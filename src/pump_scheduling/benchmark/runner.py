"""Uruchamianie benchmarku: zadania metoda × sieć × scenariusz w osobnych procesach.

Każde zadanie zapisuje swoje doby do ``jobs/<zadanie>.csv``. Istniejące pliki są pomijane, więc
przerwany benchmark można wznowić, a nową metodę dopisać bez liczenia pozostałych od nowa.
Czasy decyzji mierzymy osobno, sekwencyjnie i na jednym wątku (``timing/``), bo równoległe zadania
zakłócałyby pomiar.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib import metadata
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from pump_scheduling.baselines import run_day
from pump_scheduling.env import make_env

from .scenarios import scenario_days

# Wersja semantyki wyników: podnieść, gdy zmiana kodu zmienia wyniki przy tym samym configu
# (wtedy wszystkie zadania liczą się od nowa przy wznowieniu).
RESULTS_VERSION = 1

# Przybliżony koszt doby dla metody (do kolejkowania: najdłuższe zadania startują pierwsze).
_COST = {"ga": 30.0, "nsga2": 30.0, "mpc": 25.0}


def _container(cfg: Any) -> Any:
    return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else cfg


def build_controller(
    method: Mapping[str, Any], network_cfg: Mapping[str, Any], config_dir: Path, checkpoint: str | None, device: str = "cpu"
):
    """Sterownik metody: wczytany checkpoint polityki RL albo baseline z ``configs/baseline/``."""
    if checkpoint is not None:
        from pump_scheduling.rl import load_policy

        return load_policy(checkpoint, deterministic=True, device=device)
    from hydra.utils import instantiate

    root = OmegaConf.create({"network": dict(network_cfg)})
    root.baseline = OmegaConf.merge(
        OmegaConf.load(Path(config_dir) / "baseline" / f"{method['baseline']}.yaml"), method.get("overrides") or {}
    )
    return instantiate(root.baseline)


def job_fingerprint(job: Mapping[str, Any]) -> str:
    """Odcisk wszystkiego, od czego zależą wyniki zadania: configi metody, env, sieci, scenariusza, checkpoint."""
    checkpoint = job.get("checkpoint")
    stamp = os.path.getmtime(checkpoint) if checkpoint and os.path.exists(checkpoint) else None
    keys = ("method_spec", "network_cfg", "env_cfg", "scenario", "scenario_spec", "days_limit", "warmup_days", "device")
    payload = {k: job.get(k) for k in keys} | {"checkpoint": checkpoint, "mtime": stamp, "version": RESULTS_VERSION}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _stored_fingerprint(path: Path) -> str | None:
    """Odcisk z pliku wyników; ``""`` dla plików sprzed odcisków, None gdy pliku nie ma."""
    if not path.exists():
        return None
    with open(path, encoding="utf-8", newline="") as f:
        row = next(csv.DictReader(f), None)
    return (row or {}).get("fingerprint") or ""


def run_job(job: Mapping[str, Any]) -> str:
    """Liczy jedno zadanie (w procesie roboczym) i zapisuje wiersze dób do ``job["out_file"]``."""
    if job.get("checkpoint"):
        import torch

        torch.set_num_threads(1)  # czas decyzji na jednym wątku, jak pozostałe metody
    env = make_env(job["network_cfg"], job["env_cfg"])
    device = job.get("device", "cpu")
    controller = build_controller(job["method_spec"], job["network_cfg"], Path(job["config_dir"]), job.get("checkpoint"), device)
    rows = []
    try:
        if job.get("warmup_days"):
            warmup_spec = {**job["scenario_spec"], "seed": int(job["scenario_spec"]["seed"]) + 100_000}
            for day in scenario_days(job["scenario"], warmup_spec, env, job["warmup_days"]):
                run_day(env, controller, day.seed, day.options)
        for day in scenario_days(job["scenario"], job["scenario_spec"], env, job.get("days_limit")):
            row = run_day(env, controller, day.seed, day.options)
            rows.append({
                "method": job["method"],
                "network": job["network"],
                "scenario": job["scenario"],
                "train_seed": job.get("train_seed", ""),
                "zero_shot": int(bool(job.get("zero_shot", False))),
                "device": device,
                "day": day.index,
                "seed": day.seed,
                "fingerprint": job_fingerprint(job),
                **row,
            })  # fmt: skip
    finally:
        if hasattr(controller, "close"):
            controller.close()
        env.close()
    if not rows:
        raise ValueError(f"Scenariusz {job['scenario']} nie ma żadnej doby (days_limit={job.get('days_limit')})")
    out = Path(job["out_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out)
    return str(out)


def expand_jobs(cfg: DictConfig, config_dir: Path, out_dir: Path) -> tuple[list[dict], list[dict]]:
    """Lista zadań głównych (wszystkie doby) i zadań pomiaru czasu."""
    from pump_scheduling.rl import checkpoint_info

    env_cfg = _container(cfg.env)
    holdout = set(cfg.get("holdout_networks") or [])
    devices = [d for d in (cfg.timing.get("devices") or ["cpu"]) if d == "cpu" or _cuda_available()]
    jobs, timing = [], []
    for network in cfg.networks:
        network_cfg = OmegaConf.to_container(OmegaConf.load(config_dir / "network" / f"{network}.yaml"))
        for name, method in cfg.methods.items():
            method = _container(method)
            variants: list[dict[str, Any]] = []
            if method.get("checkpoints"):
                paths = sorted(glob.glob(method["checkpoints"]))
                if not paths:
                    print(f"UWAGA: metoda {name}: brak checkpointów {method['checkpoints']}, pomijam")
                for path in paths:
                    info = checkpoint_info(path)
                    trained_on = info["network"] if isinstance(info["network"], list) else [info["network"]]
                    if holdout.intersection(trained_on):
                        raise ValueError(
                            f"{path}: trening na sieci {sorted(holdout.intersection(trained_on))} z holdout_networks "
                            "(sieci tylko do testu zero-shot)"
                        )
                    variants.append({
                        "checkpoint": path,
                        "train_seed": info["seed"],
                        "zero_shot": network not in trained_on,
                        "suffix": f"__s{info['seed']}",
                    })  # fmt: skip
            else:
                variants.append({"checkpoint": None, "train_seed": "", "zero_shot": False, "suffix": ""})
            for v_index, variant in enumerate(variants):
                common = {
                    "method": name,
                    "method_spec": method,
                    "network": network,
                    "network_cfg": network_cfg,
                    "env_cfg": env_cfg,
                    "config_dir": str(config_dir),
                    "checkpoint": variant["checkpoint"],
                    "train_seed": variant["train_seed"],
                    "zero_shot": variant["zero_shot"],
                }
                for scenario, spec in cfg.scenarios.items():
                    spec = _container(spec)
                    jobs.append({
                        **common,
                        "scenario": scenario,
                        "scenario_spec": spec,
                        "days_limit": cfg.days_limit,
                        "out_file": str(out_dir / "jobs" / f"{name}{variant['suffix']}__{network}__{scenario}.csv"),
                        "cost": _COST.get(method.get("baseline", ""), 1.0) * min(spec["days"], spec["days"] if cfg.days_limit is None else cfg.days_limit),
                    })  # fmt: skip
                if v_index == 0 and cfg.timing.days > 0:
                    spec = _container(cfg.scenarios[cfg.timing.scenario])
                    # Baseline'y liczą tylko na CPU; polityki RL mierzymy na każdym urządzeniu z listy.
                    for device in devices if variant["checkpoint"] else ["cpu"]:
                        timing.append({
                            **common,
                            "device": device,
                            "scenario": cfg.timing.scenario,
                            "scenario_spec": spec,
                            "days_limit": cfg.timing.days,
                            "warmup_days": cfg.timing.warmup_days,
                            "out_file": str(out_dir / "timing" / f"{name}__{network}__{device}.csv"),
                        })  # fmt: skip
    return jobs, timing


def _cuda_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def run_jobs(jobs: list[dict], workers: int, overwrite: bool) -> list[str]:
    """Liczy brakujące zadania równolegle. Zwraca opisy zadań, które się nie udały."""
    pending, legacy = [], 0
    for j in jobs:
        stored = _stored_fingerprint(Path(j["out_file"]))
        if stored == "":  # plik sprzed odcisków: zostaje (nie wiemy, z jakiego configu powstał)
            legacy += 1
        if overwrite or stored is None or (stored and stored != job_fingerprint(j)):
            pending.append(j)
    if legacy and not overwrite:
        print(f"UWAGA: {legacy} plików wyników bez odcisku configu (sprzed tej wersji) jest pomijanych jako gotowe; "
              "po zmianie configu lub kodu użyj overwrite=true albo nowego name")  # fmt: skip
    pending.sort(key=lambda j: -j.get("cost", 1.0))
    print(f"Zadania: {len(jobs)}, do policzenia: {len(pending)}, procesy: {workers}")
    failures: list[str] = []
    if not pending:
        return failures
    start = time.perf_counter()
    if workers <= 1:
        for k, job in enumerate(pending, 1):
            failures += _run_one(job, k, len(pending), start)
        return failures
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_job, job): job for job in pending}
        for k, future in enumerate(as_completed(futures), 1):
            job = futures[future]
            try:
                future.result()
                print(f"[{k}/{len(pending)}, {time.perf_counter() - start:.0f} s] {Path(job['out_file']).stem}")
            except Exception as error:  # zadanie się nie udało: raportujemy i liczymy dalej
                failures.append(f"{Path(job['out_file']).stem}: {error!r}")
                print(f"[{k}/{len(pending)}] BŁĄD {failures[-1]}")
    return failures


def _run_one(job: dict, k: int, n: int, start: float) -> list[str]:
    try:
        run_job(job)
        print(f"[{k}/{n}, {time.perf_counter() - start:.0f} s] {Path(job['out_file']).stem}")
        return []
    except Exception as error:
        print(f"[{k}/{n}] BŁĄD {Path(job['out_file']).stem}: {error!r}")
        return [f"{Path(job['out_file']).stem}: {error!r}"]


def environment_info() -> dict[str, Any]:
    """Sprzęt, wersje bibliotek i commit, żeby wyniki dało się odtworzyć."""

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return ""

    versions = {}
    for package in ("numpy", "torch", "pymoo", "wntr", "epanet-plus", "gymnasium"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            pass
    gpu = ""
    try:
        import torch

        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        pass
    return {
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "cpu_count": os.cpu_count(),
        "gpu": gpu,
        "versions": versions,
    }


def write_meta(out_dir: Path, cfg: DictConfig, started: float, failures: list[str]) -> None:
    """Zapisuje meta.json. Przy wznowieniu sumuje czas liczenia i zachowuje datę pierwszego przebiegu."""
    meta_file = out_dir / "meta.json"
    previous = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    now = time.time()
    meta = {
        **environment_info(),
        "started": previous.get("started", time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(started))),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
        "duration_s": round(previous.get("duration_s", 0.0) + now - started, 1),
        "runs": previous.get("runs", 0) + 1,
        "failures": failures,  # z ostatniego przebiegu; wcześniejsze nieudane zadania liczą się przy wznowieniu
        "config": OmegaConf.to_container(cfg, resolve=True),
    }
    meta_file.write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
