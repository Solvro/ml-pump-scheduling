"""Benchmark: wszystkie metody na tych samych sieciach, scenariuszach i metrykach (docs/benchmark/README.md)."""

from __future__ import annotations

import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from .evaluate import evaluate, evaluation_days, summarize
from .metrics import METRICS, Metric
from .report import write_report
from .runner import expand_jobs, run_job, run_jobs, write_meta
from .scenarios import Day, scenario_days

__all__ = [
    "METRICS",
    "Day",
    "Metric",
    "evaluate",
    "evaluation_days",
    "run_benchmark",
    "run_job",
    "scenario_days",
    "summarize",
    "write_report",
]


def run_benchmark(cfg: DictConfig, config_dir: Path, repo_dir: Path) -> Path:
    """Liczy brakujące zadania, mierzy czasy decyzji i składa raport. Zwraca ścieżkę report.md."""
    from pump_scheduling.rl import checkpoint_info

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    jobs, timing = expand_jobs(cfg, config_dir, out_dir)
    failures: list[str] = []
    if not cfg.report_only:
        failures += run_jobs(jobs, cfg.workers, cfg.overwrite)
        print("Pomiar czasu decyzji (sekwencyjnie, jeden wątek)")
        failures += run_jobs(timing, 1, cfg.overwrite)
        write_meta(out_dir, cfg, started, failures)

    # Czas treningu metod uczonych: średnia po checkpointach (do tabeli nakładu wdrożenia).
    train_times = {}
    for job in jobs:
        if job["checkpoint"]:
            train_times.setdefault(job["method"], {})[job["checkpoint"]] = checkpoint_info(job["checkpoint"])["train_time_s"]
    train_min = {m: sum(t.values()) / len(t) / 60.0 for m, t in train_times.items() if all(v is not None for v in t.values())}

    publish = repo_dir / cfg.publish if cfg.publish else None
    report = write_report(
        out_dir, OmegaConf.to_container(cfg, resolve=True), repo_dir / "docs" / "benchmark" / "README.md", train_min, publish
    )
    print(f"Raport: {report}" + (f" (kopia: {publish})" if publish else ""))
    if failures:
        print(f"UWAGA: {len(failures)} zadań się nie udało, szczegóły w meta.json")
    return report
