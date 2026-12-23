"""Ocena jednego modelu albo baseline'u: doby scenariuszy benchmarku, metryki protokołu, bez porównań.

Pełny benchmark (``run_benchmark``) liczy wszystkie metody i porównuje je parami; ta funkcja służy
do szybkiego sprawdzenia jednej metody na tych samych dobach i tymi samymi metrykami.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np

from pump_scheduling.baselines import run_day
from pump_scheduling.env import make_env

from .scenarios import Day, scenario_days, validation_days
from .stats import bootstrap_ci

# Metryki podsumowania w kolejności ważności (bezpieczeństwo → koszt → zużycie → czas); opis w docs/benchmark/README.md.
SUMMARY_METRICS = (
    "feasible",
    "pressure_violation_node_hours",
    "tank_violation_hours",
    "final_level_deficit_max",
    "unmet_demand_frac",
    "adjusted_cost",
    "energy_cost",
    "switches",
    "decision_ms",
)
WITH_CI = ("feasible", "adjusted_cost")


def evaluation_days(
    scenarios: Mapping[str, Mapping[str, Any]],
    env,
    split: str = "test",
    days_limit: int | None = None,
    only: Sequence[str] | None = None,
) -> list[Day]:
    """Doby oceny: ``test`` = doby benchmarku, ``validation`` = te same scenariusze z seedami walidacji RL."""
    if split not in ("test", "validation"):
        raise ValueError("split: test | validation")
    names = list(only) if only else list(scenarios)
    unknown = set(names) - set(scenarios)
    if unknown:
        raise ValueError(f"Nieznane scenariusze: {sorted(unknown)}")
    days: list[Day] = []
    for name in names:
        spec = scenarios[name]
        n = int(spec["days"]) if days_limit is None else min(int(spec["days"]), int(days_limit))
        if split == "test":
            days += scenario_days(name, spec, env, n)
        else:
            days += validation_days(scenarios, {name: n}, env)
    return days


def _build_controller(checkpoint: str | None, baseline: Mapping[str, Any] | None):
    if checkpoint is not None:
        import torch

        from pump_scheduling.rl import load_policy

        torch.set_num_threads(1)  # czas decyzji na jednym wątku, jak w benchmarku
        return load_policy(checkpoint, deterministic=True)
    from hydra.utils import instantiate

    return instantiate(dict(baseline))


def _run_days(args: tuple) -> list[dict[str, Any]]:
    network_cfg, env_cfg, checkpoint, baseline, days = args
    env = make_env(network_cfg, env_cfg)
    controller = _build_controller(checkpoint, baseline)
    try:
        return [{"scenario": d.scenario, "day": d.index, "seed": d.seed, **run_day(env, controller, d.seed, d.options)} for d in days]
    finally:
        if hasattr(controller, "close"):
            controller.close()
        env.close()


def evaluate(
    network_cfg: Mapping[str, Any],
    env_cfg: Mapping[str, Any],
    scenarios: Mapping[str, Mapping[str, Any]],
    *,
    checkpoint: str | None = None,
    baseline: Mapping[str, Any] | None = None,
    split: str = "test",
    days_limit: int | None = None,
    only: Sequence[str] | None = None,
    workers: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ocena jednej metody: polityki RL (``checkpoint``) albo baseline'u (config z ``_target_``).

    Zwraca (wiersze dób, podsumowanie): podsumowanie ma wiersz na scenariusz i wiersz ``wszystkie``
    ze średnimi ``SUMMARY_METRICS`` i 95% przedziałami ufności (bootstrap po dobach) dla ``WITH_CI``.
    ``workers`` > 1 dzieli doby między procesy: szybciej dla MPC i GA, ale czasy decyzji są wtedy
    mniej dokładne (procesy konkurują o CPU).
    """
    if (checkpoint is None) == (baseline is None):
        raise ValueError("Podaj dokładnie jedno: checkpoint albo baseline")
    probe = make_env(network_cfg, env_cfg)
    try:
        days = evaluation_days(scenarios, probe, split, days_limit, only)
    finally:
        probe.close()
    if not days:
        raise ValueError("Brak dób do oceny")
    workers = max(1, min(int(workers), len(days)))
    chunks = [days[i::workers] for i in range(workers)]
    args = [(dict(network_cfg), dict(env_cfg), checkpoint, None if baseline is None else dict(baseline), c) for c in chunks]
    if workers == 1:
        rows = _run_days(args[0])
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [row for part in pool.map(_run_days, args) for row in part]
    order = {(d.scenario, d.index): i for i, d in enumerate(days)}
    rows.sort(key=lambda r: order[(r["scenario"], r["day"])])
    return rows, summarize(rows)


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Średnie metryk na scenariusz i łącznie (``wszystkie``), z przedziałami ufności dla ``WITH_CI``."""
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault(row["scenario"], []).append(row)
    groups["wszystkie"] = list(rows)
    out = []
    for name, group in groups.items():
        entry: dict[str, Any] = {"scenario": name, "days": len(group)}
        for key in SUMMARY_METRICS:
            values = np.array([float(r[key]) for r in group])
            entry[key] = float(np.nanmean(values))
            if key in WITH_CI:
                entry[f"{key}_ci_low"], entry[f"{key}_ci_high"] = bootstrap_ci(values)
        out.append(entry)
    return out
