"""Scenariusze testowe benchmarku (opis: docs/benchmark/README.md).

Doba testowa = seed środowiska (losuje popyt) + opcje resetu (zdarzenia, nietypowy popyt, poziomy
startowe). Zdarzenia losujemy osobnym generatorem z tego samego seeda, więc każda metoda dostaje
dokładnie te same doby, niezależnie od kolejności uruchamiania.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pump_scheduling.env import PumpSchedulingEnv

SCENARIO_KEYS = ("days", "seed", "description", "demand_scale", "tank_levels", "pump_outage", "fire", "leak")


@dataclass(frozen=True)
class Day:
    scenario: str
    index: int
    seed: int
    options: dict[str, Any] = field(default_factory=dict)


def _uniform_int(rng: np.random.Generator, bounds) -> int:
    lo, hi = bounds
    return int(rng.integers(int(lo), int(hi) + 1))


def scenario_days(name: str, spec: Mapping[str, Any], env: PumpSchedulingEnv, limit: int | None = None) -> list[Day]:
    """Doby scenariusza ``name`` na sieci ``env``. ``limit`` skraca scenariusz (szybkie testy)."""
    unknown = set(spec) - set(SCENARIO_KEYS)
    if unknown:
        raise ValueError(f"Scenariusz {name}: nieznane klucze {sorted(unknown)}")
    n_days = int(spec["days"]) if limit is None else min(int(spec["days"]), int(limit))
    days = []
    for index in range(n_days):
        seed = int(spec["seed"]) + index
        rng = np.random.default_rng([seed, 2026])  # strumień zdarzeń niezależny od losowania popytu w env
        options: dict[str, Any] = {}
        events: list[dict[str, Any]] = []
        if "demand_scale" in spec:
            lo, hi = spec["demand_scale"]
            options["episode_scale"] = float(rng.uniform(lo, hi))
        if "tank_levels" in spec:
            lo, hi = spec["tank_levels"]
            options["tank_levels"] = [float(v) for v in rng.uniform(lo, hi, len(env.tank_ids))]
        if "pump_outage" in spec:
            o = spec["pump_outage"]
            start = _uniform_int(rng, o["start_h"])
            events.append({
                "type": "pump_outage",
                "pump": str(rng.choice(env.pump_ids)),
                "start_h": start,
                "end_h": start + float(o["duration_h"]),
            })  # fmt: skip
        if "fire" in spec:
            f = spec["fire"]
            start = _uniform_int(rng, f["start_h"])
            flow = f.get("flow_lps") or float(f["flow_frac"]) * env.mean_demand_lps
            events.append({
                "type": "fire",
                "node": str(rng.choice(env.demand_node_ids)),
                "flow_lps": float(flow),
                "start_h": start,
                "end_h": start + float(f["duration_h"]),
            })  # fmt: skip
        if "leak" in spec:
            leak = spec["leak"]
            start = _uniform_int(rng, leak["start_h"])
            # Emiter q = C * p^0.5: przy typowym ciśnieniu sieci wyciek to flow_frac średniego popytu.
            emitter = float(leak["flow_frac"]) * env.mean_demand_lps / np.sqrt(max(env.typical_pressure_m, 1.0))
            duration = leak.get("duration_h")
            events.append({
                "type": "leak",
                "node": str(rng.choice(env.demand_node_ids)),
                "emitter": emitter,
                "start_h": start,
                "end_h": float("inf") if duration is None else start + float(duration),
            })  # fmt: skip
        if events:
            options["events"] = events
        days.append(Day(name, index, seed, options))
    return days
