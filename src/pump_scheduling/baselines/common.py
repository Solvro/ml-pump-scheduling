"""Wspólne elementy baseline'ów: interfejs, model do planowania i ocena jednej doby."""

from __future__ import annotations

import time
from typing import Any, Protocol

import numpy as np

from pump_scheduling.env import PumpSchedulingEnv

SUMMED_METRICS = ("energy_kwh", "energy_cost", "pressure_violations", "tank_violations", "switches")


class Baseline(Protocol):
    """Sterownik pomp. ``reset`` wołamy na początku doby (po ``env.reset``), ``act`` w każdym kroku.

    Baseline czyta stan bezpośrednio ze środowiska (``env.tank_levels``, ``env.time_s`` ...),
    a nie z obserwacji dla RL.
    """

    def reset(self, env: PumpSchedulingEnv) -> None: ...

    def act(self, env: PumpSchedulingEnv) -> np.ndarray: ...


def action_levels(env: PumpSchedulingEnv, speed_levels: list[float] | None) -> np.ndarray:
    """Dyskretne wartości akcji jednej pompy, spośród których wybierają MPC i GA."""
    if env.action_type == "onoff":
        return np.array([0.0, 1.0])
    if speed_levels is None:
        raise ValueError("Dla action_type=speed podaj speed_levels, np. [0, 0.7, 0.85, 1.0]")
    return np.asarray(speed_levels, dtype=np.float64)


def current_state(env: PumpSchedulingEnv, demand_scenario: tuple[float, np.ndarray] | None = None) -> dict[str, Any]:
    """Bieżący stan środowiska jako ``options`` do ``reset`` modelu planującego."""
    return {
        "demand_scenario": demand_scenario if demand_scenario is not None else env.demand_scenario,
        "tank_levels": env.tank_levels,
        "start_time_s": env.time_s,
        "pump_on": env.pump_on,
        "pump_speed": env.pump_speed,
        "final_level_target": env.final_level_target,  # koniec horyzontu porównujemy ze startem doby
    }


class PlanningModel:
    """Kopia środowiska do symulowania planów od zadanego stanu.

    Popyt nie jest losowany: scenariusz (rzeczywisty albo prognoza) podajemy w ``start``.
    """

    def __init__(self, env: PumpSchedulingEnv, horizon_h: int | None = None):
        overrides: dict[str, Any] = {
            "demand": {"episode_scale_std": 0.0, "node_scale_std": 0.0, "forecast_noise_std": 0.0},
            "init_tank_level_frac": None,
        }
        if horizon_h is not None:
            overrides["horizon_h"] = horizon_h
        self.env = env.clone(**overrides)
        self.n_steps = self.env.n_steps

    def evaluate(self, plan: np.ndarray, start: dict[str, Any], check_after: int | None = None) -> dict[str, float]:
        """Symuluje plan (n_steps × liczba pomp) od stanu ``start``. Zwraca sumy nagrody i składników.

        ``check_after``: po tylu krokach liczymy dodatkowo spadek poziomów względem
        ``start["final_level_target"]`` (``check_deficit``), np. w chwili końca doby wewnątrz horyzontu.
        """
        self.env.reset(options=start)
        total = {"reward": 0.0, "energy_cost_norm": 0.0, "constraint_cost": 0.0, "switches": 0.0, "check_deficit": 0.0}
        for step, action in enumerate(plan, start=1):
            _, reward, terminated, truncated, info = self.env.step(action)
            total["reward"] += reward
            total["energy_cost_norm"] += info["energy_cost_norm"]
            total["constraint_cost"] += info["cost"]
            total["switches"] += info["switches"]
            if step == check_after:
                total["check_deficit"] = float(np.mean(np.clip(start["final_level_target"] - info["tank_levels"], 0.0, None)))
            if terminated or truncated:
                break
        return total

    def close(self) -> None:
        self.env.close()


def run_day(env: PumpSchedulingEnv, baseline: Baseline, seed: int) -> dict[str, float]:
    """Jedna doba testowa: metryki z protokołu, czas planowania przed dobą i średni czas decyzji."""
    env.reset(seed=seed)
    start = time.perf_counter()
    baseline.reset(env)
    plan_s = time.perf_counter() - start

    row = dict.fromkeys(("reward", *SUMMED_METRICS), 0.0)
    decision_s, unmet, warning_steps = [], [], 0
    while True:
        start = time.perf_counter()
        action = baseline.act(env)
        decision_s.append(time.perf_counter() - start)
        _, reward, terminated, truncated, info = env.step(action)
        row["reward"] += reward
        for key in SUMMED_METRICS:
            row[key] += info[key]
        unmet.append(info["unmet_demand_frac"])
        warning_steps += bool(info["epanet_warnings"])
        if terminated or truncated:
            break
    row.update(
        final_level_deficit=info["final_level_deficit"],
        unmet_demand_frac=float(np.mean(unmet)),
        epanet_warning_steps=warning_steps,
        decision_ms=1000.0 * float(np.mean(decision_s)),
        plan_s=plan_s,
    )
    return row
