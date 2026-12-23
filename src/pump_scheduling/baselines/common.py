"""Wspólne elementy baseline'ów: interfejs, model do planowania i ocena jednej doby."""

from __future__ import annotations

import time
from typing import Any, Protocol

import numpy as np

from pump_scheduling.env import PumpSchedulingEnv

# Metryki sumowane po krokach doby.
SUMMED_METRICS = (
    "energy_kwh", "energy_cost", "pressure_violations", "tank_violations", "switches",
    "demand_m3", "unmet_m3", "leak_m3",
)  # fmt: skip


class Baseline(Protocol):
    """Sterownik pomp. ``reset`` wołamy na początku doby (po ``env.reset``), ``act`` w każdym kroku.

    ``act`` dostaje środowisko i bieżącą obserwację. Baseline'y czytają stan bezpośrednio ze środowiska
    (``env.tank_levels``, ``env.time_s`` ...), a polityki RL z obserwacji.
    """

    def reset(self, env: PumpSchedulingEnv) -> None: ...

    def act(self, env: PumpSchedulingEnv, obs: dict[str, np.ndarray]) -> np.ndarray: ...


def step_violations(info: dict[str, Any]) -> tuple[float, float]:
    """Naruszenia w kroku: (liczba, ciągła miara).

    Liczba: krok z ciśnieniem poza zakresem w którymkolwiek węźle (1) + krok, po którym któryś
    zbiornik jest pusty lub pełny (1). Ciągła miara wskazuje kierunek poprawy: średni względny
    niedobór i nadmiar ciśnienia plus odsetek zbiorników na granicy.
    Ten sam cel optymalizują PPO (``rl/ppo.py: Objective``) i MPC z ``objective: violations``.
    """
    levels = info["tank_levels"]
    count = float(info["pressure_violations"] > 0) + float(info["tank_violations"] > 0)
    shaped = info["pressure_deficit"] + info["pressure_excess"] + info["tank_violations"] / max(len(levels), 1)
    return count, float(shaped)


def final_level_violation(levels: np.ndarray, target: np.ndarray, margin: float = 0.0) -> tuple[float, float]:
    """Naruszenie poziomu końcowego: (1, jeśli któryś zbiornik jest poniżej celu + ``margin``; średni + największy brak)."""
    if not len(levels):
        return 0.0, 0.0
    short = np.clip(np.asarray(target) + margin - np.asarray(levels), 0.0, None)
    return float(short.max() > 0), float(short.mean() + short.max())


def action_levels(env: PumpSchedulingEnv, speed_levels: list[float] | None) -> np.ndarray:
    """Dyskretne wartości akcji jednej pompy, spośród których wybierają MPC i GA."""
    if env.action_type == "onoff":
        return np.array([0.0, 1.0])
    if speed_levels is None:
        raise ValueError("Dla action_type=speed podaj speed_levels, np. [0, 0.7, 0.85, 1.0]")
    return np.asarray(speed_levels, dtype=np.float64)


def current_state(env: PumpSchedulingEnv, demand: str = "perfect", events: str = "hindsight") -> dict[str, Any]:
    """Bieżący stan środowiska jako ``options`` do ``reset`` modelu planującego.

    ``demand``: ``"perfect"`` = rzeczywisty popyt doby, ``"forecast"`` = prognoza doby
    (ta sama, z której korzysta obserwacja RL).
    ``events``: ``"hindsight"`` = wszystkie zdarzenia doby, także przyszłe; ``"known"`` = tylko zdarzenia
    trwające teraz, przy założeniu, że potrwają do końca horyzontu (nie wiadomo, kiedy usuną awarię).
    """
    if demand not in ("perfect", "forecast") or events not in ("hindsight", "known"):
        raise ValueError("demand: perfect|forecast, events: hindsight|known")
    if events == "hindsight":
        day_events = env.events
    else:
        # ta sama reguła co w środowisku: zdarzenie działające w kroku, który zaczyna się teraz
        day_events = [{**e, "end_h": float("inf")} for e in env.events if env.event_active(e, env.time_s)]
    return {
        "demand_scenario": env.demand_scenario if demand == "perfect" else env.demand_forecast,
        "tank_levels": env.tank_levels,
        "start_time_s": env.time_s,
        "pump_on": env.pump_on,
        "pump_speed": env.pump_speed,
        "final_level_target": env.final_level_target,  # koniec horyzontu porównujemy ze startem doby
        "events": day_events,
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

    def evaluate(
        self, plan: np.ndarray, start: dict[str, Any], check_after: int | None = None, final_margin: float = 0.0
    ) -> dict[str, float]:
        """Symuluje plan (n_steps × liczba pomp) od stanu ``start``. Zwraca sumy nagrody i składników.

        ``check_after``: po tylu krokach liczymy dodatkowo spadek poziomów względem
        ``start["final_level_target"]`` (``check_deficit``), np. w chwili końca doby wewnątrz horyzontu.
        ``violations`` i ``violation_shaped`` sumują ``step_violations`` oraz naruszenie poziomu
        końcowego (z marginesem ``final_margin``) po ``check_after`` krokach i na końcu horyzontu.
        """
        self.env.reset(options=start)
        total = {"reward": 0.0, "energy_cost_norm": 0.0, "constraint_cost": 0.0, "switches": 0.0, "check_deficit": 0.0,
                 "violations": 0.0, "violation_shaped": 0.0}  # fmt: skip
        target = start["final_level_target"]
        for step, action in enumerate(plan, start=1):
            _, reward, terminated, truncated, info = self.env.step(action)
            total["reward"] += reward
            total["energy_cost_norm"] += info["energy_cost_norm"]
            total["constraint_cost"] += info["cost"]
            total["switches"] += info["switches"]
            count, shaped = step_violations(info)
            if step == check_after or terminated or truncated:
                final_count, final_shaped = final_level_violation(info["tank_levels"], target, final_margin)
                count, shaped = count + final_count, shaped + final_shaped
            total["violations"] += count
            total["violation_shaped"] += shaped
            if step == check_after:
                total["check_deficit"] = float(np.mean(np.clip(target - info["tank_levels"], 0.0, None)))
            if terminated or truncated:
                break
        return total

    def close(self) -> None:
        self.env.close()


class DayRecorder:
    """Metryki protokołu dla jednej doby, zbierane krok po kroku (``run_day`` i wsadowa walidacja RL)."""

    def __init__(self, env: PumpSchedulingEnv):
        self.env = env
        self.row = dict.fromkeys(("reward", *SUMMED_METRICS), 0.0)
        self.pump_switches = np.zeros(len(env.pump_ids), dtype=np.int64)
        self.min_pressure, self.max_pressure, self.peak_kw = np.inf, -np.inf, 0.0
        self.decision_s: list[float] = []
        self.warning_steps = 0
        self.last_info: dict[str, Any] | None = None

    def add(self, reward: float, info: dict[str, Any], decision_s: float | None = None) -> None:
        self.row["reward"] += reward
        for key in SUMMED_METRICS:
            self.row[key] += info[key]
        self.pump_switches += info["pump_switches"]
        self.min_pressure = min(self.min_pressure, info["min_pressure_m"])
        self.max_pressure = max(self.max_pressure, info["max_pressure_m"])
        self.peak_kw = max(self.peak_kw, info["peak_power_kw"])
        self.warning_steps += bool(info["epanet_warnings"])
        if decision_s is not None:
            self.decision_s.append(decision_s)
        self.last_info = info

    def result(self, plan_s: float = 0.0) -> dict[str, float]:
        """Metryki doby; wołać po ostatnim kroku (poziom końcowy pochodzi z jego ``info``)."""
        env, row, info = self.env, dict(self.row), self.last_info
        step_h = env.step_s / 3600.0
        decision_ms = 1000.0 * np.asarray(self.decision_s if self.decision_s else [np.nan])
        row.update(
            adjusted_cost=row["energy_cost"] + info["refill_cost"],
            refill_cost=info["refill_cost"],
            pressure_violation_node_hours=row["pressure_violations"] * step_h,
            tank_violation_hours=row["tank_violations"] * step_h,
            min_pressure_m=self.min_pressure,
            max_pressure_m=self.max_pressure,
            peak_power_kw=self.peak_kw,
            max_pump_switches=int(self.pump_switches.max()),
            final_level_deficit=info["final_level_deficit"],
            final_level_deficit_max=info["final_level_deficit_max"],
            final_volume_deficit_m3=info["final_volume_deficit_m3"],
            unmet_demand_frac=row["unmet_m3"] / row["demand_m3"] if row["demand_m3"] > 0 else 0.0,
            feasible=int(
                row["pressure_violations"] == 0
                and row["tank_violations"] == 0
                and info["final_level_deficit_max"] <= env.tank_bound_tol
            ),
            epanet_warning_steps=self.warning_steps,
            decision_ms=float(np.mean(decision_ms)),
            decision_ms_p95=float(np.percentile(decision_ms, 95)),
            decision_ms_max=float(np.max(decision_ms)),
            plan_s=plan_s,
        )
        return row


def run_day(
    env: PumpSchedulingEnv, baseline: Baseline, seed: int, options: dict[str, Any] | None = None
) -> dict[str, float]:
    """Jedna doba: metryki z protokołu (docs/benchmark/README.md), czas planowania i czasy decyzji.

    ``options`` trafia do ``env.reset``, np. zdarzenia doby ze scenariusza benchmarku.
    """
    obs, _ = env.reset(seed=seed, options=options)
    start = time.perf_counter()
    baseline.reset(env)
    plan_s = time.perf_counter() - start
    recorder = DayRecorder(env)
    while True:
        start = time.perf_counter()
        action = baseline.act(env, obs)
        decision_s = time.perf_counter() - start
        obs, reward, terminated, truncated, info = env.step(action)
        recorder.add(reward, info, decision_s)
        if terminated or truncated:
            break
    return recorder.result(plan_s)
