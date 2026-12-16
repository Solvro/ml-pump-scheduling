"""MPC: w każdym kroku planujemy pompy na horyzont (domyślnie 24 h) i wykonujemy tylko pierwszy krok planu."""

from __future__ import annotations

import numpy as np

from pump_scheduling.env import PumpSchedulingEnv

from .common import PlanningModel, action_levels, current_state


class MPC:
    """Model Predictive Control na modelu EPANET (opis: docs/baselines/mpc.md).

    Plan to tablica (kroki horyzontu × pompy) indeksów w ``action_levels``. Szukamy go przeszukiwaniem
    lokalnym: zmieniamy po jednej decyzji (krok, pompa) i zostawiamy zmianę, jeśli nagroda na
    modelu rośnie. Startujemy od planu z poprzedniego kroku przesuniętego o jeden krok.
    """

    def __init__(
        self,
        horizon_h: int = 24,
        forecast: str = "perfect",
        forecast_noise_std: float = 0.1,
        max_passes: int = 3,
        speed_levels: list[float] | None = None,
        seed: int = 0,
    ):
        if forecast not in ("perfect", "noisy"):
            raise ValueError("forecast musi być 'perfect' albo 'noisy'")
        self.horizon_h = horizon_h
        self.forecast = forecast
        self.forecast_noise_std = forecast_noise_std
        self.max_passes = max_passes
        self.speed_levels = speed_levels
        self._rng = np.random.default_rng(seed)
        self._model: PlanningModel | None = None

    def reset(self, env: PumpSchedulingEnv) -> None:
        if self._model is None:
            self._model = PlanningModel(env, horizon_h=self.horizon_h)
        self.levels = action_levels(env, self.speed_levels)
        self._plan: np.ndarray | None = None

    def act(self, env: PumpSchedulingEnv) -> np.ndarray:
        start = current_state(env, self._demand_forecast(env))
        n_steps, n_pumps, top = self._model.n_steps, len(env.pump_ids), len(self.levels) - 1
        # Koniec doby wypada wewnątrz horyzontu: tam też pilnujemy poziomów (ewaluacja sprawdza je o północy).
        steps_left = env.n_steps - env.step_index
        self._check_after = steps_left if steps_left < n_steps else None
        self._final_weight = env.weights["final_level"]
        candidates = [np.zeros((n_steps, n_pumps), dtype=int), np.full((n_steps, n_pumps), top)]
        if self._plan is not None:
            candidates.append(np.vstack([self._plan[1:], self._plan[-1:]]))
        scores = [self._score(c, start) for c in candidates]
        best = int(np.argmax(scores))
        self._plan = self._local_search(candidates[best], scores[best], start)
        return self.levels[self._plan[0]]

    def close(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None

    def _demand_forecast(self, env: PumpSchedulingEnv) -> tuple[float, np.ndarray]:
        scale, node_scale = env.demand_scenario
        if self.forecast == "perfect":
            return scale, node_scale
        noise = self._rng.normal(0.0, self.forecast_noise_std, len(node_scale) + 1)
        return max(0.0, scale * (1.0 + noise[0])), np.clip(node_scale * (1.0 + noise[1:]), 0.0, None)

    def _score(self, plan: np.ndarray, start: dict) -> float:
        res = self._model.evaluate(self.levels[plan], start, check_after=self._check_after)
        return res["reward"] - self._final_weight * res["check_deficit"]

    def _local_search(self, plan: np.ndarray, best: float, start: dict) -> np.ndarray:
        plan = plan.copy()
        for _ in range(self.max_passes):
            improved = False
            for step in range(plan.shape[0]):
                for pump in range(plan.shape[1]):
                    keep = plan[step, pump]
                    for level in range(len(self.levels)):
                        if level == keep:
                            continue
                        plan[step, pump] = level
                        score = self._score(plan, start)
                        if score > best + 1e-9:
                            best, keep, improved = score, level, True
                    plan[step, pump] = keep
            if not improved:
                break
        return plan
