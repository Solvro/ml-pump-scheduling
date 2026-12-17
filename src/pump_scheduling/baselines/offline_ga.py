"""GA / NSGA-II offline: przed dobą optymalizujemy cały harmonogram pomp na znanym scenariuszu tej doby."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.problem import Problem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize

from pump_scheduling.env import PumpSchedulingEnv

from .common import PlanningModel, action_levels, current_state
from .level_rules import LevelRules


class _ScheduleProblem(Problem):
    """Geny = indeksy poziomów akcji dla każdej pary (krok, pompa); ocena = symulacja całej doby.

    GA: minimalizujemy minus nagrodę. NSGA-II: kryteria (koszt energii, liczba przełączeń),
    ograniczenie: suma naruszeń ciśnienia, zbiorników i poziomu końcowego musi wynosić 0.
    """

    def __init__(self, model: PlanningModel, start: dict, levels: np.ndarray, n_pumps: int, multi_objective: bool):
        self.model, self.start, self.levels = model, start, levels
        self.shape = (model.n_steps, n_pumps)
        self.multi_objective = multi_objective
        super().__init__(
            n_var=model.n_steps * n_pumps,
            n_obj=2 if multi_objective else 1,
            n_ieq_constr=1 if multi_objective else 0,
            xl=0,
            xu=len(levels) - 1,
            vtype=int,
        )

    def decode(self, x: np.ndarray) -> np.ndarray:
        return self.levels[np.round(x).astype(int).reshape(self.shape)]

    def _evaluate(self, X, out, *args, **kwargs):
        results = [self.model.evaluate(self.decode(x), self.start) for x in X]
        if self.multi_objective:
            out["F"] = np.array([[r["energy_cost_norm"], r["switches"]] for r in results])
            out["G"] = np.array([[r["constraint_cost"]] for r in results])  # <= 0 znaczy: bez naruszeń
        else:
            out["F"] = np.array([[-r["reward"]] for r in results])


class OfflineGA:
    """Optymalizacja harmonogramu na całą dobę z pełną wiedzą o jej popycie (opis: docs/baselines/ga_nsga2.md).

    - ``algorithm="ga"``: jedno kryterium, ta sama nagroda co dla RL (koszt energii + ważone kary).
    - ``algorithm="nsga2"``: dwa kryteria (koszt energii, liczba przełączeń pomp) i ograniczenie twarde
      (zero naruszeń ciśnienia, zbiorników i poziomu końcowego). Z dopuszczalnych harmonogramów
      wybieramy ten z najlepszą nagrodą środowiska.

    Populacja startowa jest losowa, z jednym harmonogramem z reguł poziomowych.
    """

    def __init__(
        self,
        algorithm: str = "ga",
        pop_size: int = 50,
        n_gen: int = 60,
        speed_levels: list[float] | None = None,
        pump_tank: Mapping[str, str] | None = None,
        seed: int = 0,
    ):
        if algorithm not in ("ga", "nsga2"):
            raise ValueError("algorithm musi być 'ga' albo 'nsga2'")
        self.algorithm = algorithm
        self.pop_size = pop_size
        self.n_gen = n_gen
        self.speed_levels = speed_levels
        self.pump_tank = pump_tank  # dla harmonogramu z reguł w populacji startowej
        self.seed = seed
        self._model: PlanningModel | None = None

    def reset(self, env: PumpSchedulingEnv) -> None:
        """Planowanie całej doby; ``env`` jest tuż po ``reset``."""
        if self._model is None:
            self._model = PlanningModel(env)
        levels = action_levels(env, self.speed_levels)
        self.levels = levels
        start = current_state(env)
        n_pumps = len(env.pump_ids)
        problem = _ScheduleProblem(self._model, start, levels, n_pumps, self.algorithm == "nsga2")

        rng = np.random.default_rng(self.seed)
        initial = rng.integers(0, len(levels), (self.pop_size, problem.n_var))
        initial[0] = self._rules_schedule(env, start, levels).reshape(-1)
        operators = dict(
            sampling=initial,
            crossover=SBX(prob=1.0, eta=3.0, vtype=float, repair=RoundingRepair()),
            mutation=PM(prob=1.0, eta=3.0, vtype=float, repair=RoundingRepair()),
            eliminate_duplicates=True,
        )
        algorithm = (NSGA2 if self.algorithm == "nsga2" else GA)(pop_size=self.pop_size, **operators)
        result = minimize(problem, algorithm, ("n_gen", self.n_gen), seed=self.seed, verbose=False)

        if self.algorithm == "nsga2":
            # Spośród harmonogramów bez naruszeń bierzemy ten z najlepszą nagrodą środowiska
            # (wspólna miara dla wszystkich metod); jeśli żaden nie jest dopuszczalny, najmniej naruszający.
            X, G = result.pop.get("X"), result.pop.get("G")[:, 0]
            feasible = G <= 1e-9
            candidates = X[feasible] if feasible.any() else X[[int(np.argmin(G))]]
            rewards = [self._model.evaluate(problem.decode(x), start)["reward"] for x in candidates]
            best = candidates[int(np.argmax(rewards))]
        else:
            best = np.atleast_2d(result.X)[0]
        self.schedule = np.round(best).astype(int).reshape(problem.shape)

    def act(self, env: PumpSchedulingEnv, obs: dict | None = None) -> np.ndarray:
        return self.levels[self.schedule[env.step_index]]

    def close(self) -> None:
        if self._model is not None:
            self._model.close()
            self._model = None

    def _rules_schedule(self, env: PumpSchedulingEnv, start: dict, levels: np.ndarray) -> np.ndarray:
        """Harmonogram, który dałyby reguły poziomowe na tej dobie (indeksy w ``levels``)."""
        model_env = self._model.env
        model_env.reset(options=start)
        rules = LevelRules(pump_tank=self.pump_tank)
        rules.reset(model_env)
        schedule = []
        for _ in range(model_env.n_steps):
            on = rules.act(model_env)
            schedule.append(np.where(on > 0, int(np.argmin(np.abs(levels - 1.0))), 0))
            model_env.step(levels[schedule[-1]])
        return np.array(schedule)
