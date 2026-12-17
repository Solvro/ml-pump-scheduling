"""Reguły poziomowe zbiorników: pompa włącza się przy niskim poziomie swojego zbiornika, wyłącza przy wysokim."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np

from pump_scheduling.env import PumpSchedulingEnv


class LevelRules:
    """Sterowanie on/off z histerezą, jak w typowym wodociągu (opis: docs/baselines/level_rules.md).

    Każda pompa pilnuje jednego zbiornika. Gdy jego poziom spadnie do ``low`` (ułamek zakresu),
    pompa się włącza; gdy dojdzie do ``high``, wyłącza się; pomiędzy zachowuje poprzedni stan.
    """

    def __init__(self, low: float = 0.2, high: float = 0.8, pump_tank: Mapping[str, str] | None = None):
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("Wymagane 0 <= low < high <= 1")
        self.low, self.high = low, high
        self.pump_tank = {str(k): str(v) for k, v in (pump_tank or {}).items()}

    def reset(self, env: PumpSchedulingEnv) -> None:
        self.tank_of_pump = [self._tank_for(env, pump_id) for pump_id in env.pump_ids]
        self._on = env.pump_on

    def act(self, env: PumpSchedulingEnv, obs: dict | None = None) -> np.ndarray:
        levels = env.tank_levels
        for p, tank in enumerate(self.tank_of_pump):
            if tank is None:  # sieć bez zbiorników: pompa pracuje cały czas
                self._on[p] = True
            elif levels[tank] <= self.low:
                self._on[p] = True
            elif levels[tank] >= self.high:
                self._on[p] = False
        return self._on.astype(np.float64)  # 1.0 = praca z prędkością nominalną

    def _tank_for(self, env: PumpSchedulingEnv, pump_id: str) -> int | None:
        """Indeks zbiornika (w ``env.tank_ids``) sterującego pompą: z configu albo najbliższy w sieci."""
        if pump_id in self.pump_tank:
            return env.tank_ids.index(self.pump_tank[pump_id])
        if not env.tank_ids:
            return None
        # Najbliższy zbiornik od strony tłocznej pompy, licząc liczbę odcinków rur (pomijamy pompy).
        pump_links = {env.link_ids.index(p) for p in env.pump_ids}
        neighbours: dict[int, list[int]] = {}
        for link, (a, b) in enumerate(env.edge_index.T):
            if link not in pump_links:
                neighbours.setdefault(int(a), []).append(int(b))
                neighbours.setdefault(int(b), []).append(int(a))
        tank_nodes = {env.node_ids.index(t): i for i, t in enumerate(env.tank_ids)}
        start = int(env.edge_index[1, env.link_ids.index(pump_id)])
        seen, queue = {start}, deque([start])
        while queue:
            node = queue.popleft()
            if node in tank_nodes:
                return tank_nodes[node]
            for nxt in neighbours.get(node, []):
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return None
