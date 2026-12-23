"""Środowisko Gymnasium do sterowania pompami: EPANET wywoływany krok po kroku.

Jeden krok środowiska to jeden krok decyzji (domyślnie 1 h). Akcja ustawia pompy na cały
ten krok i działa od razu. W trakcie kroku EPANET może policzyć hydraulikę kilka razy
(np. gdy zbiornik się zapełni), dlatego energię i ciśnienia zbieramy ze wszystkich obliczeń.
"""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import wntr
from epanet_plus import EPyT
from epanet_plus import EpanetConstants as C
from gymnasium import spaces

from .network import expected_demand_lps, load_network, prepare_network

NODE_FEATURES = (
    "is_junction",
    "is_tank",
    "is_reservoir",
    "elevation",  # (wysokość - najniższa wysokość w sieci) / 100 m
    "pressure",  # ciśnienie / pressure_max, tylko złącza; z ostatniego obliczenia hydrauliki (patrz niżej)
    "tank_level",  # poziom zbiornika jako ułamek zakresu [min, max]
    "tank_capacity",  # pojemność użyteczna zbiornika / dobowy popyt sieci
    "demand_forecast",  # prognoza popytu na bieżący krok (z prognozy doby) / największy popyt węzła
    "tank_target",  # poziom zbiornika wymagany na koniec doby (ułamek zakresu), 0 poza zbiornikami
    "event_demand",  # znany dodatkowy odpływ z trwających zdarzeń (pożar, wyciek) / średni popyt sieci
)
EDGE_FEATURES = (
    "is_pipe",
    "is_pump",
    "is_valve",
    "flow",  # przepływ / średni całkowity popyt sieci (ze znakiem: + zgodnie z edge_index); jak "pressure"
    "status",  # rura i zawór: 1 otwarte, 0 zamknięte; pompa: prędkość (0 = wyłączona)
    "length",  # długość rury [km]
    "diameter",  # średnica rury [m]
    "pump_head",  # wysokość podnoszenia pompy w punkcie nominalnym / 100 m
    "pump_flow",  # przepływ pompy w punkcie nominalnym / średni całkowity popyt sieci
    "available",  # pompa: 1 sprawna, 0 w awarii w najbliższym kroku; pozostałe połączenia: 0
)
# Ciśnienia i przepływy w obserwacji po kroku pochodzą z ostatniego obliczenia hydrauliki w tym kroku,
# czyli z początku jego ostatniego podkroku, przy akcji z tego kroku (zwykle godzinę przed chwilą
# obserwacji). Stanu na koniec kroku przy nowej akcji nie da się policzyć, zanim akcja zapadnie.
# Poziomy zbiorników są już na koniec kroku.
GLOBAL_FEATURES = (
    "hour_sin",
    "hour_cos",
    "price_now",
    "price_next",
    "time_left",
    "forecast_scale",  # mnożnik popytu doby z prognozy (1 = popyt nominalny z pliku .inp)
    "forecast_rest",  # prognoza popytu sieci od teraz do końca doby / nominalny popyt całej doby
    # Profil na PROFILE_STEPS kroków naprzód (indeks 0 = bieżący krok), 0 po końcu doby:
    # prognoza popytu sieci / średni popyt sieci i cena / najwyższa cena taryfy.
    "demand_ahead_0", "demand_ahead_1", "demand_ahead_2", "demand_ahead_3", "demand_ahead_4", "demand_ahead_5",
    "demand_ahead_6", "demand_ahead_7", "demand_ahead_8", "demand_ahead_9", "demand_ahead_10", "demand_ahead_11",
    "demand_ahead_12", "demand_ahead_13", "demand_ahead_14", "demand_ahead_15", "demand_ahead_16", "demand_ahead_17",
    "demand_ahead_18", "demand_ahead_19", "demand_ahead_20", "demand_ahead_21", "demand_ahead_22", "demand_ahead_23",
    "price_ahead_0", "price_ahead_1", "price_ahead_2", "price_ahead_3", "price_ahead_4", "price_ahead_5",
    "price_ahead_6", "price_ahead_7", "price_ahead_8", "price_ahead_9", "price_ahead_10", "price_ahead_11",
    "price_ahead_12", "price_ahead_13", "price_ahead_14", "price_ahead_15", "price_ahead_16", "price_ahead_17",
    "price_ahead_18", "price_ahead_19", "price_ahead_20", "price_ahead_21", "price_ahead_22", "price_ahead_23",
)
# Pierwsze cechy globalne z wersji bez profilu: checkpointy z mniejszym ``global_dim`` dostają tylko je.
N_BASE_GLOBALS = 7
PROFILE_STEPS = 24

# Informacja uprzywilejowana tylko dla krytyka w treningu (``privileged_features``), nigdy dla aktora:
# prawdziwy popyt i przyszłe zdarzenia doby. Wartości „rest” liczą się od bieżącego kroku do końca doby.
PRIVILEGED_FEATURES = (
    "true_scale",  # rzeczywisty mnożnik popytu doby
    "true_rest",  # rzeczywisty popyt sieci do końca doby / nominalny popyt doby
    "outage_rest",  # pompo-kroki w awarii do końca doby / (liczba pomp × kroki doby)
    "fire_rest",  # woda z pożarów do końca doby / nominalny popyt doby
    "leak_rest",  # woda z wycieków (przy typowym ciśnieniu) do końca doby / nominalny popyt doby
    "true_demand_ahead_0", "true_demand_ahead_1", "true_demand_ahead_2", "true_demand_ahead_3", "true_demand_ahead_4", "true_demand_ahead_5",
    "true_demand_ahead_6", "true_demand_ahead_7", "true_demand_ahead_8", "true_demand_ahead_9", "true_demand_ahead_10", "true_demand_ahead_11",
    "true_demand_ahead_12", "true_demand_ahead_13", "true_demand_ahead_14", "true_demand_ahead_15", "true_demand_ahead_16", "true_demand_ahead_17",
    "true_demand_ahead_18", "true_demand_ahead_19", "true_demand_ahead_20", "true_demand_ahead_21", "true_demand_ahead_22", "true_demand_ahead_23",
)

# Ostrzeżenia EPANET: wynik jest policzony, ale sytuacja jest nietypowa (1 = solver nie zbiegł,
# 2 = układ niestabilny, 3 = sieć rozłączona, 4 = pompa poza zakresem, 5 = zawór poza zakresem,
# 6 = ujemne ciśnienia).
EPANET_WARNINGS = range(1, 7)

DEFAULT_DEMAND = {"episode_scale_std": 0.0, "node_scale_std": 0.0, "forecast_noise_std": 0.0}

# Zdarzenia doby (reset(options={"events": [...]})), czasy w godzinach od północy doby epizodu:
#   {"type": "pump_outage", "pump": id, "start_h": 6, "end_h": 12}       pompa niedostępna (wymuszone wyłączenie)
#   {"type": "fire", "node": id, "flow_lps": 40, "start_h": 9, "end_h": 11}   dodatkowy stały pobór wody
#   {"type": "leak", "node": id, "emitter": 2.0, "start_h": 3, "end_h": 24}   wyciek: emiter q = C * p^0.5 [L/s]
# Zdarzenie działa w każdym kroku decyzyjnym, który zachodzi na przedział [start_h, end_h): od początku
# kroku, w którym wypada start_h, do końca kroku, w którym wypada end_h (gdy end_h nie jest granicą kroku).
EVENT_TYPES = ("pump_outage", "fire", "leak")
DEFAULT_REWARD_WEIGHTS = {"pressure": 10.0, "tank": 1.0, "switch": 0.05, "final_level": 10.0}


def _mean(x: np.ndarray) -> float:
    return float(x.mean()) if x.size else 0.0


class PumpSchedulingEnv(gym.Env):
    """Dobowe sterowanie pompami na dowolnej sieci EPANET.

    Obserwacja (Dict) to graf gotowy do GNN:
        nodes (N, len(NODE_FEATURES)), edges (E, len(EDGE_FEATURES)),
        edge_index (2, E) z krawędziami w kierunku z pliku .inp, globals (len(GLOBAL_FEATURES),).
    Akcja: jedna wartość na pompę w kolejności ``pump_ids``, czyli w kolejności krawędzi z is_pump=1.
        onoff -> MultiBinary(P); speed -> Box(0, speed_max), poniżej speed_min pompa jest wyłączona.
    Nagroda: -(znormalizowany koszt energii + ważone kary za ograniczenia).
    info["cost"]: suma naruszeń ograniczeń bez wag, do constrained RL (np. PPO-Lagrangian).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        network: str | Path,
        *,
        pressure_min_m: float = 20.0,
        pressure_max_m: float = 80.0,
        step_s: int = 3600,
        horizon_h: int = 24,
        action_type: str = "onoff",
        speed_range: Sequence[float] = (0.6, 1.0),
        tariff: Sequence[float] | None = None,
        pdd: Mapping[str, float] | None = None,
        demand: Mapping[str, float] | None = None,
        init_tank_level_frac: Sequence[float] | None = None,
        tank_bound_tol: float = 0.01,
        reward_weights: Mapping[str, float] | None = None,
    ):
        super().__init__()
        self._init_args = dict(
            network=network,
            pressure_min_m=pressure_min_m,
            pressure_max_m=pressure_max_m,
            step_s=step_s,
            horizon_h=horizon_h,
            action_type=action_type,
            speed_range=speed_range,
            tariff=tariff,
            pdd=pdd,
            demand=demand,
            init_tank_level_frac=init_tank_level_frac,
            tank_bound_tol=tank_bound_tol,
            reward_weights=reward_weights,
        )
        if (horizon_h * 3600) % step_s:
            raise ValueError("horizon_h * 3600 musi być wielokrotnością step_s")
        if action_type not in ("onoff", "speed"):
            raise ValueError("action_type musi być 'onoff' albo 'speed'")

        self.pressure_min = float(pressure_min_m)
        self.pressure_max = float(pressure_max_m)
        self.step_s = int(step_s)
        self.n_steps = int(horizon_h * 3600 // step_s)
        self.action_type = action_type
        self.speed_min, self.speed_max = (float(v) for v in speed_range)
        self.tariff = np.asarray(tariff if tariff is not None else [1.0], dtype=np.float64)
        self.demand_cfg = {**DEFAULT_DEMAND, **(demand or {})}
        self.init_tank_level_frac = None if init_tank_level_frac is None else tuple(init_tank_level_frac)
        self.tank_bound_tol = float(tank_bound_tol)
        self.weights = {**DEFAULT_REWARD_WEIGHTS, **(reward_weights or {})}

        wn = prepare_network(load_network(network), step_s=self.step_s, horizon_h=horizon_h, pdd=pdd)
        self._ep = None
        self._tmpdir = Path(tempfile.mkdtemp(prefix="pump_env_"))
        inp = self._tmpdir / "network.inp"
        wntr.network.write_inpfile(wn, str(inp), units="LPS")  # SI: m, L/s, kW
        self._ep = EPyT(
            str(inp),
            use_project=True,
            rpt_file_out=str(self._tmpdir / "report.rpt"),
            ignore_error_codes=list(EPANET_WARNINGS),  # ostrzeżenia liczymy w info, błędy (>100) przerywają
        )
        self._read_static(wn)
        self._ep.openH()
        self._probe_pumps()
        self._events: list[dict[str, Any]] = []
        self._available = np.ones(len(self._pump), dtype=bool)
        self._fire_demand: dict[int, int] = {}  # węzeł -> indeks kategorii popytu pożarowego
        self._leak_nodes: set[int] = set()
        self._fc_scale, self._fc_node_scale = 1.0, np.ones(len(self.node_ids))

        n, e, p = len(self.node_ids), len(self.link_ids), len(self.pump_ids)
        self.observation_space = spaces.Dict(
            {
                "nodes": spaces.Box(-np.inf, np.inf, (n, len(NODE_FEATURES)), np.float32),
                "edges": spaces.Box(-np.inf, np.inf, (e, len(EDGE_FEATURES)), np.float32),
                "edge_index": spaces.Box(0, n - 1, (2, e), np.int64),
                "globals": spaces.Box(-np.inf, np.inf, (len(GLOBAL_FEATURES),), np.float32),
                # na najbliższy krok: 0 = pompa wymuszenie wyłączona (awaria), -1 = decyduje akcja
                "action_mask": spaces.Box(-1.0, 1.0, (p,), np.float32),
            }
        )
        if action_type == "onoff":
            self.action_space = spaces.MultiBinary(p)
        else:
            self.action_space = spaces.Box(0.0, self.speed_max, (p,), np.float32)

    # ------------------------------------------------------------------ dane statyczne sieci

    def _read_static(self, wn: wntr.network.WaterNetworkModel) -> None:
        ep = self._ep

        def idx0(xs: list[int]) -> np.ndarray:  # EPANET numeruje od 1
            return np.asarray(xs, dtype=np.int64) - 1

        self.node_ids: list[str] = ep.get_all_nodes_id()
        self.link_ids: list[str] = ep.get_all_links_id()
        self._junc = idx0(ep.get_all_junctions_idx())
        self._tank = idx0(ep.get_all_tanks_idx())
        self._res = idx0(ep.get_all_reservoirs_idx())
        self._pipe = idx0(ep.get_all_pipes_idx())
        self._pump = idx0(ep.get_all_pumps_idx())
        self._valve = idx0(ep.get_all_valves_idx())
        if len(self._pump) == 0:
            raise ValueError("Sieć nie ma żadnej pompy")
        self.pump_ids = [self.link_ids[i] for i in self._pump]
        self.tank_ids = [self.node_ids[i] for i in self._tank]
        self.edge_index = (
            np.array([ep.getlinknodes(i + 1) for i in range(len(self.link_ids))], dtype=np.int64).T - 1
        )

        self._elevation = self._node_values(C.EN_ELEVATION).astype(np.float64)
        self._tank_min = np.array([ep.get_tank_min_level(i + 1) for i in self._tank])
        self._tank_max = np.array([ep.get_tank_max_level(i + 1) for i in self._tank])
        self._tank_init = np.array([ep.getnodevalue(i + 1, C.EN_TANKLEVEL) for i in self._tank])
        tank_volume = np.array([ep.get_tank_max_vol(i + 1) - ep.get_tank_min_vol(i + 1) for i in self._tank])
        self._tank_volume_m3 = tank_volume
        self._pipe_length = self._link_values(C.EN_LENGTH).astype(np.float64)
        self._pipe_diameter = self._link_values(C.EN_DIAMETER).astype(np.float64) / 1000.0  # mm -> m
        self._pump_init_on = np.array([ep.getlinkvalue(i + 1, C.EN_INITSTATUS) > 0 for i in self._pump])

        # Popyt: wartości bazowe (do losowania scenariuszy) i nominalny przebieg w czasie.
        self._base_demands = {
            int(i): [ep.getbasedemand(i + 1, d) for d in range(1, ep.getnumdemands(i + 1) + 1)]
            for i in self._junc
        }
        self._demand_mult = ep.getoption(C.EN_DEMANDMULT)
        self._demand_nodes = np.array([i for i, b in self._base_demands.items() if sum(b) > 0], dtype=np.int64)
        self._expected = expected_demand_lps(wn, self.node_ids, self.step_s, self.n_steps)
        total = self._expected.sum(axis=1)
        self._demand_scale = max(float(total.mean()), 1e-6)  # L/s
        self._node_demand_scale = max(float(self._expected.max()), 1e-6)
        daily_m3 = float(total.sum()) * self.step_s / 1000.0
        self._tank_capacity = tank_volume / max(daily_m3, 1e-6)

    def _probe_pumps(self) -> None:
        """Punkt nominalny pomp: wszystkie włączone na starcie doby. Skaluje cechy i koszt energii."""
        ep = self._ep
        ep.initH(C.EN_INITFLOW)
        ones = np.ones(len(self._pump))
        self._apply(ones.astype(bool), ones)
        ep.runH()
        self._pump_power_nom = np.maximum(self._link_values(C.EN_ENERGY)[self._pump], 1e-6)  # kW
        self._pump_flow_nom = np.abs(self._link_values(C.EN_FLOW)[self._pump])  # L/s
        self._pump_head_nom = np.abs(self._link_values(C.EN_HEADLOSS)[self._pump])  # m
        # koszt kroku, gdy wszystkie pompy pracują nominalnie przy najwyższej cenie
        self._energy_ref = float(self._pump_power_nom.sum()) * self.step_s / 3600.0 * float(self.tariff.max())
        # energia na m3 wody przy nominalnej pracy pomp (do wyceny brakującej wody w zbiornikach)
        self._refill_kwh_per_m3 = float(self._pump_power_nom.sum()) / max(float(self._pump_flow_nom.sum()) * 3.6, 1e-9)
        pressure = self._node_values(C.EN_PRESSURE)[self._demand_nodes]
        self._typical_pressure = float(np.mean(np.clip(pressure, 0.0, None)))  # m, do skalowania wycieków

    # ------------------------------------------------------------------ API Gymnasium

    def clone(self, **overrides: Any) -> PumpSchedulingEnv:
        """Nowe, niezależne środowisko z tymi samymi ustawieniami, np. model do planowania w MPC i GA."""
        return PumpSchedulingEnv(**{**self._init_args, **overrides})

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        """Start doby. ``options`` pozwala wystartować z zadanego stanu (np. model w MPC):

        - ``demand_scenario``: (mnożnik całej sieci, mnożniki węzłów) zamiast losowania,
        - ``tank_levels``: poziomy startowe zbiorników jako ułamki zakresu [min, max],
        - ``start_time_s``: godzina startu w sekundach od północy (przesuwa wzorce popytu i taryfę),
        - ``pump_on``, ``pump_speed``: stan pomp przed pierwszym krokiem (liczenie przełączeń),
        - ``final_level_target``: poziomy, poniżej których nie wolno skończyć epizodu (domyślnie startowe),
        - ``episode_scale``: wspólny mnożnik popytu zamiast losowanego (mnożniki węzłów nadal losowane),
        - ``demand_forecast``: (mnożnik, mnożniki węzłów) prognozy doby zamiast losowanej,
        - ``events``: zdarzenia doby (awaria pompy, pożar, wyciek), patrz ``EVENT_TYPES``.

        Prognoza popytu doby to rzeczywisty scenariusz z szumem ``forecast_noise_std``, losowana raz
        na dobę. Z niej korzysta obserwacja RL i MPC (``demand_forecast``), więc metody mają tę samą informację.
        """
        super().reset(seed=seed)
        options = options or {}
        rng = self.np_random
        ep = self._ep

        # Scenariusz popytu na tę dobę: wspólny mnożnik + mnożniki węzłów.
        if "demand_scenario" in options:
            episode_scale, node_scale = options["demand_scenario"]
            self._episode_scale = float(episode_scale)
            self._node_scale = np.asarray(node_scale, dtype=np.float64).copy()
        else:
            self._episode_scale = max(0.0, 1.0 + rng.normal(0.0, self.demand_cfg["episode_scale_std"]))
            self._node_scale = np.clip(
                1.0 + rng.normal(0.0, self.demand_cfg["node_scale_std"], len(self.node_ids)), 0.0, None
            )
        if "episode_scale" in options:
            self._episode_scale = float(options["episode_scale"])
        for i, bases in self._base_demands.items():
            for d, base in enumerate(bases, start=1):
                ep.setbasedemand(i + 1, d, base * self._node_scale[i])
        ep.setoption(C.EN_DEMANDMULT, self._demand_mult * self._episode_scale)

        span = self._tank_max - self._tank_min
        if "tank_levels" in options:
            levels = self._tank_min + np.asarray(options["tank_levels"], dtype=np.float64) * span
        elif self.init_tank_level_frac is not None:
            lo, hi = self.init_tank_level_frac
            levels = self._tank_min + rng.uniform(lo, hi, len(self._tank)) * span
        else:
            levels = self._tank_init
        for i, level in zip(self._tank, levels):
            ep.setnodevalue(i + 1, C.EN_TANKLEVEL, float(level))

        if "demand_forecast" in options:
            fc_scale, fc_node_scale = options["demand_forecast"]
            self._fc_scale, self._fc_node_scale = float(fc_scale), np.asarray(fc_node_scale, dtype=np.float64).copy()
        else:
            sigma = self.demand_cfg["forecast_noise_std"]
            self._fc_scale = max(0.0, self._episode_scale * (1.0 + rng.normal(0.0, sigma)))
            self._fc_node_scale = np.clip(self._node_scale * (1.0 + rng.normal(0.0, sigma, len(self.node_ids))), 0.0, None)

        self._events = self._parse_events(options.get("events", ()))
        self._t0 = int(options.get("start_time_s", 0))
        ep.set_pattern_start_time(self._t0)
        ep.initH(C.EN_INITFLOW)  # zeruje przepływy: ta sama doba daje identyczne wyniki
        self._k, self._t = 0, 0
        self._apply_events(self._t0)
        self._on = np.asarray(options.get("pump_on", self._pump_init_on), dtype=bool) & self._available
        self._speed = np.asarray(options.get("pump_speed", self._on.astype(np.float64)), dtype=np.float64).copy()
        self._speed[~self._on] = 0.0
        self._apply(self._on, self._speed)
        ep.runH()  # stan na starcie przy pompach z pliku .inp; pierwszy krok przeliczy go z akcją agenta
        self._read_hydraulics()
        levels = self._tank_frac()
        self._final_target = np.asarray(options.get("final_level_target", levels), dtype=np.float64).copy()
        return self._observe(), {"time_h": self._t0 / 3600.0, "tank_levels": levels}

    def step(self, action):
        self._apply_events(self._t0 + self._t)
        on, speed = self._parse_action(action)
        on &= self._available  # awaria: pompa nie ruszy niezależnie od akcji
        speed = np.where(on, speed, 0.0)
        pump_switches = (on != self._on).astype(np.int64)
        switches = int(pump_switches.sum())
        self._on, self._speed = on, speed
        self._apply(on, speed)

        ep = self._ep
        dn = self._demand_nodes
        t_start, t_end = self._t, self._t + self.step_s
        energy_kwh = np.zeros(len(self._pump))
        energy_cost = 0.0
        p_low = np.full(len(dn), np.inf)
        p_high = np.full(len(dn), -np.inf)
        full_l = deficit_l = leak_l = peak_kw = 0.0
        leak_nodes = [n for n in self._leak_nodes if self._leak_active(n)]
        warning_codes: set[int] = set()
        while True:
            ep._reset_error()  # epanet-plus nie zeruje kodu ostrzeżenia po udanym wywołaniu
            t = ep.runH()
            if ep.get_last_error_code() in EPANET_WARNINGS:
                warning_codes.add(ep.get_last_error_code())
            self._read_hydraulics()
            p_low = np.minimum(p_low, self._pressure[dn])
            p_high = np.maximum(p_high, self._pressure[dn])
            power_kw = self._link_values(C.EN_ENERGY)[self._pump]
            full = float(self._node_values(C.EN_FULLDEMAND)[dn].sum())
            deficit = float(self._node_values(C.EN_DEMANDDEFICIT)[dn].sum())
            leak = sum(ep.getnodevalue(n + 1, C.EN_EMITTERFLOW) for n in leak_nodes)
            peak_kw = max(peak_kw, float(power_kw.sum()))
            dt = ep.nextH()  # przesuwa czas i aktualizuje poziomy zbiorników
            energy_kwh += power_kw * dt / 3600.0
            # moc w podkroku jest stała, a taryfa godzinowa: średnia cena podkroku z podziałem na granicach
            # godzin (EPANET nie tnie podkroków na granicach taryfy, np. Net1 ma wzorce co 2 h)
            energy_cost += float(power_kw.sum()) * dt / 3600.0 * self._mean_price(self._t0 + t, dt)
            leak_l += leak * dt
            full_l += full * dt
            deficit_l += deficit * dt
            if dt <= 0 or t + dt >= t_end:
                break
        self._t = t_end
        self._k += 1
        terminated = self._k >= self.n_steps

        price = self._price(self._t0 + t_start)
        energy_cost_norm = energy_cost / self._energy_ref
        pressure_deficit = _mean(np.clip(self.pressure_min - p_low, 0.0, None)) / self.pressure_min
        pressure_excess = _mean(np.clip(p_high - self.pressure_max, 0.0, None)) / self.pressure_max
        pressure_violations = int(np.sum((p_low < self.pressure_min) | (p_high > self.pressure_max)))
        levels = self._tank_frac()
        tol = self.tank_bound_tol
        tank_violations = int(np.sum((levels <= tol) | (levels >= 1.0 - tol)))
        tank_term = tank_violations / max(len(self._tank), 1)
        shortfall = np.clip(self._final_target - levels, 0.0, None) if terminated else np.zeros(len(self._tank))
        final_deficit = _mean(shortfall)
        final_volume_deficit = float(shortfall @ self._tank_volume_m3)
        refill_cost = final_volume_deficit * self._refill_kwh_per_m3 * float(self.tariff.min())

        w = self.weights
        reward = -(
            energy_cost_norm
            + w["pressure"] * (pressure_deficit + pressure_excess)
            + w["tank"] * tank_term
            + w["switch"] * switches / len(self._pump)
            + w["final_level"] * final_deficit
        )
        info = {
            "time_h": (self._t0 + t_end) / 3600.0,
            "price": price,  # cena na początku kroku
            "energy_kwh": float(energy_kwh.sum()),
            "energy_cost": energy_cost,
            "energy_cost_norm": energy_cost_norm,
            "pressure_violations": pressure_violations,  # węzło-kroki poza [pressure_min, pressure_max]
            "pressure_deficit": pressure_deficit,
            "pressure_excess": pressure_excess,
            "tank_violations": tank_violations,  # zbiorniki pusty/pełny na końcu kroku
            "switches": switches,
            "pump_switches": pump_switches,  # przełączenia każdej pompy w tym kroku
            "min_pressure_m": float(p_low.min()) if len(dn) else float("nan"),  # najniższe ciśnienie w węzłach z popytem
            "max_pressure_m": float(p_high.max()) if len(dn) else float("nan"),
            "peak_power_kw": peak_kw,  # największa łączna moc pomp w kroku
            "final_level_deficit": final_deficit,  # tylko w ostatnim kroku: spadek poziomów vs start doby
            "final_level_deficit_max": float(shortfall.max()) if len(shortfall) else 0.0,
            "final_volume_deficit_m3": final_volume_deficit,  # brakująca woda w zbiornikach na koniec doby
            "refill_cost": refill_cost,  # koszt jej dopompowania: nominalna energia na m3 x najtańsza taryfa
            "unmet_demand_frac": deficit_l / full_l if full_l > 0 else 0.0,
            "demand_m3": full_l / 1000.0,  # pełny popyt w kroku (z pożarem)
            "unmet_m3": deficit_l / 1000.0,  # niedostarczona woda (PDD)
            "leak_m3": leak_l / 1000.0,  # woda utracona przez wycieki
            "tank_levels": levels,
            "epanet_warnings": sorted(warning_codes),  # 1 = wynik niewiarygodny (solver nie zbiegł)
            "cost":pressure_deficit + pressure_excess + tank_term + final_deficit,
        }
        return self._observe(), float(reward), terminated, False, info

    # ------------------------------------------------------------------ stan bieżący (dla baseline'ów)

    @property
    def time_s(self) -> int:
        """Czas od północy dnia, w którym zaczął się epizod [s]."""
        return self._t0 + self._t

    @property
    def step_index(self) -> int:
        return self._k

    @property
    def tank_levels(self) -> np.ndarray:
        """Bieżące poziomy zbiorników jako ułamki zakresu [min, max], w kolejności ``tank_ids``."""
        return self._tank_frac()

    @property
    def final_level_target(self) -> np.ndarray:
        """Poziomy, poniżej których nie wolno skończyć epizodu (domyślnie poziomy z jego startu)."""
        return self._final_target.copy()

    @property
    def action_mask(self) -> np.ndarray:
        """Wymuszenia na najbliższy krok: 0 = wyłączona (awaria), -1 = decyduje akcja."""
        return np.where(self._availability(self._t0 + self._t), -1.0, 0.0).astype(np.float32)

    def privileged_features(self) -> np.ndarray:
        """Wektor ``PRIVILEGED_FEATURES`` dla krytyka w treningu: prawdziwy popyt i przyszłe zdarzenia."""
        first = self._t0 // self.step_s  # first + k = krok od północy
        remaining = np.arange(min(self._k, self.n_steps), self.n_steps)
        steps = (first + remaining) % len(self._expected)
        daily_l = max(float(self._expected.sum()), 1e-9)  # L/s × kroki; × step_s daje litry
        true_rest = float((self._expected[steps] @ self._node_scale).sum()) * self._episode_scale / daily_l
        outage = fire = leak = 0.0
        leak_lps = np.sqrt(self._typical_pressure)
        for k in remaining:
            t_abs = self._t0 + k * self.step_s
            for e in self._events:
                if not self.event_active(e, t_abs):
                    continue
                if e["type"] == "pump_outage":
                    outage += 1.0
                elif e["type"] == "fire":
                    fire += float(e["flow_lps"])
                else:
                    leak += float(e["emitter"]) * leak_lps
        ahead = np.zeros(PROFILE_STEPS)
        for i in range(PROFILE_STEPS):
            k = self._k + i
            if k < self.n_steps:
                row = self._expected[(first + k) % len(self._expected)]
                ahead[i] = float(row @ self._node_scale) * self._episode_scale / self._demand_scale
        head = [self._episode_scale, true_rest, outage / (len(self._pump) * self.n_steps), fire / daily_l, leak / daily_l]
        return np.concatenate([head, ahead]).astype(np.float32)

    @property
    def pump_on(self) -> np.ndarray:
        return self._on.copy()

    @property
    def pump_speed(self) -> np.ndarray:
        return self._speed.copy()

    @property
    def demand_scenario(self) -> tuple[float, np.ndarray]:
        """Rzeczywisty scenariusz popytu tej doby: (mnożnik całej sieci, mnożniki węzłów)."""
        return self._episode_scale, self._node_scale.copy()

    @property
    def demand_forecast(self) -> tuple[float, np.ndarray]:
        """Prognoza popytu tej doby (z szumem), w tym samym formacie co ``demand_scenario``."""
        return self._fc_scale, self._fc_node_scale.copy()

    @property
    def events(self) -> list[dict[str, Any]]:
        """Zdarzenia tej doby (awarie, pożary, wycieki) w formacie opcji ``events``."""
        return [{k: v for k, v in e.items() if not k.startswith("_")} for e in self._events]

    @property
    def pump_available(self) -> np.ndarray:
        """Które pompy są sprawne w kroku, który zaczyna się teraz (ten sam stan co cecha ``available``)."""
        return self._availability(self._t0 + self._t)

    @property
    def demand_node_ids(self) -> list[str]:
        """Węzły z popytem (bazowy popyt > 0): na nich liczymy ciśnienia i niedobór wody."""
        return [self.node_ids[i] for i in self._demand_nodes]

    @property
    def mean_demand_lps(self) -> float:
        """Średni całkowity popyt sieci w dobie [L/s]."""
        return self._demand_scale

    @property
    def tank_refill_cost(self) -> np.ndarray:
        """Koszt dopompowania pełnego zakresu każdego zbiornika (nominalna energia na m3 × najtańsza taryfa)."""
        return self._tank_volume_m3 * self._refill_kwh_per_m3 * float(self.tariff.min())

    @property
    def energy_ref(self) -> float:
        """Koszt jednego kroku, gdy wszystkie pompy pracują nominalnie przy najwyższej cenie (skala nagrody)."""
        return self._energy_ref

    @property
    def typical_pressure_m(self) -> float:
        """Średnie ciśnienie w węzłach z popytem przy wszystkich pompach włączonych [m]."""
        return self._typical_pressure

    def close(self) -> None:
        if self._ep is not None:
            try:
                self._ep.closeH()
                self._ep.close()
            finally:
                self._ep = None
                shutil.rmtree(self._tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------ pomocnicze

    def _parse_events(self, events) -> list[dict[str, Any]]:
        parsed = []
        for event in events:
            e = dict(event)
            if e.get("type") not in EVENT_TYPES:
                raise ValueError(f"Nieznany typ zdarzenia: {e.get('type')!r}, dostępne: {EVENT_TYPES}")
            e["start_h"] = float(e.get("start_h", 0.0))
            e["end_h"] = float(e.get("end_h", float("inf")))
            if e["type"] == "pump_outage":
                e["pump"] = str(e["pump"])
                e["_index"] = self.pump_ids.index(e["pump"])
            else:
                e["node"] = str(e["node"])
                e["_index"] = self.node_ids.index(e["node"])
            parsed.append(e)
        return parsed

    def event_active(self, event: Mapping[str, Any], t_abs: float) -> bool:
        """Czy zdarzenie działa w kroku decyzyjnym zaczynającym się w ``t_abs`` (sekundy od północy doby)."""
        return event["start_h"] * 3600.0 < t_abs + self.step_s and t_abs < event["end_h"] * 3600.0

    def _availability(self, t_abs: float) -> np.ndarray:
        """Sprawne pompy w kroku zaczynającym się w ``t_abs``."""
        available = np.ones(len(self._pump), dtype=bool)
        for e in self._events:
            if e["type"] == "pump_outage" and self.event_active(e, t_abs):
                available[e["_index"]] = False
        return available

    def _leak_active(self, node: int) -> bool:
        return self._ep.getnodevalue(node + 1, C.EN_EMITTER) > 0.0

    def _apply_events(self, t_abs: float) -> None:
        """Ustawia w EPANET skutki zdarzeń aktywnych w chwili ``t_abs`` (sekundy od północy doby)."""
        ep = self._ep
        self._available[:] = True
        fire = dict.fromkeys(self._fire_demand, 0.0)
        leak = dict.fromkeys(self._leak_nodes, 0.0)
        for e in self._events:
            if not self.event_active(e, t_abs):
                continue
            if e["type"] == "pump_outage":
                self._available[e["_index"]] = False
            elif e["type"] == "fire":
                fire[e["_index"]] = fire.get(e["_index"], 0.0) + float(e["flow_lps"])
            else:
                leak[e["_index"]] = leak.get(e["_index"], 0.0) + float(e["emitter"])
        multiplier = max(self._demand_mult * self._episode_scale, 1e-9)
        for node, flow in fire.items():
            if node not in self._fire_demand:  # osobna kategoria popytu ze stałym wzorcem, dodawana raz
                if "__events" not in ep.get_all_patterns_id():
                    ep.addpattern("__events")
                    ep.setpattern(ep.getpatternindex("__events"), [1.0], 1)
                ep.adddemand(node + 1, 0.0, "__events", "__fire")
                self._fire_demand[node] = ep.getnumdemands(node + 1)
            ep.setbasedemand(node + 1, self._fire_demand[node], flow / multiplier)
        for node, coefficient in leak.items():
            ep.setnodevalue(node + 1, C.EN_EMITTER, coefficient)
            self._leak_nodes.add(node)

    def _parse_action(self, action) -> tuple[np.ndarray, np.ndarray]:
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.shape != (len(self._pump),):
            raise ValueError(f"Akcja musi mieć {len(self._pump)} wartości (po jednej na pompę)")
        if self.action_type == "onoff":
            on = a > 0.5
            return on, on.astype(np.float64)
        speed = np.clip(a, 0.0, self.speed_max)
        on = speed >= self.speed_min
        return on, np.where(on, speed, 0.0)

    def _apply(self, on: np.ndarray, speed: np.ndarray) -> None:
        for i, is_on, s in zip(self._pump, on, speed):
            if is_on:
                self._ep.setlinkvalue(i + 1, C.EN_STATUS, C.EN_OPEN)
                self._ep.setlinkvalue(i + 1, C.EN_SETTING, float(s))
            else:
                self._ep.setlinkvalue(i + 1, C.EN_STATUS, C.EN_CLOSED)

    # epanet-plus 0.3.3: get{node,link}values_numpy przy każdym wywołaniu gubi bufor wyniku (wyciek ok. 8 B
    # na element). W MPC i GA, które symulują tysiące dób, to były gigabajty, więc czytamy przez listy.
    def _node_values(self, prop: int) -> np.ndarray:
        return np.asarray(self._ep.getnodevalues(prop), dtype=np.float64)

    def _link_values(self, prop: int) -> np.ndarray:
        return np.asarray(self._ep.getlinkvalues(prop), dtype=np.float64)

    def _read_hydraulics(self) -> None:
        self._pressure = self._node_values(C.EN_PRESSURE).astype(np.float64)
        self._flow = self._link_values(C.EN_FLOW).astype(np.float64)
        self._link_open = self._link_values(C.EN_STATUS) > 0

    def _tank_frac(self) -> np.ndarray:
        level = self._node_values(C.EN_PRESSURE)[self._tank]  # w zbiorniku ciśnienie = poziom wody
        return (level - self._tank_min) / np.maximum(self._tank_max - self._tank_min, 1e-9)

    def _price(self, t: float) -> float:
        return float(self.tariff[int(t // 3600) % len(self.tariff)])

    def _mean_price(self, t: float, dt: float) -> float:
        """Średnia cena w przedziale [t, t + dt] (taryfa stała w obrębie godziny)."""
        if dt <= 0:
            return self._price(t)
        total, start, end = 0.0, t, t + dt
        while start < end:
            stop = min(end, (start // 3600 + 1) * 3600)
            total += self._price(start) * (stop - start)
            start = stop
        return total / dt

    def _forecast(self) -> np.ndarray:
        """Prognoza popytu węzłów na bieżący krok z prognozy doby (bez pożarów i wycieków)."""
        k = (self._t0 // self.step_s + min(self._k, self.n_steps - 1)) % len(self._expected)
        return self._expected[k] * self._fc_node_scale * self._fc_scale

    def _forecast_rest(self) -> float:
        """Prognoza popytu sieci od bieżącego kroku do końca doby, jako ułamek nominalnego popytu doby."""
        first = self._t0 // self.step_s  # first + k = krok od północy
        steps = (first + np.arange(min(self._k, self.n_steps), self.n_steps)) % len(self._expected)
        rest = float((self._expected[steps] @ self._fc_node_scale).sum()) * self._fc_scale
        return rest / max(float(self._expected.sum()), 1e-9)

    def _observe(self) -> dict[str, np.ndarray]:
        nodes = np.zeros((len(self.node_ids), len(NODE_FEATURES)), np.float32)
        nodes[self._junc, 0] = 1.0
        nodes[self._tank, 1] = 1.0
        nodes[self._res, 2] = 1.0
        nodes[:, 3] = (self._elevation - self._elevation.min()) / 100.0
        nodes[self._junc, 4] = self._pressure[self._junc] / self.pressure_max
        nodes[self._tank, 5] = self._tank_frac()
        nodes[self._tank, 6] = self._tank_capacity
        nodes[:, 7] = self._forecast() / self._node_demand_scale
        nodes[self._tank, 8] = self._final_target
        now = self._t0 + self._t
        available = self._availability(now)
        for e in self._events:  # zdarzenia trwające w najbliższym kroku: te same, które zna MPC
            if not self.event_active(e, now) or e["type"] == "pump_outage":
                continue
            if e["type"] == "fire":
                nodes[e["_index"], 9] += float(e["flow_lps"]) / self._demand_scale
            else:  # wyciek: odpływ emitera przy typowym ciśnieniu sieci
                nodes[e["_index"], 9] += float(e["emitter"]) * np.sqrt(self._typical_pressure) / self._demand_scale

        edges = np.zeros((len(self.link_ids), len(EDGE_FEATURES)), np.float32)
        edges[self._pipe, 0] = 1.0
        edges[self._pump, 1] = 1.0
        edges[self._valve, 2] = 1.0
        edges[:, 3] = self._flow / self._demand_scale
        edges[:, 4] = self._link_open
        edges[self._pump, 4] = np.where(self._on, self._speed, 0.0)
        edges[self._pipe, 5] = self._pipe_length[self._pipe] / 1000.0
        edges[self._pipe, 6] = self._pipe_diameter[self._pipe]
        edges[self._pump, 7] = self._pump_head_nom / 100.0
        edges[self._pump, 8] = self._pump_flow_nom / self._demand_scale
        edges[self._pump, 9] = available

        hour = now / 3600.0
        price_max = float(self.tariff.max())
        globals_ = np.array(
            [
                np.sin(2 * np.pi * hour / 24),
                np.cos(2 * np.pi * hour / 24),
                self._price(now) / price_max,
                self._price(now + self.step_s) / price_max,
                (self.n_steps - self._k) / self.n_steps,
                self._fc_scale,
                self._forecast_rest(),
            ],
            dtype=np.float32,
        )
        demand_ahead, price_ahead = np.zeros(PROFILE_STEPS, np.float32), np.zeros(PROFILE_STEPS, np.float32)
        first = self._t0 // self.step_s  # first + k = krok od północy
        for i in range(PROFILE_STEPS):
            k = self._k + i
            if k < self.n_steps:
                row = self._expected[(first + k) % len(self._expected)]
                demand_ahead[i] = float(row @ self._fc_node_scale) * self._fc_scale / self._demand_scale
                price_ahead[i] = self._price(self._t0 + k * self.step_s) / price_max
        return {
            "nodes": nodes,
            "edges": edges,
            "edge_index": self.edge_index.copy(),
            "globals": np.concatenate([globals_, demand_ahead, price_ahead]),
            "action_mask": self.action_mask,
        }


def make_env(network: Mapping[str, Any], env: Mapping[str, Any]) -> PumpSchedulingEnv:
    """Tworzy środowisko z configów Hydry: grupy ``network`` i ``env``."""
    from omegaconf import DictConfig, OmegaConf

    def to_dict(cfg: Mapping[str, Any]) -> dict[str, Any]:
        return OmegaConf.to_container(cfg, resolve=True) if isinstance(cfg, DictConfig) else dict(cfg)

    network, env = to_dict(network), to_dict(env)
    return PumpSchedulingEnv(
        network["source"],
        pressure_min_m=network["pressure_min_m"],
        pressure_max_m=network["pressure_max_m"],
        **env,
    )
