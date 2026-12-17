"""Katalog metryk benchmarku: nazwy, jednostki i kierunek (opis: docs/benchmark/README.md)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    key: str  # kolumna w results.csv
    label: str  # nagłówek w raporcie
    unit: str
    lower_is_better: bool
    scale: float = 1.0  # mnożnik do wyświetlania (np. 100 dla procentów)
    digits: int = 2


# Kolejność = kolejność ważności (patrz docs/benchmark/README.md): najpierw bezpieczeństwo dostaw,
# potem koszt, potem zużycie pomp i czas.
METRICS = (
    Metric("feasible", "doby bez naruszeń", "%", False, 100.0, 0),
    Metric("pressure_violation_node_hours", "narusz. ciśnienia", "węzło-h", True, 1.0, 1),
    Metric("min_pressure_m", "min. ciśnienie", "m", False, 1.0, 1),
    Metric("tank_violation_hours", "narusz. zbiorników", "zbiornik-h", True, 1.0, 1),
    Metric("final_level_deficit_max", "spadek poziomu", "% zakresu", True, 100.0, 1),
    Metric("unmet_demand_frac", "niedobór wody", "%", True, 100.0, 2),
    Metric("adjusted_cost", "koszt skoryg.", "", True, 1.0, 0),
    Metric("gap_pct", "luka do wyroczni", "%", True, 1.0, 1),
    Metric("energy_kwh", "energia", "kWh", True, 1.0, 0),
    Metric("energy_cost", "koszt energii", "", True, 1.0, 0),
    Metric("refill_cost", "koszt dopompowania", "", True, 1.0, 0),
    Metric("peak_power_kw", "szczyt mocy", "kW", True, 1.0, 0),
    Metric("switches", "przełączenia", "na dobę", True, 1.0, 1),
    Metric("max_pump_switches", "maks. przełączeń pompy", "na dobę", True, 1.0, 1),
    Metric("leak_m3", "woda z wycieków", "m3", True, 1.0, 0),
    Metric("reward", "nagroda", "", False, 1.0, 2),
)
BY_KEY = {m.key: m for m in METRICS}

# Tabele raportu dla każdego scenariusza; metryki z przedziałem ufności wymienia WITH_CI.
SAFETY_TABLE = (
    "feasible",
    "pressure_violation_node_hours",
    "min_pressure_m",
    "tank_violation_hours",
    "final_level_deficit_max",
    "unmet_demand_frac",
)
COST_TABLE = (
    "adjusted_cost",
    "gap_pct",
    "energy_kwh",
    "switches",
    "max_pump_switches",
    "peak_power_kw",
    "reward",
)
WITH_CI = ("feasible", "adjusted_cost", "gap_pct")
