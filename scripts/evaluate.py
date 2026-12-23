"""Ocena jednego modelu albo baseline'u na dobach benchmarku (funkcja ``pump_scheduling.benchmark.evaluate``).

Wypisuje podsumowanie na scenariusz i łącznie, zapisuje ``results.csv`` (doby) i ``summary.csv``
do katalogu wyników Hydry. Porównania metod liczy pełny benchmark (``scripts/benchmark.py``).
"""

import csv
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from pump_scheduling.benchmark import evaluate

COLUMNS = {
    "feasible": ("bez narusz. [%]", 100.0),
    "pressure_violation_node_hours": ("ciśn. [węzło-h]", 1.0),
    "tank_violation_hours": ("zbiorn. [h]", 1.0),
    "final_level_deficit_max": ("spadek poz. [%]", 100.0),
    "adjusted_cost": ("koszt skoryg.", 1.0),
    "switches": ("przełączenia", 1.0),
    "decision_ms": ("decyzja [ms]", 1.0),
}


def _write(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@hydra.main(version_base="1.3", config_path="../configs", config_name="evaluate")
def main(cfg: DictConfig) -> None:
    container = OmegaConf.to_container(cfg, resolve=True)
    checkpoint = cfg.checkpoint
    baseline = None if checkpoint is not None else container["baseline"]
    name = f"polityka {checkpoint}" if checkpoint is not None else str(baseline["_target_"]).rsplit(".", 1)[-1]
    print(f"{name}, sieć {cfg.network.name}, doby {cfg.split}" + (f" (maks. {cfg.days_limit} na scenariusz)" if cfg.days_limit else ""))
    rows, summary = evaluate(
        container["network"],
        container["env"],
        container["scenarios"],
        checkpoint=checkpoint,
        baseline=baseline,
        split=cfg.split,
        days_limit=cfg.days_limit,
        only=cfg.only,
        workers=cfg.workers,
    )

    print(f"{'scenariusz':12s} {'doby':>4s} " + " ".join(f"{label:>16s}" for label, _ in COLUMNS.values()))
    for entry in summary:
        print(f"{entry['scenario']:12s} {entry['days']:4d} " + " ".join(f"{entry[k] * scale:16.{2 if k == 'decision_ms' else 1}f}" for k, (_, scale) in COLUMNS.items()))
    total = summary[-1]
    print(
        f"Łącznie: doby bez naruszeń {100 * total['feasible']:.1f}% "
        f"(95% CI {100 * total['feasible_ci_low']:.1f}–{100 * total['feasible_ci_high']:.1f}), "
        f"koszt skoryg. {total['adjusted_cost']:.0f} ({total['adjusted_cost_ci_low']:.0f}–{total['adjusted_cost_ci_high']:.0f})"
    )
    out = Path(HydraConfig.get().runtime.output_dir)
    _write(out / "results.csv", rows)
    _write(out / "summary.csv", summary)
    print(f"Wyniki: {out / 'results.csv'}, {out / 'summary.csv'}")


if __name__ == "__main__":
    main()
