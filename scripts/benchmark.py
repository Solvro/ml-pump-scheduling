"""Benchmark wszystkich metod: sieci × scenariusze × metody, jedną komendą (configs/benchmark.yaml)."""

from pathlib import Path

import hydra
from omegaconf import DictConfig

from pump_scheduling.benchmark import run_benchmark

REPO = Path(__file__).resolve().parent.parent


@hydra.main(version_base="1.3", config_path="../configs", config_name="benchmark")
def main(cfg: DictConfig) -> None:
    run_benchmark(cfg, REPO / "configs", REPO)


if __name__ == "__main__":
    main()
