"""Skrót logów treningu (progress.csv, eval.csv): kilka linii na przebieg zamiast setek wierszy.

    uv run --no-project python .claude/skills/experiment/digest.py outputs/<eksperyment>/seed*

Wartości z eval.csv dotyczą dób walidacyjnych, nie testowych.
"""

from __future__ import annotations

import csv
import glob
import math
import statistics
import sys
from pathlib import Path

VAL = (
    ("feasible", "bez naruszeń", 3),
    ("feasible_normal", "zwykłe bez nar.", 3),
    ("adjusted_cost", "koszt skoryg.", 0),
    ("switches", "przełączenia", 1),
    ("score", "wynik", 3),
)
CURVE_POINTS = 6
RECENT = 10  # iteracje do oceny bieżącej szybkości


def read(path: Path) -> list[dict[str, float]]:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                rows.append({k: float(v) for k, v in row.items()})
            except (TypeError, ValueError):  # ostatni wiersz w trakcie zapisu
                continue
    return rows


def fmt(row: dict[str, float]) -> str:
    return ", ".join(f"{label} {row[key]:.{digits}f}" for key, label, digits in VAL if key in row)


def digest(run: Path) -> dict[str, float] | None:
    progress, evals = read(run / "progress.csv"), read(run / "eval.csv")
    print(f"== {run.as_posix()}")
    if not progress:
        print("   brak danych w progress.csv")
        return None
    last = progress[-1]
    print(
        f"   kroki {last['steps']:.0f}, {last['fps']:.0f} kroków/s ({last['steps'] / max(last['fps'], 1e-9) / 60:.0f} min), "
        f"lambda {last['lam']:.2f}, approx_kl {last['approx_kl']:.4f}, clipfrac {last['clipfrac']:.2f}, "
        f"entropia {last['entropy']:.3f}, explained_var {last['explained_var']:.2f}"
    )
    if len(progress) > RECENT:  # fps w logu to średnia od startu, więc nagłe spowolnienie widać dopiero z różnicy
        before = progress[-1 - RECENT]
        seconds = last["steps"] / max(last["fps"], 1e-9) - before["steps"] / max(before["fps"], 1e-9)
        print(f"   ostatnie {RECENT} iteracji: {(last['steps'] - before['steps']) / max(seconds, 1e-9):.0f} kroków/s")
    broken = [r for r in progress if any(math.isnan(r[k]) for k in ("pg_loss", "v_loss", "approx_kl"))]
    if broken:
        print(f"   UWAGA: NaN w stratach od kroku {broken[0]['steps']:.0f}")
    if not evals:
        print("   brak walidacji w eval.csv")
        return None
    best = max(evals, key=lambda r: r["score"])
    print(f"   najlepsza walidacja (krok {best['steps']:.0f}): {fmt(best)}")
    print(f"   ostatnia walidacja  (krok {evals[-1]['steps']:.0f}): {fmt(evals[-1])}")
    n = min(CURVE_POINTS, len(evals))
    picks = [evals[round(i * (len(evals) - 1) / max(n - 1, 1))] for i in range(n)]
    print("   krzywa bez naruszeń: " + "  ".join(f"{p['steps'] / 1000:.0f}k={p['feasible']:.2f}" for p in picks))
    return best


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    # Rozwijamy wzorce sami: PowerShell nie zamienia seed* na listę katalogów.
    runs = [Path(p) for arg in sys.argv[1:] for p in (sorted(glob.glob(arg)) or [arg])]
    if not runs:
        sys.exit(__doc__)
    best = [b for b in map(digest, runs) if b is not None]
    if len(best) > 1:
        print(f"== najlepsze walidacje, {len(best)} przebiegów: średnia ± odch. std jak ±ˢ w raporcie (min–max)")
        for key, label, digits in VAL:
            values = [b[key] for b in best if key in b]
            if len(values) > 1:
                print(
                    f"   {label}: {statistics.mean(values):.{digits}f} ± {statistics.pstdev(values):.{digits}f} "
                    f"({min(values):.{digits}f}–{max(values):.{digits}f})"
                )


if __name__ == "__main__":
    main()
