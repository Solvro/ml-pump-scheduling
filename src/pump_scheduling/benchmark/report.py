"""Agregacja wyników benchmarku: summary.csv, paired.csv i report.md (opis: docs/benchmark/README.md)."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metrics import BY_KEY, COST_TABLE, METRICS, SAFETY_TABLE, WITH_CI
from .stats import bootstrap_ci, paired_comparison

KEYS = ["method", "network", "scenario"]
ALL = "wszystkie"  # pseudo-scenariusz: wszystkie doby testowe sieci razem


def load_results(out_dir: Path) -> pd.DataFrame:
    files = sorted((out_dir / "jobs").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Brak wyników w {out_dir / 'jobs'}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["train_seed"] = df["train_seed"].fillna(-1).astype(int)
    return df


def add_oracle_gap(df: pd.DataFrame, oracle_methods: list[str]) -> pd.DataFrame:
    """Luka kosztowa do wyroczni [%]: (koszt skorygowany − koszt wyroczni) / koszt wyroczni.

    Wyrocznia na danej dobie = najtańszy (koszt skorygowany) harmonogram bez naruszeń spośród metod
    z ``oracle: true``; jeśli żaden nie jest bez naruszeń, najtańszy z nich.
    """
    oracle_rows = df[df["method"].isin(oracle_methods)]
    if oracle_rows.empty:
        df["oracle_cost"] = np.nan
        df["gap_pct"] = np.nan
        return df

    def best(group: pd.DataFrame) -> float:
        feasible = group[group["feasible"] > 0]
        return float((feasible if not feasible.empty else group)["adjusted_cost"].min())

    oracle = (
        oracle_rows.groupby(["network", "scenario", "day"])[["feasible", "adjusted_cost"]]
        .apply(best)
        .rename("oracle_cost")
        .reset_index()
    )
    df = df.drop(columns=["oracle_cost", "gap_pct"], errors="ignore").merge(oracle, on=["network", "scenario", "day"], how="left")
    df["gap_pct"] = 100.0 * (df["adjusted_cost"] - df["oracle_cost"]) / df["oracle_cost"]
    return df


def day_level(df: pd.DataFrame) -> pd.DataFrame:
    """Metryki doby uśrednione po seedach treningu (metody bez seedów mają jeden wiersz na dobę)."""
    numeric = [m.key for m in METRICS if m.key in df.columns]
    return df.groupby([*KEYS, "day"], as_index=False)[[*numeric, "zero_shot"]].mean()


def summarize(df: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, group in days.groupby(KEYS, sort=False):
        raw = df[(df["method"] == key[0]) & (df["network"] == key[1]) & (df["scenario"] == key[2])]
        seeds = sorted(s for s in raw["train_seed"].unique() if s >= 0)
        row: dict[str, Any] = dict(zip(KEYS, key))
        row.update(days=len(group), seeds=len(seeds), zero_shot=int(group["zero_shot"].max() > 0))
        for metric in METRICS:
            if metric.key not in group.columns:
                continue
            values = group[metric.key].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            row[metric.key] = float(finite.mean()) if len(finite) else np.nan
            row[f"{metric.key}_std"] = float(finite.std(ddof=1)) if len(finite) > 1 else np.nan  # rozrzut między dobami
            if metric.key in WITH_CI:
                row[f"{metric.key}_ci_low"], row[f"{metric.key}_ci_high"] = bootstrap_ci(values)
            if len(seeds) > 1:  # rozrzut między seedami treningu: odchylenie średnich z poszczególnych seedów
                per_seed = raw.groupby("train_seed")[metric.key].mean()
                row[f"{metric.key}_seed_std"] = float(per_seed.std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def paired_table(days: pd.DataFrame, reference: str | None) -> pd.DataFrame:
    """Koszt skorygowany każdej metody względem metody odniesienia, parami na tych samych dobach."""
    if not reference or reference not in set(days["method"]):
        return pd.DataFrame()
    rows = []
    for (network, scenario), group in days.groupby(["network", "scenario"], sort=False):
        ref = group[group["method"] == reference].set_index("day")
        for method, rows_m in group.groupby("method", sort=False):
            if method == reference:
                continue
            m = rows_m.set_index("day").reindex(ref.index)
            for key in ("adjusted_cost", "feasible"):
                result = paired_comparison(m[key].to_numpy(), ref[key].to_numpy(), BY_KEY[key].lower_is_better)
                rows.append({"network": network, "scenario": scenario, "method": method, "reference": reference, "metric": key, **result})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- formatowanie markdown


def _num(x: float, digits: int) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.{digits}f}".replace(".", ",").replace("-", "−")


def _cell(row: Mapping[str, Any], key: str, with_ci: bool = True) -> str:
    metric = BY_KEY[key]
    text = _num(row.get(key, np.nan) * metric.scale, metric.digits)
    if with_ci and key in WITH_CI and f"{key}_ci_low" in row:
        lo, hi = row[f"{key}_ci_low"] * metric.scale, row[f"{key}_ci_high"] * metric.scale
        if np.isfinite(lo) and lo != hi:
            text += f" [{_num(lo, metric.digits)}; {_num(hi, metric.digits)}]"
    if f"{key}_seed_std" in row and np.isfinite(row[f"{key}_seed_std"]) and key in ("adjusted_cost", "gap_pct", "feasible"):
        text += f" ±{_num(row[f'{key}_seed_std'] * metric.scale, metric.digits)}ˢ"
    return text


def plural(n: int, one: str, few: str, many: str) -> str:
    """Polska odmiana: 1 doba, 2 doby, 5 dób."""
    if n == 1:
        return f"{n} {one}"
    if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14):
        return f"{n} {few}"
    return f"{n} {many}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _method_label(methods: Mapping[str, Any], name: str, row: Mapping[str, Any] | None = None) -> str:
    label = methods.get(name, {}).get("label", name)
    extra = []
    if row is not None and row.get("seeds", 0) > 1:
        extra.append(plural(int(row["seeds"]), "seed", "seedy", "seedów"))
    if row is not None and row.get("zero_shot"):
        extra.append("zero-shot")
    return f"{label} ({', '.join(extra)})" if extra else label


def _header(key: str) -> str:
    metric = BY_KEY[key]
    arrow = "↓" if metric.lower_is_better else "↑"
    return f"{metric.label} [{metric.unit}] {arrow}" if metric.unit else f"{metric.label} {arrow}"


def _scenario_tables(rows_s: pd.DataFrame, names: list[str], methods: Mapping[str, Any]) -> list[str]:
    out = []
    for title, columns in (("Bezpieczeństwo dostaw", SAFETY_TABLE), ("Koszt i eksploatacja", COST_TABLE)):
        rows = []
        for name in names:
            r = rows_s[rows_s["method"] == name]
            if not r.empty:
                row = r.iloc[0].to_dict()
                rows.append([_method_label(methods, name, row), *[_cell(row, k) for k in columns]])
        out += [f"{title}:", "", _table(["metoda", *[_header(k) for k in columns]], rows), ""]
    return out


def _paired_section(p: pd.DataFrame, names: list[str], methods: Mapping[str, Any]) -> list[str]:
    if p.empty:
        return []
    rows = []
    for name in names:
        cost = p[(p["method"] == name) & (p["metric"] == "adjusted_cost")]
        feas = p[(p["method"] == name) & (p["metric"] == "feasible")]
        if cost.empty:
            continue
        c, f = cost.iloc[0], feas.iloc[0]
        rows.append([
            _method_label(methods, name),
            f"{_num(c['mean_diff'], 0)} [{_num(c['ci_low'], 0)}; {_num(c['ci_high'], 0)}]",
            _num(100 * c["p_better"], 0),
            _num(100 * f["mean_diff"], 0),
        ])  # fmt: skip
    header = ["metoda", "różnica kosztu skoryg. [95% CI] ↓", "doby z niższym kosztem [%] ↑", "różnica odsetka dób bez naruszeń [p.p.] ↑"]
    return [
        f"Porównanie parami z metodą odniesienia ({_method_label(methods, p['reference'].iloc[0])}) na tych samych dobach:",
        "",
        _table(header, rows),
        "",
    ]


def render_report(
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    timing: pd.DataFrame,
    meta: Mapping[str, Any],
    cfg: Mapping[str, Any],
    readme_link: str = "README.md",
) -> str:
    methods = cfg["methods"]
    scenarios = cfg["scenarios"]
    order = {name: i for i, name in enumerate(methods)}
    out = [f"# Wyniki benchmarku `{cfg['name']}`", ""]
    dirty = " (z niezacommitowanymi zmianami)" if meta.get("git_dirty") else ""
    out += [
        f"- data: {meta.get('started', '?')} – {meta.get('finished', '?')}, czas liczenia: "
        f"{meta.get('duration_s', 0) / 60:.0f} min"
        + (f" ({plural(meta['runs'], 'przebieg', 'przebiegi', 'przebiegów')}, wznawiany)" if meta.get("runs", 1) > 1 else ""),
        f"- commit: `{meta.get('git_commit', '?')}`{dirty}",
        f"- sprzęt: {meta.get('cpu', '?')}, {meta.get('cpu_count', '?')} wątków CPU, GPU: {meta.get('gpu') or 'brak'}",
        f"- wersje: {', '.join(f'{k} {v}' for k, v in meta.get('versions', {}).items())}",
        "",
        f"Definicje metryk, scenariuszy i zasad porównania: [docs/benchmark/README.md]({readme_link}). "
        "W nawiasach kwadratowych 95% przedział ufności średniej (bootstrap po dobach), ±ˢ to odchylenie "
        "średnich między seedami treningu. ↓ = mniej znaczy lepiej, ↑ = więcej znaczy lepiej. "
        "Koszt i nagroda są w jednostkach umownych taryfy z `configs/env/default.yaml`.",
        "",
    ]
    if meta.get("failures"):
        out += ["**Zadania, które się nie udały:**", "", *[f"- {f}" for f in meta["failures"]], ""]

    out += ["## Metody", ""]
    rows = []
    for name, spec in methods.items():
        trained = sorted(set(summary.loc[(summary["method"] == name) & (summary["zero_shot"] == 0), "network"]))
        note = ""
        if spec.get("checkpoints"):
            seeds = int(summary.loc[summary["method"] == name, "seeds"].max()) if (summary["method"] == name).any() else 0
            note = f"{plural(seeds, 'seed', 'seedy', 'seedów')} treningu; sieć treningowa: {', '.join(trained) or '–'}"
        rows.append([spec.get("label", name), spec.get("kind", ""), spec.get("info", ""), "tak" if spec.get("oracle") else "", note])
    out += [_table(["metoda", "rodzaj", "informacja o przyszłości", "w wyroczni", "uwagi"], rows), ""]
    scenario_rows = [
        [f"`{name}`", spec.get("description", ""), plural(int(spec["days"]), "doba", "doby", "dób"), f"{spec['seed']}–{spec['seed'] + spec['days'] - 1}"]
        for name, spec in scenarios.items()
    ]
    out += ["## Scenariusze", "", _table(["scenariusz", "opis", "doby", "seedy"], scenario_rows), ""]

    for network in [n for n in cfg["networks"] if n in set(summary["network"])]:
        net_rows = summary[summary["network"] == network]
        out += [f"## Sieć {network}", ""]
        names = sorted(net_rows["method"].unique(), key=lambda m: order.get(m, 99))
        scen_names = [s for s in scenarios if s in set(net_rows["scenario"])]
        columns = scen_names + ([ALL] if ALL in set(net_rows["scenario"]) else [])
        for key, title in (("feasible", "Doby bez naruszeń [%] ↑"), ("gap_pct", "Luka kosztowa do wyroczni [%] ↓")):
            out += [f"### {title}", ""]
            rows = []
            for name in names:
                cells = []
                for scenario in columns:
                    r = net_rows[(net_rows["method"] == name) & (net_rows["scenario"] == scenario)]
                    cells.append(_cell(r.iloc[0].to_dict(), key, with_ci=False) if len(r) else "–")
                first = net_rows[net_rows["method"] == name].iloc[0].to_dict()
                rows.append([_method_label(methods, name, first), *cells])
            out += [_table(["metoda", *columns], rows), ""]

        blocks = [(ALL, "wszystkie doby testowe sieci razem, każda z tą samą wagą")] if ALL in columns else []
        blocks += [(name, scenarios[name].get("description", "")) for name in scen_names]
        for scenario, description in blocks:
            rows_s = net_rows[net_rows["scenario"] == scenario]
            n_days = plural(int(rows_s["days"].max()), "doba", "doby", "dób")
            title = "Wszystkie scenariusze" if scenario == ALL else f"Scenariusz `{scenario}`"
            out += [f"### {title} ({n_days}): {description}", ""]
            out += _scenario_tables(rows_s, names, methods)
            if not paired.empty:
                out += _paired_section(paired[(paired["network"] == network) & (paired["scenario"] == scenario)], names, methods)

    out += ["## Czas decyzji i nakład wdrożenia", ""]
    if not timing.empty:
        out += [
            f"Pomiar osobny, sekwencyjny, na jednym wątku CPU: {plural(cfg['timing']['days'], 'doba', 'doby', 'dób')} "
            f"scenariusza `{cfg['timing']['scenario']}`, przed nimi rozgrzewka "
            f"({plural(cfg['timing']['warmup_days'], 'doba', 'doby', 'dób')}, poza pomiarem). "
            "Czas treningu to czas przebiegu z `progress.csv` dla jednego seeda; przy kilku seedach trenowanych "
            "równolegle na jednym GPU jest dłuższy niż przy treningu pojedynczym.",
            "",
        ]
        rows = []
        timing = timing.assign(device=timing["device"].fillna("cpu") if "device" in timing else "cpu")
        groups = timing.groupby(["method", "network", "device"])
        for (name, network, device), g in sorted(groups, key=lambda kv: (order.get(kv[0][0], 99), kv[0][1], kv[0][2])):
            spec = methods.get(name, {})
            train = spec.get("_train_time_min")
            rows.append([
                _method_label(methods, name),
                network,
                device.upper(),
                _num(g["decision_ms"].mean(), 2),
                _num(g["decision_ms_p95"].mean(), 2),
                _num(g["decision_ms_max"].max(), 1),
                _num(g["plan_s"].mean(), 2),
                _num(train, 0) if train is not None else "–",
                spec.get("effort", ""),
            ])  # fmt: skip
        out += [_table(["metoda", "sieć", "urządzenie", "decyzja śr. [ms]", "decyzja p95 [ms]", "decyzja maks. [ms]", "planowanie przed dobą [s]", "trening [min]", "co trzeba na nowej sieci"], rows), ""]  # fmt: skip
    return "\n".join(out) + "\n"


def write_report(
    out_dir: Path,
    cfg: Mapping[str, Any],
    readme: Path,
    train_times: Mapping[str, float] | None = None,
    publish: Path | None = None,
) -> Path:
    """Czyta ``jobs/`` i ``timing/`` z ``out_dir`` i zapisuje summary.csv, paired.csv, report.md.

    ``publish``: dodatkowa kopia raportu, np. docs/benchmark/results.md.
    """
    cfg = dict(cfg)
    cfg["methods"] = {k: dict(v) for k, v in cfg["methods"].items()}
    for name, minutes in (train_times or {}).items():
        cfg["methods"][name]["_train_time_min"] = minutes
    oracle_methods = [name for name, m in cfg["methods"].items() if m.get("oracle")]
    df = add_oracle_gap(load_results(out_dir), oracle_methods)
    df.to_csv(out_dir / "results.csv", index=False)
    # Pseudo-scenariusz ALL: wszystkie doby sieci razem (doba = scenariusz:indeks, seedy dób są rozłączne).
    df = pd.concat([df, df.assign(day=df["scenario"] + ":" + df["day"].astype(str), scenario=ALL)], ignore_index=True)
    df["day"] = df["day"].astype(str)
    days = day_level(df)
    summary = summarize(df, days)
    summary.to_csv(out_dir / "summary.csv", index=False)
    paired = paired_table(days, cfg.get("reference"))
    paired.to_csv(out_dir / "paired.csv", index=False)
    timing_files = sorted((out_dir / "timing").glob("*.csv"))
    timing = pd.concat([pd.read_csv(f) for f in timing_files], ignore_index=True) if timing_files else pd.DataFrame()
    meta_file = out_dir / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    report = out_dir / "report.md"
    for path in (report, publish):
        if path is not None:
            link = Path(os.path.relpath(readme, Path(path).parent)).as_posix()
            Path(path).write_text(render_report(summary, paired, timing, meta, cfg, link), encoding="utf-8")
    return report
