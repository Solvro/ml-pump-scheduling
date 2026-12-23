---
name: bench
description: Bezpiecznie uruchamia benchmark metod (scripts/benchmark.py) i streszcza raport. Użyj, gdy użytkownik chce przeliczyć benchmark, dodać do niego metodę albo zrobić szybki test (smoke).
argument-hint: "[smoke | nadpisania Hydry]"
allowed-tools: Bash(uv run scripts/benchmark.py *)
---

# Benchmark: $ARGUMENTS

Uruchamiaj z katalogu głównego repo.

## Przed startem

1. Nie może trwać trening (pilnuje tego też hook). Nie przerywaj cudzego procesu.
2. Checkpointy: `ls outputs/gnn_ppo_net3/seed*/best.pt` (glob jest w `configs/benchmark.yaml`). Bez nich benchmark po cichu pomija GNN. Powiedz to użytkownikowi przed uruchomieniem.
3. Wznawianie: gotowe `outputs/benchmark/<name>/jobs/*.csv` są pomijane, o ile ich `fingerprint` (config metody, env, sieci, scenariusza, checkpoint, `RESULTS_VERSION`) zgadza się z bieżącym; zmiany kodu nie są wykrywane, dopóki ktoś nie podniesie `RESULTS_VERSION` w `benchmark/runner.py`, a pliki sprzed odcisków są pomijane zawsze. Gdy zmieniło się coś, co wpływa na wyniki, użyj nowego `name` (zalecane) albo za zgodą użytkownika `overwrite=true`, które przelicza też czasy. `overwrite` nie usuwa plików zadań, których nie ma już na liście, a raport wczytuje wszystkie `jobs/*.csv`: po usunięciu metody, sieci, seeda lub checkpointu konieczny jest nowy `name`.
4. `workers` dopasuj do komputera (domyślnie 12, dla 28 wątków).

## Uruchomienie

- `smoke`: `uv run scripts/benchmark.py name=smoke days_limit=1 timing.days=0 overwrite=true`. Trwa kilka minut. Sprawdza tylko, czy wszystko działa; z liczb nic nie wynika.
- pełny: `uv run scripts/benchmark.py <nadpisania>` w tle (`run_in_background`), ok. 25–30 min na 28 wątkach.

Potem sprawdź `failures` w `meta.json` i linie `UWAGA` w wyjściu.

## Wynik

Smoke: podaj metody, które przeszły, i błędy. Pełny: zleć `results-analyst` streszczenie `outputs/benchmark/<name>/` z porównaniem do `docs/benchmark/results.md`. Nie wklejaj całego raportu.

## Publikacja

`publish=docs/benchmark/results.md` tylko po zgodzie użytkownika i nigdy z wynikami `smoke`. Najpierw porównaj metody, sieci i liczbę seedów z opublikowanym raportem: jeśli czegoś brakuje (np. GNN bez checkpointów na tej maszynie), nie publikuj. Publikacja: `uv run scripts/benchmark.py name=<name> <te same nadpisania co w przebiegu> report_only=true publish=docs/benchmark/results.md`. Bez nadpisań raport weźmie metody, sieci i czasy treningu z domyślnego configu. Potem zaktualizuj tabele w `docs/models/` i `docs/baselines/` oraz liczby w CLAUDE.md.
