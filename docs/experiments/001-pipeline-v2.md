# 001: rozszerzenia pipeline_v2 na Net3

- data: 2026-12-23
- autor: Piotr Wojdas (z Claude Code)
- issue: #1 / #4 (polityka GNN na jednej sieci)
- status: ⏹ przerwany

## Hipoteza

Włączamy naraz cztery rozszerzenia z `configs/experiment/pipeline_v2.yaml`
([opis](../models/gnn_ppo.md#rozszerzenia-opcjonalne)): 24-godzinny profil prognozy popytu i cen
w obserwacji, krytyk z informacją uprzywilejowaną (prawdziwy popyt, czas trwania zdarzeń), osobną
głowę wartości dla naruszeń (A_r − λA_c) i kształtowanie potencjałem wartości wody w zbiornikach.
Obecna polityka zawodzi głównie na poziomie końcowym zbiornika 2, czyli na planowaniu napełniania
z wyprzedzeniem. Spodziewamy się, że profil cen i popytu oraz potencjał zbiorników dadzą aktorowi
sygnał do wcześniejszego napełniania, a lepszy krytyk zmniejszy wariancję przewagi, więc odsetek
dób bez naruszeń wzrośnie bez dużego wzrostu kosztu.

## Plan

- punkt odniesienia: opublikowany GNN + PPO (`gnn_ppo_net3`, 5 seedów) z
  [benchmarku](../benchmark/results.md): Net3, 90 dób testowych, 58% ± 3 dób bez naruszeń,
  koszt skoryg. 5085 ± 44; na walidacji (seed 0) 59,3%. Checkpointów tej polityki nie ma na
  maszynie treningowej, więc porównanie parami z nią będzie niemożliwe; porównujemy z liczbami
  opublikowanymi i parami z `mpc_forecast`.
- jedyna różnica względem niego: `experiment=pipeline_v2` (cztery rozszerzenia naraz). Uwaga:
  kod gałęzi `gnn_single` maskuje też w log-prob pompy wymuszone przez awarię (zmiana poza
  configiem, dotyczy tylko dób z awarią pompy) i trening idzie na CPU, nie na GPU.
- metryka i próg sukcesu: odsetek dób bez naruszeń na 90 dobach testowych Net3 (średnia z 5 seedów)
  ≥ 64% (ok. +2 odchylenia seedów od 58%) przy koszcie skoryg. ≤ 5340 (+5% względem 5085).
  Wynik 58–64% = nierozstrzygnięty, < 58% = hipoteza odrzucona.
- warunek przerwania po pilotażu (seed 0): NaN, brak uczenia albo najlepszy wynik walidacji
  < 45% dób bez naruszeń.

## Przebieg

- config lub nadpisania: `experiment=pipeline_v2`
- komenda: `uv run scripts/train.py experiment=pipeline_v2 seed=N hydra.run.dir=outputs/001-pipeline-v2/seedN`
- commit (i czy były niezacommitowane zmiany): 24aa85e + niezacommitowane zmiany gałęzi `gnn_single`
- maszyna, GPU, czas: Linux, 20 wątków CPU, bez GPU
- katalog wyników (`outputs/...`, na której maszynie): `outputs/001-pipeline-v2/seed*` (maszyna Linux bez GPU)

## Wynik

| wariant | seedy | zbiór (walidacja / test) | doby bez naruszeń | koszt skoryg. | przełączenia |
|---|---|---|---|---|---|
| pipeline_v2, 500 tys. kroków | 0 | walidacja (90 dób), `best.pt` (krok 161 tys.) | 56,7% | 5179 | 14,7 |
| pipeline_v2, przerwane przy ok. 160 tys. kroków | 1–4 | walidacja (90 dób), najlepszy punkt | 51,1–56,7% | 5119–5223 | 14,4–14,9 |
| pipeline_v2, wszystkie | 0–4 | walidacja, najlepszy punkt | 54,7% ± 2,2ˢ | — | — |

Odniesienie: opublikowany model, seed 0, 59,3% na innych 135 dobach walidacyjnych, więc
porównanie nie jest 1:1 (na 90 dobach jedna doba = 1,1 pkt proc., błąd odsetka ok. ±5 pkt proc.).
Testu nie liczyliśmy. Seedy 1–4 przerwano po ok. 2 h 15 min: cztery przebiegi naraz na laptopowym
i9-13900H szły po ok. 20 kroków/s (jeden sam: 95 kroków/s), łącznie wolniej niż jeden przebieg.

## Wniosek

Przerwany, bo walidacja nie wskazywała na poprawę (54,7% ± 2,2 wobec ok. 58–59% modelu bazowego,
różnica w granicach szumu), a pełne 5 seedów na CPU trwałoby jeszcze ok. 5 h. Powody, dla których
poprawy nie należało oczekiwać: taryfa jest stała, a kształt popytu ten sam każdego dnia, więc profil
24 h jest funkcją cech, które polityka już widzi (`time_left`, `forecast_scale`); krytyk modelu
bazowego nie był wąskim gardłem (strojenie `lr`, GAE, entropii mieściło się w szumie); NSGA-II
ze znajomością przyszłości ma 62–66%, więc zapas jest mały; cztery zmiany naraz nie pozwalają
rozdzielić efektów. Dalej: ablacja pojedynczych zmian w [002](002-ablacja-poprawek.md).
Na CPU tego laptopa nie puszczać kilku przebiegów naraz z `threads: 4`.

