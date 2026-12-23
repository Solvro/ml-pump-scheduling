# 002: ablacja poprawek z gałęzi gnn_single

- data: 2026-12-23
- autor: Piotr Wojdas (z Claude Code)
- issue: #1 / #4 (polityka GNN na jednej sieci)
- status: ❌ odrzucona

## Hipoteza

Po [001](001-pipeline-v2.md) nie wiadomo, czy któraś ze zmian gałęzi `gnn_single` pomaga, a inna
szkodzi. Sprawdzamy każdą osobno względem modelu bazowego na tym samym kodzie. Szukamy tylko efektów
dużych (przy 1 seedzie i 90 dobach walidacyjnych mniejszych nie da się odróżnić od szumu).

Zmiany:
- **poprawki kodu** (zawsze włączone na gałęzi): reguła zdarzeń nakładających się na krok, cena
  podkroku z podziałem na granicach godzin, maskowanie w log-prob pomp wymuszonych przez awarię;
  porównanie: model bazowy na kodzie z commita 24aa85e;
- `model.forecast_profile` (profil popytu i cen na 24 kroki);
- `model.privileged_critic` (krytyk z prawdziwym popytem i czasem trwania zdarzeń);
- `model.cost_critic` (osobna głowa wartości dla naruszeń);
- `algo.objective.potential_shaping=1.0`;
- `env.min_up_steps=2`, `env.min_down_steps=2` (zmienia też problem: blokada działa w walidacji);
- rollout w chwili decyzji na checkpoincie modelu bazowego (bez treningu).

## Plan

- punkt odniesienia: A = model bazowy (domyślne configi) na kodzie gałęzi, seed 0, 200 tys. kroków.
- jedyna różnica względem niego: jedna zmiana z listy na wariant (B–G), H = rollout na `best.pt` z A.
- metryka i próg sukcesu: najlepsza walidacja (90 dób, `eval.csv`). Zmiana „działa”, gdy odsetek dób
  bez naruszeń jest wyższy o ≥ 8 pkt proc. (ok. 1,5 błędu standardowego) albo koszt skoryg. niższy
  o ≥ 5% przy odsetku nie gorszym o więcej niż 3 pkt proc. Dla min. czasu pracy dodatkowo liczba
  przełączeń (spodziewany spadek z ok. 14). Efekty poniżej progu = brak dowodu wpływu.
- warunek przerwania po pilotażu (seed 0): NaN albo brak uczenia (0% po 100 tys. kroków).

## Przebieg

- config lub nadpisania: CLI, np. `model.forecast_profile=true`
- komenda: `uv run scripts/train.py algo.total_steps=200000 seed=0 <nadpisanie> hydra.run.dir=outputs/002-ablacja/<wariant>`;
  wariant G (stary kod): to samo z katalogu `git archive 24aa85e` i `PYTHONPATH=src`
- commit (i czy były niezacommitowane zmiany): 24aa85e + niezacommitowane zmiany gałęzi `gnn_single`
- maszyna, GPU, czas: laptop i9-13900H (6P + 8E rdzeni), bez GPU
- katalog wyników (`outputs/...`, na której maszynie): `outputs/002-ablacja/*` (laptop Linux)

## Wynik

| wariant | seedy | zbiór (walidacja / test) | doby bez naruszeń | koszt skoryg. | przełączenia |
|---|---|---|---|---|---|
| A: model bazowy (kod gałęzi) | 0 | walidacja (90 dób), `best.pt` (krok 200 tys.) | 55,6% (50/90) | 5181 | 14,8 |
| B: `forecast_profile` | 0 | walidacja, `best.pt` (161 tys.) | 56,7% (51/90) | 5196 | 14,0 |
| C: `privileged_critic` | 0 | walidacja, `best.pt` (154 tys.) | 55,6% (50/90) | 5176 | 14,7 |
| D: `cost_critic` | 0 | walidacja, `best.pt` (192 tys.) | 55,6% (50/90) | 5128 | 14,8 |
| E: `potential_shaping=1.0` | 0 | walidacja, `best.pt` (184 tys.) | 56,7% (51/90) | 5163 | 15,3 |
| F: min. czas pracy/postoju 2 h (też w walidacji) | 0 | walidacja, `best.pt` (169 tys.) | 47,8% (43/90) | 5128 | 8,7 |
| G: config A, stary kod (24aa85e, stare środowisko walidacji) | 0 | walidacja, `best.pt` (161 tys.) | 54,4% (49/90) | 5130 | 14,8 |
| H: rollout na `best.pt` z A, prognoza, zdarzenia known | 0 | walidacja (te same 90 dób) | 37,8% (34/90) | 5011 | 13,9 |
| H: rollout, 5 scenariuszy popytu | 0 | walidacja | 38,9% (35/90) | 5029 | 14,7 |
| H diagn.: rollout, prawdziwy popyt (niedozwolone) | 0 | walidacja | 60,0% (54/90) | 5015 | 10,2 |
| H diagn.: prawdziwy popyt + zdarzenia hindsight | 0 | walidacja | 63,3% (57/90) | 5040 | 10,2 |

Wszystkie przebiegi: Net3, 200 tys. kroków, CPU (2 wątki na przebieg, 3–4 naraz, ok. 2 h każdy).
Na 90 dobach 1 doba = 1,1 pkt proc., błąd odsetka ok. ±5 pkt proc. `eval.csv` ma tylko średnie, więc
różnic parami na tych samych dobach nie liczyliśmy. Rozrzut najlepszych walidacji A–G: 54,6% ± 2,9ˢ.
Średnia z 11 walidacji od 120 tys. kroków: A 0,526 (najbardziej niestabilne, odch. 0,047), B–E i G
0,535–0,555, F 0,446.
H liczony skryptem jednorazowym przez `run_day` (sama polityka A: 55,6%, node-h ciśnienia 0,30, jak
w `eval.csv`): rollout z prognozą podnosi node-h do 5,69 i tank-h do 1,33; ubytek 16 dób to normal −8
(z 30), low_tanks −5, pump_outage −2, fire −1. `select=safety_first` dał liczby identyczne jak
`objective` (przy λ ≈ 3 i wadze ciągłej 10 naruszenia dominują w celu, więc oba rankingi zwykle się
pokrywają; niesprawdzone). Czas decyzji: 13 ms → 241 ms (1 scenariusz), 1351 ms (5 scenariuszy).
Testu nie liczyliśmy.

## Wniosek

Żadna zmiana nie przekroczyła progu „działa”. Profil prognozy, krytyk uprzywilejowany, krytyk
kosztu, kształtowanie potencjałem i poprawki kodu zmieniają wynik o 0–1 dobę (≤ 1,1 pkt proc.)
i koszt o ≤ 1%, w granicach szumu jednego seeda: duży efekt jest wykluczony, mały nierozstrzygnięty.
Poprawki kodu (G: 49 wobec 50 dób) zostają ze względu na poprawność, nie wynik.
Min. czas pracy/postoju 2 h (F) robi to, co miał: przełączenia 14,8 → 8,7, kosztem 7 dób
(−7,8 pkt proc., tuż poniżej progu) na problemie z dodatkowym ograniczeniem. To kompromis do decyzji,
nie poprawa.
Rollout w chwili decyzji szkodzi: z prognozą 37,8% wobec 55,6%, naruszenia ciśnienia ×19, koszt
−3,3%; 5 scenariuszy popytu nie pomaga. Nawet z prawdziwym popytem daje tylko +4 doby, a z hindsight
zdarzeń +7 (63,3%, poziom NSGA-II ze znajomością przyszłości 62–66%). Przypuszczenie (niesprawdzone):
jak MPC z prognozą, optymalizuje na niedokładnym modelu i wybiera tańsze akcje na granicy ograniczeń,
a polityka uczona z szumem prognozy ma zapas. Rolloutu w tej postaci nie używać z prognozą.
Razem z 001: na Net3 polityka bazowa jest blisko sufitu wyznaczonego przez wiedzę o przyszłości.
Dalszych zmian architektury lub nagrody nie da się ocenić jednym seedem na walidacji. Dalej:
benchmark na dobach testowych z parami A wobec `mpc_forecast` i NSGA-II, z podziałem na scenariusze
(ile dób jest w ogóle wykonalnych).
