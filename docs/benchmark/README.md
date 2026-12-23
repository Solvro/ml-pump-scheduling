# Benchmark sterowania pompami

Wspólny protokół oceny wszystkich metod w repozytorium: reguł, MPC, GA/NSGA-II, polityk RL i każdej
następnej. Każda metoda dostaje te same sieci, doby testowe i zdarzenia oraz jest oceniana tymi
samymi metrykami i tą samą statystyką. Jedna komenda liczy wszystko i składa raport.

Ostatnie wyniki: [results.md](results.md). Kod: `src/pump_scheduling/benchmark/`, config:
`configs/benchmark.yaml`, skrypt: `scripts/benchmark.py`.

## Szybki start

Uruchamiać z katalogu głównego repo (ścieżki w configu są względne):

```bash
uv run scripts/benchmark.py                                 # cały benchmark → outputs/benchmark/default/
uv run scripts/benchmark.py publish=docs/benchmark/results.md   # to samo + kopia raportu do docs/
uv run scripts/benchmark.py name=smoke days_limit=1         # szybki test: 1 doba na scenariusz
uv run scripts/benchmark.py report_only=true                # tylko raport z policzonych wyników
uv run scripts/benchmark.py networks=[net3] workers=8       # zwykłe nadpisania Hydry
```

Do sprawdzenia jednej metody, bez porównań i wyroczni, służy `scripts/evaluate.py`
(funkcja `pump_scheduling.benchmark.evaluate`): te same doby i metryki, podsumowanie na scenariusz.

```bash
uv run scripts/evaluate.py checkpoint=outputs/<katalog>/best.pt          # polityka RL
uv run scripts/evaluate.py baseline=mpc baseline.forecast=forecast workers=8
```

Pełny przebieg (6 metod, 5 seedów polityki RL, 2 sieci, 7 scenariuszy, 90 dób na sieć) zajmuje
ok. 25 min na stacji z 28 wątkami CPU. Najdroższe są MPC (ok. 0,4 s na decyzję na Net3) i GA/NSGA-II
(ok. 11 s planowania na dobę); polityka RL liczy się w kilka sekund na scenariusz.

Benchmark da się wznawiać. Każde zadanie (metoda × checkpoint × sieć × scenariusz) zapisuje własny plik
w `jobs/`, a ponowne uruchomienie pomija zadania, które już mają wyniki. Dzięki temu po dodaniu
nowej metody do configu liczy się tylko ona. `overwrite=true` liczy wszystko od nowa.
Każdy wiersz ma `fingerprint`: odcisk configu metody, środowiska, sieci, scenariusza, checkpointu
(z datą modyfikacji) i `RESULTS_VERSION` z `benchmark/runner.py`. Zadanie z innym odciskiem liczy się
od nowa. Zmiany kodu, które zmieniają wyniki przy tym samym configu, wymagają podniesienia
`RESULTS_VERSION`. Pliki sprzed odcisków są pomijane jako gotowe (z ostrzeżeniem).

## Hierarchia metryk

Pompowanie ma przede wszystkim zapewnić dostawę wody, a dopiero potem robić to tanio. Dlatego
metryki są uporządkowane od najważniejszych. Nie łączymy ich w jedną ważoną liczbę: wagi takiej
sumy byłyby arbitralne (taryfa i wagi kar w `configs/env/default.yaml` są robocze), a jedna liczba
ukrywa, czy metoda jest tania dzięki dobremu planowaniu, czy dzięki temu, że łamie ograniczenia.
Dla RL to drugie jest typowym sposobem oszukiwania nagrody. Z tego samego powodu bezpieczne RL
raportuje zwrot i koszt ograniczeń osobno (Ray i in., 2019).

Kolejność czytania wyników:

1. **Bezpieczeństwo dostaw.** Czy metoda utrzymuje ciśnienie, nie przepełnia ani nie opróżnia
   zbiorników i kończy dobę z zapasem wody? Metoda, która tu przegrywa, nie wygra kosztem.
2. **Koszt.** Koszt skorygowany i luka do wyroczni, porównywane przede wszystkim między metodami
   o podobnym bezpieczeństwie.
3. **Eksploatacja.** Liczba przełączeń pomp (zużycie, uderzenia hydrauliczne) i szczyt mocy.
4. **Wdrożenie.** Czas decyzji, czas planowania i treningu, wysiłek przeniesienia na nową sieć.

Ta hierarchia odpowiada przeglądowi literatury o sterowaniu pompami (Mala-Jetmarova i in., 2017):
głównym celem jest koszt pompowania, a ciśnienia, poziomy zbiorników i bilans zbiorników na koniec
doby są ograniczeniami. Liczba przełączeń jest najczęstszym drugim celem (Lansey i Awumah, 1994).

### Katalog metryk

Metryki doby liczy `run_day` w `src/pump_scheduling/baselines/common.py`; nazwy są kolumnami
`results.csv`. Węzły z popytem to złącza o popycie bazowym > 0. Ciśnienie w kroku to minimum
i maksimum po podkrokach EPANET (gdy zbiornik się zapełni albo zmieni się wzorzec, EPANET wstawia
dodatkowe podkroki).

| poziom | kolumna | jednostka | kierunek | definicja |
|---|---|---|---|---|
| 1 | `feasible` | 0/1, w raporcie % dób | ↑ | doba bez żadnego naruszenia: zero węzło-godzin poza zakresem ciśnień, zero godzin z pustym albo pełnym zbiornikiem i żaden zbiornik nie kończy doby niżej niż zaczął o więcej niż 1% zakresu (`tank_bound_tol`) |
| 1 | `pressure_violation_node_hours` | węzło-h | ↓ | suma po krokach liczby węzłów z popytem, których ciśnienie wyszło poza `[pressure_min_m, pressure_max_m]` z configu sieci, razy długość kroku |
| 1 | `min_pressure_m` | m | ↑ | najniższe ciśnienie w węzłach z popytem w ciągu doby: jak głęboki był najgorszy spadek |
| 1 | `tank_violation_hours` | zbiornik-h | ↓ | liczba zbiornikogodzin, w których zbiornik był pusty (≤ 1% zakresu) albo pełny (≥ 99%) |
| 1 | `final_level_deficit_max` | % zakresu | ↓ | największy spadek poziomu zbiornika na koniec doby względem jej startu (nadwyżka się nie liczy) |
| 1 | `unmet_demand_frac` | % | ↓ | niedostarczona woda / pełny popyt doby (z poborem pożarowym), wg modelu PDD (Wagner i in., 1988) |
| 2 | `adjusted_cost` | j.u. | ↓ | `energy_cost + refill_cost`: koszt energii doby plus koszt odrobienia ubytku wody w zbiornikach (patrz niżej) |
| 2 | `gap_pct` | % | ↓ | `(adjusted_cost − koszt wyroczni) / koszt wyroczni`; ujemna luka = taniej niż wyrocznia, ale wtedy zwykle z naruszeniami |
| 2 | `energy_kwh` | kWh | ↓ | energia pomp w dobie (moc z EPANET × czas) |
| 2 | `energy_cost` | j.u. | ↓ | energia × taryfa godzinowa |
| 2 | `refill_cost` | j.u. | ↓ | wycena ubytku wody w zbiornikach na koniec doby |
| 3 | `switches` | na dobę | ↓ | łączna liczba włączeń i wyłączeń pomp w dobie |
| 3 | `max_pump_switches` | na dobę | ↓ | przełączenia najczęściej przełączanej pompy; to ona zużyje się pierwsza |
| 3 | `peak_power_kw` | kW | ↓ | największa łączna moc pomp w kroku; ważna przy taryfie z opłatą mocową |
| 4 | `decision_ms`, `decision_ms_p95`, `decision_ms_max` | ms | ↓ | czas jednego wywołania `act`: średnia, 95. percentyl i maksimum w dobie |
| 4 | `plan_s` | s | ↓ | czas `reset` przed dobą, czyli planowanie całej doby przez metody offline |
| – | `reward` | – | ↑ | suma nagród ze środowiska; tylko diagnostyka, bo zależy od wag kar |
| – | `leak_m3`, `demand_m3`, `unmet_m3` | m³ | – | woda z wycieków, pełny popyt i niedobór; diagnostyka scenariuszy |
| – | `epanet_warning_steps` | kroki | ↓ | kroki z ostrzeżeniem EPANET; ostrzeżenie 1 (brak zbieżności) oznacza niewiarygodny wynik kroku |

Do tego dochodzą czas treningu (z `progress.csv` przy checkpoincie) i opisowe pole `effort`
(co trzeba przygotować na nowej sieci), które razem odpowiadają metryce „nakład wdrożenia na nowej
sieci” z propozycji projektu.

### Koszt skorygowany

Sam koszt energii premiuje metody, które kończą dobę z pustszymi zbiornikami: oszczędzają dziś,
ale przerzucają koszt na następny dzień. Dlatego koszt wody brakującej w zbiornikach doliczamy:

```
refill_cost = Σ_zbiorniki max(0, poziom_startowy − poziom_końcowy) × objętość_użyteczna
              × energia_nominalna_na_m³ × najtańsza_stawka_taryfy
```

`energia_nominalna_na_m³` to moc wszystkich pomp w punkcie nominalnym podzielona przez ich łączny
przepływ (na Net3 około 0,1 kWh/m³; mierzona raz przy budowie środowiska). To dolna granica
prawdziwego kosztu dopompowania: najtańsza stawka i typowa sprawność, bez uwzględnienia, że w nocy
pompy mogą nie zdążyć. Korekta jest więc ostrożna: nie karze metody bardziej, niż kosztowałoby
odrobienie ubytku. Nadwyżka na koniec doby nie daje ujemnego kosztu, bo woda ponad poziom startowy
niczego nie zapewnia operatorowi, a zachęcałaby do pompowania „na zapas”.

Spadek poziomu jest dodatkowo ograniczeniem (`feasible`), więc metoda, która kończy dobę niżej,
jest widoczna w obu miejscach.

### Wyrocznia i luka kosztowa

Luka kosztowa mierzy, ile metoda traci do najlepszego znanego harmonogramu dla tej samej doby.
Wyrocznią doby jest najtańszy (koszt skorygowany) harmonogram bez naruszeń spośród metod oznaczonych
`oracle: true`, a gdy żaden nie jest bez naruszeń, po prostu najtańszy z nich. Obecnie wyrocznię
tworzą GA i NSGA-II offline, które znają całą dobę z góry (popyt i zdarzenia).

To wyrocznia heurystyczna: GA i NSGA-II nie gwarantują optimum, więc luka jest szacunkiem z dołu
prawdziwej luki do optimum. Docelowo wyrocznią będzie MILP z pełną wiedzą (issue #2). Wystarczy
wtedy dodać go do `methods` z `oracle: true`, bez zmian w kodzie raportu.

## Scenariusze testowe

Scenariusze są zdefiniowane w [`configs/scenarios/benchmark.yaml`](../../configs/scenarios/benchmark.yaml).
Ten sam plik czyta trening RL: doby treningowe i walidacyjne są tych samych typów, ale z innymi seedami.
Każdy scenariusz ma własny, rozłączny zakres seedów. Doby walidacyjne (strojenie, wybór `best.pt`)
mają seedy testowe + 50 000, a treningowe są losowane od 1 000 000 w górę, więc żadna doba testowa
nie trafia do treningu ani do strojenia. Szczegóły zdarzeń (węzeł, pompa, godzina) losuje się
osobnym generatorem z seeda doby, więc każda metoda dostaje identyczne doby.

| scenariusz | dób | seedy | co się dzieje |
|---|---|---|---|
| `normal` | 30 | 1000–1029 | zwykła doba: losowy mnożnik popytu całej sieci (σ = 0,1) i każdego węzła (σ = 0,05) |
| `high_demand` | 10 | 2000–2009 | popyt × 1,2–1,3 (upał) |
| `low_demand` | 10 | 3000–3009 | popyt × 0,7–0,8 (święto, noc) |
| `low_tanks` | 10 | 4000–4009 | zbiorniki na starcie wypełnione w 10–30% (np. po awarii poprzedniego dnia) |
| `pump_outage` | 10 | 5000–5009 | losowa pompa niedostępna przez 8 h, start 6:00–14:00 |
| `fire` | 10 | 6000–6009 | pożar w losowym węźle z popytem: dodatkowy pobór 30% średniego popytu sieci przez 3 h, start 8:00–18:00 |
| `leak` | 10 | 7000–7009 | wyciek w losowym węźle od godziny 0–12 do końca doby; przy typowym ciśnieniu sieci daje 10% średniego popytu |

Liczba dób spełnia minimum z propozycji projektu (co najmniej 30 dób testowych, w tym doby
ekstremalne i awarie). Jak modelujemy zdarzenia w EPANET (`src/pump_scheduling/env/pump_env.py`,
opcja `events` w `reset`):

- **awaria pompy:** pompa jest wymuszenie wyłączona; akcja „włącz” dla niej nic nie zmienia
  i nie liczy się jako przełączenie;
- **pożar:** dodatkowa kategoria popytu w węźle ze stałym wzorcem, ustawiona tak, żeby pobór
  wynosił zadany przepływ niezależnie od mnożników popytu doby;
- **wyciek:** emiter EPANET `q = C·√p`; współczynnik `C` jest dobrany tak, żeby przy typowym
  ciśnieniu sieci (średnia z węzłów przy wszystkich pompach włączonych) wyciek dawał zadany ułamek
  średniego popytu. Woda z wycieku nie liczy się do popytu ani niedoboru, ale ją raportujemy (`leak_m3`).

Zdarzenie zaczyna i kończy się na granicy kroku decyzyjnego (1 h): działa w każdym kroku, który zachodzi
na przedział `[start_h, end_h)`, więc godzina niecałkowita włącza cały krok. Scenariusze losują pełne godziny.

## Informacja dostępna dla metod

Propozycja wymaga, żeby wszystkie metody dostawały tę samą informację o popycie. W praktyce metody
różnią się jednak tym, co z natury wiedzą o przyszłości. Dlatego każda metoda ma jawnie przypisaną
klasę informacji (pole `info` w configu, kolumna w raporcie), a porównania parami robimy z metodą
o tej samej klasie co RL.

| klasa | popyt | zdarzenia | metody |
|---|---|---|---|
| bieżący stan | tylko stan sieci | widzi skutki | reguły poziomowe |
| prognoza doby | prognoza doby losowana raz na dobę (błąd mnożnika sieci i węzłów σ = 0,1) | od chwili wystąpienia, bez wiedzy o końcu | MPC (`forecast: forecast`), polityka RL |
| idealny popyt | rzeczywisty popyt doby | od chwili wystąpienia | MPC (`forecast: perfect`) |
| pełna wiedza | rzeczywisty popyt | wszystkie zdarzenia z góry | GA, NSGA-II (wyrocznia) |

RL i MPC z prognozą korzystają z tej samej prognozy (`env.demand_forecast`), więc różnią się
sposobem decydowania, a nie jakością informacji. Obserwacja RL zawiera prognozę na bieżący krok
w każdym węźle, prognozowany mnożnik popytu doby (`forecast_scale`) i prognozowany popyt do końca
doby (`forecast_rest`). Prognoza to stały dobowy wzorzec z pliku `.inp` razy mnożniki doby, więc to ta
sama informacja co prognoza na 24 h, tylko w skrócie; przebieg wzorca w ciągu doby polityka musi
wyuczyć, a MPC dostaje go wprost.

Zdarzenia obie metody widzą od początku kroku, w którym wystąpiły (od tej samej chwili, od której działają w symulacji): MPC przez `current_state(env, events="known")`
(zakłada, że zdarzenie potrwa do końca horyzontu, bo nie wie, kiedy awarię usuną), RL przez cechy
obserwacji: dostępność pompy w bieżącym kroku (`available`) oraz dodatkowy pobór aktywnego pożaru
lub wycieku w węźle (`event_demand`). Obie znają też poziom docelowy zbiorników na koniec doby
(`final_level_target`; w obserwacji RL cecha `tank_target`).

**Metoda odniesienia** dla porównań parami to `mpc_forecast`: najsilniejsza metoda online o tej
samej informacji co RL. Zmienia się ją kluczem `reference` w configu.

## Sieci i transfer

Podział sieci jest zapisany w `configs/benchmark.yaml`:

| rola | sieci | gdzie |
|---|---|---|
| trening i walidacja (strojenie, wybór `best.pt` na dobach walidacyjnych) | Net3 | `network` w `configs/train.yaml` |
| test | Net3, Net1 | `networks` |
| tylko test zero-shot | Net1 | `holdout_networks` |

Polityka RL jest trenowana na Net3, więc na Net1 jest testowana **zero-shot**: bez dotrenowania,
na sieci, której nie widziała. Raport oznacza takie wiersze dopiskiem „zero-shot”. Sieć treningową
odczytuje się z checkpointu, więc metoda trenowana na wielu sieciach (generator, issue #3) też
będzie oznaczana automatycznie. Checkpoint trenowany na sieci z `holdout_networks` przerywa benchmark
błędem: takie sieci nie mogą trafić do treningu ani do strojenia hiperparametrów.

Metody bez treningu (reguły, MPC, GA) działają na każdej sieci po dostarczeniu configu sieci.
Ich koszt wdrożenia opisuje kolumna „co trzeba na nowej sieci” w raporcie.

## Statystyka

- **Jednostką jest doba.** Dla polityk RL metryki doby najpierw uśredniamy po seedach treningu
  (propozycja: co najmniej 5), żeby każda metoda miała jedną liczbę na dobę.
- **Wszystkie doby razem**: oprócz tabel dla każdego scenariusza raport ma dla każdej sieci tabelę
  „wszystkie scenariusze” (90 dób, każda z tą samą wagą, więc zwykłe doby ważą 30/90). To jedna
  tabela metoda × metryki na sieć.
- **Średnia z 95% przedziałem ufności** dla `feasible`, `adjusted_cost` i `gap_pct`: bootstrap po
  dobach (10 000 losowań ze zwracaniem, przedział percentylowy; Efron i Tibshirani, 1993). Przy 10
  dobach przedziały są szerokie; różnice wewnątrz nich traktujemy jako nierozstrzygnięte.
- **Rozrzut między seedami (±ˢ)**: odchylenie standardowe średnich z poszczególnych seedów
  treningu. Pokazuje, jak bardzo wynik zależy od losowości treningu (Henderson i in., 2018).
- **Porównania parami** z metodą odniesienia na tych samych dobach: wspólne doby usuwają
  zmienność między dobami (wspólne liczby losowe; Law, 2015), więc wykrywają mniejsze różnice niż
  porównanie średnich. Raportujemy średnią różnicę kosztu skorygowanego z 95% CI (bootstrap), odsetek
  dób, w których metoda jest tańsza (remis = ½; „prawdopodobieństwo poprawy” wg Agarwala i in., 2021),
  oraz różnicę odsetka dób bez naruszeń.

Agarwal i in. (2021) zalecają przedziały ufności zamiast samych średnich i prawdopodobieństwo poprawy
zamiast „wygranych” w tabeli. Stosujemy oba. Nie używamy IQM: przy kilkudziesięciu dobach odrzucanie
skrajnych dób wyrzucałoby właśnie doby ekstremalne, które chcemy oceniać.

## Pomiar czasu

Czasy z głównego przebiegu nie nadają się do porównań: zadania biegną równolegle i konkurują
o procesor. Dlatego czasy decyzji mierzy osobny przebieg (`timing` w configu): sekwencyjnie, jeden
proces, PyTorch na jednym wątku CPU. Mierzone są 3 doby scenariusza `normal`, poprzedzone dobą
rozgrzewki, która się nie liczy (kompilacja, cache, inicjalizacja CUDA). Mierzymy pełne wywołanie
`act`, łącznie z budową obserwacji grafu.

Polityki RL mierzymy osobno na CPU i na GPU (`timing.devices`; GPU jest pomijane, gdy go nie ma).
Miarodajny jest wynik CPU, bo sterownik w stacji pomp zwykle nie ma GPU. Baseline'y liczą tylko na
CPU. Sprzęt i wersje bibliotek zapisuje `meta.json` i nagłówek raportu. Czas wznowionego benchmarku
się sumuje (`runs` w `meta.json`), ale nowe pomiary czasu wymagają usunięcia `timing/`.

## Pliki wynikowe

W `outputs/benchmark/<name>/`:

| plik | zawartość |
|---|---|
| `jobs/*.csv` | surowe wyniki zadań: jeden wiersz na dobę (i seed treningu) |
| `timing/*.csv` | surowe wyniki przebiegu czasowego |
| `results.csv` | wszystkie doby razem, z kosztem wyroczni i `gap_pct` |
| `summary.csv` | metoda × sieć × scenariusz (w tym `wszystkie`): średnie, odchylenia między dobami (`*_std`), przedziały ufności (`*_ci_low`, `*_ci_high`), rozrzut seedów (`*_seed_std`) |
| `paired.csv` | porównania parami z metodą odniesienia (`mean_diff`, `ci_low`, `ci_high`, `p_better`) |
| `report.md` | raport do czytania: macierze „doby bez naruszeń” i „luka” (metoda × scenariusz), tabele scenariuszy, porównania parami, czasy |
| `meta.json` | data, czas liczenia, commit git (i czy były niezacommitowane zmiany), CPU, GPU, wersje bibliotek, nieudane zadania |

Kolumny meta w `results.csv`: `method`, `network`, `scenario`, `train_seed` (−1 dla metod bez
treningu), `zero_shot`, `day`, `seed`.

## Jak dodać metodę

1. **Metoda w interfejsie baseline'ów** (`reset(env)`, `act(env, obs)`, `close()`; opis
   w [../baselines/README.md](../baselines/README.md)): config w `configs/baseline/<nazwa>.yaml`
   z `_target_`, potem wpis w `methods`:

   ```yaml
   milp:
     label: MILP hindsight
     kind: optymalizacja offline
     info: pełna wiedza o dobie
     baseline: milp
     oracle: true
     effort: model MILP sieci (linearyzacja krzywych pomp)
   ```

   `overrides` nadpisuje pola configu baseline'u, tak jak dwa warianty MPC.

2. **Polityka RL:** `checkpoints` z globem checkpointów (`.../seed*/best.pt`). Każdy checkpoint to
   osobny seed treningu. Ładowanie robi `pump_scheduling.rl.load_policy`. Polityka innego typu niż
   `GNNActorCritic` potrzebuje własnego ładowania w `build_controller`
   (`src/pump_scheduling/benchmark/runner.py`).

3. `uv run scripts/benchmark.py`: liczą się tylko brakujące zadania, raport obejmuje wszystko.

Metoda nie może korzystać z informacji spoza swojej klasy (np. RL nie czyta `env.demand_scenario`
ani `env.events`). Pole `info` ma to opisywać uczciwie.

## Decyzje w sprawach otwartych z issue #7

- **Czy naruszenie dyskwalifikuje dobę?** Nie. Naruszenia raportujemy obok kosztu, a odsetek dób
  bez naruszeń jest pierwszą metryką. Liczenie kosztu tylko na dobach bez naruszeń porównywałoby
  metody na różnych zbiorach dób (każda odpadłaby gdzie indziej), więc średnie nie byłyby
  porównywalne. Spadek poziomu na koniec doby jest dodatkowo wyceniony w koszcie skorygowanym.
- **Co jest wyrocznią przed MILP?** Na każdej dobie najlepszy harmonogram bez naruszeń z GA i NSGA-II
  (patrz wyżej).
- **Skąd realistyczna taryfa i wagi kar?** Nadal otwarte. Benchmark nie zależy od wag kar (nagroda
  jest tylko diagnostyką), ale zależy od taryfy. Taryfę warto zastąpić prawdziwą taryfą strefową
  dla odbiorców przemysłowych i przeliczyć benchmark.

## Ograniczenia

- **Brak wyroczni MILP** (issue #2): luka jest liczona do GA/NSGA-II, więc jest szacunkiem z dołu.
- **Polityka RL trenuje na dobach tych samych typów co test** (inne seedy, inne węzły i godziny
  zdarzeń). Scenariusze awarii sprawdzają więc uogólnienie na nowe doby, a nie na nowe rodzaje
  zdarzeń. Odporność na zdarzenia spoza katalogu wymaga osobnego scenariusza, którego nie ma
  w treningu.
- Zdarzenia zaczynają się na granicy godziny, a model wycieku (emiter) i pożaru (stały pobór) jest
  uproszczony.
- Taryfa i wagi kar są robocze. Koszt jest w jednostkach umownych, a ranking metod może zależeć od
  taryfy.
- Tylko dwie sieci testowe, a Net1 (1 pompa, 1 zbiornik) jest bardzo prosta. Wiarygodna ocena
  zero-shot wymaga więcej sieci, najlepiej z generatora (issue #3), z wydzieloną pulą testową.
- Pomijamy jakość wody i wiek wody, które propozycja wymienia jako opcjonalne.
- Pomiar czasu jest robiony na stacji roboczej, nie na sprzęcie sterownika.

## Źródła

- Agarwal R., Schwarzer M., Castro P. S., Courville A., Bellemare M. G. (2021). Deep reinforcement
  learning at the edge of the statistical precipice. NeurIPS 2021.
- Efron B., Tibshirani R. J. (1993). An Introduction to the Bootstrap. Chapman & Hall.
- Henderson P., Islam R., Bachman P., Pineau J., Precup D., Meger D. (2018). Deep reinforcement
  learning that matters. AAAI 2018.
- Lansey K. E., Awumah K. (1994). Optimal pump operations considering pump switches. Journal of
  Water Resources Planning and Management 120(1), 17–35.
- Law A. M. (2015). Simulation Modeling and Analysis, 5th ed. McGraw-Hill (wspólne liczby losowe).
- Mala-Jetmarova H., Sultanova N., Savic D. (2017). Lost in optimisation of water distribution
  systems? A literature review of system operation. Environmental Modelling & Software 93, 209–254.
- Ray A., Achiam J., Amodei D. (2019). Benchmarking safe exploration in deep reinforcement learning
  (Safety Gym). OpenAI.
- Wagner J. M., Shamir U., Marks D. H. (1988). Water distribution reliability: simulation methods.
  Journal of Water Resources Planning and Management 114(3), 276–294.
