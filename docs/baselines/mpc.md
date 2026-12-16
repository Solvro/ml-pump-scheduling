# MPC z horyzontem 24 h

Kod: [`src/pump_scheduling/baselines/mpc.py`](../../src/pump_scheduling/baselines/mpc.py),
config: [`configs/baseline/mpc.yaml`](../../configs/baseline/mpc.yaml).

## Czym jest

Model Predictive Control, czyli sterowanie z przesuwanym horyzontem. W każdej godzinie MPC:

1. bierze bieżący stan sieci (poziomy zbiorników, godzina, stan pomp);
2. układa plan pracy pomp na następne 24 h, symulując kolejne kandydujące plany na modelu sieci;
3. wykonuje tylko pierwszą godzinę planu;
4. godzinę później planuje od nowa, już od rzeczywistego stanu.

Dzięki ponownemu planowaniu MPC poprawia błędy prognozy na bieżąco. To realistyczny sterownik
optymalizacyjny: działa online i nie wymaga wiedzy o przyszłości, jeśli dostaje zaszumioną prognozę.

## Model do planowania

MPC symuluje plany na `PlanningModel` z [`common.py`](../../src/pump_scheduling/baselines/common.py).
To kopia środowiska (`env.clone`) z tą samą siecią EPANET i taryfą, ale bez losowania popytu.
Przed każdą symulacją model startuje od bieżącego stanu przez `reset(options=...)`:

- `demand_scenario`: mnożniki popytu, rzeczywiste albo z prognozy;
- `tank_levels`, `start_time_s`, `pump_on`, `pump_speed`: stan w chwili decyzji;
- `final_level_target`: poziomy z początku doby, z którymi porównujemy koniec horyzontu.

Przy prognozie `perfect` model odtwarza rzeczywistą dobę praktycznie dokładnie
(różnice rzędu 1e-4 kWh i 1e-5 poziomu, sprawdzone na Net3).

## Co optymalizuje

Plan to tablica (24 kroki × liczba pomp). Każdy element to indeks poziomu akcji:
`{0, 1}` dla `action_type=onoff` albo indeks w `speed_levels` dla `action_type=speed`.

Ocena planu = suma nagrody środowiska po 24 krokach na modelu. To ta sama nagroda, którą dostaje
RL: koszt energii plus ważone kary za ciśnienie, zbiorniki, przełączenia i poziom końcowy.

Dodatkowo, jeśli koniec doby (północ) wypada wewnątrz horyzontu, MPC karze spadek poziomów
zbiorników o północy z wagą `final_level` środowiska. Bez tego MPC w środku dnia widzi tanią taryfę
po północy (22–6) i odkłada napełnianie zbiorników na następną dobę. Ewaluacja sprawdza poziomy
o północy, więc taka doba kończyłaby się z pustymi zbiornikami.

## Jak szuka planu

Przeszukiwanie lokalne (coordinate descent):

1. Kandydaci startowi: wszystkie pompy wyłączone, wszystkie włączone oraz plan z poprzedniej
   godziny przesunięty o jeden krok. MPC bierze najlepszego.
2. Po kolei dla każdej pary (krok, pompa) próbuje każdego innego poziomu akcji. Zmianę zostawia,
   jeśli ocena planu rośnie.
3. Powtarza przejścia, aż żadna zmiana nie pomaga albo minie `max_passes` przejść.

Jedno przejście na Net3 (2 pompy, on/off) to 48 symulacji doby. Pojedyncza symulacja trwa kilka ms,
więc decyzja zajmuje około 0,3–0,4 s.
Przesunięty plan z poprzedniej godziny jest zwykle już blisko optimum, więc kolejne decyzje są tańsze.

## Prognoza popytu

- `forecast: perfect`: MPC zna rzeczywisty scenariusz popytu doby, czyli mnożnik całej sieci
  i mnożniki węzłów. Pokazuje, ile daje sama optymalizacja przy idealnej prognozie.
- `forecast: noisy`: w każdej decyzji MPC losuje prognozę `mnożnik × (1 + N(0, σ))`, osobno dla
  całej sieci i dla każdego węzła, z `σ = forecast_noise_std`. Kształt dobowego wzorca popytu
  z pliku `.inp` zna dokładnie.

Do ustalenia: protokół wymaga tej samej informacji o popycie dla wszystkich metod. Agent RL widzi
zaszumioną prognozę tylko na bieżący krok (w obserwacji), a MPC potrzebuje prognozy na cały horyzont.
Wariant `noisy` jest bliższy agentowi RL, ale nie jest z nim identyczny.

## Parametry

| parametr | domyślnie | znaczenie |
|----------|-----------|-----------|
| `horizon_h` | 24 | długość horyzontu planowania |
| `forecast` | `perfect` | `perfect` albo `noisy` |
| `forecast_noise_std` | 0.1 | σ szumu prognozy dla `noisy` (jak szum prognozy w obserwacji RL) |
| `max_passes` | 3 | maks. liczba przejść przeszukiwania lokalnego na decyzję |
| `speed_levels` | `null` | poziomy prędkości dla `action_type=speed`, np. `[0, 0.7, 0.85, 1.0]` |
| `seed` | 0 | seed szumu prognozy |

Przykład: `uv run scripts/evaluate.py baseline=mpc baseline.forecast=noisy days=10`.

## Ograniczenia

- Przeszukiwanie lokalne znajduje optimum lokalne, bez gwarancji globalnego.
- Czas decyzji rośnie z liczbą pomp i poziomów akcji: jedno przejście to
  24 × liczba pomp × (liczba poziomów − 1) symulacji doby.
- Model to ta sama sieć co w ewaluacji. Jedynym źródłem błędu modelu jest prognoza popytu.
  W prawdziwym wodociągu model sieci też byłby niedokładny.
