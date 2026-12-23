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
optymalizacyjny: działa online i nie wymaga wiedzy o przyszłości, jeśli dostaje prognozę zamiast
rzeczywistego popytu (`forecast: forecast`).

## Model do planowania

MPC symuluje plany na `PlanningModel` z [`common.py`](../../src/pump_scheduling/baselines/common.py).
To kopia środowiska (`env.clone`) z tą samą siecią EPANET i taryfą, ale bez losowania popytu.
Przed każdą symulacją model startuje od bieżącego stanu przez `reset(options=...)`:

- `demand_scenario`: mnożniki popytu, rzeczywiste albo z prognozy;
- `tank_levels`, `start_time_s`, `pump_on`, `pump_speed`: stan w chwili decyzji;
- `final_level_target`: poziomy z początku doby, z którymi porównujemy koniec horyzontu;
- `events`: zdarzenia, które właśnie trwają (awaria pompy, pożar, wyciek).

Zdarzenia MPC poznaje dopiero wtedy, gdy wystąpią, i nie wie, kiedy się skończą. Trwające
zdarzenie przyjmuje więc do końca horyzontu, a gdy minie, przestaje je uwzględniać
(`current_state(env, events="known")`). Przyszłych zdarzeń nie zna.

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

### Cel jak w RL (`objective: violations`)

Opcja do uczciwego porównania z polityką GNN + PPO: MPC ocenia plan tym samym celem, na którym uczy
się PPO ([`docs/models/gnn_ppo.md`](../models/gnn_ppo.md#sygnał-uczenia)):

```
ocena = −( koszt energii + 0,05 × przełączenia / liczba pomp + λ × (count_weight × n + 10 × c) )
```

`n` to liczba naruszeń (krok z ciśnieniem poza zakresem, krok z pustym lub pełnym zbiornikiem,
poziom poniżej celu + 2% o północy i na końcu horyzontu), a `c` to ich ciągła miara. Obie liczy
ta sama funkcja co w treningu RL (`step_violations`, `final_level_violation` w `common.py`).
Domyślnie λ = 5, czyli mniej więcej tyle, ile osiąga regulator PID na końcu treningu PPO.

Wynik: MPC z tym celem nie staje się bezpieczniejsze. Na 8 zwykłych dobach walidacyjnych żaden
wariant (λ = 2, 5, 10 i 20, z licznikiem naruszeń i bez niego, 3 albo 8 przejść przeszukiwania)
nie przeszedł doby bez naruszeń, a spadek poziomu na koniec doby wzrósł z ok. 15% do ok. 20%
zakresu. Przyczyna leży w optymalizatorze. Przy wysokich zbiornikach dwie pompy naraz
podnoszą ciśnienie powyżej 80 m, więc napełnienie zbiorników bez naruszeń wymaga planu, w którym
pompa 335 włącza się i wyłącza co godzinę. Przeszukiwanie lokalne, które zmienia jedną decyzję
naraz, takiego planu nie znajduje i odpuszcza poziom końcowy. Polityka PPO uczy się go, bo
stochastyczna polityka wygładza schodkową liczbę naruszeń. Wyniki na dobach testowych są
w [benchmarku](../benchmark/results.md) (wiersz „MPC 24 h, prognoza, cel jak RL”).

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
- `forecast: forecast`: MPC dostaje prognozę doby ze środowiska (`env.demand_forecast`). Środowisko
  losuje ją raz na dobę przy `reset`: `mnożnik × (1 + N(0, σ))` osobno dla całej sieci i każdego
  węzła, z `σ = demand.forecast_noise_std`. Kształt dobowego wzorca popytu z pliku `.inp` jest znany
  dokładnie.

Z tej samej prognozy doby powstaje cecha `demand_forecast` w obserwacji polityk RL, więc MPC
z `forecast: forecast` i RL mają tę samą informację o popycie (protokół projektu). RL widzi ją tylko
na bieżący krok, MPC na cały horyzont. Dlatego benchmark porównuje RL parami właśnie z tym wariantem
([../benchmark/README.md](../benchmark/README.md)).

## Parametry

| parametr | domyślnie | znaczenie |
|----------|-----------|-----------|
| `horizon_h` | 24 | długość horyzontu planowania |
| `forecast` | `perfect` | `perfect` (rzeczywisty popyt) albo `forecast` (prognoza doby ze środowiska) |
| `max_passes` | 3 | maks. liczba przejść przeszukiwania lokalnego na decyzję |
| `speed_levels` | `null` | poziomy prędkości dla `action_type=speed`, np. `[0, 0.7, 0.85, 1.0]` |
| `objective` | `env` | `env` (nagroda środowiska) albo `violations` (cel jak w RL) |
| `violation_weight` | 5 | `violations`: λ, koszt jednego naruszenia |
| `count_weight` | 1 | `violations`: waga liczby naruszeń; 0 = tylko ciągła miara |
| `shaping` | 10 | `violations`: waga ciągłej miary naruszeń |
| `final_margin` | 0,02 | `violations`: zapas poziomu końcowego nad celem |
| `switch_weight` | 0,05 | `violations`: kara za przełączenie na pompę |

Błąd prognozy ustawia się w środowisku: `env.demand.forecast_noise_std` (domyślnie 0,1).

Przykład: `uv run scripts/evaluate.py baseline=mpc baseline.forecast=forecast days_limit=2 workers=7`.

## Ograniczenia

- Przeszukiwanie lokalne znajduje optimum lokalne, bez gwarancji globalnego.
- Czas decyzji rośnie z liczbą pomp i poziomów akcji: jedno przejście to
  24 × liczba pomp × (liczba poziomów − 1) symulacji doby.
- Model to ta sama sieć co w ewaluacji. Jedynymi źródłami błędu modelu są prognoza popytu
  i nieznany przebieg zdarzeń.
  W prawdziwym wodociągu model sieci też byłby niedokładny.
