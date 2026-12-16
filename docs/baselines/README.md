# Baseline'y

Baseline'y to metody odniesienia dla podejść RL. Mierzymy je tym samym protokołem i na tych samych
dobach testowych co polityki RL. Kod jest w [`src/pump_scheduling/baselines/`](../../src/pump_scheduling/baselines/),
configi w [`configs/baseline/`](../../configs/baseline/).

| metoda | opis | wiedza o popycie | kiedy liczy | czas na Net3 | rola |
|--------|------|------------------|-------------|--------------|------|
| reguły poziomowe | [level_rules.md](level_rules.md) | żadna, tylko bieżące poziomy zbiorników | w każdym kroku | ~0,005 ms / decyzję | dolna granica: sterowanie jak w typowym wodociągu |
| MPC 24 h | [mpc.md](mpc.md) | prognoza na 24 h: idealna albo z szumem | w każdym kroku, z planem na 24 h | ~0,3–0,4 s / decyzję | realistyczny sterownik optymalizacyjny |
| GA / NSGA-II offline | [ga_nsga2.md](ga_nsga2.md) | pełna wiedza o całej dobie | raz przed dobą | ~10 s / dobę | przybliżenie najlepszego wyniku, zanim powstanie MILP |

Wyrocznia MILP z issue #2 nie jest jeszcze zaimplementowana.

## Wspólny interfejs

Każdy baseline ma trzy metody:

- `reset(env)`: wołana na początku doby, zaraz po `env.reset`. Metody offline planują tu całą dobę.
- `act(env)`: zwraca akcję na bieżący krok, w tym samym formacie co akcja agenta RL
  (jedna wartość na pompę w kolejności `env.pump_ids`).
- `close()`: zwalnia model do planowania.

Baseline'y czytają prawdziwy stan bezpośrednio ze środowiska (`env.tank_levels`, `env.time_s`,
`env.pump_on`, `env.demand_scenario` ...), a nie z obserwacji dla RL.

MPC i GA symulują plany na `PlanningModel` ([`common.py`](../../src/pump_scheduling/baselines/common.py)).
To kopia środowiska (`env.clone`), którą można zresetować do dowolnego stanu przez `reset(options=...)`.
Opcje opisuje docstring `PumpSchedulingEnv.reset`.

## Uruchamianie

```bash
uv run scripts/evaluate.py baseline=rules days=30
uv run scripts/evaluate.py baseline=mpc baseline.forecast=noisy days=10
uv run scripts/evaluate.py network=net1 baseline=ga
uv run scripts/evaluate.py -m baseline=rules,mpc,ga,nsga2 days=30   # kilka naraz
```

- Doby testowe to seedy `seed .. seed+days-1` (domyślnie od 1000). Każda metoda dostaje te same doby:
  ten sam scenariusz popytu i te same poziomy startowe.
- Skrypt wypisuje metryki każdej doby oraz średnią ± odchylenie standardowe.
  Wyniki trafiają do `outputs/<data>/<godzina>/results.csv`, a przy `-m` do `multirun/...`.
- Domyślna sieć to Net3, a domyślne `days: 30` to minimum z protokołu
  ([`configs/evaluate.yaml`](../../configs/evaluate.yaml)).

## Metryki (kolumny `results.csv`)

| kolumna | znaczenie |
|---------|-----------|
| `reward` | suma nagrody środowiska po dobie (ta sama co dla RL) |
| `energy_kwh` | energia pomp w dobie |
| `energy_cost` | koszt energii według taryfy (jednostki względne) |
| `pressure_violations` | węzło-kroki z ciśnieniem poza [`pressure_min_m`, `pressure_max_m`] |
| `tank_violations` | zbiornik-kroki z pustym lub pełnym zbiornikiem (poniżej 1% lub powyżej 99% zakresu) |
| `final_level_deficit` | średni spadek poziomów zbiorników na koniec doby względem startu (ułamek zakresu) |
| `switches` | liczba przełączeń pomp w dobie |
| `unmet_demand_frac` | średni ułamek niedostarczonej wody (PDD) |
| `epanet_warning_steps` | kroki z ostrzeżeniem EPANET (kod 1 = solver nie zbiegł) |
| `decision_ms` | średni czas `act` w ms |
| `plan_s` | czas `reset` baseline'u w s (planowanie przed dobą) |

Koszt energii porównujemy zawsze razem z `final_level_deficit`. Metoda, która kończy dobę
z pustszymi zbiornikami, zużyła wodę zgromadzoną wcześniej, więc jej koszt wygląda na niższy.

## Wyniki przykładowe

Net3, domyślny [`configs/env/default.yaml`](../../configs/env/default.yaml), 10 dób (seedy 1000–1009),
średnia ± odchylenie standardowe. Taryfa i wagi kar to wartości tymczasowe, dobrane bez danych.
Liczby służą do porównania metod między sobą, a nie jako wynik w jednostkach rzeczywistych.

| metoda | nagroda | energia [kWh] | koszt | narusz. ciśn. | narusz. zbiorn. | spadek poziomów | przełączenia | czas |
|--------|---------|---------------|-------|---------------|-----------------|-----------------|--------------|------|
| reguły poziomowe | −15,63 ± 2,55 | 5691 ± 591 | 4501 ± 590 | 1,0 | 5,3 | 0,172 | 1,7 | 0,005 ms / decyzję |
| MPC, prognoza idealna | −12,59 ± 1,10 | 5803 ± 443 | 4541 ± 386 | 0,2 | 0,0 | 0,013 | 10,2 | 275 ms / decyzję |
| MPC, prognoza z szumem | −12,99 ± 1,39 | 5538 ± 531 | 4364 ± 524 | 0,7 | 0,1 | 0,077 | 17,9 | 384 ms / decyzję |
| GA offline | −11,79 ± 1,34 | 5253 ± 569 | 3915 ± 527 | 0,1 | 0,1 | 0,107 | 6,4 | 8,7 s / dobę |
| NSGA-II offline | −12,92 ± 1,68 | 5955 ± 591 | 4685 ± 609 | 0,1 | 0,0 | 0,001 | 12,6 | 8,9 s / dobę |

Wnioski:

- Reguły mają najgorszą nagrodę, często opróżniają lub przepełniają zbiorniki i kończą dobę średnio
  o 17% zakresu niżej, niż zaczęły. Koszt energii mają podobny do MPC, ale częściowo dlatego,
  że zużywają wodę ze zbiorników.
- MPC z idealną prognozą prawie nie narusza ograniczeń i utrzymuje poziomy na koniec doby.
- MPC z zaszumioną prognozą ma niższy koszt niż z idealną, ale kończy dobę z niższymi zbiornikami,
  częściej narusza ograniczenia i przełącza pompy prawie dwa razy częściej, bo prognoza zmienia się
  przy każdej decyzji.
- GA ma najlepszą nagrodę i najniższy koszt, ale kończy dobę o około 11% zakresu niżej. Przy obecnych
  wagach kara za poziom końcowy (`final_level: 10`) jest mniejsza niż oszczędność energii.
  Wagi nagrody trzeba więc jeszcze dobrać; dotyczy to też agentów RL, które uczą się tej samej nagrody.
- NSGA-II traktuje naruszenia jako ograniczenie twarde, więc utrzymuje poziomy i płaci więcej niż GA.
  Na 1 z 10 dób (seed 1006) nie znalazł harmonogramu bez naruszeń i wybrał najmniej naruszający.
