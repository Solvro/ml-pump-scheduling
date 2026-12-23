# Baseline'y

Baseline'y to metody odniesienia dla podejść RL. Mierzymy je tym samym protokołem i na tych samych
dobach testowych co polityki RL. Kod jest w [`src/pump_scheduling/baselines/`](../../src/pump_scheduling/baselines/),
configi w [`configs/baseline/`](../../configs/baseline/).

| metoda | opis | wiedza o popycie | kiedy liczy | czas na Net3 | rola |
|--------|------|------------------|-------------|--------------|------|
| reguły poziomowe | [level_rules.md](level_rules.md) | żadna, tylko bieżące poziomy zbiorników | w każdym kroku | ~0,005 ms / decyzję | dolna granica: sterowanie jak w typowym wodociągu |
| MPC 24 h | [mpc.md](mpc.md) | prognoza doby ze środowiska (jak RL) albo rzeczywisty popyt | w każdym kroku, z planem na 24 h | ~0,3–0,4 s / decyzję | realistyczny sterownik optymalizacyjny |
| GA / NSGA-II offline | [ga_nsga2.md](ga_nsga2.md) | pełna wiedza o całej dobie | raz przed dobą | ~10 s / dobę | przybliżenie najlepszego wyniku, zanim powstanie MILP |

Wyrocznia MILP z issue #2 nie jest jeszcze zaimplementowana.

## Wspólny interfejs

Każdy baseline ma trzy metody:

- `reset(env)`: wołana na początku doby, zaraz po `env.reset`. Metody offline planują tu całą dobę.
- `act(env, obs)`: zwraca akcję na bieżący krok, w tym samym formacie co akcja agenta RL
  (jedna wartość na pompę w kolejności `env.pump_ids`). `obs` to obserwacja RL; baseline'y jej nie używają.
- `close()`: zwalnia model do planowania.

Baseline'y czytają prawdziwy stan bezpośrednio ze środowiska (`env.tank_levels`, `env.time_s`,
`env.pump_on`, `env.demand_scenario` ...), a nie z obserwacji dla RL.

MPC i GA symulują plany na `PlanningModel` ([`common.py`](../../src/pump_scheduling/baselines/common.py)).
To kopia środowiska (`env.clone`), którą można zresetować do dowolnego stanu przez `reset(options=...)`.
Opcje opisuje docstring `PumpSchedulingEnv.reset`.

## Uruchamianie

```bash
uv run scripts/evaluate.py baseline=rules
uv run scripts/evaluate.py baseline=mpc baseline.forecast=forecast workers=8
uv run scripts/evaluate.py network=net1 baseline=ga workers=8
uv run scripts/evaluate.py baseline=rules days_limit=3 only=[normal,fire]   # szybki test
uv run scripts/evaluate.py -m baseline=rules,mpc,ga,nsga2                    # kilka naraz
```

- Skrypt ocenia jedną metodę na dobach scenariuszy benchmarku (zwykłe, wysoki i niski popyt, niskie
  zbiorniki, awaria pompy, pożar, wyciek; 90 dób na sieć) tymi samymi metrykami, bez porównań
  z innymi metodami. Każda metoda dostaje te same doby. Porównania liczy
  [benchmark](../benchmark/README.md).
- Wypisuje podsumowanie na scenariusz i łącznie (odsetek dób bez naruszeń z 95% przedziałem ufności,
  naruszenia, koszt skorygowany, przełączenia, czas decyzji). Wyniki trafiają do
  `outputs/<data>/<godzina>/results.csv` (doby) i `summary.csv`, a przy `-m` do `multirun/...`.
- `days_limit` skraca każdy scenariusz, `only` wybiera scenariusze, `split=validation` bierze doby
  walidacyjne (do strojenia), `workers` liczy doby w kilku procesach (MPC i GA są wtedy szybsze, ale
  czas decyzji mniej dokładny). Ustawienia: [`configs/evaluate.yaml`](../../configs/evaluate.yaml).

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

## Wyniki

Pełne porównanie wszystkich metod (dwie sieci, siedem scenariuszy, w tym doby ekstremalne i awarie,
przedziały ufności, porównania parami) daje benchmark: opis w [../benchmark/README.md](../benchmark/README.md),
wyniki w [../benchmark/results.md](../benchmark/results.md).

Wycinek: Net3, scenariusz `normal` (30 dób, seedy 1000–1029), średnie na dobę. Taryfa i wagi kar
są tymczasowe, więc liczby służą do porównania metod między sobą. Koszt skorygowany = koszt energii
+ wycena wody brakującej w zbiornikach na koniec doby (definicja w opisie benchmarku).

| metoda | doby bez naruszeń | narusz. ciśn. [węzło-h] | narusz. zbiorn. [zbiornik-h] | spadek poziomu (najgorszy zbiornik) | koszt energii | koszt skoryg. | przełączenia | nagroda |
|--------|-------------------|-------------------------|------------------------------|-------------------------------------|---------------|---------------|--------------|---------|
| reguły poziomowe | 0% | 0,97 | 4,30 | 21,5% | 4649 | 4804 | 1,6 | −15,40 |
| MPC, prognoza doby | 20% | 0,30 | 0,13 | 9,3% | 4499 | 4536 | 13,0 | −12,86 |
| MPC, idealny popyt | 33% | 0,27 | 0,03 | 5,5% | 4582 | 4591 | 10,3 | −12,77 |
| GA offline | 0% | 0,03 | 0,10 | 20,5% | 3983 | 4129 | 6,7 | −11,96 |
| NSGA-II offline | 80% | 0,03 | 0,00 | 1,6% | 4773 | 4775 | 12,7 | −13,20 |

Wnioski:

- Reguły nie spełniają ograniczeń na żadnej dobie: zbiorniki dochodzą do pustego lub pełnego
  (4,3 zbiornik-h na dobę), a najgorszy zbiornik kończy dobę o 21% zakresu niżej, niż zaczął.
- MPC z prognozą doby ma podobny koszt jak MPC z idealnym popytem, bo co godzinę planuje od
  rzeczywistego stanu. Błąd prognozy (rzędu 10%) widać w bezpieczeństwie: ograniczenia spełnia
  na 20% dób zamiast 33% i kończy dobę niżej. Przełącza też pompy częściej (13 wobec 10 razy
  na dobę), bo plan zmienia się z każdą decyzją.
- GA ma najniższy koszt i najlepszą nagrodę, ale nie spełnia ograniczeń na żadnej dobie: kończy dobę
  ze zbiornikiem o ok. 20% zakresu niżej. Przy obecnych wagach kara za poziom końcowy
  (`final_level: 10`) jest mniejsza niż oszczędność energii. Dotyczy to wszystkich metod
  optymalizujących nagrodę, także agentów RL. Na dobach z wysokim popytem żadna metoda nie wraca
  do poziomu startowego, choć przy wszystkich pompach włączonych jest to możliwe.
- NSGA-II traktuje naruszenia jako ograniczenie twarde, więc spełnia ograniczenia najczęściej (80% dób)
  i płaci najwięcej. Dlatego wyrocznią benchmarku jest najlepszy harmonogram *bez naruszeń* z GA
  i NSGA-II, a nie po prostu najtańszy.
