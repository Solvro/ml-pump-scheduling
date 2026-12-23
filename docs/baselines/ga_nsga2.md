# GA i NSGA-II offline

Kod: [`src/pump_scheduling/baselines/offline_ga.py`](../../src/pump_scheduling/baselines/offline_ga.py),
configi: [`configs/baseline/ga.yaml`](../../configs/baseline/ga.yaml),
[`configs/baseline/nsga2.yaml`](../../configs/baseline/nsga2.yaml).

## Czym jest

Optymalizacja całej doby z góry, przy pełnej wiedzy o jej popycie (*hindsight*):

1. przed dobą algorytm ewolucyjny szuka harmonogramu pomp na 24 h, symulując całe doby na modelu;
2. w trakcie doby sterownik tylko odtwarza ten harmonogram, bez reagowania na stan sieci.

Model to ta sama sieć EPANET co w ewaluacji i ten sam scenariusz popytu, a symulacja jest
deterministyczna. Wykonany harmonogram daje więc dokładnie wynik z planowania.

To nie jest sterownik do wdrożenia, bo wymaga znajomości przyszłości. Służy jako przybliżenie
najlepszego osiągalnego wyniku, dopóki nie mamy wyroczni MILP. Oba algorytmy pochodzą z biblioteki
[pymoo](https://pymoo.org/).

## Kodowanie harmonogramu

Osobnik to wektor 24 × liczba pomp liczb całkowitych. Każda liczba to indeks poziomu akcji
w danej godzinie: `{0, 1}` dla on/off albo indeks w `speed_levels` dla sterowania prędkością.

Krzyżowanie SBX i mutacja wielomianowa działają na liczbach rzeczywistych, a `RoundingRepair`
zaokrągla wynik do liczb całkowitych. To standardowy przepis pymoo na zmienne całkowite.
Duplikaty są usuwane z populacji.

Populacja startowa jest losowa, z jednym wyjątkiem: jeden osobnik to harmonogram, który dałyby
[reguły poziomowe](level_rules.md) na tej samej dobie. GA nie traci najlepszego osobnika,
więc wynik GA nigdy nie jest gorszy od reguł.

## GA: jedno kryterium

`algorithm: ga` minimalizuje minus sumę nagrody środowiska po dobie. To ta sama funkcja celu co dla
RL i MPC: koszt energii plus ważone kary. Wynik zależy więc od wag kar w
[`configs/env/default.yaml`](../../configs/env/default.yaml).
Przy obecnych wagach GA kończy dobę ze zbiornikami średnio o około 11% zakresu niżej niż na starcie,
bo kara za poziom końcowy jest mniejsza niż oszczędność energii (wyniki w [README](README.md#wyniki)).

## NSGA-II: dwa kryteria i ograniczenie

`algorithm: nsga2` nie używa wag kar. Zamiast tego:

- kryteria (minimalizowane): koszt energii i liczba przełączeń pomp w dobie;
- ograniczenie twarde: suma naruszeń (deficyt i nadmiar ciśnienia, zbiornik pusty lub pełny,
  spadek poziomu na koniec doby) musi wynosić 0.

NSGA-II zwraca front Pareto: harmonogramy, w których tańsza energia wymaga więcej przełączeń.
Sterownik potrzebuje jednego harmonogramu, więc z harmonogramów bez naruszeń w końcowej populacji
wybieramy ten z najlepszą nagrodą środowiska (wspólna miara dla wszystkich metod).
Jeśli żaden nie jest dopuszczalny, bierzemy harmonogram z najmniejszymi naruszeniami.

Wcześniejsza wersja z kryteriami (koszt, naruszenia) wybierała harmonogramy z około 20 przełączeniami
na dobę. Obecne sformułowanie na 29 z 30 dób testowych Net3 daje 0 naruszeń przy około 13 przełączeniach.

## Parametry

| parametr | domyślnie | znaczenie |
|----------|-----------|-----------|
| `algorithm` | `ga` / `nsga2` | wariant |
| `pop_size` | 50 | liczebność populacji |
| `n_gen` | 60 | liczba pokoleń |
| `speed_levels` | `null` | poziomy prędkości dla `action_type=speed` |
| `pump_tank` | z configu sieci | mapa pompa → zbiornik dla harmonogramu z reguł w populacji startowej |
| `seed` | 0 | seed populacji startowej i operatorów |

Budżet to około `pop_size × n_gen` = 3000 symulacji doby, czyli około 10 s planowania na dobę na Net3.

Przykład: `uv run scripts/evaluate.py baseline=nsga2 baseline.n_gen=100 days_limit=1 workers=7`.

## Ograniczenia

- Brak gwarancji optimum: to heurystyka z ograniczonym budżetem. Różnica do MILP pokaże, jak daleko
  jest od optimum.
- Przestrzeń rośnie wykładniczo: (liczba poziomów)^(24 × liczba pomp). Przy wielu pompach albo
  sterowaniu prędkością potrzeba większego budżetu.
- Harmonogram jest wykonywany w pętli otwartej. Gdyby popyt różnił się od założonego, sterownik
  by tego nie zauważył. Tutaj tak się nie dzieje, bo GA zna rzeczywisty popyt.
