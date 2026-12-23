# Polityka GNN + PPO na jednej sieci

Kod:
- model: [`src/pump_scheduling/models/gnn.py`](../../src/pump_scheduling/models/gnn.py);
- trening: [`src/pump_scheduling/rl/ppo.py`](../../src/pump_scheduling/rl/ppo.py),
  [`scripts/train.py`](../../scripts/train.py);
- configi: [`configs/model/gnn.yaml`](../../configs/model/gnn.yaml),
  [`configs/algo/ppo.yaml`](../../configs/algo/ppo.yaml), [`configs/train.yaml`](../../configs/train.yaml),
  [`configs/scenarios/benchmark.yaml`](../../configs/scenarios/benchmark.yaml),
  [`configs/experiment/`](../../configs/experiment/) (gotowe zestawy rozszerzeń).

Tło i uzasadnienie decyzji: [przegląd literatury](../research/gnn_rl.md).

## Co robi

Polityka dostaje obserwację środowiska jako graf sieci wodociągowej i co godzinę decyduje,
które pompy mają pracować (akcja on/off). Trenujemy ją metodą PPO na jednej sieci, domyślnie Net3.

Architektura nie zależy od rozmiaru sieci ani liczby pomp. Ten sam model można później trenować
na wielu sieciach naraz i testować na nowych (issue #4).

## Dlaczego Net3

Spośród sieci z biblioteki WNTR:

| sieć | węzły | pompy | zbiorniki | uwagi |
|------|-------|-------|-----------|-------|
| Net1 | 11 | 1 | 1 | za mała, żeby GNN miał co robić |
| Net2 | 36 | 0 | 1 | brak pomp |
| **Net3** | **97** | **2** | **3** | 2 źródła, pompy daleko od zbiorników (6–25 krawędzi) |
| ky4 | 964 | 2 | 4 | ok. 10× większa od Net3 przy tej samej liczbie pomp |
| ky10 | 935 | 13 | 13 | dobra na kolejny krok: wiele pomp |
| Net6 | 3356 | 61 | 32 | za duża na pierwszy model |

Net3 jest jedyną małą siecią z kilkoma pompami i zbiornikami. Ma gotowy config z limitami ciśnień
(`configs/network/net3.yaml`) i wyniki baseline'ów, z którymi porównujemy model.

## Obserwacja jako graf

Środowisko zwraca `nodes` (97 × 10), `edges` (119 × 10), `edge_index` i `globals` (7).
Cechy opisują `NODE_FEATURES`, `EDGE_FEATURES` i `GLOBAL_FEATURES` w
[`pump_env.py`](../../src/pump_scheduling/env/pump_env.py). Są już znormalizowane względem sieci
(rzędu 1), więc model ich dodatkowo nie normalizuje.

| gdzie | cechy |
|---|---|
| węzeł | typ (węzeł, zbiornik, źródło), wysokość, ciśnienie, poziom i pojemność zbiornika, prognoza popytu na bieżący krok, **poziom docelowy zbiornika na koniec doby**, **dodatkowy pobór aktywnego pożaru lub wycieku** |
| krawędź | typ (rura, pompa, zawór), przepływ, status, długość, średnica, punkt nominalny pompy, **dostępność pompy** (0 w czasie awarii) |
| globalne | godzina (sin, cos), cena teraz i w następnym kroku, czas do końca doby, **prognozowany mnożnik popytu doby**, **prognozowany popyt do końca doby** |

Pogrubione cechy doszły przy strojeniu. Bez nich polityka nie wiedziała, do jakiego poziomu ma
napełnić zbiorniki, że pompa jest zepsuta (widziała tylko, że nie rusza), ani ile wody sieć
jeszcze pobierze. MPC z prognozą dostaje te same informacje wprost ze stanu środowiska, więc obie
metody mają tę samą klasę informacji ([benchmark](../benchmark/README.md#informacja-dostępna-dla-metod)).
Zmiana listy cech unieważnia stare checkpointy.

Ciśnienia i przepływy w obserwacji pochodzą z ostatniego obliczenia hydrauliki w zakończonym kroku
(początek jego ostatniego podkroku, przy akcji z tego kroku, zwykle godzinę przed chwilą obserwacji).
Poziomy zbiorników są już na koniec kroku. Stanu sieci przy nowej akcji nie da się policzyć, zanim
akcja zapadnie.

Prognozę popytu środowisko losuje raz przy `reset` (błąd mnożnika sieci i węzłów, σ = 0,1).
Z tej samej prognozy korzysta MPC z `forecast: forecast`.

`batch_graphs` skleja obserwacje z wielu środowisk w jeden graf rozłączny (jak w PyTorch Geometric,
ale bez tej zależności). Każde połączenie z pliku `.inp` daje dwie krawędzie skierowane:
- zgodną z kierunkiem z `.inp`;
- odwrotną: przepływ ze zmienionym znakiem i dodatkowa cecha `reverse = 1`.

Dzięki temu informacja płynie w obie strony, a model wie, w którą stronę pompa tłoczy.

## Architektura

```
obserwacja ──► enkodery wejścia (MLP) ──► 4 × blok Graph Network ──┬─► głowica pompy ──► p(włącz) dla każdej pompy
                                                                   │
osobny enkoder krytyka (ta sama budowa) ──────────────────────────────► głowica wartości ──► V(stan)
```

**Blok Graph Network** (Battaglia i in., 2018), z resztą i LayerNorm po każdej aktualizacji:

1. krawędzie: `e ← e + MLP(e, węzeł nadawcy, węzeł odbiorcy, globalny)`;
2. węzły: `h ← h + MLP(h, średnia z krawędzi wchodzących, globalny)`
   (opcja `aggregation: mean_max` dodaje maksimum);
3. wektor globalny: `g ← g + MLP(g, średnia i maksimum węzłów, średnia krawędzi)`.

Wektor globalny działa jak dodatkowy węzeł połączony ze wszystkimi. Na Net3 od pomp do zbiorników
jest 6–25 krawędzi, a średnica grafu to 30. Bez wektora globalnego pompa nie „widziałaby”
zbiorników przy 4 warstwach.

Pierwszą warstwę MLP krawędzi liczymy jako sumę rzutów: węzły i wektor globalny mnożymy przez
odpowiednie części macierzy wag, zanim rozešlemy je na krawędzie. Wynik jest taki sam jak przy
sklejeniu wektorów, ale nie powstaje tensor 4 × `hidden` na każdą krawędź: o 33% mniej pamięci GPU.

**Aktor**: dla każdej pompy ta sama sieć MLP dostaje `[krawędź pompy, węzeł ssawny, węzeł tłoczny,
wektor globalny]` i zwraca logit rozkładu Bernoulliego (pompa włączona lub nie). Pompy są niezależne
przy danym stanie. Prawdopodobieństwo akcji całej sieci to iloczyn po pompach. Pompa w awarii
(cecha `available` = 0) dostaje akcję 0 i nie wchodzi do log-prawdopodobieństwa ani entropii:
środowisko i tak ją wyłącza, więc jej losowanie dodawałoby tylko szum do gradientu w dobach z awarią.
Opublikowane checkpointy (`outputs/gnn_ppo_net3`) trenowano jeszcze bez tego maskowania; ich
działanie w ocenie się nie zmienia, bo środowisko wyłączało taką pompę niezależnie od akcji.

**Krytyk**: osobny enkoder tej samej budowy (`share_encoder: false`), a na nim MLP na
`[wektor globalny, średnia węzłów, maksimum węzłów]`.

Domyślnie `hidden = 64` i `layers = 4`, czyli ok. 520 tys. parametrów (oba enkodery).

## Trening

### Doby treningowe

Każde środowisko po zakończeniu doby losuje nową z tych samych typów co doby testowe benchmarku
(`configs/scenarios/benchmark.yaml`): zwykłe, z wysokim i niskim popytem, z niskimi zbiornikami,
z awarią pompy, pożarem i wyciekiem (udziały w `algo.train_mix`, zwykłe doby 3/9). W 30% dób, które
same nie ustawiają poziomów startowych, zbiorniki startują z losowym wypełnieniem 10–90%, więc
polityka musi czytać poziom docelowy z obserwacji. Seedy dób treningowych są losowane od 1 000 000,
walidacyjnych to seedy testowe + 50 000, a testowe zaczynają się od 1000: zbiory się nie pokrywają.

### Sygnał uczenia

Nagroda środowiska (koszt energii + kary ważone `reward_weights`) jest dobra dla MPC i GA, ale
polityka uczona na niej kończy dobę z niższymi zbiornikami: kara za poziom końcowy jest mniejsza
niż zaoszczędzona energia (5% dób bez naruszeń w poprzedniej wersji). Dlatego PPO uczy się na
własnym sygnale (`Objective`, `algo.objective`):

```
r = −( koszt energii / energy_ref + 0,05 × przełączenia / liczba pomp + λ × (n + 10 × c) )
```

- `n`: liczba naruszeń w kroku, każde liczone jako 1: ciśnienie poza zakresem w którymkolwiek
  węźle, pusty lub pełny zbiornik, a na końcu doby zbiornik poniżej poziomu docelowego
  + `final_margin` (2% zakresu). Margines daje zapas na błąd prognozy popytu.
- `c`: ciągła miara tych samych naruszeń (jak `info["cost"]`, plus największy brak poziomu
  końcowego). Pokazuje kierunek poprawy, gdy `n` się nie zmienia.
- `λ` dobiera regulator PID (PPO-Lagrangian w wersji Stooke i in., 2020): po każdej iteracji
  λ rośnie, gdy średnia liczba naruszeń na dobę w treningu przekracza `budget` = 0,5, i maleje
  w przeciwnym razie. λ startuje od 1 i w trakcie treningu dochodzi do ok. 4–5.

`objective.type: env` przywraca nagrodę środowiska, a `penalty` daje stałe λ.

### PPO

Pętla w stylu CleanRL:

1. 64 środowiska zbierają po 24 kroki: 1536 kroków na iterację.
2. Sygnał uczenia jest dzielony przez bieżące odchylenie zwrotu (jak `VecNormalize` w SB3).
3. Przewagi liczymy przez GAE z `gamma = 1` i `lambda = 0,95`. Doba jest skończonym epizodem,
   a celem jest pełny koszt doby. Czas do końca doby jest w obserwacji (`time_left`).
4. Aktualizacja: 4 epoki × 4 minibatche po 384 grafy, obcięty stosunek prawdopodobieństw
   (`clip = 0,2`), premia za entropię 0,01, liniowy spadek `lr` od 3e-4 do 0, 500 tys. kroków.
5. Co 5 iteracji walidacja deterministycznej polityki (pompa włączona, gdy p > 0,5) na 90 dobach
   walidacyjnych w proporcjach benchmarku (30 zwykłych, po 10 z każdego innego scenariusza),
   liczona wsadowo. Metryki zbiera ten sam `DayRecorder` co benchmark.
6. `best.pt` to checkpoint z najwyższym wynikiem
   `odsetek dób bez naruszeń − 2 × koszt skorygowany / (energy_ref × 24)`. Odpowiada to
   hierarchii benchmarku: 1 p.p. dób bez naruszeń waży tyle co ok. 1% kosztu.

### Szybkość

Na RTX 4070 Ti pojedynczy trening idzie ok. 550–600 kroków/s (500 tys. kroków ≈ 15 min).
Czas dzieli się mniej więcej po równo między krok środowiska w Pythonie (ok. 0,5 ms na krok)
a aktualizację na GPU (ok. 50 ms na minibatch, ograniczone narzutem wywołań, nie obliczeniami).
Kilka przebiegów równolegle zwiększa łączną przepustowość, dopóki starcza pamięci GPU:
4 przebiegi po ok. 330 kroków/s, 5 po ok. 230 kroków/s (ok. 10 GB). Po przekroczeniu 12 GB
Windows przenosi pamięć GPU do RAM-u i wszystko zwalnia ok. 5×. Na CPU trening jest ok. 10× wolniejszy.

## Uruchamianie

```bash
uv run scripts/train.py                              # Net3, seed 0, 500 tys. kroków
uv run scripts/train.py seed=3 hydra.run.dir=outputs/gnn_ppo_net3/seed3
uv run scripts/train.py algo.objective.type=env      # nagroda środowiska zamiast celu z karami
uv run scripts/evaluate.py checkpoint=outputs/<data>/<godzina>/best.pt   # doby testowe benchmarku (split=validation do strojenia)
```

Pięć seedów z protokołu uruchamiamy jako pięć osobnych procesów (`-m seed=0,1,2,3,4` liczy je
po kolei).

Pliki w katalogu przebiegu:

| plik | zawartość |
|------|-----------|
| `progress.csv` | co iterację: metryki dób treningowych (w tym odsetek bez naruszeń), λ, straty PPO, `approx_kl`, `clipfrac`, `explained_var`, kroki/s |
| `eval.csv` | co `eval_every` iteracji: metryki na dobach walidacyjnych i wynik |
| `best.pt`, `last.pt` | najlepszy (wg wyniku walidacji) i ostatni model z configiem przebiegu |

## Rozszerzenia (opcjonalne)

Domyślny config odtwarza opisany wyżej model. Rozszerzenia włącza się osobno.
`experiment=pipeline_v2` (`configs/experiment/pipeline_v2.yaml`) włącza wszystkie cztery naraz;
w benchmarku to metoda `gnn_ppo_v2` (checkpointy w `outputs/gnn_ppo_v2_net3/seed*`).

Wyniki na Net3 (walidacja, 1 seed; [001](../experiments/001-pipeline-v2.md),
[002](../experiments/002-ablacja-poprawek.md)): profil prognozy, krytyk uprzywilejowany, krytyk
kosztu i kształtowanie potencjałem, osobno i razem, nie zmieniają wyniku ponad szum. Przy stałej
taryfie i stałym kształcie popytu profil nie niesie nowej informacji. Pełnej oceny (5 seedów,
500 tys. kroków, doby testowe) jeszcze nie liczyliśmy. Dwa inne warianty sprawdziliśmy i usunęliśmy:
minimalny czas pracy i postoju pomp 2 h (przełączenia ok. 15 → 9 na dobę, ale 48% dób bez naruszeń
wobec 56%) i rollout w chwili decyzji na modelu z prognozą (38% wobec 56%: planowanie na prognozie
wybiera akcje na granicy ograniczeń, jak MPC); szczegóły w [002](../experiments/002-ablacja-poprawek.md).

| rozszerzenie | gdzie | co robi |
|---|---|---|
| profil prognozy | `model.forecast_profile: true` | wektor globalny rośnie o 48 cech: prognoza popytu sieci (`demand_ahead_0..23`, względem średniego popytu) i cena (`price_ahead_0..23`, względem najwyższej) na 24 kroki naprzód, 0 po końcu doby. Ta sama informacja co prognoza doby i taryfa, tylko rozpisana w czasie |
| krytyk z informacją uprzywilejowaną | `model.privileged_critic: true` | krytyk dostaje w treningu `PRIVILEGED_FEATURES`: rzeczywisty mnożnik popytu, rzeczywisty popyt do końca doby i jego profil na 24 kroki, pompo-kroki awarii, wodę z pożarów i wycieków do końca doby. Aktor tego nie widzi, więc klasa informacji polityki się nie zmienia; poza treningiem krytyk dostaje zera |
| osobny krytyk naruszeń | `model.cost_critic: true` | druga głowa wartości dla kosztu naruszeń c; przewaga polityki = A_r − λ·A_c, każda część z własną normalizacją zwrotu; strata krytyka to suma po głowach. Bez tego jedna głowa uczy się sygnału r − λ·c, który zmienia się razem z λ |
| kształtowanie potencjałem | `algo.objective.potential_shaping` (waga) | do części energii dochodzi F = Φ(s') − Φ(s), Φ = waga × wartość wody w zbiornikach ponad poziom docelowy (koszt jej dopompowania po najtańszej taryfie), Φ = 0 na koniec doby. Przy gamma = 1 suma F w dobie jest stała (−Φ(s0)), więc optymalna polityka się nie zmienia |

Profil prognozy dopisano na końcu `GLOBAL_FEATURES`: model z mniejszym `global_dim` (stare
checkpointy) bierze tylko pierwsze 7 cech, więc dalej się wczytuje. Checkpointy zapisują λ z końca
treningu (`lam`).

Pełny trening (5 seedów; na RTX 4070 Ti ok. 36 min dla 5 przebiegów naraz, na CPU kilka godzin),
potem benchmark (osobno, po treningu):

```bash
uv run scripts/train.py -m experiment=pipeline_v2 seed=0,1,2,3,4 hydra.sweep.dir=outputs/gnn_ppo_v2_net3 'hydra.sweep.subdir=seed${seed}'
uv run scripts/benchmark.py name=v2
uv run scripts/benchmark.py name=v2 reference=gnn_ppo report_only=true
```

Pierwszy benchmark liczy wszystkie metody (w tym `gnn_ppo_v2`) i porównuje parami z `mpc_forecast`;
drugi przebudowuje raport z porównaniem parami względem obecnej polityki `gnn_ppo`.

## Strojenie

Strojenie odbyło się tylko na dobach walidacyjnych. Każdy wariant trenował 500 tys. kroków
z seedem 0, a jego `best.pt` oceniliśmy na 135 dobach walidacyjnych (45 zwykłych, po 15 z innych
scenariuszy). Te same doby policzyliśmy baseline'ami.

| wariant | doby bez naruszeń | zwykłe doby bez naruszeń | koszt skoryg. | wynik |
|---|---|---|---|---|
| NSGA-II offline (zna przyszłość) | 65,9% | 86,7% | 5100 | −0,483 |
| MPC 24 h, prognoza (ta sama informacja co RL) | 14,8% | 15,6% | 4778 | −0,922 |
| GA offline (zna przyszłość) | 0% | 0% | 4390 | −0,983 |
| reguły poziomowe | 3,0% | 0% | 5078 | −1,107 |
| nagroda środowiska (`type: env`)¹ | ok. 6% | 0% | ok. 4430 | ok. −0,93 |
| stała kara, λ = 1 | 57,8% | 80,0% | 5063 | −0,556 |
| Lagrange (PID), budżet 0,5 | 59,3% | 80,0% | 5131 | −0,557 |
| + margines poziomu końcowego 0 / 2 / 4 / 6% | 58,5 / 59,3 / 58,5 / 59,3% | 77,8–80,0% | 5101 / 5119 / 5200 / 5161 | −0,557 / −0,554 / −0,580 / −0,563 |
| + budżet 1,0 | 59,3% | 80,0% | 5150 | −0,561 |
| + `lr` 6e-4 | 59,3% | 80,0% | 5156 | −0,562 |
| + kształtowanie 3 zamiast 10 | 58,5% | 77,8% | 5076 | −0,552 |
| + `hidden` 128 | 58,5% | 77,8% | 5165 | −0,572 |
| + `aggregation: mean_max` | 58,5% | 77,8% | 5143 | −0,567 |

¹ przerwany po 80 tys. kroków, ocena na 45 dobach; wynik zgodny z poprzednią wersją modelu
w benchmarku (5% dób bez naruszeń).

Wnioski ze strojenia:

- **Najważniejszy jest sygnał uczenia.** Liczenie każdego naruszenia jako osobnej kary podnosi
  odsetek dób bez naruszeń z ok. 6% do ok. 58% przy koszcie wyższym o ok. 15%. To prawie poziom
  NSGA-II (66%, ten sam koszt), który zna całą dobę z góry, i 4× więcej niż MPC z tą samą prognozą.
- **Stała kara oscyluje, Lagrange nie.** Przy λ = 1 odsetek dób bez naruszeń na walidacji skakał
  między 13% a 56% (polityka na przemian oszczędzała i wracała do bezpieczeństwa). Z λ z regulatora
  PID po pierwszych 50 tys. kroków trzymał się w przedziale 47–58%, więc wybór `best.pt` jest mniej losowy.
- **Pozostałe ustawienia nie mają znaczenia ponad szum.** Większa sieć, 6 warstw, agregacja
  `mean_max`, `lr`, GAE λ = 0,9 z `clip` 0,25, spadek entropii od 0,03 do 0, waga kształtowania,
  budżet i margines dają wyniki różniące się o mniej niż 0,03 (ok. 1 doba na 135). Zostawiamy
  najtańszy model (`hidden` 64, 4 warstwy, średnia).
- **Wszystkie warianty zawodzą na tych samych dobach.** Na dobach `high_demand` nikt nie kończy
  doby bez naruszeń: zbiornik, który najbardziej opadł, da się dopompować tylko kosztem
  przelania innego. Na zwykłych dobach polityka myli się na zbiorniku 2. Wyłącza pompę 335
  w drogiej godzinie 21:00, licząc na nadrobienie w tańszych 22–23, ale wtedy zbiornik 2 już nie
  rośnie i doba kończy się 2–4% poniżej startu. NSGA-II na tych dobach przechodzi, płacąc
  o 150–420 więcej. Wymuszenie pomp na ostatnie godziny nie pomaga (przelewa inne zbiorniki):
  potrzebny jest inny plan od rana, czyli lepsze planowanie, a nie hiperparametry PPO.

## Wyniki

Polityka jest oceniana w [benchmarku](../benchmark/README.md): pięć seedów treningu (0–4, `best.pt`),
Net3 (sieć treningowa) i Net1 (zero-shot), siedem scenariuszy, łącznie 90 dób testowych na sieć.
Pełne tabele: [../benchmark/results.md](../benchmark/results.md). Taryfa i wagi kar są tymczasowe.
„Poprzednia wersja” to ten sam model trenowany na nagrodzie środowiska, tylko na zwykłych dobach,
bez nowych cech obserwacji i z wyborem `best.pt` według nagrody.

**Net3, wszystkie 90 dób** (średnie na dobę, polityka uśredniona po seedach, ±ˢ to odchylenie
średnich między seedami):

| metoda | doby bez naruszeń | narusz. ciśn. [węzło-h] | narusz. zbiorn. [zbiornik-h] | spadek poziomu (najgorszy zbiornik) | koszt skoryg. | luka do wyroczni | przełączenia | decyzja (CPU, 1 wątek) |
|---|---|---|---|---|---|---|---|---|
| reguły poziomowe | 2% | 6,8 | 4,2 | 21,5% | 4974 | +6,1% | 1,4 | 0,01 ms |
| MPC, prognoza doby | 10% | 5,9 | 0,9 | 14,8% | 4624 | −1,3% | 11,9 | 383 ms |
| MPC, prognoza doby, cel jak RL | 21% | 16,5 | 1,7 | 21,1% | 4972 | +6,8% | 14,3 | 438 ms |
| MPC, idealny popyt | 18% | 3,4 | 0,7 | 11,6% | 4667 | −0,4% | 9,6 | 348 ms |
| NSGA-II offline (zna przyszłość) | 62% | 0,6 | 0,1 | 5,1% | 4972 | +6,0% | 12,3 | 11 s planu na dobę |
| GA offline (zna przyszłość) | 0% | 0,8 | 0,1 | 23,3% | 4284 | −9,0% | 7,1 | 11 s planu na dobę |
| GNN + PPO, poprzednia wersja | 5% | 4,2 | 1,5 | 23,5% | 4283 | −8,9% | 4,6 | 4,0 ms |
| **GNN + PPO** | **58% ± 3ˢ** | 0,9 | 0,3 | 6,7% | 5085 ± 44ˢ | +9,3% | 14,0 | 3,7 ms |

**Doby bez naruszeń według scenariusza (Net3):**

| metoda | normal | high_demand | low_demand | low_tanks | pump_outage | fire | leak |
|---|---|---|---|---|---|---|---|
| MPC, prognoza doby | 20% | 0% | 10% | 20% | 0% | 0% | 0% |
| MPC, prognoza doby, cel jak RL | 7% | 0% | 50% | 90% | 0% | 20% | 10% |
| NSGA-II offline | 80% | 0% | 100% | 100% | 20% | 40% | 60% |
| GNN + PPO, poprzednia wersja | 0% | 0% | 0% | 42% | 0% | 0% | 0% |
| **GNN + PPO** | **77%** | 0% | **98%** | **100%** | 14% | 38% | 46% |

**Net1, zero-shot:** 40% ± 18ˢ dób bez naruszeń (poprzednio 31%; MPC z prognozą 76%, reguły 54%),
koszt skorygowany 1433, czyli +47% do wyroczni (poprzednio +34%; reguły +17%).

Wnioski:

- **Bezpieczeństwo jak u NSGA-II, bez znajomości przyszłości.** Odsetek dób bez naruszeń wzrósł
  z 5% do 58% (95% CI 49–68%) i jest w granicach niepewności NSGA-II (62%, CI 52–72%), który zna
  całą dobę z góry i liczy plan 11 s. Na zwykłych dobach, przy niskim popycie i przy niskich
  zbiornikach polityka dorównuje NSGA-II; słabiej radzi sobie z awarią pompy i wyciekiem.
  Najgorszy zbiornik kończy dobę średnio 6,7% zakresu poniżej startu zamiast 23,5%.
- **Przewagi nie daje sam cel uczenia.** MPC z dokładnie tym samym celem (`objective: violations`,
  [opis](../baselines/mpc.md#cel-jak-w-rl-objective-violations)) podnosi odsetek dób bez naruszeń
  tylko z 10% do 21%. Parami na tych samych dobach GNN ma o 37 p.p. więcej dób bez naruszeń i jest
  droższy o 113 [49; 178], czyli ok. 2%; tańszy jest na 40% dób. Przeszukiwanie lokalne MPC nie
  znajduje planu, który napełnia zbiorniki bez przekroczenia 80 m (pompa 335 włączana co godzinę),
  a przy awarii pompy całkiem zawodzi (126 węzło-h naruszeń ciśnienia). GNN tego planu się nauczył.
  Na prostej sieci Net1 ten sam cel pomaga MPC (88% dób bez naruszeń wobec 76%).
- **Bezpieczeństwo kosztuje.** Koszt skorygowany wzrósł z 4283 do 5085 (+19%) i jest o 2% wyższy niż
  u NSGA-II. W porównaniu parami z MPC z tą samą prognozą polityka jest droższa o 461
  [403; 518] i tańsza tylko na 7% dób, ale ma o 48 p.p. więcej dób bez naruszeń. Poprzednia wersja
  była tania, bo kończyła dobę z niedopełnionymi zbiornikami.
- **Seedy są zgodne.** Rozrzut między seedami to ±3 p.p. dób bez naruszeń i ±44 kosztu. Poprzednio
  trzy z pięciu seedów utknęły w gorszym optimum.
- **Więcej przełączeń.** 14 przełączeń na dobę, z czego prawie wszystkie na pompie 335
  (12,9 na dobę), wobec 7,7 dla najczęściej przełączanej pompy u MPC. Polityka steruje poziomami,
  włączając i wyłączając tę pompę co 1–2 h. Kara 0,05 za przełączenie tego nie hamuje; jeśli
  zużycie pomp jest ważne, trzeba ją podnieść albo dodać limit przełączeń jako naruszenie.
- **Transfer zero-shot nadal nie działa.** Na Net1 polityka jest częściej bezpieczna niż
  poprzednio, ale droższa, i przegrywa z regułami poziomowymi. Trening na jednej sieci nie
  wystarcza (issue #3, #4).
- **Decyzja w 3,7 ms na CPU**, ok. 100× szybciej niż MPC. GPU nie pomaga dla jednego małego grafu
  (9,4 ms).

## Ograniczenia i dalsze kroki

- Tylko akcje on/off. Sterowanie prędkością (`action_type: speed`) wymaga głowicy z rozkładem
  ciągłym, np. Beta.
- Brak osobnego filtra bezpieczeństwa (`configs/safety/none.yaml`). Propozycja przewiduje maskowanie
  akcji i przejście na reguły poziomowe; naiwne wymuszenie pomp pod koniec doby pogarsza wynik, więc
  filtr musi planować. Rollout na modelu z prognozą (wybór akcji przez symulację do północy) pogorszył
  wynik ([002](../experiments/002-ablacja-poprawek.md)).
- Polityka przegrywa z NSGA-II na dobach, które wymagają planu z wyprzedzeniem kilku godzin.
  Kierunki: uczenie z demonstracji NSGA-II (behavioral cloning jako start PPO), polityka z pamięcią
  (np. GRU na wektorze globalnym) albo krytyk z dłuższym kontekstem.
- Ablacja MLP vs GNN na tej samej sieci: issue #1.
- Trening na wielu sieciach i test zero-shot: issue #4.
