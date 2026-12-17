# Polityka GNN + PPO na jednej sieci

Kod:
- model: [`src/pump_scheduling/models/gnn.py`](../../src/pump_scheduling/models/gnn.py);
- trening: [`src/pump_scheduling/rl/ppo.py`](../../src/pump_scheduling/rl/ppo.py),
  [`scripts/train.py`](../../scripts/train.py);
- configi: [`configs/model/gnn.yaml`](../../configs/model/gnn.yaml),
  [`configs/algo/ppo.yaml`](../../configs/algo/ppo.yaml), [`configs/train.yaml`](../../configs/train.yaml).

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

Środowisko zwraca `nodes` (97 × 8), `edges` (119 × 9), `edge_index` i `globals` (5).
Cechy opisują `NODE_FEATURES`, `EDGE_FEATURES` i `GLOBAL_FEATURES` w
[`pump_env.py`](../../src/pump_scheduling/env/pump_env.py). Są już znormalizowane względem sieci
(rzędu 1), więc model ich dodatkowo nie normalizuje.

Cecha węzła `demand_forecast` to prognoza popytu na bieżący krok, wzięta z prognozy doby, którą
środowisko losuje raz przy `reset` (błąd mnożnika sieci i węzłów, σ = 0,1). Z tej samej prognozy
korzysta MPC z `forecast: forecast`, więc obie metody mają tę samą informację o popycie
(protokół benchmarku).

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
2. węzły: `h ← h + MLP(h, średnia z krawędzi wchodzących, globalny)`;
3. wektor globalny: `g ← g + MLP(g, średnia i maksimum węzłów, średnia krawędzi)`.

Wektor globalny działa jak dodatkowy węzeł połączony ze wszystkimi. Na Net3 od pomp do zbiorników
jest 6–25 krawędzi, a średnica grafu to 30. Bez wektora globalnego pompa nie „widziałaby”
zbiorników przy 4 warstwach.

**Aktor**: dla każdej pompy ta sama sieć MLP dostaje `[krawędź pompy, węzeł ssawny, węzeł tłoczny,
wektor globalny]` i zwraca logit rozkładu Bernoulliego (pompa włączona lub nie). Pompy są niezależne
przy danym stanie. Prawdopodobieństwo akcji całej sieci to iloczyn po pompach.

**Krytyk**: osobny enkoder tej samej budowy (`share_encoder: false`), a na nim MLP na
`[wektor globalny, średnia węzłów, maksimum węzłów]`.

Domyślnie `hidden = 64` i `layers = 4`, czyli ok. 520 tys. parametrów (oba enkodery).

## Trening PPO

Pętla w stylu CleanRL:

1. 16 środowisk, każde z innym losowym scenariuszem popytu, zbiera po 48 kroków (2 doby):
   razem 768 kroków na iterację.
2. Nagroda jest dzielona przez bieżące odchylenie zwrotu (jak `VecNormalize` w SB3).
3. Przewagi liczymy przez GAE z `gamma = 1` i `lambda = 0,95`. Doba jest skończonym epizodem,
   a celem jest pełny koszt doby. Czas do końca doby jest w obserwacji (`time_left`).
4. Aktualizacja: 4 epoki × 4 minibatche, obcięty stosunek prawdopodobieństw (`clip = 0,2`),
   premia za entropię 0,01, liniowy spadek `lr` od 3e-4 do 0.
5. Co 10 iteracji walidacja deterministycznej polityki (pompa włączona, gdy p > 0,5) na 10 dobach
   z seedami 500–509. Najlepszy model zapisujemy do `best.pt`.

Seedy dób treningowych zaczynają się od 10 000, walidacyjne od 500, a testowe
(`configs/evaluate.yaml`) od 1000, więc zbiory się nie pokrywają.

Na RTX 4070 Ti pojedynczy trening idzie ok. 590 kroków/s, czyli 500 tys. kroków to ok. 14 min.
Pięć seedów równolegle na jednej karcie daje po ok. 165 kroków/s każdy (ok. 50 min).
Na CPU jest ok. 10× wolniej: ok. 1 s na minibatch wobec 34 ms na GPU.
Domyślne `device: auto` wybiera GPU, jeśli jest dostępne. Na Windows `pyproject.toml` instaluje
PyTorcha z CUDA 13.2.

## Uruchamianie

```bash
uv run scripts/train.py                              # Net3, seed 0, 500 tys. kroków
uv run scripts/train.py -m seed=0,1,2,3,4            # protokół: 5 seedów treningu
uv run scripts/train.py algo.total_steps=1000000 model.hidden=128
uv run scripts/evaluate.py checkpoint=outputs/<data>/<godzina>/best.pt   # 30 dób testowych
```

Pliki w katalogu przebiegu (`outputs/<data>/<godzina>/`):

| plik | zawartość |
|------|-----------|
| `progress.csv` | co iterację: średnie metryki dób treningowych, straty PPO, `approx_kl`, `clipfrac`, `explained_var`, kroki/s |
| `eval.csv` | co `eval_every` iteracji: metryki na dobach walidacyjnych |
| `best.pt`, `last.pt` | najlepszy (wg nagrody walidacyjnej) i ostatni model z configiem przebiegu |

Ewaluacja checkpointu przechodzi przez to samo `run_day` co baseline'y, więc metryki są wprost
porównywalne z [tabelą baseline'ów](../baselines/README.md).

## Wyniki

Polityka jest oceniana w [benchmarku](../benchmark/README.md): pięć seedów treningu (0–4, `best.pt`),
Net3 (sieć treningowa) i Net1 (zero-shot), siedem scenariuszy, łącznie 90 dób testowych na sieć.
Pełne tabele: [../benchmark/results.md](../benchmark/results.md). Taryfa i wagi kar są tymczasowe.

**Net3, zwykłe doby** (scenariusz `normal`, 30 dób, średnie na dobę, polityka uśredniona po seedach):

| metoda | doby bez naruszeń | narusz. ciśn. [węzło-h] | narusz. zbiorn. [zbiornik-h] | spadek poziomu (najgorszy zbiornik) | koszt energii | koszt skoryg. | przełączenia | nagroda |
|--------|-------------------|-------------------------|------------------------------|-------------------------------------|---------------|---------------|--------------|---------|
| reguły poziomowe | 0% | 0,97 | 4,30 | 21,5% | 4649 | 4804 | 1,6 | −15,40 |
| MPC, prognoza doby | 20% | 0,30 | 0,13 | 9,3% | 4499 | 4536 | 13,0 | −12,86 |
| MPC, idealny popyt | 33% | 0,27 | 0,03 | 5,5% | 4582 | 4591 | 10,3 | −12,77 |
| NSGA-II offline | 80% | 0,03 | 0,00 | 1,6% | 4773 | 4775 | 12,7 | −13,20 |
| GA offline (zna przyszłość) | 0% | 0,03 | 0,10 | 20,5% | 3983 | 4129 | 6,7 | −11,96 |
| **GNN + PPO** | 0% | 0,03 | 1,19 | 21,4% | 3921 | 4082 ± 17ˢ | 4,4 | −12,18 |

±ˢ to odchylenie średnich między seedami treningu.

**Wszystkie 90 dób** (z dobami ekstremalnymi i awariami):

| sieć | doby bez naruszeń | koszt skoryg. | luka do wyroczni | vs MPC z prognozą (parami) | decyzja (CPU, 1 wątek) |
|------|-------------------|---------------|------------------|----------------------------|------------------------|
| Net3 | 5% (MPC: 10%, NSGA-II: 62%) | 4283 (GA: 4284, MPC: 4624) | −8,9% | taniej o 341 [286; 398] na 91% dób | 4,0 ms (MPC: 383 ms) |
| Net1, zero-shot | 31% ± 18ˢ (MPC: 76%) | 1298 ± 166ˢ (MPC: 1078) | +33,9% | drożej o 220 [200; 240] na 99% dób | 2,6 ms (MPC: 118 ms) |

Wnioski:

- **Koszt na sieci treningowej.** Polityka zna tylko bieżący stan i prognozę na bieżący krok,
  a ma koszt skorygowany taki jak GA, który zna całą dobę z góry. Jest tańsza od MPC z tą samą
  prognozą na 91% dób, przełącza pompy najrzadziej z metod optymalizujących (4,6 na dobę),
  a decyzję podejmuje ok. 100× szybciej.
- **Bezpieczeństwo jest słabe.** Jak GA, polityka oszczędza, kończąc dobę z niższymi zbiornikami
  (najgorszy zbiornik o ok. 21% zakresu niżej) i częściej dopuszcza pusty lub pełny zbiornik.
  Bez naruszeń przechodzi tylko 5% dób. Przy obecnych wagach nagrody to opłacalne: kara za poziom
  końcowy jest mniejsza niż zaoszczędzona energia, a wycena brakującej wody w koszcie skorygowanym
  (dolna granica) tego nie odwraca. Potrzebne jest twarde ograniczenie (safety filter,
  PPO-Lagrangian na `info["cost"]`) albo większa waga `final_level`.
- **Transfer zero-shot nie działa.** Na Net1 (1 pompa, 1 zbiornik, inne ciśnienia) polityka jest
  o 34% droższa od wyroczni, gorsza od reguł poziomowych, i ma duży rozrzut między seedami.
  Trening na jednej sieci nie wystarcza: potrzebny jest trening na wielu sieciach (issue #3, #4).
- **Seedy treningu.** Seedy 2 i 4 osiągają nagrodę testową ok. −12,0 (jak wcześniejsze modele),
  a seedy 0, 1 i 3 utknęły w gorszym optimum (ok. −12,3: mniej przełączeń, więcej naruszeń
  zbiorników). Koszt skorygowany różni się między seedami mało (±17), ale bezpieczeństwo bardziej.
- **GPU nie przyspiesza decyzji.** Dla jednego małego grafu narzut transferu przeważa:
  7,9 ms na GPU wobec 4,0 ms na CPU.

## Ograniczenia i dalsze kroki

- Tylko akcje on/off. Sterowanie prędkością (`action_type: speed`) wymaga głowicy z rozkładem
  ciągłym, np. Beta.
- Safety filter i maskowanie akcji z `configs/safety/` nie są jeszcze zaimplementowane;
  trening ignoruje tę grupę.
- Obserwacja zawiera prognozę popytu tylko na bieżący krok. Prognozę całej doby polityka musi
  wywnioskować z godziny i wyuczonego wzorca dobowego; jawna prognoza na 24 h w obserwacji
  może pomóc.
- Polityka nie dostaje informacji o awariach (dostępność pomp, pożar, wyciek) i nie trenowała
  na takich dobach.
- Ablacja MLP vs GNN na tej samej sieci: issue #1.
- Trening na wielu sieciach i test zero-shot: issue #4.
