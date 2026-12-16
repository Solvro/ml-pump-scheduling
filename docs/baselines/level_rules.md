# Reguły poziomowe zbiorników

Kod: [`src/pump_scheduling/baselines/level_rules.py`](../../src/pump_scheduling/baselines/level_rules.py),
config: [`configs/baseline/rules.yaml`](../../configs/baseline/rules.yaml).

## Czym jest

Najprostszy sterownik, taki jak w wielu prawdziwych wodociągach i w oryginalnych plikach `.inp`.
Każda pompa pilnuje jednego zbiornika i działa jak termostat:

- poziom zbiornika spadł do `low` → pompa się włącza,
- poziom doszedł do `high` → pompa się wyłącza,
- pomiędzy progami pompa zostaje w poprzednim stanie (histereza, żeby nie przełączać co godzinę).

Poziom liczymy jako ułamek zakresu zbiornika: 0 = poziom minimalny, 1 = maksymalny.
Domyślnie `low = 0.2`, `high = 0.8`. Takie progi ma oryginalna reguła pompy 9 w sieci Net1.

Reguły nie znają taryfy, prognozy popytu ani ciśnień w sieci. Pokazują, ile kosztuje sterowanie
bez żadnej optymalizacji. Dobra metoda powinna je wyraźnie pobić.

## Jak działa

`reset(env)` na początku doby:

1. Przypisuje każdej pompie zbiornik:
   - z mapy `pump_tank` w configu sieci, np. `pump_tank: {"335": "1"}` w
     [`configs/network/net3.yaml`](../../configs/network/net3.yaml);
   - w przeciwnym razie bierze zbiornik najbliższy stronie tłocznej pompy. Szuka go wszerz (BFS)
     od węzła za pompą i liczy liczbę odcinków, pomijając inne pompy.
2. Bierze stan pomp z pliku `.inp` (`env.pump_on`) jako stan początkowy histerezy.

`act(env)` w każdym kroku czyta `env.tank_levels` i dla każdej pompy stosuje regułę powyżej.
Zwraca `1.0` (praca, przy `action_type=speed` z prędkością nominalną) albo `0.0` (postój).
W sieci bez zbiorników pompy pracują cały czas.

Przypisanie na sieciach z biblioteki:

| sieć | pompa → zbiornik | skąd |
|------|------------------|------|
| Net1 | 9 → 2 | najbliższy (zgodny z oryginalną regułą) |
| Net3 | 335 → 1 | config, z oryginalnych reguł Net3 |
| Net3 | 10 → 3 | najbliższy; w oryginale pompa 10 chodziła według zegara (1:00–15:00) |

## Parametry

| parametr | domyślnie | znaczenie |
|----------|-----------|-----------|
| `low` | 0.2 | próg włączenia (ułamek zakresu zbiornika) |
| `high` | 0.8 | próg wyłączenia |
| `pump_tank` | z configu sieci albo `null` | mapa id pompy → id zbiornika; brak wpisu = najbliższy zbiornik |

Przykład: `uv run scripts/evaluate.py baseline=rules baseline.low=0.3 baseline.high=0.9`.

## Ograniczenia

- Pompuje wtedy, gdy zbiornik jest pusty, a nie wtedy, gdy prąd jest tani.
- Nie pilnuje ciśnień: na Net3 zdarzają się naruszenia ciśnienia.
- Nie pilnuje poziomu na koniec doby: zbiorniki często kończą dobę niżej, niż zaczęły.
- Na nowej sieci trzeba dobrać progi i sprawdzić przypisanie pomp do zbiorników.
  To jest koszt wdrożenia, który porównujemy z metodami uczonymi.
- Decyzja zajmuje mikrosekundy.
