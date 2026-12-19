# Wyniki benchmarku `default`

- data: 2026-12-17 20:01:59 – 2026-12-19 22:46:00, czas liczenia: 32 min (4 przebiegi, wznawiany)
- commit: `a5b6dad` (z niezacommitowanymi zmianami)
- sprzęt: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel, 28 wątków CPU, GPU: NVIDIA GeForce RTX 4070 Ti
- wersje: numpy 2.5.5, torch 2.16.0+cu132, pymoo 0.6.2, wntr 1.5.0, epanet-plus 0.3.3, gymnasium 1.4.0

Definicje metryk, scenariuszy i zasad porównania: [docs/benchmark/README.md](README.md). W nawiasach kwadratowych 95% przedział ufności średniej (bootstrap po dobach), ±ˢ to odchylenie średnich między seedami treningu. ↓ = mniej znaczy lepiej, ↑ = więcej znaczy lepiej. Koszt i nagroda są w jednostkach umownych taryfy z `configs/env/default.yaml`.

## Metody

| metoda | rodzaj | informacja o przyszłości | w wyroczni | uwagi |
|---|---|---|---|---|
| reguły poziomowe | reguły | tylko bieżący stan |  |  |
| MPC 24 h, prognoza | optymalizacja online | prognoza doby, zdarzenia gdy wystąpią |  |  |
| MPC 24 h, prognoza, cel jak RL | optymalizacja online | prognoza doby, zdarzenia gdy wystąpią |  |  |
| MPC 24 h, idealny popyt | optymalizacja online | rzeczywisty popyt, zdarzenia gdy wystąpią |  |  |
| GA offline | optymalizacja offline | pełna wiedza o dobie | tak |  |
| NSGA-II offline | optymalizacja offline | pełna wiedza o dobie | tak |  |
| GNN + PPO | RL | prognoza doby, zdarzenia gdy wystąpią |  | 5 seedów treningu; sieć treningowa: net3 |

## Scenariusze

| scenariusz | opis | doby | seedy |
|---|---|---|---|
| `normal` | zwykłe doby, popyt z losowym mnożnikiem całej sieci (σ = 0,1) i węzłów (σ = 0,05) | 30 dób | 1000–1029 |
| `high_demand` | popyt wyższy o 20–30% | 10 dób | 2000–2009 |
| `low_demand` | popyt niższy o 20–30% | 10 dób | 3000–3009 |
| `low_tanks` | zbiorniki na starcie doby wypełnione w 10–30% | 10 dób | 4000–4009 |
| `pump_outage` | awaria losowej pompy na 8 h, start między 6:00 a 14:00 | 10 dób | 5000–5009 |
| `fire` | pożar w losowym węźle, 30% średniego popytu sieci przez 3 h, start między 8:00 a 18:00 | 10 dób | 6000–6009 |
| `leak` | wyciek w losowym węźle od godziny 0–12 do końca doby, 10% średniego popytu przy typowym ciśnieniu | 10 dób | 7000–7009 |

## Sieć net3

### Doby bez naruszeń [%] ↑

| metoda | normal | high_demand | low_demand | low_tanks | pump_outage | fire | leak | wszystkie |
|---|---|---|---|---|---|---|---|---|
| reguły poziomowe | 0 | 0 | 0 | 10 | 0 | 0 | 10 | 2 |
| MPC 24 h, prognoza | 20 | 0 | 10 | 20 | 0 | 0 | 0 | 10 |
| MPC 24 h, prognoza, cel jak RL | 7 | 0 | 50 | 90 | 0 | 20 | 10 | 21 |
| MPC 24 h, idealny popyt | 33 | 0 | 10 | 10 | 0 | 20 | 20 | 18 |
| GA offline | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| NSGA-II offline | 80 | 0 | 100 | 100 | 20 | 40 | 60 | 62 |
| GNN + PPO (5 seedów) | 77 ±2ˢ | 0 ±0ˢ | 98 ±4ˢ | 100 ±0ˢ | 14 ±5ˢ | 38 ±4ˢ | 46 ±8ˢ | 58 ±3ˢ |

### Luka kosztowa do wyroczni [%] ↓

| metoda | normal | high_demand | low_demand | low_tanks | pump_outage | fire | leak | wszystkie |
|---|---|---|---|---|---|---|---|---|
| reguły poziomowe | 4,6 | 9,4 | 1,1 | 16,5 | −1,1 | 7,1 | 8,4 | 6,1 |
| MPC 24 h, prognoza | −1,1 | 4,6 | −7,8 | 0,2 | −7,5 | 4,5 | −2,2 | −1,3 |
| MPC 24 h, prognoza, cel jak RL | 3,6 | 9,0 | 13,8 | 18,2 | −5,2 | 11,8 | 3,0 | 6,8 |
| MPC 24 h, idealny popyt | 0,1 | 3,4 | −9,1 | 1,8 | −5,0 | 5,0 | −0,2 | −0,4 |
| GA offline | −10,2 | 0,0 | −19,8 | −14,7 | −3,0 | −4,6 | −8,0 | −9,0 |
| NSGA-II offline | 3,7 | 14,4 | 0,0 | 0,0 | 6,4 | 13,8 | 8,1 | 6,0 |
| GNN + PPO (5 seedów) | 8,7 ±1,5ˢ | 8,2 ±0,6ˢ | 11,2 ±3,2ˢ | 14,2 ±2,9ˢ | 0,7 ±0,8ˢ | 15,5 ±1,8ˢ | 7,6 ±0,7ˢ | 9,3 ±1,1ˢ |

### Wszystkie scenariusze (90 dób): wszystkie doby testowe sieci razem, każda z tą samą wagą

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 2 [0; 6] | 6,8 | 18,4 | 4,2 | 21,5 | 0,13 |
| MPC 24 h, prognoza | 10 [4; 17] | 5,9 | 19,1 | 0,9 | 14,8 | 0,18 |
| MPC 24 h, prognoza, cel jak RL | 21 [13; 30] | 16,5 | 16,4 | 1,7 | 21,1 | 0,50 |
| MPC 24 h, idealny popyt | 18 [10; 26] | 3,4 | 19,5 | 0,7 | 11,6 | 0,13 |
| GA offline | 0 | 0,8 | 20,0 | 0,1 | 23,3 | 0,06 |
| NSGA-II offline | 62 [52; 72] | 0,6 | 20,4 | 0,1 | 5,1 | 0,06 |
| GNN + PPO (5 seedów) | 58 [49; 68] ±3ˢ | 0,9 | 22,2 | 0,3 | 6,7 | 0,06 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 4974 [4767; 5175] | 6,1 [4,3; 8,1] | 6040 | 1,4 | 1,3 | 319 | −16,17 |
| MPC 24 h, prognoza | 4624 [4437; 4804] | −1,3 [−2,9; 0,4] | 5847 | 11,9 | 7,7 | 372 | −14,14 |
| MPC 24 h, prognoza, cel jak RL | 4972 [4797; 5149] | 6,8 [4,7; 9,0] | 5696 | 14,3 | 9,1 | 372 | −17,16 |
| MPC 24 h, idealny popyt | 4667 [4480; 4843] | −0,4 [−1,8; 0,9] | 5924 | 9,6 | 6,3 | 372 | −13,72 |
| GA offline | 4284 [4088; 4471] | −9,0 [−10,5; −7,5] | 5503 | 7,1 | 5,3 | 372 | −12,49 |
| NSGA-II offline | 4972 [4762; 5178] | 6,0 [4,2; 7,8] | 6214 | 12,3 | 7,8 | 372 | −13,90 |
| GNN + PPO (5 seedów) | 5085 [4925; 5237] ±44ˢ | 9,3 [7,9; 10,7] ±1,1ˢ | 6271 | 14,0 | 12,9 | 372 | −14,39 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 350 [262; 439] | 20 | −8 |
| MPC 24 h, prognoza, cel jak RL | 348 [263; 437] | 22 | 11 |
| MPC 24 h, idealny popyt | 43 [−13; 97] | 44 | 8 |
| GA offline | −340 [−412; −266] | 87 | −10 |
| NSGA-II offline | 348 [267; 427] | 19 | 52 |
| GNN + PPO | 461 [403; 518] | 7 | 48 |

### Scenariusz `normal` (30 dób): zwykłe doby, popyt z losowym mnożnikiem całej sieci (σ = 0,1) i węzłów (σ = 0,05)

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 0 | 1,0 | 20,2 | 4,3 | 21,5 | 0,00 |
| MPC 24 h, prognoza | 20 [7; 37] | 0,3 | 21,1 | 0,1 | 9,3 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 7 [0; 17] | 1,4 | 19,6 | 0,1 | 23,2 | 0,00 |
| MPC 24 h, idealny popyt | 33 [17; 50] | 0,3 | 21,4 | 0,0 | 5,5 | 0,00 |
| GA offline | 0 | 0,0 | 21,1 | 0,1 | 20,5 | 0,00 |
| NSGA-II offline | 80 [63; 93] | 0,0 | 21,7 | 0,0 | 1,6 | 0,00 |
| GNN + PPO (5 seedów) | 77 [61; 90] ±2ˢ | 0,0 | 24,1 | 0,0 | 2,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 4804 [4554; 5075] | 4,6 [1,4; 8,0] | 5843 | 1,6 | 1,6 | 312 | −15,40 |
| MPC 24 h, prognoza | 4536 [4341; 4746] | −1,1 [−3,5; 1,4] | 5778 | 13,0 | 8,2 | 372 | −12,86 |
| MPC 24 h, prognoza, cel jak RL | 4746 [4545; 4956] | 3,6 [0,7; 6,5] | 5321 | 16,1 | 10,1 | 372 | −14,28 |
| MPC 24 h, idealny popyt | 4591 [4409; 4776] | 0,1 [−1,4; 1,6] | 5861 | 10,3 | 7,0 | 372 | −12,77 |
| GA offline | 4129 [3920; 4344] | −10,2 [−12,1; −8,2] | 5325 | 6,7 | 5,1 | 372 | −11,96 |
| NSGA-II offline | 4775 [4516; 5047] | 3,7 [1,2; 6,5] | 6038 | 12,7 | 7,8 | 372 | −13,20 |
| GNN + PPO (5 seedów) | 4974 [4813; 5139] ±64ˢ | 8,7 [7,0; 10,2] ±1,5ˢ | 6136 | 16,5 | 15,5 | 372 | −13,85 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 268 [151; 395] | 23 | −20 |
| MPC 24 h, prognoza, cel jak RL | 210 [57; 360] | 37 | −13 |
| MPC 24 h, idealny popyt | 55 [−35; 137] | 40 | 13 |
| GA offline | −407 [−497; −319] | 93 | −20 |
| NSGA-II offline | 238 [115; 366] | 27 | 60 |
| GNN + PPO | 437 [346; 523] | 3 | 57 |

### Scenariusz `high_demand` (10 dób): popyt wyższy o 20–30%

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 0 | 0,0 | 21,5 | 1,2 | 40,6 | 0,00 |
| MPC 24 h, prognoza | 0 | 0,5 | 20,8 | 0,0 | 31,5 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 0 | 8,6 | 15,8 | 1,2 | 36,0 | 0,05 |
| MPC 24 h, idealny popyt | 0 | 0,0 | 21,5 | 0,0 | 28,5 | 0,00 |
| GA offline | 0 | 0,0 | 20,9 | 0,0 | 35,0 | 0,00 |
| NSGA-II offline | 0 | 0,1 | 20,7 | 0,0 | 18,8 | 0,00 |
| GNN + PPO (5 seedów) | 0 ±0ˢ | 0,1 | 21,5 | 0,2 | 22,4 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 6299 [6261; 6344] | 9,4 [7,0; 11,7] | 7401 | 0,0 | 0,0 | 309 | −19,16 |
| MPC 24 h, prognoza | 6032 [5830; 6267] | 4,6 [1,9; 7,4] | 7383 | 13,3 | 9,9 | 372 | −17,62 |
| MPC 24 h, prognoza, cel jak RL | 6280 [6095; 6467] | 9,0 [6,5; 11,9] | 7240 | 15,4 | 10,8 | 372 | −19,29 |
| MPC 24 h, idealny popyt | 5963 [5821; 6132] | 3,4 [1,7; 5,2] | 7398 | 7,6 | 5,1 | 372 | −17,14 |
| GA offline | 5768 [5619; 5938] | 0,0 | 7169 | 7,4 | 5,6 | 372 | −16,95 |
| NSGA-II offline | 6592 [6503; 6689] | 14,4 [12,5; 16,2] | 7846 | 12,6 | 9,6 | 372 | −18,61 |
| GNN + PPO (5 seedów) | 6237 [6143; 6338] ±37ˢ | 8,2 [6,5; 10,0] ±0,6ˢ | 7583 | 9,7 | 8,7 | 372 | −17,76 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 266 [70; 441] | 20 | 0 |
| MPC 24 h, prognoza, cel jak RL | 248 [154; 330] | 10 | 0 |
| MPC 24 h, idealny popyt | −70 [−198; 69] | 70 | 0 |
| GA offline | −265 [−422; −111] | 80 | 0 |
| NSGA-II offline | 560 [393; 708] | 0 | 0 |
| GNN + PPO | 205 [47; 355] | 30 | 0 |

### Scenariusz `low_demand` (10 dób): popyt niższy o 20–30%

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 0 | 0,1 | 20,4 | 2,2 | 2,0 | 0,00 |
| MPC 24 h, prognoza | 10 [0; 30] | 0,0 | 23,2 | 0,2 | 8,9 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 50 [20; 80] | 0,4 | 20,6 | 0,0 | 2,2 | 0,00 |
| MPC 24 h, idealny popyt | 10 [0; 30] | 0,0 | 23,2 | 0,3 | 10,9 | 0,00 |
| GA offline | 0 | 0,0 | 22,6 | 0,0 | 28,8 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 21,8 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów) | 98 [94; 100] ±4ˢ | 0,0 | 25,5 | 0,0 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 3509 [3426; 3600] | 1,1 [0,3; 2,1] | 4729 | 2,0 | 2,0 | 312 | −10,24 |
| MPC 24 h, prognoza | 3201 [3063; 3345] | −7,8 [−10,6; −4,8] | 4321 | 10,3 | 7,1 | 372 | −9,00 |
| MPC 24 h, prognoza, cel jak RL | 3946 [3850; 4065] | 13,8 [11,1; 16,4] | 4655 | 13,9 | 9,0 | 372 | −11,00 |
| MPC 24 h, idealny popyt | 3156 [3009; 3290] | −9,1 [−12,1; −6,3] | 4230 | 7,8 | 5,6 | 372 | −8,86 |
| GA offline | 2785 [2668; 2908] | −19,8 [−21,4; −18,3] | 3731 | 6,4 | 4,6 | 372 | −8,04 |
| NSGA-II offline | 3470 [3384; 3565] | 0,0 | 4654 | 12,3 | 7,3 | 372 | −9,63 |
| GNN + PPO (5 seedów) | 3859 [3750; 3970] ±113ˢ | 11,2 [10,6; 11,7] ±3,2ˢ | 4854 | 15,6 | 14,6 | 372 | −10,77 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 308 [228; 387] | 0 | −10 |
| MPC 24 h, prognoza, cel jak RL | 746 [593; 864] | 0 | 40 |
| MPC 24 h, idealny popyt | −45 [−198; 95] | 60 | 0 |
| GA offline | −416 [−533; −310] | 100 | −10 |
| NSGA-II offline | 269 [166; 362] | 20 | 90 |
| GNN + PPO | 658 [552; 754] | 0 | 88 |

### Scenariusz `low_tanks` (10 dób): zbiorniki na starcie doby wypełnione w 10–30%

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 10 [0; 30] | 0,6 | 20,5 | 2,7 | 3,7 | 0,00 |
| MPC 24 h, prognoza | 20 [0; 50] | 0,7 | 20,0 | 0,1 | 3,9 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 90 [70; 100] | 0,0 | 21,6 | 0,3 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 10 [0; 30] | 0,7 | 19,5 | 0,0 | 1,0 | 0,00 |
| GA offline | 0 | 0,5 | 19,9 | 0,1 | 14,6 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 20,5 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów) | 100 ±0ˢ | 0,0 | 23,3 | 0,0 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 5781 [5314; 6218] | 16,5 [9,1; 24,8] | 6975 | 1,4 | 1,0 | 341 | −16,59 |
| MPC 24 h, prognoza | 4958 [4673; 5271] | 0,2 [−5,3; 6,6] | 6390 | 10,4 | 6,8 | 371 | −13,75 |
| MPC 24 h, prognoza, cel jak RL | 5834 [5594; 6098] | 18,2 [11,1; 25,4] | 7124 | 10,4 | 7,0 | 371 | −16,04 |
| MPC 24 h, idealny popyt | 5074 [4682; 5500] | 1,8 [−1,0; 5,1] | 6533 | 11,2 | 6,9 | 371 | −13,95 |
| GA offline | 4281 [3845; 4768] | −14,7 [−16,2; −13,1] | 5740 | 7,4 | 5,1 | 371 | −12,20 |
| NSGA-II offline | 5013 [4521; 5540] | 0,0 | 6470 | 10,9 | 6,7 | 371 | −13,75 |
| GNN + PPO (5 seedów) | 5653 [5364; 5976] ±141ˢ | 14,2 [8,8; 19,6] ±2,9ˢ | 7131 | 10,5 | 9,5 | 372 | −15,46 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 823 [407; 1239] | 20 | −10 |
| MPC 24 h, prognoza, cel jak RL | 877 [745; 1029] | 0 | 70 |
| MPC 24 h, idealny popyt | 116 [−78; 278] | 40 | −10 |
| GA offline | −677 [−911; −466] | 100 | −20 |
| NSGA-II offline | 55 [−237; 319] | 40 | 80 |
| GNN + PPO | 696 [563; 799] | 0 | 80 |

### Scenariusz `pump_outage` (10 dób): awaria losowej pompy na 8 h, start między 6:00 a 14:00

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 0 | 46,6 | 9,7 | 8,7 | 38,7 | 0,56 |
| MPC 24 h, prognoza | 0 | 43,0 | 11,4 | 5,9 | 33,6 | 0,95 |
| MPC 24 h, prognoza, cel jak RL | 0 | 125,8 | −0,7 | 12,4 | 40,4 | 3,78 |
| MPC 24 h, idealny popyt | 0 | 22,4 | 12,6 | 5,3 | 29,5 | 0,61 |
| GA offline | 0 | 0,5 | 20,4 | 0,6 | 26,8 | 0,00 |
| NSGA-II offline | 20 [0; 50] | 0,3 | 20,9 | 0,6 | 15,7 | 0,00 |
| GNN + PPO (5 seedów) | 14 [0; 34] ±5ˢ | 2,1 | 19,6 | 1,8 | 23,6 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 4684 [4287; 5141] | −1,1 [−5,2; 3,4] | 5546 | 2,3 | 1,7 | 346 | −20,35 |
| MPC 24 h, prognoza | 4375 [4009; 4747] | −7,5 [−11,4; −3,8] | 5351 | 8,0 | 4,8 | 372 | −20,74 |
| MPC 24 h, prognoza, cel jak RL | 4497 [4038; 5013] | −5,2 [−10,9; 0,7] | 4873 | 10,2 | 6,2 | 372 | −35,17 |
| MPC 24 h, idealny popyt | 4506 [4060; 5023] | −5,0 [−10,8; 0,8] | 5529 | 7,6 | 4,8 | 372 | −18,04 |
| GA offline | 4591 [4208; 4962] | −3,0 [−7,4; 0,0] | 5772 | 7,4 | 5,1 | 372 | −13,76 |
| NSGA-II offline | 5031 [4648; 5482] | 6,4 [2,1; 10,9] | 6156 | 8,0 | 5,5 | 372 | −14,56 |
| GNN + PPO (5 seedów) | 4762 [4402; 5176] ±37ˢ | 0,7 [−2,6; 4,0] ±0,8ˢ | 5802 | 9,5 | 7,9 | 372 | −14,73 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 309 [127; 506] | 10 | 0 |
| MPC 24 h, prognoza, cel jak RL | 122 [−125; 380] | 40 | 0 |
| MPC 24 h, idealny popyt | 131 [−67; 336] | 40 | 0 |
| GA offline | 216 [−10; 445] | 30 | 0 |
| NSGA-II offline | 656 [465; 851] | 0 | 20 |
| GNN + PPO | 387 [272; 509] | 0 | 14 |

### Scenariusz `fire` (10 dób): pożar w losowym węźle, 30% średniego popytu sieci przez 3 h, start między 8:00 a 18:00

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 0 | 8,0 | 12,3 | 5,0 | 28,7 | 0,57 |
| MPC 24 h, prognoza | 0 | 6,4 | 13,5 | 0,8 | 12,4 | 0,64 |
| MPC 24 h, prognoza, cel jak RL | 20 [0; 50] | 6,6 | 13,0 | 0,7 | 18,7 | 0,64 |
| MPC 24 h, idealny popyt | 20 [0; 50] | 5,1 | 13,7 | 0,5 | 9,2 | 0,57 |
| GA offline | 0 | 4,2 | 13,5 | 0,2 | 21,0 | 0,53 |
| NSGA-II offline | 40 [10; 70] | 3,6 | 14,3 | 0,3 | 4,1 | 0,50 |
| GNN + PPO (5 seedów) | 38 [10; 68] ±4ˢ | 4,2 | 15,4 | 0,4 | 4,4 | 0,51 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 4672 [4322; 5103] | 7,1 [3,4; 10,9] | 5686 | 1,7 | 1,7 | 312 | −15,89 |
| MPC 24 h, prognoza | 4563 [4177; 5010] | 4,5 [0,7; 8,4] | 5771 | 13,9 | 8,3 | 372 | −13,55 |
| MPC 24 h, prognoza, cel jak RL | 4851 [4613; 5132] | 11,8 [7,7; 15,4] | 5546 | 15,4 | 9,3 | 372 | −14,81 |
| MPC 24 h, idealny popyt | 4573 [4287; 4920] | 5,0 [2,9; 7,1] | 5804 | 11,2 | 6,7 | 372 | −13,27 |
| GA offline | 4159 [3833; 4511] | −4,6 [−8,4; −1,3] | 5345 | 7,8 | 6,3 | 372 | −12,34 |
| NSGA-II offline | 4949 [4518; 5382] | 13,8 [6,5; 21,2] | 6100 | 15,3 | 9,6 | 372 | −14,09 |
| GNN + PPO (5 seedów) | 5015 [4760; 5300] ±76ˢ | 15,5 [12,7; 18,6] ±1,8ˢ | 6158 | 16,5 | 15,5 | 372 | −14,37 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 109 [−35; 246] | 40 | 0 |
| MPC 24 h, prognoza, cel jak RL | 288 [70; 517] | 30 | 20 |
| MPC 24 h, idealny popyt | 10 [−127; 144] | 40 | 20 |
| GA offline | −404 [−543; −277] | 100 | 0 |
| NSGA-II offline | 385 [166; 621] | 20 | 40 |
| GNN + PPO | 452 [274; 600] | 10 | 38 |

### Scenariusz `leak` (10 dób): wyciek w losowym węźle od godziny 0–12 do końca doby, 10% średniego popytu przy typowym ciśnieniu

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 10 [0; 30] | 2,8 | 20,9 | 5,4 | 14,9 | 0,04 |
| MPC 24 h, prognoza | 0 | 1,7 | 20,0 | 0,3 | 15,4 | 0,03 |
| MPC 24 h, prognoza, cel jak RL | 10 [0; 30] | 3,1 | 18,3 | 0,2 | 23,1 | 0,03 |
| MPC 24 h, idealny popyt | 20 [0; 50] | 1,4 | 21,2 | 0,0 | 9,3 | 0,03 |
| GA offline | 0 | 2,2 | 19,6 | 0,0 | 21,8 | 0,03 |
| NSGA-II offline | 60 [30; 90] | 1,5 | 20,2 | 0,0 | 2,0 | 0,02 |
| GNN + PPO (5 seedów) | 46 [20; 74] ±8ˢ | 1,4 | 22,0 | 0,0 | 4,0 | 0,03 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 5407 [4806; 5953] | 8,4 [3,3; 13,8] | 6494 | 0,9 | 0,9 | 311 | −17,13 |
| MPC 24 h, prognoza | 4879 [4366; 5410] | −2,2 [−6,1; 2,5] | 6073 | 11,7 | 7,9 | 372 | −14,04 |
| MPC 24 h, prognoza, cel jak RL | 5104 [4652; 5595] | 3,0 [−2,8; 9,2] | 5862 | 15,6 | 9,1 | 372 | −15,24 |
| MPC 24 h, idealny popyt | 4955 [4491; 5369] | −0,2 [−4,5; 4,1] | 6241 | 9,8 | 6,8 | 372 | −13,87 |
| GA offline | 4583 [4093; 5044] | −8,0 [−12,1; −3,8] | 5794 | 7,4 | 5,8 | 372 | −13,22 |
| NSGA-II offline | 5368 [4819; 5876] | 8,1 [1,5; 15,1] | 6581 | 13,0 | 7,9 | 372 | −14,85 |
| GNN + PPO (5 seedów) | 5321 [4939; 5674] ±33ˢ | 7,6 [3,2; 12,7] ±0,7ˢ | 6506 | 14,7 | 13,7 | 372 | −14,84 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 528 [202; 838] | 20 | 10 |
| MPC 24 h, prognoza, cel jak RL | 225 [−14; 448] | 10 | 10 |
| MPC 24 h, idealny popyt | 77 [−121; 239] | 30 | 20 |
| GA offline | −295 [−468; −131] | 90 | 0 |
| NSGA-II offline | 489 [245; 744] | 10 | 60 |
| GNN + PPO | 443 [228; 624] | 10 | 46 |

## Sieć net1

### Doby bez naruszeń [%] ↑

| metoda | normal | high_demand | low_demand | low_tanks | pump_outage | fire | leak | wszystkie |
|---|---|---|---|---|---|---|---|---|
| reguły poziomowe | 20 | 90 | 100 | 100 | 60 | 50 | 30 | 54 |
| MPC 24 h, prognoza | 83 | 100 | 90 | 100 | 0 | 50 | 90 | 76 |
| MPC 24 h, prognoza, cel jak RL | 100 | 100 | 100 | 100 | 0 | 90 | 100 | 88 |
| MPC 24 h, idealny popyt | 80 | 80 | 100 | 100 | 0 | 50 | 70 | 71 |
| GA offline | 57 | 40 | 80 | 80 | 20 | 40 | 20 | 50 |
| NSGA-II offline | 100 | 100 | 100 | 100 | 60 | 100 | 100 | 96 |
| GNN + PPO (5 seedów, zero-shot) | 30 ±19ˢ | 42 ±28ˢ | 36 ±22ˢ | 42 ±24ˢ | 58 ±4ˢ | 36 ±21ˢ | 54 ±24ˢ | 40 ±18ˢ |

### Luka kosztowa do wyroczni [%] ↓

| metoda | normal | high_demand | low_demand | low_tanks | pump_outage | fire | leak | wszystkie |
|---|---|---|---|---|---|---|---|---|
| reguły poziomowe | 9,2 | 13,3 | 41,6 | 26,5 | 13,6 | 17,5 | 10,9 | 16,8 |
| MPC 24 h, prognoza | 12,9 | 4,2 | 17,7 | 29,8 | −15,5 | 4,5 | 9,1 | 9,8 |
| MPC 24 h, prognoza, cel jak RL | 22,7 | 8,9 | 31,7 | 29,0 | −10,2 | 16,0 | 18,1 | 18,0 |
| MPC 24 h, idealny popyt | 14,0 | 3,6 | 22,8 | 31,9 | −11,5 | 9,3 | 6,4 | 11,6 |
| GA offline | −3,5 | −3,4 | −1,1 | −0,2 | −2,9 | −4,7 | −6,1 | −3,2 |
| NSGA-II offline | 0,8 | 0,3 | 0,8 | 0,6 | 8,4 | 1,1 | 0,4 | 1,6 |
| GNN + PPO (5 seedów, zero-shot) | 48,6 ±2,1ˢ | 34,8 ±1,2ˢ | 70,4 ±3,4ˢ | 64,6 ±3,1ˢ | 16,1 ±1,8ˢ | 49,0 ±2,1ˢ | 41,7 ±1,6ˢ | 46,9 ±1,7ˢ |

### Wszystkie scenariusze (90 dób): wszystkie doby testowe sieci razem, każda z tą samą wagą

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 54 [44; 64] | 1,1 | 72,0 | 0,1 | 4,6 | 0,43 |
| MPC 24 h, prognoza | 76 [67; 84] | 5,6 | 62,3 | 0,7 | 1,1 | 1,99 |
| MPC 24 h, prognoza, cel jak RL | 88 [81; 94] | 4,4 | 65,4 | 0,6 | 0,5 | 1,72 |
| MPC 24 h, idealny popyt | 71 [61; 80] | 4,6 | 62,8 | 0,6 | 1,3 | 1,54 |
| GA offline | 50 [40; 60] | 1,1 | 68,8 | 0,1 | 2,7 | 0,43 |
| NSGA-II offline | 96 [91; 99] | 1,1 | 69,3 | 0,1 | 0,1 | 0,43 |
| GNN + PPO (5 seedów, zero-shot) | 40 [33; 46] ±18ˢ | 5,1 | 73,2 | 1,1 | 0,1 | 0,44 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1141 [1103; 1180] | 16,8 [14,0; 19,7] | 1445 | 1,6 | 1,6 | 97 | −13,98 |
| MPC 24 h, prognoza | 1078 [1035; 1121] | 9,8 [6,7; 12,9] | 1363 | 8,6 | 8,6 | 96 | −20,53 |
| MPC 24 h, prognoza, cel jak RL | 1156 [1112; 1198] | 18,0 [14,8; 21,2] | 1429 | 10,0 | 10,0 | 96 | −19,44 |
| MPC 24 h, idealny popyt | 1092 [1053; 1130] | 11,6 [8,6; 14,8] | 1361 | 8,9 | 8,9 | 96 | −19,18 |
| GA offline | 958 [919; 996] | −3,2 [−4,1; −2,4] | 1329 | 4,3 | 4,3 | 96 | −12,07 |
| NSGA-II offline | 1006 [965; 1045] | 1,6 [0,6; 2,8] | 1380 | 3,9 | 3,9 | 96 | −12,37 |
| GNN + PPO (5 seedów, zero-shot) | 1433 [1390; 1477] ±16ˢ | 46,9 [43,4; 50,4] ±1,7ˢ | 1797 | 5,7 | 5,7 | 97 | −18,16 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 63 [31; 96] | 36 | −21 |
| MPC 24 h, prognoza, cel jak RL | 78 [55; 100] | 24 | 12 |
| MPC 24 h, idealny popyt | 14 [−8; 36] | 49 | −4 |
| GA offline | −120 [−147; −92] | 87 | −26 |
| NSGA-II offline | −73 [−103; −40] | 76 | 20 |
| GNN + PPO | 355 [337; 374] | 0 | −36 |

### Scenariusz `normal` (30 dób): zwykłe doby, popyt z losowym mnożnikiem całej sieci (σ = 0,1) i węzłów (σ = 0,05)

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 20 [7; 33] | 0,0 | 75,6 | 0,0 | 8,3 | 0,00 |
| MPC 24 h, prognoza | 83 [70; 97] | 0,3 | 69,4 | 0,0 | 0,6 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 100 | 0,0 | 73,7 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 80 [63; 93] | 0,0 | 72,0 | 0,0 | 0,7 | 0,00 |
| GA offline | 57 [40; 73] | 0,0 | 71,8 | 0,0 | 2,4 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 72,5 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów, zero-shot) | 30 [21; 39] ±19ˢ | 5,5 | 77,3 | 1,2 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1062 [1015; 1109] | 9,2 [6,1; 12,8] | 1361 | 1,6 | 1,6 | 97 | −11,71 |
| MPC 24 h, prognoza | 1097 [1046; 1149] | 12,9 [8,8; 17,2] | 1369 | 8,8 | 8,8 | 96 | −12,34 |
| MPC 24 h, prognoza, cel jak RL | 1195 [1142; 1247] | 22,7 [20,2; 25,4] | 1483 | 10,7 | 10,7 | 96 | −13,01 |
| MPC 24 h, idealny popyt | 1108 [1061; 1158] | 14,0 [10,4; 17,9] | 1365 | 9,2 | 9,2 | 96 | −12,06 |
| GA offline | 941 [898; 985] | −3,5 [−5,1; −2,0] | 1318 | 4,2 | 4,2 | 96 | −10,19 |
| NSGA-II offline | 984 [940; 1026] | 0,8 [0,2; 1,5] | 1358 | 3,9 | 3,9 | 96 | −10,46 |
| GNN + PPO (5 seedów, zero-shot) | 1443 [1399; 1486] ±20ˢ | 48,6 [46,2; 51,1] ±2,1ˢ | 1806 | 6,4 | 6,4 | 97 | −16,87 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | −35 [−84; 15] | 63 | −63 |
| MPC 24 h, prognoza, cel jak RL | 98 [60; 137] | 27 | 17 |
| MPC 24 h, idealny popyt | 11 [−38; 62] | 47 | −3 |
| GA offline | −156 [−195; −117] | 97 | −27 |
| NSGA-II offline | −113 [−153; −76] | 87 | 17 |
| GNN + PPO | 346 [308; 382] | 0 | −53 |

### Scenariusz `high_demand` (10 dób): popyt wyższy o 20–30%

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 90 [70; 100] | 0,0 | 72,4 | 0,0 | 0,2 | 0,00 |
| MPC 24 h, prognoza | 100 | 0,0 | 68,9 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 100 | 0,0 | 68,8 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 80 [50; 100] | 0,0 | 67,7 | 0,0 | 0,7 | 0,00 |
| GA offline | 40 [10; 70] | 0,0 | 68,3 | 0,0 | 3,2 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 68,6 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów, zero-shot) | 42 [24; 62] ±28ˢ | 0,3 | 72,4 | 0,8 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1479 [1442; 1516] | 13,3 [10,9; 15,4] | 1767 | 1,0 | 1,0 | 97 | −15,50 |
| MPC 24 h, prognoza | 1360 [1332; 1388] | 4,2 [1,8; 6,4] | 1670 | 8,0 | 8,0 | 96 | −14,60 |
| MPC 24 h, prognoza, cel jak RL | 1422 [1380; 1465] | 8,9 [6,6; 11,2] | 1727 | 8,2 | 8,2 | 96 | −15,25 |
| MPC 24 h, idealny popyt | 1353 [1328; 1377] | 3,6 [1,5; 5,7] | 1626 | 7,4 | 7,4 | 96 | −14,53 |
| GA offline | 1262 [1228; 1297] | −3,4 [−5,2; −1,5] | 1635 | 5,0 | 5,0 | 96 | −13,62 |
| NSGA-II offline | 1312 [1266; 1360] | 0,3 [0,0; 0,9] | 1685 | 4,4 | 4,4 | 96 | −13,91 |
| GNN + PPO (5 seedów, zero-shot) | 1759 [1731; 1790] ±16ˢ | 34,8 [32,1; 37,3] ±1,2ˢ | 2134 | 2,9 | 2,9 | 97 | −19,33 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 119 [88; 149] | 0 | −10 |
| MPC 24 h, prognoza, cel jak RL | 62 [37; 84] | 20 | 0 |
| MPC 24 h, idealny popyt | −8 [−28; 12] | 70 | −20 |
| GA offline | −99 [−121; −79] | 100 | −60 |
| NSGA-II offline | −49 [−76; −20] | 70 | 0 |
| GNN + PPO | 399 [382; 415] | 0 | −58 |

### Scenariusz `low_demand` (10 dób): popyt niższy o 20–30%

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 100 | 0,0 | 75,4 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, prognoza | 90 [70; 100] | 0,0 | 75,3 | 0,0 | 0,1 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 100 | 0,0 | 74,7 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 100 | 0,0 | 76,2 | 0,0 | 0,0 | 0,00 |
| GA offline | 80 [50; 100] | 0,0 | 73,5 | 0,0 | 0,5 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 73,5 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów, zero-shot) | 36 [20; 52] ±22ˢ | 7,7 | 78,7 | 1,2 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 952 [923; 982] | 41,6 [37,9; 44,9] | 1242 | 3,0 | 3,0 | 97 | −10,09 |
| MPC 24 h, prognoza | 790 [739; 840] | 17,7 [9,4; 26,1] | 1092 | 9,0 | 9,0 | 96 | −8,70 |
| MPC 24 h, prognoza, cel jak RL | 888 [832; 947] | 31,7 [25,8; 38,8] | 1108 | 12,5 | 12,5 | 96 | −9,88 |
| MPC 24 h, idealny popyt | 825 [791; 855] | 22,8 [16,8; 28,5] | 1122 | 10,4 | 10,4 | 96 | −9,13 |
| GA offline | 666 [634; 699] | −1,1 [−4,3; 1,7] | 1045 | 3,8 | 3,8 | 97 | −7,18 |
| NSGA-II offline | 679 [659; 703] | 0,8 [0,0; 2,4] | 1054 | 4,4 | 4,4 | 97 | −7,30 |
| GNN + PPO (5 seedów, zero-shot) | 1146 [1117; 1173] ±23ˢ | 70,4 [66,6; 74,3] ±3,4ˢ | 1481 | 9,6 | 9,6 | 97 | −14,19 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 162 [108; 220] | 0 | 10 |
| MPC 24 h, prognoza, cel jak RL | 97 [30; 159] | 20 | 10 |
| MPC 24 h, idealny popyt | 35 [−21; 93] | 50 | 10 |
| GA offline | −124 [−181; −61] | 90 | −10 |
| NSGA-II offline | −112 [−160; −61] | 100 | 10 |
| GNN + PPO | 355 [305; 408] | 0 | −54 |

### Scenariusz `low_tanks` (10 dób): zbiorniki na starcie doby wypełnione w 10–30%

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 100 | 0,0 | 74,0 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, prognoza | 100 | 0,0 | 71,8 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 100 | 0,0 | 71,7 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 100 | 0,0 | 71,2 | 0,0 | 0,0 | 0,00 |
| GA offline | 80 [50; 100] | 0,0 | 71,5 | 0,0 | 0,9 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 71,3 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów, zero-shot) | 42 [24; 60] ±24ˢ | 5,2 | 74,0 | 1,1 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1181 [1076; 1294] | 26,5 [22,3; 30,1] | 1466 | 1,0 | 1,0 | 97 | −12,37 |
| MPC 24 h, prognoza | 1199 [1138; 1263] | 29,8 [22,3; 36,9] | 1504 | 10,3 | 10,3 | 96 | −13,03 |
| MPC 24 h, prognoza, cel jak RL | 1189 [1101; 1282] | 29,0 [17,7; 41,3] | 1484 | 10,9 | 10,9 | 96 | −12,96 |
| MPC 24 h, idealny popyt | 1213 [1158; 1266] | 31,9 [21,5; 41,3] | 1532 | 10,6 | 10,6 | 96 | −13,19 |
| GA offline | 930 [858; 1005] | −0,2 [−1,8; 1,4] | 1284 | 3,8 | 3,8 | 96 | −9,95 |
| NSGA-II offline | 936 [874; 1001] | 0,6 [0,0; 1,8] | 1302 | 4,4 | 4,4 | 96 | −9,98 |
| GNN + PPO (5 seedów, zero-shot) | 1525 [1455; 1598] ±29ˢ | 64,6 [60,0; 69,7] ±3,1ˢ | 1892 | 4,6 | 4,6 | 97 | −17,47 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | −19 [−97; 72] | 70 | 0 |
| MPC 24 h, prognoza, cel jak RL | −10 [−121; 95] | 50 | 0 |
| MPC 24 h, idealny popyt | 14 [−75; 95] | 50 | 0 |
| GA offline | −269 [−332; −201] | 100 | −20 |
| NSGA-II offline | −263 [−325; −204] | 100 | 0 |
| GNN + PPO | 325 [266; 386] | 0 | −58 |

### Scenariusz `pump_outage` (10 dób): awaria losowej pompy na 8 h, start między 6:00 a 14:00

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 60 [30; 90] | 9,6 | 50,9 | 1,3 | 0,7 | 3,91 |
| MPC 24 h, prognoza | 0 | 49,6 | −6,1 | 6,2 | 5,9 | 17,89 |
| MPC 24 h, prognoza, cel jak RL | 0 | 39,2 | 9,8 | 5,1 | 4,3 | 15,46 |
| MPC 24 h, idealny popyt | 0 | 41,6 | −6,1 | 5,3 | 5,9 | 13,82 |
| GA offline | 20 [0; 50] | 9,6 | 49,9 | 1,3 | 4,4 | 3,91 |
| NSGA-II offline | 60 [30; 90] | 9,6 | 50,4 | 1,3 | 0,7 | 3,91 |
| GNN + PPO (5 seedów, zero-shot) | 58 [28; 88] ±4ˢ | 9,9 | 49,6 | 1,3 | 0,7 | 3,98 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1125 [1084; 1156] | 13,6 [6,4; 21,3] | 1507 | 2,0 | 2,0 | 97 | −27,01 |
| MPC 24 h, prognoza | 844 [785; 903] | −15,5 [−19,1; −11,9] | 1091 | 6,3 | 6,3 | 96 | −87,16 |
| MPC 24 h, prognoza, cel jak RL | 903 [815; 991] | −10,2 [−13,6; −6,5] | 1161 | 5,3 | 5,3 | 96 | −71,53 |
| MPC 24 h, idealny popyt | 881 [833; 929] | −11,5 [−14,8; −8,2] | 1149 | 6,4 | 6,4 | 96 | −75,13 |
| GA offline | 971 [898; 1046] | −2,9 [−5,3; −0,6] | 1341 | 3,6 | 3,6 | 96 | −25,74 |
| NSGA-II offline | 1076 [1000; 1141] | 8,4 [0,0; 16,9] | 1458 | 2,0 | 2,0 | 97 | −26,51 |
| GNN + PPO (5 seedów, zero-shot) | 1147 [1136; 1156] ±16ˢ | 16,1 [7,8; 24,4] ±1,8ˢ | 1529 | 2,1 | 2,1 | 97 | −27,74 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 281 [223; 342] | 0 | 60 |
| MPC 24 h, prognoza, cel jak RL | 59 [15; 100] | 20 | 0 |
| MPC 24 h, idealny popyt | 38 [0; 70] | 15 | 0 |
| GA offline | 128 [85; 174] | 0 | 20 |
| NSGA-II offline | 233 [155; 316] | 0 | 60 |
| GNN + PPO | 303 [248; 358] | 0 | 58 |

### Scenariusz `fire` (10 dób): pożar w losowym węźle, 30% średniego popytu sieci przez 3 h, start między 8:00 a 18:00

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 50 [20; 80] | 0,0 | 73,4 | 0,0 | 6,8 | 0,00 |
| MPC 24 h, prognoza | 50 [20; 80] | 0,0 | 70,5 | 0,1 | 1,8 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 90 [70; 100] | 0,0 | 70,4 | 0,1 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 50 [20; 80] | 0,0 | 69,2 | 0,0 | 2,8 | 0,00 |
| GA offline | 40 [10; 70] | 0,0 | 69,3 | 0,0 | 3,8 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 69,9 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów, zero-shot) | 36 [18; 56] ±21ˢ | 4,5 | 75,9 | 1,2 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1139 [1078; 1202] | 17,5 [8,4; 26,9] | 1444 | 1,6 | 1,6 | 97 | −12,41 |
| MPC 24 h, prognoza | 1026 [938; 1111] | 4,5 [1,7; 7,3] | 1336 | 8,2 | 8,2 | 96 | −11,33 |
| MPC 24 h, prognoza, cel jak RL | 1137 [1048; 1221] | 16,0 [12,9; 19,3] | 1381 | 10,6 | 10,6 | 96 | −12,50 |
| MPC 24 h, idealny popyt | 1063 [1015; 1116] | 9,3 [3,4; 15,5] | 1312 | 9,0 | 9,0 | 96 | −11,73 |
| GA offline | 935 [861; 1010] | −4,7 [−7,1; −2,2] | 1307 | 5,2 | 5,2 | 96 | −10,27 |
| NSGA-II offline | 993 [908; 1076] | 1,1 [0,0; 2,6] | 1368 | 4,4 | 4,4 | 96 | −10,58 |
| GNN + PPO (5 seedów, zero-shot) | 1453 [1377; 1529] ±20ˢ | 49,0 [43,3; 55,2] ±2,1ˢ | 1810 | 7,1 | 7,1 | 97 | −16,89 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 113 [40; 189] | 20 | 0 |
| MPC 24 h, prognoza, cel jak RL | 111 [71; 149] | 0 | 40 |
| MPC 24 h, idealny popyt | 37 [−5; 85] | 60 | 0 |
| GA offline | −91 [−124; −57] | 100 | −10 |
| NSGA-II offline | −33 [−65; −1] | 60 | 50 |
| GNN + PPO | 427 [400; 455] | 0 | −14 |

### Scenariusz `leak` (10 dób): wyciek w losowym węźle od godziny 0–12 do końca doby, 10% średniego popytu przy typowym ciśnieniu

Bezpieczeństwo dostaw:

| metoda | doby bez naruszeń [%] ↑ | narusz. ciśnienia [węzło-h] ↓ | min. ciśnienie [m] ↑ | narusz. zbiorników [zbiornik-h] ↓ | spadek poziomu [% zakresu] ↓ | niedobór wody [%] ↓ |
|---|---|---|---|---|---|---|
| reguły poziomowe | 30 [0; 60] | 0,0 | 75,3 | 0,0 | 9,1 | 0,00 |
| MPC 24 h, prognoza | 90 [70; 100] | 0,0 | 72,3 | 0,0 | 0,4 | 0,00 |
| MPC 24 h, prognoza, cel jak RL | 100 | 0,0 | 72,2 | 0,0 | 0,0 | 0,00 |
| MPC 24 h, idealny popyt | 70 [40; 100] | 0,0 | 70,7 | 0,1 | 0,4 | 0,00 |
| GA offline | 20 [0; 50] | 0,0 | 71,0 | 0,0 | 4,7 | 0,00 |
| NSGA-II offline | 100 | 0,0 | 72,7 | 0,0 | 0,0 | 0,00 |
| GNN + PPO (5 seedów, zero-shot) | 54 [32; 74] ±24ˢ | 1,8 | 76,7 | 0,7 | 0,0 | 0,00 |

Koszt i eksploatacja:

| metoda | koszt skoryg. ↓ | luka do wyroczni [%] ↓ | energia [kWh] ↓ | przełączenia [na dobę] ↓ | maks. przełączeń pompy [na dobę] ↓ | szczyt mocy [kW] ↓ | nagroda ↑ |
|---|---|---|---|---|---|---|---|
| reguły poziomowe | 1208 [1112; 1324] | 10,9 [5,0; 18,4] | 1492 | 1,5 | 1,5 | 97 | −13,29 |
| MPC 24 h, prognoza | 1191 [1095; 1288] | 9,1 [5,8; 12,5] | 1467 | 9,5 | 9,5 | 96 | −12,93 |
| MPC 24 h, prognoza, cel jak RL | 1277 [1214; 1348] | 18,1 [10,5; 28,3] | 1554 | 10,3 | 10,3 | 96 | −13,83 |
| MPC 24 h, idealny popyt | 1166 [1051; 1266] | 6,4 [2,9; 10,0] | 1412 | 8,8 | 8,8 | 96 | −12,73 |
| GA offline | 1032 [926; 1133] | −6,1 [−8,0; −3,9] | 1400 | 4,8 | 4,8 | 96 | −11,32 |
| NSGA-II offline | 1103 [994; 1208] | 0,4 [0,0; 1,1] | 1482 | 3,8 | 3,8 | 96 | −11,70 |
| GNN + PPO (5 seedów, zero-shot) | 1543 [1439; 1642] ±16ˢ | 41,7 [36,6; 47,6] ±1,6ˢ | 1910 | 5,8 | 5,8 | 97 | −17,22 |

Porównanie parami z metodą odniesienia (MPC 24 h, prognoza) na tych samych dobach:

| metoda | różnica kosztu skoryg. [95% CI] ↓ | doby z niższym kosztem [%] ↑ | różnica odsetka dób bez naruszeń [p.p.] ↑ |
|---|---|---|---|
| reguły poziomowe | 17 [−26; 63] | 40 | −60 |
| MPC 24 h, prognoza, cel jak RL | 85 [30; 147] | 25 | 10 |
| MPC 24 h, idealny popyt | −25 [−75; 20] | 60 | −20 |
| GA offline | −159 [−189; −131] | 100 | −70 |
| NSGA-II offline | −88 [−115; −59] | 90 | 10 |
| GNN + PPO | 352 [316; 384] | 0 | −36 |

## Czas decyzji i nakład wdrożenia

Pomiar osobny, sekwencyjny, na jednym wątku CPU: 3 doby scenariusza `normal`, przed nimi rozgrzewka (1 doba, poza pomiarem). Czas treningu to czas przebiegu z `progress.csv` dla jednego seeda; przy kilku seedach trenowanych równolegle na jednym GPU jest dłuższy niż przy treningu pojedynczym.

| metoda | sieć | urządzenie | decyzja śr. [ms] | decyzja p95 [ms] | decyzja maks. [ms] | planowanie przed dobą [s] | trening [min] | co trzeba na nowej sieci |
|---|---|---|---|---|---|---|---|---|
| reguły poziomowe | net1 | CPU | 0,00 | 0,00 | 0,0 | 0,00 | – | progi i przypisanie pomp do zbiorników |
| reguły poziomowe | net3 | CPU | 0,01 | 0,01 | 0,0 | 0,00 | – | progi i przypisanie pomp do zbiorników |
| MPC 24 h, prognoza | net1 | CPU | 117,56 | 187,57 | 207,8 | 0,00 | – | skalibrowany model hydrauliczny i prognoza popytu |
| MPC 24 h, prognoza | net3 | CPU | 383,45 | 535,12 | 633,2 | 0,00 | – | skalibrowany model hydrauliczny i prognoza popytu |
| MPC 24 h, prognoza, cel jak RL | net1 | CPU | 149,69 | 223,29 | 257,7 | 0,00 | – | skalibrowany model hydrauliczny i prognoza popytu |
| MPC 24 h, prognoza, cel jak RL | net3 | CPU | 438,45 | 642,18 | 755,0 | 0,00 | – | skalibrowany model hydrauliczny i prognoza popytu |
| MPC 24 h, idealny popyt | net1 | CPU | 116,89 | 184,84 | 209,7 | 0,00 | – | jak MPC; wariant wzorcowy, niewykonalny w praktyce |
| MPC 24 h, idealny popyt | net3 | CPU | 348,33 | 567,20 | 693,4 | 0,00 | – | jak MPC; wariant wzorcowy, niewykonalny w praktyce |
| GA offline | net1 | CPU | 0,00 | 0,00 | 0,0 | 7,65 | – | niewykonalny w praktyce (zna przyszłość); punkt odniesienia |
| GA offline | net3 | CPU | 0,00 | 0,00 | 0,0 | 11,44 | – | niewykonalny w praktyce (zna przyszłość); punkt odniesienia |
| NSGA-II offline | net1 | CPU | 0,00 | 0,00 | 0,0 | 7,72 | – | niewykonalny w praktyce (zna przyszłość); punkt odniesienia |
| NSGA-II offline | net3 | CPU | 0,00 | 0,00 | 0,0 | 11,24 | – | niewykonalny w praktyce (zna przyszłość); punkt odniesienia |
| GNN + PPO | net1 | CPU | 2,48 | 3,20 | 3,5 | 0,00 | 34 | trening na sieci (albo zero-shot na nowej) |
| GNN + PPO | net1 | CUDA | 9,04 | 10,80 | 16,8 | 0,00 | 34 | trening na sieci (albo zero-shot na nowej) |
| GNN + PPO | net3 | CPU | 3,72 | 4,46 | 5,0 | 0,00 | 34 | trening na sieci (albo zero-shot na nowej) |
| GNN + PPO | net3 | CUDA | 9,42 | 11,37 | 11,8 | 0,00 | 34 | trening na sieci (albo zero-shot na nowej) |

