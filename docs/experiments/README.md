# Dziennik eksperymentów

Co sprawdziliśmy i co z tego wynikło, także gdy się nie udało. Przed nowym eksperymentem przeczytaj
tabelę, żeby nie powtarzać nieudanych prób.

- Jeden eksperyment = jeden plik `NNN-krotka-nazwa.md` według [szablonu](TEMPLATE.md) i jedna linia w tabeli.
- Hipotezę i próg sukcesu zapisujemy **przed** treningiem i nie zmieniamy ich po zobaczeniu wyników.
- `outputs/` nie jest w gicie, więc najważniejsze liczby muszą być we wpisie.
- Warianty wybieramy na dobach walidacyjnych. Doby testowe liczymy dopiero dla wybranego wariantu.
- W Claude Code cały proces prowadzi `/experiment <opis>`.

Status: ✅ hipoteza potwierdzona, ❌ odrzucona, ➖ nierozstrzygnięta, ⏹ przerwany, ⏳ w toku.

| nr | data | hipoteza | status | wniosek |
|---|---|---|---|---|
| [001](001-pipeline-v2.md) | 2026-12-23 | cztery rozszerzenia naraz (profil, krytyk uprzywilejowany, krytyk kosztu, kształtowanie potencjałem) poprawiają GNN + PPO na Net3 | ⏹ | walidacja 54,7% ± 2,2 (5 seedów, w tym 4 przerwane) wobec ok. 58–59%: brak poprawy, profil nie niesie nowej informacji przy stałej taryfie |
| [002](002-ablacja-poprawek.md) | 2026-12-23 | ablacja pojedynczych zmian z gałęzi gnn_single, 1 seed, 200 tys. kroków | ❌ | żadna zmiana nie przekracza progu (B–E, G: ±1 doba wobec 50/90); min. czas pracy: przełączenia 14,8 → 8,7 za −7 dób; rollout z prognozą szkodzi (37,8% wobec 55,6%) |

## Wcześniejsze próby (przed założeniem dziennika)

Szczegóły i liczby: [strojenie GNN + PPO](../models/gnn_ppo.md#strojenie). Warianty treningu miały po
jednym seedzie i były oceniane na walidacji. Dwa ostatnie wiersze to wyniki testowe
z [benchmarku](../benchmark/results.md) (90 dób na sieć, zero-shot z 5 seedów).

| próba | status | wniosek |
|---|---|---|
| kary za liczbę naruszeń zamiast nagrody środowiska | ✅ | decyduje o wyniku: ok. 6% → ok. 58% dób bez naruszeń, koszt wyższy o ok. 15% |
| stała kara (λ = 1) zamiast Lagrange'a z PID | ❌ | podobny najlepszy wynik, ale walidacja oscyluje między 13% a 56% |
| większy model (`hidden` 128, 6 warstw, `mean_max`) | ❌ | różnica w granicach szumu, zostaje najtańszy model |
| `lr`, GAE λ, `clip`, entropia, kształtowanie, budżet, margines końcowy | ❌ | różnice w granicach szumu; wszystkie warianty zawodzą na tych samych dobach |
| wymuszenie pomp w ostatnich godzinach doby | ❌ | przelewa inne zbiorniki; potrzebny jest lepszy plan od rana |
| MPC z tym samym celem co RL | ❌ | na Net3 tylko 21% dób bez naruszeń; na Net1 pomaga (88%) ([opis](../baselines/mpc.md#cel-jak-w-rl-objective-violations)) |
| zero-shot Net3 → Net1 po treningu na jednej sieci | ❌ | 40% ± 18 dób bez naruszeń i +47% kosztu, gorzej niż reguły |
