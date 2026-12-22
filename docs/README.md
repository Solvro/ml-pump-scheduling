# Dokumentacja

Opis funkcjonalności repozytorium. Każdy obszar ma osobny podfolder.

- [baselines/](baselines/README.md): metody odniesienia, z którymi porównujemy podejścia RL:
  reguły poziomowe zbiorników, MPC z horyzontem 24 h, GA i NSGA-II offline.
- [benchmark/](benchmark/README.md): wspólny protokół oceny wszystkich metod: metryki i ich hierarchia,
  scenariusze testowe (doby ekstremalne, awarie), statystyka, uruchamianie; ostatnie wyniki
  w [benchmark/results.md](benchmark/results.md).
- [models/](models/gnn_ppo.md): modele RL; na razie polityka GNN trenowana PPO na jednej sieci (Net3).
- [research/](research/gnn_rl.md): przeglądy literatury: GNN + RL do sterowania pompami, ograniczenia w RL (kara, Lagrange) i strojenie PPO.
- [experiments/](experiments/README.md): dziennik eksperymentów: hipoteza, konfiguracja, wynik i wniosek, także z nieudanych prób.
