---
name: experiment
description: Prowadzi eksperyment RL od hipotezy do wpisu w dzienniku - sprawdzenie wcześniejszych prób, config, pilotaż, 5 seedów, ocena, wniosek. Użyj, gdy użytkownik chce coś wytrenować, dostroić albo porównać warianty treningu.
argument-hint: <opis hipotezy>
allowed-tools: Bash(uv run scripts/train.py *), Bash(uv run --no-project python .claude/skills/experiment/digest.py *)
---

# Eksperyment: $ARGUMENTS

## 1. Czy to już było

Przeczytaj `docs/experiments/README.md` i sekcję „Strojenie” w `docs/models/gnn_ppo.md`. Jeśli podobna próba się nie powiodła, powiedz to użytkownikowi i podaj, co teraz byłoby inne.

## 2. Hipoteza przed treningiem

Skopiuj `docs/experiments/TEMPLATE.md` do `docs/experiments/NNN-krotka-nazwa.md` (kolejny numer) i wypełnij wszystko do sekcji „Przebieg” włącznie z progiem sukcesu i warunkiem przerwania po pilotażu. Progu nie zmieniaj po zobaczeniu wyników. Gdy eksperyment wymaga kodu: plan, `implementer`, `reviewer`. Same nadpisania parametrów zapisz jako `configs/experiment/<nazwa>.yaml` z `# @package _global_` w pierwszej linii i uruchamiaj przez `experiment=<nazwa>`.

## 3. Sprzęt i jedna zgoda

Zespół pracuje na różnych komputerach, więc nie zakładaj GPU. Sprawdź:

```
uv run python -c "import os, torch; c = torch.cuda; print(os.cpu_count(), [(c.get_device_name(i), c.mem_get_info(i)) for i in range(c.device_count())])"
```

Oszacuj czas: na RTX 4070 Ti 500 tys. kroków na Net3 to ok. 15 min dla jednego przebiegu, a 5 równolegle ok. 36 min i ok. 10 GB pamięci GPU. Na CPU trening jest ok. 10× wolniejszy. Dla innego sprzętu podaj szacunek jako niepewny.

**Zapytaj użytkownika, czy można puścić trening na tym komputerze.** Podaj wykryty sprzęt, liczbę przebiegów, szacowany czas pilotażu i całości oraz liczbę przebiegów naraz. Ta zgoda obejmuje pilotaż i 5 seedów. `allowed-tools` przepuszcza trening bez okna uprawnień, więc to pytanie jest jedynym zabezpieczeniem. Bez zgody niczego nie trenuj: podaj gotowe komendy do uruchomienia na innej maszynie i wróć do kroku 5, gdy wyniki będą w `outputs/`.

## 4. Pilotaż, potem 5 seedów

Każdy przebieg uruchom osobnym poleceniem w tle (`run_in_background`), bez `&` i bez odpytywania: koniec procesu sam Cię obudzi.

```
uv run scripts/train.py experiment=<nazwa> seed=0 hydra.run.dir=outputs/<NNN-nazwa>/seed0
```

Po pilotażu (seed 0) uruchom skrót logów i porównaj go z warunkiem przerwania:

```
uv run --no-project python .claude/skills/experiment/digest.py outputs/<NNN-nazwa>/seed*
```

- Warunek przerwania niespełniony: od razu uruchom seedy 1–4 bez ponownego pytania. Naraz tyle, ile mieści pamięć GPU (12 GB to maks. 5, bezpiecznie 4); na CPU po jednym.
- Warunek przerwania spełniony, NaN albo brak uczenia: przerwij, zapisz to w dzienniku i zgłoś.
- Błąd braku pamięci albo prędkość spadła kilkukrotnie: zmniejsz liczbę przebiegów naraz.

W trakcie treningu nie zmieniaj `src/` ani używanych configów. Nie wczytuj `progress.csv` do rozmowy, używaj skrótu.

## 5. Ocena

Strojenie i wybór wariantu opieraj na walidacji (`eval.csv`). Doby testowe licz dopiero dla wybranego wariantu, po zakończeniu treningów, pod nową nazwą benchmarku. Wariant dodaj jako osobną metodę obok dotychczasowej:

```
uv run scripts/benchmark.py name=<NNN-nazwa> +methods.wariant.label=<etykieta> +methods.wariant.kind=RL '+methods.wariant.checkpoints=outputs/<NNN-nazwa>/seed*/best.pt'
```

Raport porównuje parami z `mpc_forecast`. Jeśli są checkpointy `gnn_ppo`, powtórz komendę z `reference=gnn_ppo report_only=true`, żeby porównać wariant z obecną polityką. Jeśli ich nie ma, benchmark ją pominie: napisz we wpisie, że porównania parami z nią brakuje.

Zleć `results-analyst` ocenę: podaj plik hipotezy, ścieżkę wyników i punkt odniesienia.

## 6. Dziennik

Wpisz „Wynik” i „Wniosek” od analityka do pliku eksperymentu i dodaj linię w `docs/experiments/README.md`, także gdy hipoteza upadła albo eksperyment przerwano. `outputs/` nie jest w gicie, więc kluczowe liczby muszą być we wpisie. Jeśli wniosek zmienia domyślne ustawienia lub opis metody, zaktualizuj `docs/models/` i krótko CLAUDE.md. Nie commituj bez zgody.
