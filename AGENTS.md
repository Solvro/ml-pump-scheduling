# Agenci Claude Code w tym repo

Opis konfiguracji Claude Code dla zespołu i instrukcja uruchomienia na nowym komputerze. Zasady pracy
z kodem są w [CLAUDE.md](CLAUDE.md); obowiązują każdego agenta, także z innych narzędzi, które czytają ten plik.

## Nowy komputer

Cała konfiguracja jest w repo (`.claude/`), więc po sklonowaniu działa bez kopiowania plików.

1. Zainstaluj [Claude Code](https://code.claude.com/docs), [uv](https://docs.astral.sh/uv/), git
   i [GitHub CLI](https://cli.github.com/). Na Windows polecamy Git for Windows (Git Bash).
2. `gh auth login` (potrzebne do `/issue`).
3. Sklonuj repo i w jego katalogu głównym uruchom `uv sync`, a potem `claude`. Uruchamiaj Claude Code zawsze z katalogu głównego.
4. Zaakceptuj zaufanie do katalogu: bez tego Claude Code pomija uprawnienia `allow` z repo.
5. Jeśli Claude Code działał już w tym katalogu, zanim pojawił się w nim `.claude/agents/`, uruchom go ponownie.
6. Sprawdź listy: `/agents` (4 agentów), `/hooks` (3 zdarzenia), a po wpisaniu `/` skille `experiment`, `bench` i `issue`.
7. Przetestuj hooki (niżej).

Nie ma w repo: `outputs/` (checkpointy i wyniki) oraz `.local/`. Pełny benchmark z GNN wymaga skopiowania
`outputs/gnn_ppo_net3/seed*/` z maszyny, na której trenowano. Własne ustawienia trzymaj
w `.claude/settings.local.json` (poza gitem).

## Agenci (`.claude/agents/`)

| agent | rola | model | zapis | CLAUDE.md w kontekście |
|---|---|---|---|---|
| `implementer` | wdraża gotowy plan: kod, config, dokumentacja, weryfikacja skryptem jednorazowym | Sonnet | tak | tak |
| `reviewer` | recenzja zmian i druga opinia o planach, ze świeżym kontekstem | Opus | nie | tak |
| `results-analyst` | co wynika z benchmarku i eksperymentów, co jest szumem | Opus | nie | nie, własny wyciąg |
| `researcher` | literatura i rekomendacja podejścia | Opus | `docs/research/` | nie, własny wyciąg |

„Nie” w kolumnie zapisu oznacza brak narzędzi Edit i Write oraz zakaz w prompcie. `reviewer` i `results-analyst`
mają Basha, więc nie jest to twarda blokada. Do szukania w kodzie służy wbudowany Explore z modelem Haiku.

Claude dobiera agentów sam. Można też poprosić wprost, np. „niech `reviewer` oceni ten plan”.

## Skille (`.claude/skills/`)

| skill | co robi |
|---|---|
| `/experiment <hipoteza>` | wcześniejsze próby → hipoteza i próg → pytanie o zgodę na trening na tym komputerze → pilotaż → 5 seedów → ocena → [dziennik](docs/experiments/README.md) |
| `/bench [smoke]` | kontrola przed startem, benchmark, streszczenie; publikacja tylko za zgodą |
| `/issue <nr>` | issue → plan do akceptacji → implementacja → recenzja → dokumentacja |

`experiment/digest.py` skraca `progress.csv` i `eval.csv` do kilku linii na przebieg. Działa też bez Claude Code:
`uv run --no-project python .claude/skills/experiment/digest.py outputs/<eksperyment>/seed*`.

## Hooki (`.claude/hooks/guard.py`, włączane w `.claude/settings.json`)

| kiedy | co | skutek |
|---|---|---|
| przed komendą | benchmark w trakcie treningu, trening w trakcie benchmarku albo oba w jednym poleceniu (`report_only=true` przechodzi) | blokada |
| po edycji | wywołanie `getnodevalues_numpy` / `getlinkvalues_numpy` | ostrzeżenie |
| po edycji | `*_FEATURES` inne niż w ostatnim commicie | ostrzeżenie, raz na sesję |
| koniec odpowiedzi | zmieniono `src/`, a `docs/` nie | przypomnienie, raz na sesję |

Hooki widzą tylko to, co robi Claude Code: nie zatrzymają benchmarku uruchomionego ręcznie w terminalu.
Zmian w `src/` zrobionych przez Basha (np. `sed`) też nie zauważą. `settings.json` dodatkowo blokuje
`pip install` i zawsze pyta o `git commit`, `git push` i publikację raportu benchmarku (`publish=`).

### Test hooków

W jednym terminalu uruchom `uv run scripts/train.py` (przerwiesz go po teście przez Ctrl+C). W tym czasie
poproś Claude'a o `uv run scripts/benchmark.py name=smoke days_limit=1`. Polecenie ma zostać zablokowane
z komunikatem „Trwa trening”.

Hooki sprawdzono na Linuksie. **Na Windows wykrywanie procesów (PowerShell, `Get-CimInstance`) nie było
jeszcze testowane**, więc zrób tam ten test przy pierwszym uruchomieniu.

## Zmiany w konfiguracji

- Nowy agent lub skill tylko dla powtarzalnej pracy, której nie obsługują obecne.
- `results-analyst` i `researcher` nie czytają CLAUDE.md. Gdy zmieniają się metryki, protokół albo lista
  odrzuconych rozwiązań, popraw też ich prompty.
- Nie ma osobnego agenta do treningów: proces w tle sam wznawia rozmowę, a logi skraca skrypt.
