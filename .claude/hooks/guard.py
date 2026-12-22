"""Hooki Claude Code dla tego repo (konfiguracja: .claude/settings.json, opis: AGENTS.md).

Jeden skrypt na wszystkie zdarzenia, tylko biblioteka standardowa, Linux/macOS/Windows:
- PreToolUse (Bash, PowerShell): blokuje benchmark w trakcie treningu i trening w trakcie benchmarku;
- PostToolUse (Edit, Write): ostrzega przed getterami ``*_numpy`` z epanet-plus i zmianą list ``*_FEATURES``;
- Stop: raz na sesję przypomina o docs/, gdy zmieniono src/.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FEATURES_FILE = "src/pump_scheduling/env/pump_env.py"
FEATURE_LISTS = ("NODE_FEATURES", "EDGE_FEATURES", "GLOBAL_FEATURES")
NUMPY_GETTER = re.compile(r"\bget(?:node|link)values_numpy\s*\(")


def launched(command: str, script: str) -> list[str]:
    """Fragmenty polecenia, które uruchamiają ``scripts/<script>`` przez uv albo pythona."""
    pattern = rf"(?:\buv(?:\.exe)?\s+run|\bpython[\d.]*(?:\.exe)?)\b[^|;&\n]*?scripts[/\\]{re.escape(script)}[^|;&\n]*"
    return re.findall(pattern, command.replace("\\\n", " "))


def process_args() -> list[list[str]]:
    """Argumenty wszystkich procesów."""
    if os.name == "nt":
        query = (
            "[Console]::OutputEncoding=[Text.Encoding]::UTF8; Get-CimInstance Win32_Process -Filter "
            "\"Name LIKE 'python%' OR Name LIKE 'uv%'\" | ForEach-Object { $_.CommandLine }"
        )
        out = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", query], capture_output=True, timeout=20, check=True
        ).stdout.decode("utf-8", "replace")
        return [[a.strip('"') for a in re.findall(r'"[^"]*"|\S+', line)] for line in out.splitlines() if line.strip()]
    if Path("/proc/self/cmdline").exists():
        found = []
        for entry in Path("/proc").glob("[0-9]*/cmdline"):
            try:
                raw = entry.read_bytes()
            except OSError:  # proces zdążył się skończyć
                continue
            found.append([a.decode("utf-8", "replace") for a in raw.split(b"\0") if a])
        return found
    out = subprocess.run(["ps", "-axo", "args="], capture_output=True, text=True, timeout=20, check=True).stdout
    return [line.split() for line in out.splitlines()]


def is_running(script: str) -> bool:
    for args in process_args():
        if not args or not re.match(r"(python|uv)", re.split(r"[/\\]", args[0])[-1].lower()):
            continue
        if any(re.search(rf"(^|[/\\])scripts[/\\]{re.escape(script)}$", a) for a in args[1:]):
            return True
    return False


def pre_tool_use(data: dict) -> dict | None:
    command = data.get("tool_input", {}).get("command") or ""
    # report_only=true tylko składa raport, bez pomiaru czasu.
    benchmarks = [c for c in launched(command, "benchmark.py") if "report_only=true" not in c.lower()]
    reason = None
    trainings = launched(command, "train.py")
    if benchmarks and trainings:
        reason = "Trening i benchmark w jednym poleceniu mogą biec równocześnie. Uruchom je osobno, jedno po drugim."
    elif benchmarks and is_running("train.py"):
        reason = (
            "Trwa trening (scripts/train.py): benchmark zmierzyłby zaburzone czasy decyzji. "
            "Poczekaj na koniec treningu; nie przerywaj go bez zgody użytkownika."
        )
    elif trainings and is_running("benchmark.py"):
        reason = "Trwa benchmark (scripts/benchmark.py): trening zaburzyłby pomiar czasu decyzji. Poczekaj na jego koniec."
    if reason is None:
        return None
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def feature_lists(source: str) -> dict[str, tuple]:
    found = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in FEATURE_LISTS:
            found[node.targets[0].id] = ast.literal_eval(node.value)
    return found


def changed_features(root: Path) -> list[str]:
    """Listy cech, które różnią się od wersji z HEAD."""
    head = subprocess.run(["git", "-C", str(root), "show", f"HEAD:{FEATURES_FILE}"], capture_output=True, timeout=20)
    if head.returncode != 0:
        return []
    try:
        old = feature_lists(head.stdout.decode("utf-8"))
        new = feature_lists((root / FEATURES_FILE).read_text(encoding="utf-8"))
    except (SyntaxError, ValueError):  # plik w trakcie edycji albo lista nie jest literałem
        return []
    return [name for name in FEATURE_LISTS if old.get(name) != new.get(name)]


def state_dir(data: dict) -> Path:
    """Znaczniki sesji (co zmieniono, o czym już przypomniano), poza repo."""
    session = re.sub(r"[^\w-]", "_", str(data.get("session_id", "brak")))
    path = Path(tempfile.gettempdir()) / "pump-scheduling-hooks" / session
    path.mkdir(parents=True, exist_ok=True)
    return path


def post_tool_use(data: dict, root: Path) -> dict | None:
    tool_input = data.get("tool_input", {})
    try:
        relative = Path(tool_input.get("file_path") or "").resolve().relative_to(root).as_posix()
    except ValueError:  # plik spoza repo, np. skrypt jednorazowy
        return None
    state, messages = state_dir(data), []
    if relative.startswith("src/"):
        (state / "src").touch()
    elif relative.startswith("docs/"):
        (state / "docs").touch()
    text = tool_input.get("new_string") or tool_input.get("content") or ""
    if relative.endswith(".py") and NUMPY_GETTER.search(text):
        messages.append(
            f"{relative}: gettery get*values_numpy z epanet-plus gubią pamięć przy każdym wywołaniu (dziesiątki GB "
            "w treningu, MPC i GA). W pętlach użyj wersji listowych, jak _node_values i _link_values w pump_env.py."
        )
    if relative == FEATURES_FILE and not (state / "features_warned").exists():
        changed = changed_features(root)
        if changed:
            (state / "features_warned").touch()
            messages.append(
                f"Zmieniono {', '.join(changed)}: stare checkpointy przestaną się wczytywać. Upewnij się, że to "
                "zamierzone, powiedz o tym użytkownikowi i zaktualizuj opis obserwacji w docs/models/gnn_ppo.md i CLAUDE.md."
            )
    if not messages:
        return None
    return {"hookSpecificOutput": {"hookEventName": "PostToolUse", "additionalContext": "\n".join(messages)}}


def stop(data: dict, root: Path) -> dict | None:
    state = state_dir(data)
    if data.get("stop_hook_active") or not (state / "src").exists():
        return None
    if (state / "docs").exists() or (state / "docs_reminded").exists():
        return None
    status = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "src"], capture_output=True, timeout=20)
    if status.returncode == 0 and not status.stdout.strip():  # zmiany wycofane albo już zacommitowane
        return None
    (state / "docs_reminded").touch()
    return {
        "decision": "block",
        "reason": "W tej sesji zmieniono src/, a docs/ nie. Jeśli zmieniło się działanie, zaktualizuj właściwy dokument "
        "w docs/. Jeśli nie ma czego aktualizować albo praca jeszcze trwa, napisz to jednym zdaniem i zakończ.",
    }


def main() -> None:
    data = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    root = Path(__file__).resolve().parents[2]
    event = data.get("hook_event_name")
    if event == "PreToolUse":
        result = pre_tool_use(data)
    elif event == "PostToolUse":
        result = post_tool_use(data, root)
    elif event == "Stop":
        result = stop(data, root)
    else:
        result = None
    if result is not None:
        sys.stdout.write(json.dumps(result))  # ASCII: niezależne od strony kodowej konsoli


if __name__ == "__main__":
    main()
