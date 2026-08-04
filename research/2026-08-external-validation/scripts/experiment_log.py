#!/usr/bin/env python3
"""Append-only experiment runner and generated registry for the recovery series.

Usage:
    python experiment_log.py refresh
    python experiment_log.py run --experiment-id <id> --output-dir <path> -- <command> [args...]

The runner deliberately records no environment variables.  Arguments that look
like credentials are redacted before they are written to disk.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "experiment-log"
EVENTS_PATH = LOG_DIR / "runs.jsonl"
REGISTRY_PATH = LOG_DIR / "registry.json"
MARKDOWN_PATH = LOG_DIR / "README.md"
RUN_LOG_DIR = LOG_DIR / "process-logs"
CURATION_PATH = LOG_DIR / "curation.json"

PRIMARY_REPORT_ORDER = (
    "selection.json",
    "training_report.json",
    "test_results.json",
    "results.json",
    "metrics.json",
    "oof_results.json",
    "frozen_candidate.json",
    "result_commit.json",
    "error_analysis.json",
    "early_stop_report.json",
    "aborted_run_report.json",
    "rddist_development_results.json",
    "rddist_development_metrics.json",
    "precommit.json",
    "manifest.json",
    "parity.json",
)

HASHED_SUFFIXES = {".json", ".csv", ".md", ".txt"}
SENSITIVE_ARG = re.compile(
    r"(?i)(password|passwd|secret|token|cookie|session|api[-_]?key|private[-_]?key)"
)
SAFE_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT).as_posix()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(value, dict):
        return None, f"top-level JSON is {type(value).__name__}, expected object"
    return value, None


def choose_primary(paths: Iterable[Path]) -> Path | None:
    by_name = {path.name: path for path in paths}
    for name in PRIMARY_REPORT_ORDER:
        if name in by_name:
            return by_name[name]
    return next(iter(sorted(paths)), None)


def find_experiment_name(report: dict[str, Any] | None, directory: Path) -> str:
    if report:
        for key in ("experiment", "candidate_id", "model", "name"):
            value = report.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return directory.name


def find_admission(report: dict[str, Any] | None) -> bool | None:
    if not report:
        return None
    for key, value in report.items():
        if (key.endswith("_admitted") or key in {"admitted", "accepted"}) and isinstance(
            value, bool
        ):
            return value
    return None


def infer_state(directory: Path, primary: Path | None, report: dict[str, Any] | None) -> str:
    name = directory.name.lower()
    primary_name = primary.name if primary else ""
    admission = find_admission(report)
    if admission is True:
        return "admitted_development"
    if admission is False:
        return "rejected_development"
    if "aborted" in primary_name:
        return "aborted"
    if "early_stop" in primary_name:
        return "stopped_by_rule"
    if "future-locked" in name or "multiclinic250" in name:
        return "sealed_not_run"
    if primary is None:
        return "missing_structured_report"
    if primary_name == "precommit.json":
        return "precommitted"
    if "fold" in name:
        return "completed_supporting_fold"
    if "audit" in name or "onnx-candidate" in name:
        return "completed_artifact_stage"
    return "completed"


def metric_block(report: dict[str, Any] | None) -> dict[str, Any]:
    if not report:
        return {}
    candidates: list[Any] = [
        report.get("selected", {}).get("development_metrics")
        if isinstance(report.get("selected"), dict)
        else None,
        report.get("best_result", {}).get("combined_metrics")
        if isinstance(report.get("best_result"), dict)
        else None,
        report.get("test_metrics"),
        report.get("metrics"),
        report.get("development_metrics"),
    ]
    for candidate in candidates:
        if isinstance(candidate, dict) and any(
            key in candidate
            for key in ("accuracy", "balanced_accuracy", "macro_f1", "malignant_sensitivity")
        ):
            return {
                key: candidate[key]
                for key in (
                    "support",
                    "accuracy",
                    "balanced_accuracy",
                    "macro_f1",
                    "malignant_sensitivity",
                )
                if key in candidate
            }
    return {}


def scan_entry(directory: Path) -> dict[str, Any]:
    files = sorted(path for path in directory.rglob("*") if path.is_file())
    json_paths = [path for path in files if path.suffix.lower() == ".json"]
    primary = choose_primary(json_paths)
    report, parse_error = load_json(primary) if primary else (None, None)
    artifacts = []
    for path in files:
        item: dict[str, Any] = {"path": relative(path), "size_bytes": path.stat().st_size}
        if path.suffix.lower() in HASHED_SUFFIXES:
            item["sha256"] = sha256(path)
        artifacts.append(item)
    latest_mtime = max((path.stat().st_mtime for path in files), default=directory.stat().st_mtime)
    entry: dict[str, Any] = {
        "id": directory.name,
        "date": directory.parent.name.removeprefix("recovery-"),
        "directory": relative(directory),
        "experiment": find_experiment_name(report, directory),
        "state": infer_state(directory, primary, report),
        "last_artifact_at": datetime.fromtimestamp(latest_mtime, timezone.utc).isoformat(
            timespec="seconds"
        ),
        "primary_report": relative(primary) if primary else None,
        "primary_report_sha256": sha256(primary) if primary else None,
        "metrics": metric_block(report),
        "artifact_count": len(artifacts),
        "artifacts": artifacts,
    }
    admission = find_admission(report)
    if admission is not None:
        entry["admitted"] = admission
    if parse_error:
        entry["parse_error"] = parse_error
    if report:
        for key in ("dataset_role", "selection_set", "labels_used_for_candidate_selection"):
            if key in report:
                entry[key] = report[key]
    return entry


def read_curation() -> dict[str, dict[str, Any]]:
    if not CURATION_PATH.exists():
        return {}
    value = json.loads(CURATION_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"{CURATION_PATH} must contain a JSON object")
    return {str(key): item for key, item in value.items() if isinstance(item, dict)}


def read_events() -> list[dict[str, Any]]:
    if not EVENTS_PATH.exists():
        return []
    events = []
    for line_number, line in enumerate(
        EVENTS_PATH.read_text(encoding="utf-8").splitlines(), start=1
    ):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            events.append({"line": line_number, "status": "invalid_event", "error": str(exc)})
            continue
        events.append(value)
    return events


def percent(value: Any) -> str:
    return f"{100.0 * float(value):.2f}%" if isinstance(value, (int, float)) else "—"


def write_registry() -> dict[str, Any]:
    directories = sorted(
        directory
        for recovery_root in ROOT.glob("recovery-????-??-??")
        if recovery_root.is_dir()
        for directory in recovery_root.iterdir()
        if directory.is_dir()
    )
    curation = read_curation()
    entries = []
    for directory in directories:
        entry = scan_entry(directory)
        override = curation.get(entry["id"])
        if override:
            entry["curation"] = override
            if isinstance(override.get("state"), str):
                entry["state"] = override["state"]
            if isinstance(override.get("summary"), str):
                entry["summary"] = override["summary"]
        entries.append(entry)
    state_counts: dict[str, int] = {}
    for entry in entries:
        state_counts[entry["state"]] = state_counts.get(entry["state"], 0) + 1
    registry = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "scope": "Every immediate experiment or artifact-stage directory under recovery-YYYY-MM-DD",
        "integrity_scope": (
            "SHA-256 is computed for structured .json/.csv/.md/.txt artifacts; "
            "binary hashes remain in their canonical reports or curation evidence"
        ),
        "entry_count": len(entries),
        "state_counts": dict(sorted(state_counts.items())),
        "event_count": len(read_events()),
        "entries": entries,
    }
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    REGISTRY_PATH.write_text(
        json.dumps(registry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# Журнал экспериментов",
        "",
        "Это сгенерированный индекс всех каталогов `recovery-YYYY-MM-DD/*`. "
        "Первичные отчёты и их SHA-256 остаются источником истины; "
        "ручное редактирование этого файла запрещено.",
        "",
        (
            f"Обновлено: `{registry['generated_at']}`. "
            f"Записей: `{len(entries)}`. "
            f"Событий запуска: `{registry['event_count']}`."
        ),
        "",
        "| Дата | ID | Состояние | Эксперимент | Accuracy | Balanced | Sens | Первичный отчёт |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for entry in entries:
        metrics = entry["metrics"]
        report = f"`{entry['primary_report']}`" if entry["primary_report"] else "—"
        experiment = str(entry["experiment"]).replace("|", "\\|")
        lines.append(
            f"| {entry['date']} | `{entry['id']}` | `{entry['state']}` | {experiment} | "
            f"{percent(metrics.get('accuracy'))} | {percent(metrics.get('balanced_accuracy'))} | "
            f"{percent(metrics.get('malignant_sensitivity'))} | {report} |"
        )
    lines.extend(
        [
            "",
            "## Правило для следующих запусков",
            "",
            "Запускать новый процесс через:",
            "",
            "```bash",
            "python experiment_log.py run --experiment-id <id> "
            "--output-dir recovery-YYYY-MM-DD/<id> -- <command> [args...]",
            "```",
            "",
            "Средство запуска до старта добавляет событие `running` в `runs.jsonl`, "
            "после завершения — `completed`, `failed` или `interrupted`, "
            "сохраняет объединённый stdout/stderr и пересобирает этот индекс. "
            "Переменные окружения не записываются; похожие на секреты аргументы редактируются.",
        ]
    )
    MARKDOWN_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return registry


def redact_command(command: list[str]) -> list[str]:
    redacted: list[str] = []
    redact_next = False
    for argument in command:
        if redact_next:
            redacted.append("<redacted>")
            redact_next = False
            continue
        if "=" in argument:
            key, _ = argument.split("=", 1)
            if SENSITIVE_ARG.search(key):
                redacted.append(f"{key}=<redacted>")
                continue
        redacted.append(argument)
        if argument.startswith("-") and SENSITIVE_ARG.search(argument):
            redact_next = True
    return redacted


def append_event(event: dict[str, Any]) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with EVENTS_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def git_state() -> dict[str, Any]:
    def capture(*args: str) -> str | None:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    status = capture("status", "--porcelain")
    return {
        "commit": capture("rev-parse", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def run_logged(args: argparse.Namespace) -> int:
    if not SAFE_ID.fullmatch(args.experiment_id):
        raise SystemExit("experiment-id must match [a-zA-Z0-9][a-zA-Z0-9._-]{0,127}")
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise SystemExit("missing command after --")
    output_dir = (ROOT / args.output_dir).resolve()
    process: subprocess.Popen[str] | None = None
    try:
        output_dir.relative_to(ROOT)
    except ValueError as exc:
        raise SystemExit("output-dir must stay inside the repository") from exc
    output_dir.mkdir(parents=True, exist_ok=True)
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{args.experiment_id}"
    process_log = RUN_LOG_DIR / f"{run_id}.log"
    redacted_command = redact_command(command)
    common = {
        "schema_version": 1,
        "run_id": run_id,
        "experiment_id": args.experiment_id,
        "output_dir": relative(output_dir),
        "cwd": relative(ROOT),
        "command": redacted_command,
        "process_log": relative(process_log),
        "git": git_state(),
    }
    append_event({**common, "timestamp": utc_now(), "status": "running"})
    return_code = 130
    status = "interrupted"
    try:
        with process_log.open("w", encoding="utf-8") as log_handle:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_handle.write(line)
                log_handle.flush()
            return_code = process.wait()
            status = "completed" if return_code == 0 else "failed"
    except KeyboardInterrupt:
        if process is not None:
            process.terminate()
            process.wait()
    finally:
        append_event({**common, "timestamp": utc_now(), "status": status, "exit_code": return_code})
        write_registry()
    return return_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    subparsers.add_parser("refresh", help="rebuild registry.json and README.md")
    run_parser = subparsers.add_parser(
        "run", help="run a command with an append-only start/end event"
    )
    run_parser.add_argument("--experiment-id", required=True)
    run_parser.add_argument("--output-dir", required=True)
    run_parser.add_argument("command", nargs=argparse.REMAINDER)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.action == "refresh":
        registry = write_registry()
        print(
            json.dumps(
                {"registry": relative(REGISTRY_PATH), "entries": registry["entry_count"]}, indent=2
            )
        )
        return 0
    return run_logged(args)


if __name__ == "__main__":
    raise SystemExit(main())
