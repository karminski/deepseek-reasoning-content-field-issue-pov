#!/usr/bin/env python3
"""Verify whether DeepSeek accepts replayed empty reasoning_content variants.

This script patches an already-captured request JSON, then posts two variants:

1. ``reasoning_content`` as an empty string.
2. ``reasoning_content`` as an empty object.

It is intentionally small and independent from ``pov_chat_replay.py`` so the evidence is easy to
read and rerun.
"""

from __future__ import annotations

import copy
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

_SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_REQUEST_JSON = (
    "./case-2026-04-30T11-00-01-step43/request-step-044.json"
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    if value is not None and value.strip():
        return value.strip()
    return default


def _resolve_script_path(raw: str) -> Path:
    path = Path(raw)
    if path.is_absolute():
        return path
    return (_SCRIPT_DIR / path).resolve()


def _api_key() -> str:
    for name in ("POV_API_KEY", "OPENAI_API_KEY", "BENCHMARK_SUBJECT_API_KEY"):
        value = _env(name)
        if value:
            return value
    print(
        "Missing API key: set POV_API_KEY (or OPENAI_API_KEY / BENCHMARK_SUBJECT_API_KEY).",
        file=sys.stderr,
    )
    raise SystemExit(1)


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    messages = data.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"{path} must contain a messages array")
    return data


def _request_target() -> tuple[str, dict[str, str]]:
    base = _env("POV_BASE_URL") or "https://api.deepseek.com/v1"
    url = f"{base.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "Content-Type": "application/json",
    }
    return url, headers


def _find_patch_index(body: dict[str, Any]) -> int:
    explicit = _env("POV_ECHO_MESSAGE_INDEX")
    messages = body.get("messages")
    if not isinstance(messages, list):
        raise ValueError("request body must contain a messages array")
    if explicit is not None:
        idx = int(explicit)
        if idx < 0 or idx >= len(messages):
            raise ValueError(f"POV_ECHO_MESSAGE_INDEX={idx} outside messages range")
        return idx

    candidates: list[int] = []
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        has_tool_calls = bool(message.get("tool_calls"))
        missing_reasoning = "reasoning_content" not in message
        if message.get("role") == "assistant" and has_tool_calls and missing_reasoning:
            candidates.append(idx)
    if not candidates:
        raise ValueError(
            "No assistant message with tool_calls and missing reasoning_content was found. "
            "Set POV_ECHO_MESSAGE_INDEX to patch a specific message."
        )
    if len(candidates) > 1:
        raise ValueError(
            f"Found multiple patch candidates {candidates}; set POV_ECHO_MESSAGE_INDEX."
        )
    return candidates[0]


def _patched_body(body: dict[str, Any], message_index: int, value: Any) -> dict[str, Any]:
    patched = copy.deepcopy(body)
    messages = patched["messages"]
    message = messages[message_index]
    if not isinstance(message, dict):
        raise ValueError(f"messages[{message_index}] is not an object")
    message["reasoning_content"] = value
    return patched


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _log_dir(request_path: Path) -> Path:
    raw = _env("POV_ECHO_LOG_DIR")
    if raw:
        return _resolve_script_path(raw)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return _SCRIPT_DIR / "reasoning-echo-logs" / f"{request_path.stem}-{stamp}"


def _post_variant(
    *,
    name: str,
    body: dict[str, Any],
    url: str,
    headers: dict[str, str],
    log_dir: Path,
) -> dict[str, Any]:
    request_path = log_dir / f"{name}-request.json"
    response_path = log_dir / f"{name}-response.txt"
    _write_json(request_path, body)
    started = time.perf_counter()
    try:
        response = httpx.post(url, headers=headers, json=body, timeout=120.0)
        elapsed_s = time.perf_counter() - started
        response_text = response.text
        _write_text(response_path, response_text)
        result = {
            "variant": name,
            "status_code": response.status_code,
            "is_success": response.is_success,
            "elapsed_s": elapsed_s,
            "request_path": str(request_path),
            "response_path": str(response_path),
            "response_preview": response_text[:1000],
        }
    except httpx.RequestError as exc:
        elapsed_s = time.perf_counter() - started
        result = {
            "variant": name,
            "status_code": None,
            "is_success": False,
            "elapsed_s": elapsed_s,
            "request_path": str(request_path),
            "response_path": str(response_path),
            "error": f"{type(exc).__name__}: {exc}",
        }
    _write_json(log_dir / f"{name}-result.json", result)
    return result


def _render_summary(console: Console, rows: list[dict[str, Any]], log_dir: Path) -> None:
    table = Table(title="reasoning_content echo validation")
    table.add_column("variant")
    table.add_column("HTTP")
    table.add_column("accepted")
    table.add_column("elapsed")
    table.add_column("preview")
    for row in rows:
        status = str(row.get("status_code"))
        accepted = "yes" if row.get("is_success") else "no"
        preview = str(row.get("response_preview") or row.get("error") or "")
        table.add_row(
            str(row.get("variant")),
            status,
            accepted,
            f"{float(row.get('elapsed_s') or 0):.2f}s",
            preview.replace("\n", " ")[:140],
        )
    console.print(table)
    console.print(Panel.fit(f"[bold]Logs:[/] {log_dir}", border_style="cyan"))


def main() -> int:
    load_dotenv(_SCRIPT_DIR / ".env")
    console = Console()
    request_path = _resolve_script_path(_env("POV_ECHO_REQUEST_JSON") or _DEFAULT_REQUEST_JSON)
    try:
        body = _load_json(request_path)
        message_index = _find_patch_index(body)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Failed to prepare request: {exc}", file=sys.stderr)
        return 1

    log_dir = _log_dir(request_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    url, headers = _request_target()
    console.print(
        Panel.fit(
            f"[bold]POST[/] {url}\n"
            f"[bold]request[/] {request_path}\n"
            f"[bold]patch[/] messages[{message_index}].reasoning_content",
            title="Reasoning Echo Variants",
            border_style="magenta",
        )
    )

    variants = [
        ("empty-string", ""),
        ("empty-object", {}),
    ]
    rows = [
        _post_variant(
            name=name,
            body=_patched_body(body, message_index, value),
            url=url,
            headers=headers,
            log_dir=log_dir,
        )
        for name, value in variants
    ]
    _write_json(
        log_dir / "summary.json",
        {
            "request_path": str(request_path),
            "patched_message_index": message_index,
            "results": rows,
        },
    )
    _render_summary(console, rows, log_dir)
    return 0 if all(row.get("is_success") for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
