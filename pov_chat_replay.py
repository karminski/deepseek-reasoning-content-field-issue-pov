#!/usr/bin/env python3
"""POST a captured OpenAI-compatible ``chat.completions`` request JSON from the bundled case.

Default: ``case-2026-04-30T11-00-01-step43/request-step-043.json`` (repeat to estimate how
often the model returns ``tool_calls`` without ``reasoning_content``). Override with
``POV_REQUEST_JSON``. Loads ``.env`` from this script's directory.

Env: see ``.env.example``. Official DeepSeek docs:
https://api-docs.deepseek.com/quick_start/pricing
https://api-docs.deepseek.com/guides/thinking_mode
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue as queue_lib
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

_SCRIPT_DIR = Path(__file__).resolve().parent
_DEFAULT_REQUEST_JSON = "./case-2026-04-30T11-00-01-step43/request-step-043.json"


def _env(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    if v is not None and str(v).strip():
        return str(v).strip()
    return default


def _int_env(name: str, default: int) -> int:
    raw = _env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        print(f"Invalid int for {name}={raw!r}, using default {default}", file=sys.stderr)
        return default


def _api_key() -> str:
    for k in ("POV_API_KEY", "OPENAI_API_KEY", "BENCHMARK_SUBJECT_API_KEY"):
        v = _env(k)
        if v:
            return v
    print(
        "Missing API key: set POV_API_KEY (or OPENAI_API_KEY / BENCHMARK_SUBJECT_API_KEY) in .env",
        file=sys.stderr,
    )
    sys.exit(1)
    raise AssertionError


def _append_badge(
    line: Text,
    label: str,
    value: str,
    *,
    style: str,
    bracket_style: str = "dim",
) -> None:
    line.append("[", style=bracket_style)
    line.append(f"{label}: {value}", style=style)
    line.append("] ", style=bracket_style)


def _resolve_script_path(raw: str) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else _SCRIPT_DIR / p


def _load_request_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"request JSON must contain an object: {path}")
    if not isinstance(data.get("messages"), list):
        raise ValueError(f"request JSON must contain a messages list: {path}")
    return data


def _print_generation_diagnosis(console: Console, r: httpx.Response) -> None:
    """Inspect a generation response for the suspected illegal shape."""
    diag = _diagnose_generation_response(r)
    if not diag.get("parsed"):
        console.print("[yellow]Could not parse response JSON for generation diagnosis.[/]")
        return

    has_tool_calls = bool(diag["has_tool_calls"])
    has_reasoning = bool(diag["has_reasoning"])
    is_bad_generation = bool(diag["is_bad_generation"])
    badge_style = "bold white on red" if is_bad_generation else "bold white on green"

    line = Text()
    _append_badge(
        line,
        "generated_tool_calls",
        "yes" if has_tool_calls else "no",
        style=badge_style,
    )
    _append_badge(
        line,
        "reasoning_content",
        "present" if has_reasoning else "missing",
        style=badge_style,
    )
    tool_names = diag.get("tool_names")
    if isinstance(tool_names, list) and tool_names:
        _append_badge(line, "tool_names", ", ".join(map(str, tool_names)), style="bright_blue")
    border_style = "red" if is_bad_generation else "green"
    console.print(Panel.fit(line, border_style=border_style))


def _diagnose_generation_response(r: httpx.Response) -> dict[str, Any]:
    """Return structured diagnosis for JSON or SSE chat completion responses."""
    try:
        data = r.json()
        source = "json"
    except ValueError:
        data = _aggregate_sse_response_text(r.text)
        if data is None:
            return {
                "parsed": False,
                "status_code": r.status_code,
                "source": "unparsed",
                "is_bad_generation": False,
            }
        source = "sse"
    choices = data.get("choices") if isinstance(data, dict) else None
    msg = None
    finish_reason = None
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict) and isinstance(first.get("message"), dict):
            msg = first["message"]
            finish_reason = first.get("finish_reason")
    if not isinstance(msg, dict):
        return {
            "parsed": False,
            "status_code": r.status_code,
            "source": source,
            "is_bad_generation": False,
        }

    tool_calls = msg.get("tool_calls")
    has_tool_calls = isinstance(tool_calls, list) and bool(tool_calls)
    reasoning = str(msg.get("reasoning_content") or "")
    content = str(msg.get("content") or "")
    has_reasoning = bool(reasoning.strip())
    is_bad_generation = has_tool_calls and not has_reasoning
    names: list[str] = []
    if isinstance(tool_calls, list) and tool_calls:
        for tc in tool_calls:
            if isinstance(tc, dict):
                fn = tc.get("function")
                if isinstance(fn, dict) and fn.get("name"):
                    names.append(str(fn["name"]))
    return {
        "parsed": True,
        "status_code": r.status_code,
        "source": source,
        "response_id": data.get("id") if isinstance(data, dict) else None,
        "model": data.get("model") if isinstance(data, dict) else None,
        "finish_reason": finish_reason,
        "has_tool_calls": has_tool_calls,
        "has_reasoning": has_reasoning,
        "is_bad_generation": is_bad_generation,
        "tool_names": names,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
    }


def _aggregate_sse_response_text(text: str) -> dict[str, Any] | None:
    """Convert an SSE chat.completion.chunk stream into a ChatCompletion-like dict."""
    role: str | None = None
    content = ""
    reasoning = ""
    finish_reason: str | None = None
    tool_calls: dict[int, dict[str, Any]] = {}
    response_id: str | None = None
    model: str | None = None

    saw_chunk = False
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            chunk = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if not isinstance(chunk, dict):
            continue
        saw_chunk = True
        response_id = response_id or (str(chunk.get("id")) if chunk.get("id") else None)
        model = model or (str(chunk.get("model")) if chunk.get("model") else None)
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            if delta.get("role"):
                role = str(delta["role"])
            if isinstance(delta.get("content"), str):
                content += delta["content"]
            if isinstance(delta.get("reasoning_content"), str):
                reasoning += delta["reasoning_content"]
            for tc_delta in delta.get("tool_calls") or []:
                if isinstance(tc_delta, dict):
                    _merge_tool_call_delta(tool_calls, tc_delta)

    if not saw_chunk:
        return None

    message: dict[str, Any] = {"role": role or "assistant"}
    if content:
        message["content"] = content
    if reasoning:
        message["reasoning_content"] = reasoning
    if tool_calls:
        message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
    return {
        "id": response_id,
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
    }


def _merge_tool_call_delta(
    tool_calls: dict[int, dict[str, Any]],
    delta: dict[str, Any],
) -> None:
    idx = int(delta.get("index") or 0)
    target = tool_calls.setdefault(
        idx,
        {"index": idx, "type": "function", "function": {"name": "", "arguments": ""}},
    )
    if delta.get("id"):
        target["id"] = delta["id"]
    if delta.get("type"):
        target["type"] = delta["type"]
    fn_delta = delta.get("function")
    if not isinstance(fn_delta, dict):
        return
    fn = target.setdefault("function", {"name": "", "arguments": ""})
    if not isinstance(fn, dict):
        return
    if isinstance(fn_delta.get("name"), str):
        fn["name"] = fn_delta["name"]
    if isinstance(fn_delta.get("arguments"), str):
        fn["arguments"] = str(fn.get("arguments") or "") + fn_delta["arguments"]


def main() -> int:
    load_dotenv(_SCRIPT_DIR / ".env")
    console = Console(stderr=False)

    request_json = _env("POV_REQUEST_JSON") or _DEFAULT_REQUEST_JSON
    request_path = _resolve_script_path(request_json)
    try:
        body = _load_request_json(request_path)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        print(f"Failed to load request JSON ({request_path}): {e}", file=sys.stderr)
        return 1
    repeat = max(1, _int_env("POV_REPEAT", 100))
    if repeat > 1:
        return _post_body_repeated(console, body, repeat=repeat, request_path=request_path)
    return _post_body(console, body, diagnose_generation=True)


def _post_body(console: Console, body: dict[str, Any], *, diagnose_generation: bool) -> int:
    url, headers = _request_target()
    model = body.get("model")
    max_c = body.get("max_context")
    reff = body.get("reasoning_effort")
    think = body.get("thinking")
    console.print(
        f"[bold]POST[/] {url} [bold]model=[/]{model!r} [bold]max_context=[/]{max_c!s} "
        f"[bold]reasoning_effort=[/]{reff!s} [bold]thinking=[/]{think!s}"
    )
    try:
        r = httpx.post(url, headers=headers, json=body, timeout=120.0)
    except httpx.RequestError as e:
        print(f"HTTP error: {e}", file=sys.stderr)
        return 1

    console.print(f"[bold]HTTP[/] {r.status_code}")
    if diagnose_generation:
        _print_generation_diagnosis(console, r)
    txt = r.text
    if len(txt) > 8000:
        console.print(txt[:8000] + "\n[dim]... (truncated)[/]")
    else:
        console.print(txt)
    return 0 if r.is_success else 1


def _request_target() -> tuple[str, dict[str, str]]:
    base = _env("POV_BASE_URL") or "https://api.deepseek.com/v1"
    url = f"{base.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {_api_key()}", "Content-Type": "application/json"}
    return url, headers


def _repeat_log_dir(request_path: Path) -> Path:
    raw = _env("POV_REPEAT_LOG_DIR")
    if raw:
        return _resolve_script_path(raw)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return _SCRIPT_DIR / "pov-repeat-logs" / f"{request_path.stem}-{stamp}"


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _empty_repeat_stats(
    repeat: int,
    request_path: Path,
    log_dir: Path,
    parallel: int,
) -> dict[str, Any]:
    return {
        "repeat": repeat,
        "parallel": parallel,
        "http_success": 0,
        "http_error": 0,
        "tool_calls": 0,
        "reasoning_present": 0,
        "bad_generation": 0,
        "request_path": str(request_path),
        "log_dir": str(log_dir),
    }


def _update_repeat_stats(stats: dict[str, Any], record: dict[str, Any]) -> None:
    status_code = record.get("status_code")
    diag = record.get("diagnosis")
    diag = diag if isinstance(diag, dict) else {}
    if isinstance(status_code, int) and 200 <= status_code < 300:
        stats["http_success"] += 1
    else:
        stats["http_error"] += 1
    if diag.get("has_tool_calls"):
        stats["tool_calls"] += 1
    if diag.get("has_reasoning"):
        stats["reasoning_present"] += 1
    if diag.get("is_bad_generation"):
        stats["bad_generation"] += 1


def _run_repeat_round(
    *,
    round_no: int,
    worker_id: int,
    body: dict[str, Any],
    url: str,
    headers: dict[str, str],
    log_dir_str: str,
) -> dict[str, Any]:
    log_dir = Path(log_dir_str)
    prefix = f"round-{round_no:03d}"
    start = time.perf_counter()
    _write_json(log_dir / f"{prefix}-request.json", body)
    try:
        r = httpx.post(url, headers=headers, json=body, timeout=120.0)
        response_text = r.text
        diag = _diagnose_generation_response(r)
        status_code: int | None = r.status_code
        error = None
    except httpx.RequestError as e:
        response_text = ""
        diag = {
            "parsed": False,
            "status_code": None,
            "source": "request_error",
            "is_bad_generation": False,
        }
        status_code = None
        error = f"{type(e).__name__}: {e}"

    (log_dir / f"{prefix}-response.txt").write_text(response_text, encoding="utf-8")
    elapsed_s = time.perf_counter() - start
    record = {
        "round": round_no,
        "worker_id": worker_id,
        "ts": datetime.now(UTC).isoformat(),
        "elapsed_s": elapsed_s,
        "status_code": status_code,
        "error": error,
        "diagnosis": diag,
    }
    _write_json(log_dir / f"{prefix}-diagnosis.json", record)
    return record


def _repeat_worker(
    worker_id: int,
    rounds: list[int],
    body: dict[str, Any],
    url: str,
    headers: dict[str, str],
    log_dir_str: str,
    queue: Any,
) -> list[dict[str, Any]]:
    started = time.perf_counter()
    queue.put(
        {
            "event": "worker_start",
            "worker_id": worker_id,
            "total": len(rounds),
            "ts": datetime.now(UTC).isoformat(),
        }
    )
    rows: list[dict[str, Any]] = []
    for round_no in rounds:
        record = _run_repeat_round(
            round_no=round_no,
            worker_id=worker_id,
            body=body,
            url=url,
            headers=headers,
            log_dir_str=log_dir_str,
        )
        rows.append(record)
        diag = record.get("diagnosis") or {}
        queue.put(
            {
                "event": "round_done",
                "worker_id": worker_id,
                "round": round_no,
                "status_code": record.get("status_code"),
                "elapsed_s": record.get("elapsed_s"),
                "has_tool_calls": diag.get("has_tool_calls"),
                "has_reasoning": diag.get("has_reasoning"),
                "is_bad_generation": diag.get("is_bad_generation"),
                "tool_names": diag.get("tool_names") or [],
            }
        )
    queue.put(
        {
            "event": "worker_done",
            "worker_id": worker_id,
            "elapsed_s": time.perf_counter() - started,
        }
    )
    return rows


def _split_rounds(repeat: int, parallel: int) -> list[list[int]]:
    buckets: list[list[int]] = [[] for _ in range(parallel)]
    for idx, round_no in enumerate(range(1, repeat + 1)):
        buckets[idx % parallel].append(round_no)
    return [bucket for bucket in buckets if bucket]


def _post_body_repeated(
    console: Console,
    body: dict[str, Any],
    *,
    repeat: int,
    request_path: Path,
) -> int:
    url, headers = _request_target()
    log_dir = _repeat_log_dir(request_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    parallel = max(1, min(_int_env("POV_PARALLEL", 1), repeat))
    console.print(
        Panel.fit(
            f"[bold]Repeat mode[/] POV_REPEAT={repeat}\n"
            f"POV_PARALLEL={parallel}\n"
            f"request={request_path}\n"
            f"logs={log_dir}",
            border_style="magenta",
        )
    )

    stats = _empty_repeat_stats(repeat, request_path, log_dir, parallel)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    if parallel > 1:
        rows = _post_body_repeated_parallel(
            console,
            body,
            repeat,
            request_path,
            log_dir,
            url,
            headers,
        )
        for record in rows:
            _update_repeat_stats(stats, record)
        stats["bad_generation_rate"] = stats["bad_generation"] / repeat if repeat > 0 else 0.0
        stats["elapsed_s"] = time.perf_counter() - started
        _write_json(log_dir / "summary.json", {"stats": stats, "rounds": rows})
        _print_repeat_summary(console, stats, repeat, log_dir)
        return 0

    for i in range(1, repeat + 1):
        record = _run_repeat_round(
            round_no=i,
            worker_id=1,
            body=body,
            url=url,
            headers=headers,
            log_dir_str=str(log_dir),
        )
        rows.append(record)
        _update_repeat_stats(stats, record)
        diag = record.get("diagnosis") or {}
        status_code = record.get("status_code")

        tool_names = diag.get("tool_names") or []
        console.print(
            f"[{i:03d}/{repeat:03d}] status={status_code} "
            f"tool_calls={diag.get('has_tool_calls')} "
            f"reasoning={diag.get('has_reasoning')} "
            f"bad={diag.get('is_bad_generation')} tools={tool_names}"
        )

    stats["bad_generation_rate"] = (
        stats["bad_generation"] / repeat if repeat > 0 else 0.0
    )
    stats["elapsed_s"] = time.perf_counter() - started
    _write_json(log_dir / "summary.json", {"stats": stats, "rounds": rows})
    _print_repeat_summary(console, stats, repeat, log_dir)
    return 0


def _post_body_repeated_parallel(
    console: Console,
    body: dict[str, Any],
    repeat: int,
    request_path: Path,
    log_dir: Path,
    url: str,
    headers: dict[str, str],
) -> list[dict[str, Any]]:
    parallel = max(1, min(_int_env("POV_PARALLEL", 1), repeat))
    chunks = _split_rounds(repeat, parallel)
    manager = mp.Manager()
    queue = manager.Queue()
    rows: list[dict[str, Any]] = []
    total_done = 0
    worker_done = 0

    progress = Progress(
        SpinnerColumn(),
        TextColumn("[bold]{task.fields[label]}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    )
    with progress:
        total_task = progress.add_task("total", total=repeat, label="total")
        worker_tasks: dict[int, TaskID] = {}
        with ProcessPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(_repeat_worker, idx, chunk, body, url, headers, str(log_dir), queue)
                for idx, chunk in enumerate(chunks, 1)
            ]
            while worker_done < len(futures):
                try:
                    event = queue.get(timeout=0.2)
                except queue_lib.Empty:
                    for future in futures:
                        if future.done():
                            exc = future.exception()
                            if exc is not None:
                                raise exc from None
                    continue
                kind = event.get("event")
                worker_id = int(event.get("worker_id") or 0)
                if kind == "worker_start":
                    task = progress.add_task(
                        f"worker-{worker_id}",
                        total=int(event.get("total") or 0),
                        label=f"worker-{worker_id}",
                    )
                    worker_tasks[worker_id] = task
                elif kind == "round_done":
                    total_done += 1
                    task = worker_tasks.get(worker_id)
                    if task is not None:
                        progress.advance(task)
                    progress.advance(total_task)
                    console.print(
                        f"[worker-{worker_id}] round={event.get('round')} "
                        f"status={event.get('status_code')} "
                        f"elapsed={float(event.get('elapsed_s') or 0):.2f}s "
                        f"tool_calls={event.get('has_tool_calls')} "
                        f"reasoning={event.get('has_reasoning')} "
                        f"bad={event.get('is_bad_generation')} "
                        f"tools={event.get('tool_names')}"
                    )
                elif kind == "worker_done":
                    worker_done += 1
                    console.print(
                        f"[worker-{worker_id}] done "
                        f"elapsed={float(event.get('elapsed_s') or 0):.2f}s"
                    )
            for future in futures:
                rows.extend(future.result())

    rows.sort(key=lambda r: int(r.get("round") or 0))
    _write_json(
        log_dir / "parallel-summary.json",
        {
            "request_path": str(request_path),
            "repeat": repeat,
            "parallel": parallel,
            "total_done": total_done,
        },
    )
    return rows


def _print_repeat_summary(
    console: Console,
    stats: dict[str, Any],
    repeat: int,
    log_dir: Path,
) -> None:
    console.print(
        Panel.fit(
            f"[bold]Bad generations:[/] {stats['bad_generation']}/{repeat} "
            f"([red]{stats['bad_generation_rate']:.2%}[/])\n"
            f"[bold]Tool-call rounds:[/] {stats['tool_calls']}/{repeat}\n"
            f"[bold]Reasoning present rounds:[/] {stats['reasoning_present']}/{repeat}\n"
            f"[bold]Elapsed:[/] {float(stats.get('elapsed_s') or 0):.2f}s\n"
            f"[bold]Logs:[/] {log_dir}",
            border_style="red" if stats["bad_generation"] else "green",
            title="Repeat Summary",
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
