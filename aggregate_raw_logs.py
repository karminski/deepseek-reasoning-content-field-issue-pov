#!/usr/bin/env python3
"""Aggregate benchmark raw request/response logs for DeepSeek reasoning PoV.

Input:
- .kimi-benchmark/subject-raw-requests.jsonl
- .kimi-benchmark/subject-raw-responses.jsonl
- .kimi-benchmark/subject-context.jsonl (optional, used to flag persisted bad assistant rows)

Output:
- terminal summary by benchmark_subject_http_step
- optional aggregated JSONL with one record per step
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DSML_INVOKE_RE = re.compile(r"<[^>]*DSML[^>]*invoke\s+name=\"([^\"]+)\"", re.IGNORECASE)


@dataclass
class ToolCallParts:
    index: int
    id: str = ""
    name: str = ""
    arguments: str = ""


@dataclass
class ResponseStep:
    step: str
    chunks: int = 0
    response_ids: set[str] = field(default_factory=set)
    reasoning: str = ""
    content: str = ""
    finish_reasons: list[str] = field(default_factory=list)
    usage: dict[str, Any] | None = None
    tool_calls: dict[int, ToolCallParts] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)

    @property
    def structured_tool_names(self) -> list[str]:
        return [tc.name for _, tc in sorted(self.tool_calls.items()) if tc.name]

    @property
    def dsml_tool_names(self) -> list[str]:
        return DSML_INVOKE_RE.findall(self.content)

    @property
    def tool_names(self) -> list[str]:
        return self.structured_tool_names or self.dsml_tool_names

    @property
    def has_dsml(self) -> bool:
        return "DSML" in self.content

    def to_json(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "chunks": self.chunks,
            "response_ids": sorted(self.response_ids),
            "reasoning_content": self.reasoning,
            "content": self.content,
            "finish_reasons": self.finish_reasons,
            "usage": self.usage,
            "structured_tool_calls": [
                {
                    "index": tc.index,
                    "id": tc.id,
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for _, tc in sorted(self.tool_calls.items())
            ],
            "dsml_tool_names": self.dsml_tool_names,
            "errors": self.errors,
        }


@dataclass
class ContextBadAssistant:
    message_index: int
    tool_names: list[str]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                rows.append({"_decode_error": str(e), "_line_no": line_no})
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def _step_sort_key(step: str) -> tuple[int, str]:
    try:
        return int(step), step
    except ValueError:
        return 10**9, step


def _step_from_row(row: dict[str, Any], fallback: int) -> str:
    step = row.get("benchmark_subject_http_step")
    return str(step) if step is not None and str(step) else f"unknown-{fallback}"


def _append_tool_delta(step: ResponseStep, tool_delta: dict[str, Any]) -> None:
    idx = int(tool_delta.get("index") or 0)
    tc = step.tool_calls.setdefault(idx, ToolCallParts(index=idx))
    if tool_delta.get("id"):
        tc.id = str(tool_delta["id"])
    fn = tool_delta.get("function")
    if isinstance(fn, dict):
        if fn.get("name"):
            tc.name = str(fn["name"])
        if fn.get("arguments"):
            tc.arguments += str(fn["arguments"])


def load_requests(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for fallback, row in enumerate(_load_jsonl(path), 1):
        step = _step_from_row(row, fallback)
        payload = row.get("payload")
        if isinstance(payload, dict):
            out[step] = payload
    return out


def load_responses(path: Path) -> dict[str, ResponseStep]:
    grouped: dict[str, ResponseStep] = {}
    fallback = 0
    for row in _load_jsonl(path):
        fallback += 1
        step_name = _step_from_row(row, fallback)
        step = grouped.setdefault(step_name, ResponseStep(step=step_name))
        step.chunks += 1

        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        if payload.get("id"):
            step.response_ids.add(str(payload["id"]))
        if isinstance(payload.get("usage"), dict):
            step.usage = payload["usage"]
        if row.get("event") == "error":
            step.errors.append(payload)
            continue

        for choice in payload.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            if choice.get("finish_reason"):
                step.finish_reasons.append(str(choice["finish_reason"]))
            delta = choice.get("delta")
            message = choice.get("message")
            if isinstance(delta, dict):
                part = delta
            elif isinstance(message, dict):
                part = message
            else:
                part = {}
            if isinstance(part.get("reasoning_content"), str):
                step.reasoning += part["reasoning_content"]
            if isinstance(part.get("content"), str):
                step.content += part["content"]
            for tool_delta in part.get("tool_calls") or []:
                if isinstance(tool_delta, dict):
                    _append_tool_delta(step, tool_delta)
    return grouped


def latest_context_bad_assistants(path: Path) -> list[ContextBadAssistant]:
    latest: list[dict[str, Any]] = []
    for row in _load_jsonl(path):
        if row.get("type") == "context_snapshot" and isinstance(row.get("messages"), list):
            latest = [m for m in row["messages"] if isinstance(m, dict)]

    bad: list[ContextBadAssistant] = []
    for i, msg in enumerate(latest):
        if msg.get("role") != "assistant":
            continue
        tool_names: list[str] = []
        for tc in msg.get("tool_calls") or []:
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                name = tc["function"].get("name")
                if name:
                    tool_names.append(str(name))
        if not tool_names:
            continue
        content = msg.get("content")
        has_think = False
        if isinstance(content, list):
            has_think = any(isinstance(p, dict) and p.get("type") == "think" for p in content)
        if not has_think:
            bad.append(ContextBadAssistant(message_index=i, tool_names=tool_names))
    return bad


def aggregate_records(
    requests: dict[str, dict[str, Any]],
    responses: dict[str, ResponseStep],
) -> list[dict[str, Any]]:
    steps = sorted(set(requests) | set(responses), key=_step_sort_key)
    records: list[dict[str, Any]] = []
    for step in steps:
        response = responses.get(step)
        records.append(
            {
                "step": step,
                "request": requests.get(step),
                "response": response.to_json() if response else None,
            }
        )
    return records


def print_summary(
    requests: dict[str, dict[str, Any]],
    responses: dict[str, ResponseStep],
    bad_context: list[ContextBadAssistant],
) -> None:
    print("== Summary ==")
    print(f"raw_requests: {len(requests)}")
    print(f"raw_response_steps: {len(responses)}")
    with_reasoning = sum(bool(s.reasoning.strip()) for s in responses.values())
    with_structured_tools = sum(bool(s.structured_tool_names) for s in responses.values())
    print(f"response_steps_with_reasoning: {with_reasoning}")
    print(f"response_steps_with_structured_tool_calls: {with_structured_tools}")
    print(f"response_steps_with_dsml_content: {sum(s.has_dsml for s in responses.values())}")
    print(f"context_bad_assistants: {len(bad_context)}")
    for bad in bad_context:
        print(f"  messages[{bad.message_index}] tools={bad.tool_names}")
    print()


def print_step_table(
    requests: dict[str, dict[str, Any]],
    responses: dict[str, ResponseStep],
) -> None:
    print("== Step Table ==")
    for step in sorted(set(requests) | set(responses), key=_step_sort_key):
        req = requests.get(step) or {}
        resp = responses.get(step)
        msg_count = len(req.get("messages") or []) if isinstance(req.get("messages"), list) else 0
        tool_count = len(req.get("tools") or []) if isinstance(req.get("tools"), list) else 0
        if resp is None:
            print(
                f"step={step:>3} request_messages={msg_count:>4} "
                f"request_tools={tool_count:>3} no_response"
            )
            continue
        finish = ",".join(dict.fromkeys(resp.finish_reasons)) or "-"
        structured = bool(resp.structured_tool_names)
        print(
            f"step={step:>3} request_messages={msg_count:>4} request_tools={tool_count:>3} "
            f"chunks={resp.chunks:>5} reasoning_chars={len(resp.reasoning):>5} "
            f"content_chars={len(resp.content):>5} structured_tools={structured!s:<5} "
            f"dsml={resp.has_dsml!s:<5} finish={finish:<10} tools={resp.tool_names}"
        )
    print()


def write_aggregated_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "benchmark",
        type=Path,
        help="Benchmark sandbox root or .kimi-benchmark directory.",
    )
    parser.add_argument(
        "--requests",
        type=Path,
        default=None,
        help="Override raw requests JSONL.",
    )
    parser.add_argument(
        "--responses",
        type=Path,
        default=None,
        help="Override raw responses JSONL.",
    )
    parser.add_argument(
        "--context",
        type=Path,
        default=None,
        help="Override subject context JSONL.",
    )
    parser.add_argument(
        "--write-aggregated",
        action="store_true",
        help="Write aggregated-raw-steps.jsonl next to the benchmark logs.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Override aggregate output path.")
    args = parser.parse_args()

    meta_dir = (
        args.benchmark
        if args.benchmark.name == ".kimi-benchmark"
        else args.benchmark / ".kimi-benchmark"
    )
    request_path = args.requests or meta_dir / "subject-raw-requests.jsonl"
    response_path = args.responses or meta_dir / "subject-raw-responses.jsonl"
    context_path = args.context or meta_dir / "subject-context.jsonl"

    if not response_path.is_file():
        raise SystemExit(f"raw response log not found: {response_path}")
    requests = load_requests(request_path)
    responses = load_responses(response_path)
    bad_context = latest_context_bad_assistants(context_path) if context_path.is_file() else []
    records = aggregate_records(requests, responses)

    print(f"request_path: {request_path} exists={request_path.is_file()}")
    print(f"response_path: {response_path}")
    print(f"context_path: {context_path} exists={context_path.is_file()}")
    print()
    print_summary(requests, responses, bad_context)
    print_step_table(requests, responses)

    if args.write_aggregated:
        output = args.output or meta_dir / "aggregated-raw-steps.jsonl"
        write_aggregated_jsonl(records, output)
        print(f"wrote: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
