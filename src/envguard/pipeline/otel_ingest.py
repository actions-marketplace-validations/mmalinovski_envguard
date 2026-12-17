"""OpenTelemetry GenAI production trace ingester (OTLP JSON -> normalized EnvAction traces)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from envguard.models import EnvAction


class TraceToolCall(BaseModel):
    span_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    error: bool = False


class IngestedTrace(BaseModel):
    """Normalized production agent execution trace extracted from OpenTelemetry GenAI spans."""

    trace_id: str
    user_prompt: str = ""
    outcome: Literal["success", "failure", "escalated"] = "success"
    feedback_score: float | None = None
    tool_calls: list[TraceToolCall] = Field(default_factory=list)

    def to_env_actions(self, append_submit: bool = True) -> list[EnvAction]:
        actions = [
            EnvAction(
                surface="openenv_ws",
                tool_name=call.tool_name,
                arguments=call.arguments,
            )
            for call in self.tool_calls
        ]
        if append_submit and (not actions or actions[-1].tool_name != "submit_task"):
            actions.append(EnvAction(surface="openenv_ws", tool_name="submit_task", arguments={}))
        return actions


def _extract_attr_value(val_obj: Any) -> Any:
    """Decode OTLP AnyValue dicts (`{"stringValue": ...}`, `{"intValue": ...}`) or raw primitives."""
    if not isinstance(val_obj, dict):
        return val_obj
    if "stringValue" in val_obj:
        return val_obj["stringValue"]
    if "intValue" in val_obj:
        return int(val_obj["intValue"])
    if "doubleValue" in val_obj:
        return float(val_obj["doubleValue"])
    if "boolValue" in val_obj:
        return bool(val_obj["boolValue"])
    return val_obj


def _parse_attributes(raw_attrs: Any) -> dict[str, Any]:
    if isinstance(raw_attrs, dict):
        return dict(raw_attrs)
    if isinstance(raw_attrs, list):
        parsed: dict[str, Any] = {}
        for item in raw_attrs:
            if isinstance(item, dict) and "key" in item:
                parsed[str(item["key"])] = _extract_attr_value(item.get("value"))
        return parsed
    return {}


def _maybe_json(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def ingest_otel_payload(payload: dict[str, Any]) -> list[IngestedTrace]:
    """Parse OTLP JSON (`resourceSpans[].scopeSpans[].spans[]`) into normalized IngestedTrace objects."""
    spans_by_trace: dict[str, list[dict[str, Any]]] = {}

    # Support standard OTLP JSON envelope as well as flat `{"spans": [...]}` exports
    raw_spans: list[dict[str, Any]] = []
    if "resourceSpans" in payload:
        for res_span in payload.get("resourceSpans", []):
            for scope_span in res_span.get("scopeSpans", []):
                raw_spans.extend(scope_span.get("spans", []))
    elif "spans" in payload:
        raw_spans.extend(payload.get("spans", []))

    for span in raw_spans:
        if not isinstance(span, dict):
            continue
        tid = str(span.get("traceId") or span.get("trace_id") or "default_trace")
        spans_by_trace.setdefault(tid, []).append(span)

    traces: list[IngestedTrace] = []
    for trace_id, spans in spans_by_trace.items():
        # Preserve chronological span order
        spans_sorted = sorted(
            spans,
            key=lambda s: int(s.get("startTimeUnixNano", s.get("start_time_ns", 0)) or 0),
        )
        user_prompt = ""
        outcome: Literal["success", "failure", "escalated"] = "success"
        feedback_score: float | None = None
        tool_calls: list[TraceToolCall] = []

        for span in spans_sorted:
            attrs = _parse_attributes(span.get("attributes", []))
            status_code = str((span.get("status") or {}).get("code", "")).upper()

            if not user_prompt:
                prompt_val = (
                    attrs.get("gen_ai.prompt")
                    or attrs.get("gen_ai.input.messages")
                    or attrs.get("agent.task")
                )
                if isinstance(prompt_val, str) and prompt_val:
                    user_prompt = prompt_val

            if attrs.get("envguard.outcome") in ("success", "failure", "escalated"):
                outcome = attrs["envguard.outcome"]
            elif status_code in ("STATUS_CODE_ERROR", "ERROR", "2"):
                outcome = "failure"

            if "envguard.feedback_score" in attrs:
                feedback_score = float(attrs["envguard.feedback_score"])

            op_name = str(attrs.get("gen_ai.operation.name", ""))
            tool_name = attrs.get("gen_ai.tool.name")
            if tool_name or op_name == "execute_tool":
                raw_args = _maybe_json(attrs.get("gen_ai.tool.call.arguments", {}))
                args_dict = raw_args if isinstance(raw_args, dict) else {}
                raw_result = _maybe_json(attrs.get("gen_ai.tool.call.result"))
                tool_calls.append(
                    TraceToolCall(
                        span_id=str(span.get("spanId") or span.get("span_id") or ""),
                        tool_name=str(tool_name or span.get("name", "")),
                        arguments=args_dict,
                        result=raw_result,
                        error=status_code in ("STATUS_CODE_ERROR", "ERROR", "2"),
                    )
                )

        traces.append(
            IngestedTrace(
                trace_id=trace_id,
                user_prompt=user_prompt,
                outcome=outcome,
                feedback_score=feedback_score,
                tool_calls=tool_calls,
            )
        )

    return traces


def ingest_otel_file(path: Path) -> list[IngestedTrace]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    return ingest_otel_payload(raw)
