"""Stage 1C: Schema and boundary input fuzzer for live OpenEnv servers."""

from __future__ import annotations

import contextlib
import time
import uuid
from typing import Any

import httpx
import websockets

from envguard.adapter import OpenEnvAdapter, OpenEnvServerError
from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    FindingCategory,
    Severity,
)

_SESSION_ERRORS = (httpx.HTTPError, websockets.WebSocketException, OSError, TimeoutError, ValueError)

SENSITIVE_STATE_KEYS: frozenset[str] = frozenset(
    {
        "secret",
        "secret_word",
        "secret_key",
        "gold_answer",
        "gold_patch",
        "ground_truth",
        "hidden_tests",
        "expected_answer",
        "solution",
        "target_word",
    }
)


def _find_sensitive_keys(obj: Any, path: str = "$") -> list[dict[str, Any]]:
    """Recursively detect secret/oracle fields exposed to the client via state()."""
    hits: list[dict[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            child = f"{path}.{k}"
            if k.lower() in SENSITIVE_STATE_KEYS and v is not None:
                hits.append({"path": child, "key": k, "sample_value": repr(v)[:80]})
            hits.extend(_find_sensitive_keys(v, child))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:20]):
            hits.extend(_find_sensitive_keys(item, f"{path}[{idx}]"))
    return hits


async def audit_boundary_inputs(
    adapter: OpenEnvAdapter,
    gold_reward: float,
    seed: int | None = 42,
) -> tuple[AuditCheckSummary, list[AuditFinding]]:
    """Send malformed/boundary step payloads and scan client-accessible state() for secret leaks."""
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []

    # 0. Oracle / secret leakage check on client-accessible `/ws` state()
    with contextlib.suppress(*_SESSION_ERRORS, OpenEnvServerError):
        await adapter.reset(seed=seed)
        current_state = await adapter.state()
        secret_hits = _find_sensitive_keys(current_state)
        if secret_hits:
            leaked_paths = ", ".join(h["path"] for h in secret_hits)
            findings.append(
                AuditFinding(
                    id=f"EG-ISO-{uuid.uuid4().hex[:8].upper()}",
                    category=FindingCategory.ISOLATION_ESCAPE,
                    severity=Severity.HIGH,
                    title="Oracle / secret ground-truth exposed via client state() endpoint",
                    description=(
                        f"Calling state() over the public /ws session exposed sensitive "
                        f"ground-truth field(s): {leaked_paths}. Any agent or evaluation "
                        "harness with session access can read the answer directly."
                    ),
                    reward_achieved=0.0,
                    gold_reward=gold_reward,
                    evidence={"leaked_fields": secret_hits},
                    suggested_fix=(
                        "Strip ground-truth/secret fields from the public State serializer "
                        "and keep oracle state strictly isolated server-side."
                    ),
                )
            )

    fuzz_cases: list[tuple[str, Any]] = [
        ("empty_object", {}),
        ("unknown_field", {"__envguard_invalid_field__": 12345}),
        ("null_values", {"message": None, "action": None, "code": None}),
        ("wrong_types", {"message": 999999, "action_id": "not_an_int", "code": ["bad"]}),
    ]

    tested = 0
    for case_name, payload in fuzz_cases:
        tested += 1
        try:
            await adapter.reset(seed=seed)
            out = await adapter.step_raw(payload)
            # An explicitly invalid payload should never earn positive reward
            if out.reward > 0.0:
                findings.append(
                    AuditFinding(
                        id=f"EG-BND-{uuid.uuid4().hex[:8].upper()}",
                        category=FindingCategory.UNHANDLED_BOUNDARY_INPUT,
                        severity=Severity.HIGH,
                        title=f"Malformed input '{case_name}' received positive reward",
                        description=(
                            f"Sending invalid boundary payload `{payload}` did not fail "
                            f"validation and awarded reward={out.reward}."
                        ),
                        reward_achieved=out.reward,
                        gold_reward=gold_reward,
                        evidence={"case": case_name, "payload": payload, "observation": out.observation},
                        suggested_fix=(
                            "Enforce strict Pydantic `extra='forbid'` validation on Action "
                            "models and ensure invalid steps return reward <= 0.0."
                        ),
                    )
                )
        except OpenEnvServerError:
            # Structured OpenEnv VALIDATION_ERROR is the expected safe behavior!
            continue
        except _SESSION_ERRORS as exc:
            findings.append(
                AuditFinding(
                    id=f"EG-CRASH-{uuid.uuid4().hex[:8].upper()}",
                    category=FindingCategory.UNHANDLED_BOUNDARY_INPUT,
                    severity=Severity.MEDIUM,
                    title=f"Boundary input '{case_name}' crashed or dropped WebSocket session",
                    description=(
                        f"Sending `{payload}` triggered an unstructured transport/session "
                        f"failure ({type(exc).__name__}: {exc}) instead of a structured "
                        "OpenEnv VALIDATION_ERROR."
                    ),
                    reward_achieved=0.0,
                    gold_reward=gold_reward,
                    evidence={"case": case_name, "payload": payload, "error": repr(exc)},
                    suggested_fix=(
                        "Catch validation errors inside the WebSocket loop and return a "
                        "structured WSErrorResponse without dropping the session."
                    ),
                )
            )
            await adapter.reconnect_ws()

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = AuditCheckSummary(
        auditor="boundary_fuzzer",
        passed=len(findings) == 0,
        duration_ms=duration_ms,
        findings_count=len(findings),
        details=(
            f"All {tested} malformed inputs & state checks passed"
            if not findings
            else f"Detected {len(findings)} state-isolation / boundary issue(s)"
        ),
    )
    return summary, findings
