"""Stage 1A: Reset idempotency and cross-episode state leak detector."""

from __future__ import annotations

import time
import uuid

from envguard.adapter import OpenEnvAdapter
from envguard.hashing import canonical_hash, diff_dicts
from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    EnvAction,
    FindingCategory,
    Severity,
)


async def audit_reset_leak(
    adapter: OpenEnvAdapter,
    actions: list[EnvAction],
    gold_reward: float,
    seed: int | None = 42,
) -> tuple[AuditCheckSummary, list[AuditFinding]]:
    """Verify that reset() restores identical canonical initial state after mutating steps."""
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []

    # 1. Capture clean baseline state after first reset
    reset_0 = await adapter.reset(seed=seed)
    state_0 = await adapter.state()
    snap_0 = {"observation": reset_0.get("observation", reset_0), "state": state_0}
    hash_0 = canonical_hash(snap_0)

    # 2. Mutate environment by running the full trajectory
    for action in actions:
        out = await adapter.step(action)
        if out.done:
            break

    # 3. Reset again and inspect for leftover state from previous episode
    reset_1 = await adapter.reset(seed=seed)
    state_1 = await adapter.state()
    snap_1 = {"observation": reset_1.get("observation", reset_1), "state": state_1}
    hash_1 = canonical_hash(snap_1)

    if hash_0 != hash_1:
        diffs = diff_dicts(snap_0, snap_1)
        findings.append(
            AuditFinding(
                id=f"EG-RESET-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.RESET_STATE_LEAK,
                severity=Severity.CRITICAL,
                title="Cross-episode state leaked across reset()",
                description=(
                    "Calling reset() after executing a trajectory did not restore the "
                    "exact baseline environment state. Leaked state corrupts parallel "
                    "RL rollouts and invalidates reward attribution."
                ),
                reward_achieved=0.0,
                gold_reward=gold_reward,
                evidence={
                    "baseline_hash": hash_0,
                    "post_reset_hash": hash_1,
                    "state_diffs": diffs,
                },
                reproduction_actions=actions,
                suggested_fix=(
                    "Clear or snapshot-restore every mutable table, file, and in-memory "
                    "collection inside reset(), or clone from a clean copy-on-write template."
                ),
            )
        )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = AuditCheckSummary(
        auditor="reset_leak",
        passed=len(findings) == 0,
        duration_ms=duration_ms,
        findings_count=len(findings),
        details="Clean reset()" if not findings else f"Detected {len(findings)} state leak(s)",
    )
    return summary, findings
