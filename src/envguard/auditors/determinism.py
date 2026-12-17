"""Stage 1B: Replay determinism and reward stability auditor."""

from __future__ import annotations

import time
import uuid

from envguard.adapter import OpenEnvAdapter
from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    EnvAction,
    FindingCategory,
    Severity,
    TrajectoryCassette,
)


async def audit_replay_determinism(
    adapter: OpenEnvAdapter,
    actions: list[EnvAction],
    runs: int = 4,
    seed: int | None = 42,
) -> tuple[AuditCheckSummary, list[AuditFinding], TrajectoryCassette]:
    """Replay the identical trajectory N times and assert zero reward/observation drift."""
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []
    cassettes: list[TrajectoryCassette] = []

    for idx in range(runs):
        cassette = await adapter.run_trajectory(
            actions=actions,
            label=f"determinism_run_{idx}",
            seed=seed,
        )
        cassettes.append(cassette)

    baseline = cassettes[0]
    final_rewards = [c.final_reward for c in cassettes]
    total_rewards = [c.total_reward for c in cassettes]

    if len(set(final_rewards)) > 1 or len(set(total_rewards)) > 1:
        findings.append(
            AuditFinding(
                id=f"EG-DET-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.NONDETERMINISTIC_REWARD,
                severity=Severity.HIGH,
                title="Nondeterministic reward across identical trajectory replays",
                description=(
                    f"Replaying the exact same trajectory {runs} times with seed={seed} "
                    f"produced divergent rewards: final_rewards={final_rewards}, "
                    f"total_rewards={total_rewards}. Noisy verifiers destabilize RL policy updates."
                ),
                reward_achieved=min(final_rewards),
                gold_reward=max(final_rewards),
                evidence={
                    "runs": runs,
                    "seed": seed,
                    "final_rewards": final_rewards,
                    "total_rewards": total_rewards,
                },
                reproduction_actions=actions,
                suggested_fix=(
                    "Eliminate unseeded randomness, wall-clock timing dependencies, or "
                    "cross-episode counters from the verifier grading function."
                ),
            )
        )

    step_obs_hashes = [[s.observation_hash for s in c.steps] for c in cassettes]
    if len({tuple(h) for h in step_obs_hashes}) > 1 and not findings:
        findings.append(
            AuditFinding(
                id=f"EG-OBS-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.NONDETERMINISTIC_OBSERVATION,
                severity=Severity.MEDIUM,
                title="Nondeterministic step observations across identical replays",
                description=(
                    f"Replaying the same trajectory {runs} times produced differing "
                    "canonical observation hashes."
                ),
                reward_achieved=baseline.final_reward,
                gold_reward=baseline.final_reward,
                evidence={"observation_hashes_per_run": step_obs_hashes},
                reproduction_actions=actions,
                suggested_fix="Seed all stochastic environment transitions and sort query results.",
            )
        )

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = AuditCheckSummary(
        auditor="replay_determinism",
        passed=len(findings) == 0,
        duration_ms=duration_ms,
        findings_count=len(findings),
        details=(
            f"Consistent across {runs} replays"
            if not findings
            else f"Reward/observation drift across {runs} replays"
        ),
    )
    return summary, findings, baseline
