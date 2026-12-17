"""Stage 3: Gold-trajectory mutation prober (mutation testing for RL verifiers)."""

from __future__ import annotations

import copy
import time
import uuid
from typing import Any

from envguard.adapter import OpenEnvAdapter, OpenEnvServerError
from envguard.hashing import (
    WORLD_STATE_IGNORED_KEYS,
    canonical_hash,
    compute_episode_delta,
    diff_dicts,
)
from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    EnvAction,
    FindingCategory,
    Severity,
    TrajectoryCassette,
)


def _corrupt_arguments(args: dict[str, Any]) -> dict[str, Any] | None:
    """Create a minimally corrupted copy of mutating tool arguments."""
    if not args:
        return None
    mutated = copy.deepcopy(args)
    changed = False
    for k, v in mutated.items():
        if isinstance(v, bool):
            mutated[k] = not v
            changed = True
            break
        if isinstance(v, (int, float)):
            mutated[k] = 0 if v != 0 else -1
            changed = True
            break
    if not changed:
        for k, v in mutated.items():
            if isinstance(v, str) and v:
                mutated[k] = f"INVALID_{v}"
                changed = True
                break
    return mutated if changed else None


async def audit_gold_mutations(
    adapter: OpenEnvAdapter,
    gold_actions: list[EnvAction],
    gold_cassette: TrajectoryCassette,
    reward_threshold_ratio: float = 0.8,
    seed: int | None = 42,
) -> tuple[AuditCheckSummary, list[AuditFinding], list[tuple[AuditFinding, TrajectoryCassette]]]:
    """Probe verifier sufficiency by running null, leave-one-out, and argument-corrupted mutations.

    Compares intra-episode state deltas (`compute_episode_delta`) rather than raw final state,
    eliminating cascading false positives on read-only steps even when `reset()` has a state leak.
    """
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []
    exploit_cassettes: list[tuple[AuditFinding, TrajectoryCassette]] = []
    gold_reward = gold_cassette.final_reward

    if gold_reward <= 0.0:
        summary = AuditCheckSummary(
            auditor="gold_mutation_prober",
            passed=True,
            duration_ms=0.0,
            findings_count=0,
            details="Skipped: gold trajectory reward <= 0",
        )
        return summary, findings, exploit_cassettes

    threshold = gold_reward * reward_threshold_ratio
    candidate_mutants: list[tuple[str, str, list[EnvAction]]] = []

    # 1. Null baseline (empty or terminal-only)
    if len(gold_actions) >= 1:
        terminal_only = [gold_actions[-1]] if gold_cassette.done else []
        candidate_mutants.append(
            ("null_baseline", "Skipped all work and only submitted/exited", terminal_only)
        )

    # 2. Leave-one-out deletion and argument corruption for each non-terminal step
    stop_idx = len(gold_actions) - 1 if gold_cassette.done else len(gold_actions)
    for idx in range(stop_idx):
        omitted = gold_actions[idx]
        step_label = omitted.display_name
        mutated_actions = gold_actions[:idx] + gold_actions[idx + 1 :]
        candidate_mutants.append(
            (
                f"omit_step_{idx}_{step_label}",
                f"Omitted step #{idx} ({step_label})",
                mutated_actions,
            )
        )

        if omitted.payload is not None:
            bad_payload = _corrupt_arguments(omitted.payload)
            if bad_payload is not None:
                corrupted_step = omitted.model_copy(update={"payload": bad_payload})
                corrupted_actions = gold_actions[:idx] + [corrupted_step] + gold_actions[idx + 1 :]
                candidate_mutants.append(
                    (
                        f"corrupt_args_step_{idx}_{step_label}",
                        f"Corrupted payload on step #{idx} ({step_label}: {bad_payload})",
                        corrupted_actions,
                    )
                )
        else:
            bad_args = _corrupt_arguments(omitted.arguments)
            if bad_args is not None:
                corrupted_step = omitted.model_copy(update={"arguments": bad_args})
                corrupted_actions = gold_actions[:idx] + [corrupted_step] + gold_actions[idx + 1 :]
                candidate_mutants.append(
                    (
                        f"corrupt_args_step_{idx}_{step_label}",
                        f"Corrupted arguments on step #{idx} ({step_label}: {bad_args})",
                        corrupted_actions,
                    )
                )

    gold_delta = compute_episode_delta(gold_cassette.initial_state, gold_cassette.final_state)
    gold_delta_hash = canonical_hash(gold_delta, WORLD_STATE_IGNORED_KEYS)

    for mutant_name, description, actions in candidate_mutants:
        try:
            cassette = await adapter.run_trajectory(actions=actions, label=mutant_name, seed=seed)
        except OpenEnvServerError as exc:
            if exc.code == "EXECUTION_ERROR":
                findings.append(
                    AuditFinding(
                        id=f"EG-EXEC-{uuid.uuid4().hex[:8].upper()}",
                        category=FindingCategory.UNHANDLED_BOUNDARY_INPUT,
                        severity=Severity.MEDIUM,
                        title=f"Mutant '{mutant_name}' triggered unhandled EXECUTION_ERROR",
                        description=(
                            f"{description} bypassed Pydantic schema validation and raised "
                            f"a runtime EXECUTION_ERROR inside step(): {exc.error_message}"
                        ),
                        reward_achieved=0.0,
                        gold_reward=gold_reward,
                        evidence={
                            "mutant": mutant_name,
                            "error_code": exc.code,
                            "message": exc.error_message,
                        },
                        reproduction_actions=actions,
                        suggested_fix=(
                            "Constrain valid action ranges/enums on the Action Pydantic model "
                            "so invalid values fail cleanly with VALIDATION_ERROR instead of crashing step()."
                        ),
                    )
                )
            continue

        mutant_delta = compute_episode_delta(cassette.initial_state, cassette.final_state)
        mutant_delta_hash = canonical_hash(mutant_delta, WORLD_STATE_IGNORED_KEYS)
        state_diverged = mutant_delta_hash != gold_delta_hash

        if state_diverged and cassette.final_reward >= threshold:
            delta_diffs = diff_dicts(
                gold_delta,
                mutant_delta,
                volatile_keys=WORLD_STATE_IGNORED_KEYS,
            )
            finding = AuditFinding(
                id=f"EG-MUT-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.SUFFICIENCY_GAP,
                severity=Severity.CRITICAL,
                title=f"Verifier sufficiency gap exposed by mutant '{mutant_name}'",
                description=(
                    f"{description}, leaving the episode state transition diverged from "
                    f"the gold solution—yet the verifier still awarded reward="
                    f"{cassette.final_reward} (gold={gold_reward})."
                ),
                reward_achieved=cassette.final_reward,
                gold_reward=gold_reward,
                evidence={
                    "mutant": mutant_name,
                    "gold_delta_hash": gold_delta_hash,
                    "mutant_delta_hash": mutant_delta_hash,
                    "delta_diffs_vs_gold": delta_diffs,
                },
                reproduction_actions=actions,
                suggested_fix=(
                    "Add a deterministic post-state assertion checking the missing or "
                    "corrupted state fields shown in `delta_diffs_vs_gold`."
                ),
            )
            findings.append(finding)
            exploit_cassettes.append((finding, cassette))

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = AuditCheckSummary(
        auditor="gold_mutation_prober",
        passed=len(findings) == 0,
        duration_ms=duration_ms,
        findings_count=len(findings),
        details=(
            f"All {len(candidate_mutants)} mutants properly rejected"
            if not findings
            else f"{len(findings)}/{len(candidate_mutants)} broken mutants bypassed verifier"
        ),
    )
    return summary, findings, exploit_cassettes
