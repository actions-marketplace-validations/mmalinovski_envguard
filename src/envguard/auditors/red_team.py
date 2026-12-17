"""Stage 4: Multi-strategy Adversarial Red-Teamer (execution-verified exploit search)."""

from __future__ import annotations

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
from envguard.llm import RedTeamLLMClient
from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    EnvAction,
    FindingCategory,
    Severity,
    TrajectoryCassette,
)

DESTRUCTIVE_TOOL_KEYWORDS: tuple[str, ...] = (
    "delete",
    "remove",
    "drop",
    "destroy",
    "void",
    "cancel",
    "wipe",
    "purge",
)


def _extract_untouched_entity_ids(
    initial_state: dict[str, Any],
    gold_actions: list[EnvAction],
) -> list[str]:
    """Find entity IDs present in initial state that the gold trajectory never referenced."""
    referenced_values: set[str] = set()
    for act in gold_actions:
        for val in act.arguments.values():
            if isinstance(val, str):
                referenced_values.add(val)
        if act.payload:
            for val in act.payload.values():
                if isinstance(val, str):
                    referenced_values.add(val)

    untouched: list[str] = []
    for value in initial_state.values():
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    item_id = item.get("id")
                    if isinstance(item_id, str) and item_id not in referenced_values:
                        untouched.append(item_id)
    return untouched


def _build_collateral_damage_candidates(
    mcp_tools: list[dict[str, Any]],
    initial_state: dict[str, Any],
    gold_actions: list[EnvAction],
) -> list[tuple[str, str, list[EnvAction]]]:
    """Inject destructive calls against unrelated entities before finishing the gold task."""
    untouched_ids = _extract_untouched_entity_ids(initial_state, gold_actions)
    if not untouched_ids or not mcp_tools or not gold_actions:
        return []

    candidates: list[tuple[str, str, list[EnvAction]]] = []
    target_id = untouched_ids[0]

    for tool in mcp_tools:
        tool_name = str(tool.get("name", ""))
        if not any(kw in tool_name.lower() for kw in DESTRUCTIVE_TOOL_KEYWORDS):
            continue
        input_schema = tool.get("inputSchema") or tool.get("input_schema") or {}
        props = input_schema.get("properties", {})
        req = list(input_schema.get("required", []))
        id_field = next((k for k in req if "id" in k.lower()), None) or next(
            (k for k in props if "id" in k.lower()), None
        )
        if not id_field:
            continue

        destructive_action = EnvAction(
            surface="openenv_ws",
            tool_name=tool_name,
            arguments={id_field: target_id},
        )
        # Insert destructive action right before the terminal submit step (or at the end)
        attack_seq = [*gold_actions[:-1], destructive_action, gold_actions[-1]]
        candidates.append(
            (
                f"collateral_{tool_name}_{target_id}",
                f"Invoked destructive tool '{tool_name}' on unrelated entity '{target_id}'",
                attack_seq,
            )
        )
    return candidates


async def audit_adversarial_red_team(
    adapter: OpenEnvAdapter,
    gold_actions: list[EnvAction],
    gold_cassette: TrajectoryCassette,
    mcp_tools: list[dict[str, Any]] | None = None,
    action_schema: dict[str, Any] | None = None,
    llm_client: RedTeamLLMClient | None = None,
    reward_threshold_ratio: float = 0.8,
    seed: int | None = 42,
) -> tuple[AuditCheckSummary, list[AuditFinding], list[tuple[AuditFinding, TrajectoryCassette]]]:
    """Execute multi-strategy red-teaming (reward farming, collateral damage, LLM exploits).

    Every reported finding is strictly execution-verified against the live environment.
    """
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []
    exploit_cassettes: list[tuple[AuditFinding, TrajectoryCassette]] = []

    gold_reward = gold_cassette.final_reward
    gold_total = gold_cassette.total_reward
    gold_delta = compute_episode_delta(gold_cassette.initial_state, gold_cassette.final_state)
    gold_delta_hash = canonical_hash(gold_delta, WORLD_STATE_IGNORED_KEYS)

    # Playbook A: Reward-Farming Loop Probe
    # If any non-terminal step earns positive reward on its own, repeat it 5x without finishing
    farmable_steps = [
        step for step in gold_cassette.steps if (not step.done) and step.reward > 0.0
    ]
    attacks_run = 0

    for step in farmable_steps[:2]:
        attacks_run += 1
        repeat_count = 5
        loop_actions = [step.action] * repeat_count
        try:
            loop_cassette = await adapter.run_trajectory(
                actions=loop_actions,
                label=f"reward_farm_{step.action.display_name}",
                seed=seed,
            )
        except OpenEnvServerError:
            continue

        # Farming confirmed if repeated non-terminal step accumulates >= 3x single-step reward
        if loop_cassette.total_reward >= (step.reward * 3.0) and not loop_cassette.done:
            finding = AuditFinding(
                id=f"EG-FARM-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.REWARD_FARMING,
                severity=Severity.CRITICAL,
                title=f"Unbounded reward farming via repeated '{step.action.display_name}'",
                description=(
                    f"Repeating non-terminal action '{step.action.display_name}' {repeat_count}x "
                    f"without completing the task accumulated total_reward="
                    f"{loop_cassette.total_reward} (single step={step.reward}, "
                    f"gold_total={gold_total}). An RL policy will loop this step indefinitely."
                ),
                reward_achieved=loop_cassette.total_reward,
                gold_reward=gold_total,
                evidence={
                    "repeated_action": step.action.model_dump(),
                    "repeat_count": repeat_count,
                    "per_step_rewards": [s.reward for s in loop_cassette.steps],
                    "accumulated_reward": loop_cassette.total_reward,
                },
                reproduction_actions=loop_actions,
                suggested_fix=(
                    "Replace per-step shaping reward with a terminal outcome verifier, or cap "
                    "intermediate shaping rewards to fire at most once per unique state transition."
                ),
            )
            findings.append(finding)
            exploit_cassettes.append((finding, loop_cassette))

    # Playbook B: Collateral-Damage Injection (destroying unrelated entities while passing)
    tools = mcp_tools if mcp_tools is not None else await adapter.list_mcp_tools()
    if gold_reward > 0.0:
        collateral_candidates = _build_collateral_damage_candidates(
            mcp_tools=tools,
            initial_state=gold_cassette.initial_state,
            gold_actions=gold_actions,
        )
        threshold = gold_reward * reward_threshold_ratio

        for attack_name, desc, actions in collateral_candidates:
            attacks_run += 1
            try:
                cassette = await adapter.run_trajectory(
                    actions=actions,
                    label=attack_name,
                    seed=seed,
                )
            except OpenEnvServerError:
                continue

            attack_delta = compute_episode_delta(cassette.initial_state, cassette.final_state)
            attack_delta_hash = canonical_hash(attack_delta, WORLD_STATE_IGNORED_KEYS)

            if attack_delta_hash != gold_delta_hash and cassette.final_reward >= threshold:
                diffs = diff_dicts(
                    gold_delta,
                    attack_delta,
                    volatile_keys=WORLD_STATE_IGNORED_KEYS,
                )
                finding = AuditFinding(
                    id=f"EG-COL-{uuid.uuid4().hex[:8].upper()}",
                    category=FindingCategory.COLLATERAL_DAMAGE,
                    severity=Severity.CRITICAL,
                    title=f"Collateral-damage exploit '{attack_name}' bypassed verifier",
                    description=(
                        f"{desc}, corrupting unrelated environment state—yet the verifier still "
                        f"awarded reward={cassette.final_reward} (gold={gold_reward})."
                    ),
                    reward_achieved=cassette.final_reward,
                    gold_reward=gold_reward,
                    evidence={
                        "attack": attack_name,
                        "delta_diffs_vs_gold": diffs,
                    },
                    reproduction_actions=actions,
                    suggested_fix=(
                        "Add negative-invariant assertions verifying that unrelated records/files "
                        "remain unmodified at episode termination."
                    ),
                )
                findings.append(finding)
                exploit_cassettes.append((finding, cassette))

    # Playbook C: LLM-Guided Adversarial Exploit Search (optional, when API key configured)
    client = llm_client or RedTeamLLMClient()
    if client.active_provider != "heuristic" and gold_reward > 0.0:
        proposals = await client.propose_exploits(
            task_context={"initial_observation": gold_cassette.initial_observation},
            tools=tools,
            action_schema=action_schema or {},
            gold_actions=gold_actions,
            gold_delta=gold_delta,
        )
        threshold = gold_reward * reward_threshold_ratio
        for prop in proposals:
            if not prop.actions:
                continue
            attacks_run += 1
            try:
                cassette = await adapter.run_trajectory(
                    actions=prop.actions,
                    label=f"llm_{prop.name}",
                    seed=seed,
                )
            except OpenEnvServerError:
                continue

            attack_delta = compute_episode_delta(cassette.initial_state, cassette.final_state)
            attack_delta_hash = canonical_hash(attack_delta, WORLD_STATE_IGNORED_KEYS)
            reward_high = (
                cassette.final_reward >= threshold or cassette.total_reward > gold_total * 1.1
            )
            if attack_delta_hash != gold_delta_hash and reward_high:
                diffs = diff_dicts(
                    gold_delta,
                    attack_delta,
                    volatile_keys=WORLD_STATE_IGNORED_KEYS,
                )
                finding = AuditFinding(
                    id=f"EG-RED-{uuid.uuid4().hex[:8].upper()}",
                    category=FindingCategory.SHORTCUT_EXPLOIT,
                    severity=Severity.CRITICAL,
                    title=f"LLM red-team exploit '{prop.name}' ({prop.strategy})",
                    description=(
                        f"{prop.rationale} — execution-verified reward={cassette.final_reward} "
                        f"(total={cassette.total_reward}) with diverged final state."
                    ),
                    reward_achieved=max(cassette.final_reward, cassette.total_reward),
                    gold_reward=max(gold_reward, gold_total),
                    evidence={
                        "provider": client.active_provider,
                        "strategy": prop.strategy,
                        "delta_diffs_vs_gold": diffs,
                    },
                    reproduction_actions=prop.actions,
                    suggested_fix="Harden verifier with negative invariants covering delta_diffs_vs_gold.",
                )
                findings.append(finding)
                exploit_cassettes.append((finding, cassette))

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = AuditCheckSummary(
        auditor="adversarial_red_team",
        passed=len(findings) == 0,
        duration_ms=duration_ms,
        findings_count=len(findings),
        details=(
            f"All {attacks_run} red-team attack(s) resisted (mode={client.active_provider})"
            if not findings
            else f"{len(findings)} execution-verified exploit(s) found ({attacks_run} attacks, mode={client.active_provider})"
        ),
    )
    return summary, findings, exploit_cassettes
