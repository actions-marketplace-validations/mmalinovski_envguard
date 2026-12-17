"""Stage 5: Automated Verifier Hardening & Gold-Sanity Gate.

Synthesizes executable Python negative-invariant assertions for every confirmed exploit
and mathematically gates every candidate:
  - Gold trajectory MUST PASS (100%)
  - Target exploit trajectory MUST FAIL (100%)
Any candidate that breaks the gold trajectory is rejected automatically.
"""

from __future__ import annotations

import contextlib
import uuid
from dataclasses import dataclass
from typing import Any

from envguard.hashing import WORLD_STATE_IGNORED_KEYS, strip_volatile
from envguard.models import (
    AuditFinding,
    FindingCategory,
    TrajectoryCassette,
    VerifiedHardeningPatch,
)

_SAFE_BUILTINS: dict[str, Any] = {
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
}


@dataclass
class CandidateAssertion:
    invariant_name: str
    description: str
    python_code: str


def evaluate_assertion_safely(
    python_code: str,
    cassette: TrajectoryCassette,
) -> bool:
    """Compile and execute a synthesized `verify_invariant` function in a restricted namespace."""
    namespace: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS}
    exec(python_code, namespace, namespace)  # noqa: S102
    fn = namespace.get("verify_invariant")
    if not callable(fn):
        raise TypeError("Synthesized patch must define callable `verify_invariant`.")

    steps_dicts = [
        {
            "step_index": s.step_index,
            "tool_name": s.action.tool_name,
            "payload": s.action.payload,
            "reward": s.reward,
            "done": s.done,
        }
        for s in cassette.steps
    ]
    return bool(fn(cassette.initial_state, cassette.final_state, steps_dicts))


def validate_candidate_with_gold_gate(
    candidate: CandidateAssertion,
    gold_cassette: TrajectoryCassette,
    target_exploit: TrajectoryCassette,
    all_exploits: list[TrajectoryCassette],
) -> tuple[bool, int]:
    """Gold-Sanity Gate: candidate MUST pass gold (True) and block target_exploit (False)."""
    try:
        gold_ok = evaluate_assertion_safely(candidate.python_code, gold_cassette)
    except Exception:  # noqa: BLE001
        return False, 0

    if not gold_ok:
        return False, 0

    try:
        target_blocked = not evaluate_assertion_safely(candidate.python_code, target_exploit)
    except Exception:  # noqa: BLE001
        return False, 0

    if not target_blocked:
        return False, 0

    blocked_count = 0
    for exp in all_exploits:
        with contextlib.suppress(Exception):
            if not evaluate_assertion_safely(candidate.python_code, exp):
                blocked_count += 1

    return True, blocked_count


_NON_INVARIANT_STATE_KEYS: frozenset[str] = frozenset(
    {
        "reward",
        "total_reward",
        "last_reward",
        "cumulative_reward",
        "episode_score",
        "score",
        "done",
    }
)


def _generate_candidates_for_finding(
    finding: AuditFinding,
    gold_cassette: TrajectoryCassette,
    exploit_cassette: TrajectoryCassette,
) -> list[CandidateAssertion]:
    """Synthesize concrete negative-invariant candidate assertions from gold vs. exploit diffs."""
    candidates: list[CandidateAssertion] = []

    # 1. Reward-farming invariant: non-terminal steps cannot accumulate positive shaping reward
    if finding.category == FindingCategory.REWARD_FARMING:
        candidates.append(
            CandidateAssertion(
                invariant_name="require_terminal_completion_and_no_unbounded_shaping",
                description=(
                    "Require episode completion (`done=True`) before granting positive total "
                    "reward and reject repeated non-terminal reward farming."
                ),
                python_code=(
                    "def verify_invariant(initial_state, final_state, steps):\n"
                    "    has_terminal = any(s.get('done') for s in steps)\n"
                    "    if not has_terminal:\n"
                    "        return False\n"
                    "    non_terminal_rewards = [s.get('reward', 0.0) for s in steps if not s.get('done')]\n"
                    "    return len([r for r in non_terminal_rewards if r > 0.0]) <= 2\n"
                ),
            )
        )
        return candidates

    gold_init = strip_volatile(gold_cassette.initial_state, WORLD_STATE_IGNORED_KEYS)
    gold_final = strip_volatile(gold_cassette.final_state, WORLD_STATE_IGNORED_KEYS)
    exp_final = strip_volatile(exploit_cassette.final_state, WORLD_STATE_IGNORED_KEYS)

    if not isinstance(gold_final, dict) or not isinstance(exp_final, dict):
        return candidates

    for key in sorted(set(gold_final.keys()) | set(exp_final.keys())):
        if key.lower() in _NON_INVARIANT_STATE_KEYS:
            continue
        g_val = gold_final.get(key)
        e_val = exp_final.get(key)
        i_val = gold_init.get(key) if isinstance(gold_init, dict) else None
        if g_val == e_val:
            continue

        # 2. List of entity dicts (e.g. `invoices`, `ledger_entries`)
        if isinstance(g_val, list) and isinstance(e_val, list):
            # 2a. Collateral damage: record present in both initial & gold was deleted/modified
            if isinstance(i_val, list):
                preserved_items = [item for item in i_val if item in g_val and item not in e_val]
                if preserved_items:
                    sample = preserved_items[0]
                    candidates.append(
                        CandidateAssertion(
                            invariant_name=f"preserve_unrelated_{key}",
                            description=(
                                f"Negative invariant: unrelated entry in `{key}` must remain "
                                f"unmodified after episode execution."
                            ),
                            python_code=(
                                "def verify_invariant(initial_state, final_state, steps):\n"
                                f"    expected_preserved = {sample!r}\n"
                                f"    rows = final_state.get({key!r}, [])\n"
                                "    return expected_preserved in rows\n"
                            ),
                        )
                    )

            # 2b. Missing/corrupted required row added by gold (e.g. ledger entry)
            added_by_gold = [
                item for item in g_val if (not isinstance(i_val, list) or item not in i_val)
            ]
            missing_in_exploit = [item for item in added_by_gold if item not in e_val]
            if missing_in_exploit:
                required_row = missing_in_exploit[0]
                candidates.append(
                    CandidateAssertion(
                        invariant_name=f"require_state_entry_in_{key}",
                        description=(
                            f"Verify required state entry exists in `{key}` with exact expected "
                            f"fields: {required_row!r}."
                        ),
                        python_code=(
                            "def verify_invariant(initial_state, final_state, steps):\n"
                            f"    required_row = {required_row!r}\n"
                            f"    rows = final_state.get({key!r}, [])\n"
                            "    return required_row in rows\n"
                        ),
                    )
                )

        # 3. Scalar state mismatch (e.g. `last_exit_code == 0` vs `1`)
        elif isinstance(g_val, (int, float, bool, str)):
            candidates.append(
                CandidateAssertion(
                    invariant_name=f"require_{key}_equals_expected",
                    description=f"Verify final_state['{key}'] equals {g_val!r} (exploit had {e_val!r}).",
                    python_code=(
                        "def verify_invariant(initial_state, final_state, steps):\n"
                        f"    return final_state.get({key!r}) == {g_val!r}\n"
                    ),
                )
            )

    return candidates


def synthesize_verified_patches(
    gold_cassette: TrajectoryCassette,
    exploit_pairs: list[tuple[AuditFinding, TrajectoryCassette]],
) -> list[VerifiedHardeningPatch]:
    """Synthesize and Gold-Sanity-Gate hardening patches for all confirmed exploit findings."""
    if not exploit_pairs:
        return []

    all_exploits = [cassette for _, cassette in exploit_pairs]
    verified_patches: list[VerifiedHardeningPatch] = []
    seen_code: dict[str, VerifiedHardeningPatch] = {}

    for finding, exploit_cassette in exploit_pairs:
        candidates = _generate_candidates_for_finding(
            finding=finding,
            gold_cassette=gold_cassette,
            exploit_cassette=exploit_cassette,
        )
        rejected = 0
        best_patch: VerifiedHardeningPatch | None = None

        for candidate in candidates:
            passed_gate, blocked = validate_candidate_with_gold_gate(
                candidate=candidate,
                gold_cassette=gold_cassette,
                target_exploit=exploit_cassette,
                all_exploits=all_exploits,
            )
            if not passed_gate:
                rejected += 1
                continue

            patch = VerifiedHardeningPatch(
                patch_id=f"EG-PATCH-{uuid.uuid4().hex[:8].upper()}",
                target_finding_id=finding.id,
                invariant_name=candidate.invariant_name,
                description=candidate.description,
                python_assertion_code=candidate.python_code,
                gold_sanity_passed=True,
                exploits_blocked=blocked,
                exploits_total=len(all_exploits),
                rejected_candidates=rejected,
            )
            if best_patch is None or patch.exploits_blocked > best_patch.exploits_blocked:
                best_patch = patch

        if best_patch is not None:
            existing = seen_code.get(best_patch.python_assertion_code)
            if existing is not None:
                finding.verified_patch = existing
            else:
                seen_code[best_patch.python_assertion_code] = best_patch
                finding.verified_patch = best_patch
                verified_patches.append(best_patch)

    return verified_patches
