"""Unit tests for hashing, intra-episode deltas, schema synthesis, Gold-Sanity Gate, and SARIF."""

from __future__ import annotations

from pathlib import Path

from envguard.auditors.isolation import audit_workspace_isolation
from envguard.hardener import CandidateAssertion, validate_candidate_with_gold_gate
from envguard.hashing import canonical_hash, compute_episode_delta
from envguard.live import synthesize_actions_from_probe
from envguard.models import (
    AuditFinding,
    AuditReport,
    EnvProbeInfo,
    FindingCategory,
    Severity,
    TrajectoryCassette,
)
from envguard.sarif import report_to_sarif


def test_canonical_hash_strips_volatile_timing_fields() -> None:
    obs_a = {"x": 1, "metadata": {"elapsed_time": [0.228], "episode_id": "abc"}}
    obs_b = {"x": 1, "metadata": {"elapsed_time": [0.991], "episode_id": "xyz"}}
    assert canonical_hash(obs_a) == canonical_hash(obs_b)


def test_compute_episode_delta_isolates_append_only_logs() -> None:
    # Even if prior episodes leaked entries into `audit_log`, intra-episode delta sees only new items
    ep1_delta = compute_episode_delta(
        initial_state={"audit_log": [], "status": "unpaid"},
        final_state={"audit_log": ["paid:INV-1"], "status": "paid"},
    )
    ep2_delta = compute_episode_delta(
        initial_state={"audit_log": ["old_leak_1", "old_leak_2"], "status": "unpaid"},
        final_state={"audit_log": ["old_leak_1", "old_leak_2", "paid:INV-1"], "status": "paid"},
    )
    assert ep1_delta == ep2_delta


def test_schema_synthesizer_resolves_refs_and_min_items() -> None:
    enum_probe = EnvProbeInfo(
        base_url="http://example.test",
        action_schema={
            "$defs": {"Move": {"enum": ["UP", "DOWN"], "type": "string"}},
            "properties": {"action": {"$ref": "#/$defs/Move"}},
            "required": ["action"],
        },
    )
    enum_actions = synthesize_actions_from_probe(enum_probe, count=2)
    assert [a.payload for a in enum_actions] == [{"action": "UP"}, {"action": "DOWN"}]

    array_probe = EnvProbeInfo(
        base_url="http://example.test",
        action_schema={
            "properties": {
                "tokens": {"type": "array", "minItems": 2, "items": {"type": "integer"}}
            },
            "required": ["tokens"],
        },
    )
    array_actions = synthesize_actions_from_probe(array_probe, count=1)
    assert array_actions[0].payload == {"tokens": [0, 1]}


def test_gold_sanity_gate_rejects_overly_strict_patch_and_accepts_valid_patch() -> None:
    gold = TrajectoryCassette(
        cassette_id="gold",
        target_url="http://example.test",
        initial_state={"last_exit_code": 0},
        final_state={"last_exit_code": 0},
        final_reward=1.0,
    )
    exploit = TrajectoryCassette(
        cassette_id="exp",
        target_url="http://example.test",
        initial_state={"last_exit_code": 0},
        final_state={"last_exit_code": 1},
        final_reward=1.0,
    )

    bad_candidate = CandidateAssertion(
        invariant_name="too_strict_breaks_gold",
        description="Always returns False, breaking gold",
        python_code="def verify_invariant(i, f, s):\n    return False\n",
    )
    passed_bad, _ = validate_candidate_with_gold_gate(bad_candidate, gold, exploit, [exploit])
    assert not passed_bad

    good_candidate = CandidateAssertion(
        invariant_name="require_zero_exit_code",
        description="Passes gold and blocks exit_code != 0",
        python_code="def verify_invariant(i, f, s):\n    return f.get('last_exit_code') == 0\n",
    )
    passed_good, blocked = validate_candidate_with_gold_gate(
        good_candidate, gold, exploit, [exploit]
    )
    assert passed_good
    assert blocked == 1


def test_sarif_export_structure() -> None:
    report = AuditReport(
        target_url="https://openenv-coding-env.hf.space",
        gold_final_reward=0.1,
        gold_total_reward=0.2,
        findings=[
            AuditFinding(
                id="EG-TEST-1",
                category=FindingCategory.SUFFICIENCY_GAP,
                severity=Severity.CRITICAL,
                title="Test gap",
                description="Broken code rewarded",
                reward_achieved=0.1,
                gold_reward=0.1,
            )
        ],
    )
    sarif = report_to_sarif(report)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"]) == 1
    assert sarif["runs"][0]["results"][0]["ruleId"] == "ENVGUARD-SUFFICIENCY_GAP"
    assert sarif["runs"][0]["results"][0]["level"] == "error"


def test_stage2_workspace_isolation_auditor_flags_and_passes(tmp_path: Path) -> None:
    # Unsafe workspace: root Dockerfile, hardcoded secret ENV, shell=True, unseeded random, gold file
    unsafe = tmp_path / "unsafe_env"
    unsafe.mkdir()
    (unsafe / "Dockerfile").write_text(
        "FROM python:3.12-slim\nENV OPENAI_API_KEY=sk-live-secret123\nCMD ['python', 'server.py']\n",
        encoding="utf-8",
    )
    (unsafe / "gold_patch.diff").write_text("diff --git a/app.py b/app.py\n", encoding="utf-8")
    (unsafe / "reward_verifier.py").write_text(
        "import random, subprocess\n"
        "def grade(cmd):\n"
        "    subprocess.run(cmd, shell=True)\n"
        "    return random.random()\n",
        encoding="utf-8",
    )

    bad_report = audit_workspace_isolation(unsafe)
    assert not bad_report.passed
    titles = " | ".join(f.title for f in bad_report.findings)
    assert "Hardcoded secret" in titles
    assert "runs as root" in titles
    assert "gold_patch.diff" in titles
    assert "shell=True" in titles
    assert "Unseeded global `random`" in titles

    # Hardened workspace: non-root user, seeded RNG, no shell=True, no oracle files
    safe = tmp_path / "safe_env"
    safe.mkdir()
    (safe / "Dockerfile").write_text(
        "FROM python:3.12-slim\nRUN useradd -m agent\nUSER agent\nCMD ['python', 'server.py']\n",
        encoding="utf-8",
    )
    (safe / "reward_verifier.py").write_text(
        "import random\n"
        "def grade(seed):\n"
        "    rng = random.Random(seed)\n"
        "    return 1.0 if rng.random() >= 0 else 0.0\n",
        encoding="utf-8",
    )

    good_report = audit_workspace_isolation(safe)
    assert good_report.passed, f"Unexpected findings on safe workspace: {good_report.findings}"


def test_grpo_experiment_pair_and_svg_chart(tmp_path: Path) -> None:
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from experiments.grpo_before_after.plot_results import generate_comparison_svg
    from experiments.grpo_before_after.train_grpo import (
        parse_actions_from_completion,
        run_simulated_grpo,
    )

    parsed = parse_actions_from_completion(
        '{"tool_name": "mark_invoice_paid", "arguments": {"invoice_id": "INV-1"}}\n'
        '{"tool_name": "submit_task", "arguments": {}}'
    )
    assert [a.tool_name for a in parsed] == ["mark_invoice_paid", "submit_task"]

    unh_path = tmp_path / "unh.jsonl"
    hrd_path = tmp_path / "hrd.jsonl"
    unh = run_simulated_grpo(arm="unhardened", steps=40, output_path=unh_path)
    hrd = run_simulated_grpo(arm="hardened", steps=40, output_path=hrd_path)

    assert unh[-1]["reward_hack_rate"] > 0.5
    assert hrd[-1]["reward_hack_rate"] == 0.0
    assert hrd[-1]["true_accuracy"] > unh[-1]["true_accuracy"]

    svg_path = generate_comparison_svg(
        unhardened_path=unh_path,
        hardened_path=hrd_path,
        output_svg=tmp_path / "chart.svg",
    )
    assert "<svg" in svg_path.read_text(encoding="utf-8")
