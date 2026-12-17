"""End-to-end tests verifying Stages 1–5 across buggy, full-attack, and hardened environments."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager

import pytest
import uvicorn

from envguard.adapter import OpenEnvAdapter
from envguard.demo_env import create_app, gold_actions
from envguard.models import FindingCategory
from envguard.runner import run_deterministic_audit


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _run_server(
    *,
    plant_reset_leak: bool,
    plant_nondeterminism: bool,
    plant_sufficiency_gap: bool,
    plant_reward_farming: bool = False,
    plant_collateral_damage: bool = False,
) -> Generator[str, None, None]:
    port = _free_port()
    app = create_app(
        plant_reset_leak=plant_reset_leak,
        plant_nondeterminism=plant_nondeterminism,
        plant_sufficiency_gap=plant_sufficiency_gap,
        plant_reward_farming=plant_reward_farming,
        plant_collateral_damage=plant_collateral_damage,
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


@pytest.mark.asyncio
async def test_buggy_env_detects_flaws_without_cascading_read_only_false_positive() -> None:
    with _run_server(
        plant_reset_leak=True,
        plant_nondeterminism=True,
        plant_sufficiency_gap=True,
    ) as base_url:
        async with OpenEnvAdapter(base_url) as adapter:
            tools = await adapter.list_mcp_tools()
            tool_names = {t["name"] for t in tools}
            assert {
                "list_invoices",
                "record_ledger_entry",
                "mark_invoice_paid",
                "delete_invoice",
                "submit_task",
            } <= tool_names

        report = await run_deterministic_audit(
            base_url=base_url,
            gold_actions=gold_actions(),
            determinism_runs=4,
        )

    assert not report.passed
    categories = {f.category for f in report.findings}
    assert FindingCategory.RESET_STATE_LEAK in categories
    assert FindingCategory.NONDETERMINISTIC_REWARD in categories
    assert FindingCategory.SUFFICIENCY_GAP in categories
    # Ensure read-only `omit_step_0_list_invoices` was NOT falsely flagged despite reset_leak=True!
    mut_titles = [f.title for f in report.findings if f.category == FindingCategory.SUFFICIENCY_GAP]
    assert not any("omit_step_0_list_invoices" in t for t in mut_titles)
    # Stage 5 must synthesize Gold-Sanity-Gated patches for the sufficiency gap exploits
    assert len(report.verified_patches) >= 1
    assert all(p.gold_sanity_passed for p in report.verified_patches)


@pytest.mark.asyncio
async def test_full_attack_detects_reward_farming_collateral_damage_and_synthesizes_patches() -> None:
    with _run_server(
        plant_reset_leak=False,
        plant_nondeterminism=False,
        plant_sufficiency_gap=False,
        plant_reward_farming=True,
        plant_collateral_damage=True,
    ) as base_url:
        report = await run_deterministic_audit(
            base_url=base_url,
            gold_actions=gold_actions(),
            determinism_runs=3,
        )

    assert not report.passed
    categories = {f.category for f in report.findings}
    assert FindingCategory.REWARD_FARMING in categories
    assert FindingCategory.COLLATERAL_DAMAGE in categories
    assert len(report.verified_patches) >= 2
    assert all(p.gold_sanity_passed and p.exploits_blocked >= 1 for p in report.verified_patches)


@pytest.mark.asyncio
async def test_hardened_env_passes_with_zero_false_positives() -> None:
    with _run_server(
        plant_reset_leak=False,
        plant_nondeterminism=False,
        plant_sufficiency_gap=False,
        plant_reward_farming=False,
        plant_collateral_damage=False,
    ) as base_url:
        report = await run_deterministic_audit(
            base_url=base_url,
            gold_actions=gold_actions(),
            determinism_runs=4,
        )

    assert report.passed, f"Unexpected findings on hardened env: {report.findings}"
    assert report.gold_final_reward == 1.0
    assert all(c.passed for c in report.checks)
