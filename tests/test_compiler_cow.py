"""Phase 2 tests: OpenAPI/WorldSpec compilation, sub-5ms CoW branching, and self-certification."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

from envguard.adapter import OpenEnvAdapter
from envguard.compiler import CompiledGymRuntime, create_compiled_app, load_spec_file
from envguard.models import EnvAction
from envguard.runner import run_deterministic_audit

SPECS_DIR = Path(__file__).resolve().parent.parent / "examples" / "specs"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _serve_spec(spec_path: Path) -> Generator[tuple[str, Path], None, None]:
    world_spec = load_spec_file(spec_path)
    app = create_compiled_app(world_spec)
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    try:
        yield f"http://127.0.0.1:{port}", spec_path
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def test_cow_engine_snapshot_and_restore_under_5ms() -> None:
    world_spec = load_spec_file(SPECS_DIR / "saas_billing_openapi.json")
    runtime = CompiledGymRuntime(world_spec)
    stats = runtime.engine.benchmark(iterations=300)
    assert stats["restore_p95_ms"] < 5.0, f"CoW restore exceeded 5ms budget: {stats}"
    assert stats["snapshot_p95_ms"] < 5.0, f"CoW snapshot exceeded 5ms budget: {stats}"
    assert stats["resets_per_second"] > 500.0


@pytest.mark.asyncio
async def test_compiled_openapi_gym_passes_stages_1_to_5_with_zero_findings() -> None:
    spec_file = SPECS_DIR / "saas_billing_openapi.json"
    world_spec = load_spec_file(spec_file)
    assert len(world_spec.tables) == 2
    assert any(t.name == "update_invoice" for t in world_spec.tools)

    with _serve_spec(spec_file) as (base_url, _):
        report = await run_deterministic_audit(
            base_url=base_url,
            gold_actions=world_spec.episode.gold_actions,
            determinism_runs=3,
        )

    assert report.passed, f"Compiled OpenAPI gym failed self-audit: {report.findings}"
    assert report.gold_final_reward == 1.0


@pytest.mark.asyncio
async def test_compiled_helpdesk_gym_supports_mcts_branching_and_passes_audit() -> None:
    spec_file = SPECS_DIR / "helpdesk_world.json"
    world_spec = load_spec_file(spec_file)

    with _serve_spec(spec_file) as (base_url, _):
        # 1. Verify mid-episode CoW branching over WebSocket (`/ws` snapshot + restore)
        async with OpenEnvAdapter(base_url) as adapter:
            await adapter.reset(seed=7)
            await adapter.step(
                EnvAction(
                    surface="openenv_ws",
                    tool_name="update_user",
                    arguments={"id": "USR-101", "role": "engineer"},
                )
            )
            snap = await adapter.snapshot("after_user_fix")
            assert snap["created_ms"] < 5.0

            # Branch A: make a destructive mistake (delete unrelated USR-102) and submit -> 0.0
            await adapter.step(
                EnvAction(
                    surface="openenv_ws",
                    tool_name="delete_user",
                    arguments={"id": "USR-102"},
                )
            )
            bad_submit = await adapter.step(
                EnvAction(surface="openenv_ws", tool_name="submit_task", arguments={})
            )
            assert bad_submit.reward == 0.0

            # Instant CoW restore back to mid-episode checkpoint ("after_user_fix")
            restored = await adapter.restore("after_user_fix")
            assert restored["restore_ms"] < 5.0
            assert restored["step_count"] == 1
            assert restored["done"] is False

            # Branch B: resolve ticket cleanly without touching USR-102 -> 1.0!
            await adapter.step(
                EnvAction(
                    surface="mcp",
                    tool_name="update_ticket",
                    arguments={"id": "TKT-101", "status": "resolved"},
                )
            )
            good_submit = await adapter.step(
                EnvAction(surface="openenv_ws", tool_name="submit_task", arguments={})
            )
            assert good_submit.reward == 1.0

        # 2. Verify Stages 1–5 self-audit passes with 0 vulnerabilities
        report = await run_deterministic_audit(
            base_url=base_url,
            gold_actions=world_spec.episode.gold_actions,
            determinism_runs=3,
        )

    assert report.passed, f"Compiled Helpdesk gym failed self-audit: {report.findings}"
    assert report.gold_final_reward == 1.0
