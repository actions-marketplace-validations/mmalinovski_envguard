"""Phase 3 tests: OpenTelemetry GenAI ingestion -> CoW Gym -> SFT/DPO/GRPO TRL export."""

from __future__ import annotations

import ast
import json
import socket
import threading
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn

from envguard.compiler import create_compiled_app, load_spec_file
from envguard.pipeline import (
    compile_traces_to_world_spec,
    export_training_bundle,
    ingest_otel_file,
)
from envguard.runner import run_deterministic_audit

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@contextmanager
def _serve_world(world_spec) -> Generator[str, None, None]:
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
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def test_otel_ingester_parses_production_success_and_failure_traces() -> None:
    traces = ingest_otel_file(EXAMPLES_DIR / "traces" / "prod_billing_otel.json")
    assert len(traces) == 2

    by_outcome = {t.outcome: t for t in traces}
    assert "failure" in by_outcome
    assert "success" in by_outcome
    assert [c.tool_name for c in by_outcome["failure"].tool_calls] == [
        "list_invoices",
        "delete_invoice",
    ]
    assert [c.tool_name for c in by_outcome["success"].tool_calls] == [
        "list_invoices",
        "update_invoice",
    ]


@pytest.mark.asyncio
async def test_full_phase3_trace_to_gym_to_trl_export_loop(tmp_path: Path) -> None:
    base_spec = load_spec_file(EXAMPLES_DIR / "specs" / "saas_billing_openapi.json")
    traces = ingest_otel_file(EXAMPLES_DIR / "traces" / "prod_billing_otel.json")
    compiled_spec, contrastive_failures = compile_traces_to_world_spec(base_spec, traces)

    assert len(contrastive_failures) == 1

    with _serve_world(compiled_spec) as base_url:
        # 1. Verify the trace-compiled gym passes EnvGuard Stages 1–5 with 0 findings
        report = await run_deterministic_audit(
            base_url=base_url,
            gold_actions=compiled_spec.episode.gold_actions,
            determinism_runs=3,
        )
        assert report.passed, f"Trace-compiled gym failed audit: {report.findings}"

        # 2. Export SFT, CoW-branched DPO pairs, GRPO prompts, and runnable TRL script
        summary = await export_training_bundle(
            base_url=base_url,
            spec=compiled_spec,
            output_dir=tmp_path / "train_out",
            seeds=[42, 43, 44],
            contrastive_failures=contrastive_failures,
        )

    assert summary.sft_examples == 3
    assert summary.dpo_pairs == 3
    assert summary.grpo_prompts == 3
    assert summary.cow_restores_executed == 3

    # Verify exported JSONL payloads and generated Python script syntax
    sft_lines = Path(summary.sft_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(sft_lines) == 3
    first_sft = json.loads(sft_lines[0])
    assert first_sft["metadata"]["reward"] == 1.0
    assert any(m["role"] == "tool" for m in first_sft["messages"])

    dpo_lines = Path(summary.dpo_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(dpo_lines) == 3
    first_dpo = json.loads(dpo_lines[0])
    assert first_dpo["metadata"]["chosen_reward"] == 1.0
    assert first_dpo["metadata"]["rejected_reward"] == 0.0

    # Generated TRL GRPO training script must parse cleanly as valid Python
    script_src = Path(summary.trl_script_path).read_text(encoding="utf-8")
    ast.parse(script_src)
