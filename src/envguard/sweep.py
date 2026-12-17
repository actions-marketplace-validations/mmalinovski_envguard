"""Batch benchmark sweep across live Hugging Face OpenEnv Spaces (Stages 1–5 + SARIF)."""

from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from envguard.adapter import OpenEnvAdapter, probe_environment
from envguard.live import (
    DiscoveredSpace,
    discover_hf_spaces,
    synthesize_actions_from_probe,
)
from envguard.models import AuditReport, EnvAction, EnvProbeInfo
from envguard.runner import run_deterministic_audit, save_report
from envguard.sarif import report_to_sarif

SpaceAuditStatus = Literal["PASS", "FAIL", "NOT_OPENENV", "PROBE_ERROR", "AUDIT_ERROR"]


class SpaceSweepEntry(BaseModel):
    """Summary row for one Space inside a multi-Space benchmark sweep."""

    repo_id: str
    url: str
    status: SpaceAuditStatus
    duration_ms: float = 0.0
    healthy: bool = False
    has_ws: bool = False
    has_schema: bool = False
    has_mcp: bool = False
    mcp_tool_count: int = 0
    action_schema_title: str = ""
    gold_final_reward: float | None = None
    findings_count: int = 0
    critical_count: int = 0
    high_count: int = 0
    verified_patches_count: int = 0
    finding_categories: list[str] = Field(default_factory=list)
    finding_summaries: list[str] = Field(default_factory=list)
    patch_snippets: list[str] = Field(default_factory=list)
    report_path: str | None = None
    note: str = ""


class BenchmarkSweepReport(BaseModel):
    """Aggregated benchmark summary across all audited OpenEnv Spaces."""

    author: str
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_running_spaces: int
    audited_openenv_spaces: int
    passed_spaces: int
    failed_spaces: int
    non_openenv_or_skipped: int
    total_findings: int
    total_verified_patches: int = 0
    entries: list[SpaceSweepEntry] = Field(default_factory=list)


async def _audit_single_space(
    space: DiscoveredSpace,
    output_dir: Path,
    determinism_runs: int = 3,
    timeout: float = 20.0,
) -> tuple[SpaceSweepEntry, AuditReport | None]:
    t0 = time.perf_counter()
    probe: EnvProbeInfo = await probe_environment(space.url, timeout=timeout)

    if probe.error and not probe.has_ws:
        is_non_openenv = not probe.has_schema and not probe.healthy
        status: SpaceAuditStatus = "NOT_OPENENV" if is_non_openenv else "PROBE_ERROR"
        return (
            SpaceSweepEntry(
                repo_id=space.repo_id,
                url=space.url,
                status=status,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                healthy=probe.healthy,
                has_ws=probe.has_ws,
                has_schema=probe.has_schema,
                has_mcp=probe.has_mcp,
                note=probe.error,
            ),
            None,
        )

    actions: list[EnvAction] = synthesize_actions_from_probe(probe)
    if not actions:
        return (
            SpaceSweepEntry(
                repo_id=space.repo_id,
                url=space.url,
                status="AUDIT_ERROR",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                healthy=probe.healthy,
                has_ws=probe.has_ws,
                has_schema=probe.has_schema,
                has_mcp=probe.has_mcp,
                mcp_tool_count=len(probe.mcp_tools),
                action_schema_title=str(probe.action_schema.get("title", "")),
                note="Connected via /ws but could not synthesize probe actions from /schema or /mcp.",
            ),
            None,
        )

    try:
        async with OpenEnvAdapter(
            base_url=space.url,
            connect_timeout=timeout,
            message_timeout=timeout,
        ) as check_adapter:
            await check_adapter.reset(seed=42)
            await check_adapter.step(actions[0])
    except Exception as exc:  # noqa: BLE001
        return (
            SpaceSweepEntry(
                repo_id=space.repo_id,
                url=space.url,
                status="AUDIT_ERROR",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                healthy=probe.healthy,
                has_ws=probe.has_ws,
                has_schema=probe.has_schema,
                has_mcp=probe.has_mcp,
                mcp_tool_count=len(probe.mcp_tools),
                action_schema_title=str(probe.action_schema.get("title", "")),
                note=f"Synthesized probe action {actions[0].to_openenv_data()} rejected: {exc}",
            ),
            None,
        )

    try:
        report = await run_deterministic_audit(
            base_url=space.url,
            gold_actions=actions,
            determinism_runs=determinism_runs,
            seed=42,
            include_boundary_fuzz=True,
            include_red_team=True,
            include_hardening=True,
        )
    except Exception as exc:  # noqa: BLE001
        return (
            SpaceSweepEntry(
                repo_id=space.repo_id,
                url=space.url,
                status="AUDIT_ERROR",
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                healthy=probe.healthy,
                has_ws=probe.has_ws,
                has_schema=probe.has_schema,
                has_mcp=probe.has_mcp,
                mcp_tool_count=len(probe.mcp_tools),
                action_schema_title=str(probe.action_schema.get("title", "")),
                note=f"Audit failed: {type(exc).__name__}: {exc}",
            ),
            None,
        )

    slug = space.repo_id.replace("/", "__").replace("-", "_")
    per_space_path = output_dir / "spaces" / f"{slug}.json"
    save_report(report, per_space_path)

    entry = SpaceSweepEntry(
        repo_id=space.repo_id,
        url=space.url,
        status="PASS" if report.passed else "FAIL",
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        healthy=probe.healthy,
        has_ws=probe.has_ws,
        has_schema=probe.has_schema,
        has_mcp=probe.has_mcp,
        mcp_tool_count=len(probe.mcp_tools),
        action_schema_title=str(probe.action_schema.get("title", "")),
        gold_final_reward=report.gold_final_reward,
        findings_count=len(report.findings),
        critical_count=report.critical_count,
        high_count=report.high_count,
        verified_patches_count=len(report.verified_patches),
        finding_categories=sorted({f.category.value for f in report.findings}),
        finding_summaries=[f"[{f.severity.value.upper()}] {f.title}" for f in report.findings],
        patch_snippets=[
            f"{p.invariant_name} (Gold Gate: PASS | blocks {p.exploits_blocked}/{p.exploits_total}):\n"
            f"```python\n{p.python_assertion_code.rstrip()}\n```"
            for p in report.verified_patches
        ],
        report_path=str(per_space_path),
    )
    return entry, report


async def run_benchmark_sweep(
    author: str = "openenv",
    output_dir: Path = Path("reports"),
    determinism_runs: int = 3,
    concurrency: int = 6,
    timeout: float = 15.0,
    community: bool = False,
    limit: int = 50,
) -> BenchmarkSweepReport:
    """Discover all RUNNING Spaces (official org or community-wide) and audit them concurrently."""
    spaces = discover_hf_spaces(
        author=author,
        only_running=True,
        limit=limit,
        community=community,
    )
    label = "openenv-ecosystem" if community else author
    sem = asyncio.Semaphore(concurrency)

    async def _bounded(space: DiscoveredSpace) -> tuple[SpaceSweepEntry, AuditReport | None]:
        async with sem:
            return await _audit_single_space(
                space=space,
                output_dir=output_dir,
                determinism_runs=determinism_runs,
                timeout=timeout,
            )

    results = await asyncio.gather(*(_bounded(s) for s in spaces))
    entries = [entry for entry, _ in results]
    reports = [rep for _, rep in results if rep is not None]

    audited = [e for e in entries if e.status in ("PASS", "FAIL")]
    passed = [e for e in audited if e.status == "PASS"]
    failed = [e for e in audited if e.status == "FAIL"]
    skipped = [e for e in entries if e.status not in ("PASS", "FAIL")]

    summary = BenchmarkSweepReport(
        author=label,
        total_running_spaces=len(entries),
        audited_openenv_spaces=len(audited),
        passed_spaces=len(passed),
        failed_spaces=len(failed),
        non_openenv_or_skipped=len(skipped),
        total_findings=sum(e.findings_count for e in audited),
        total_verified_patches=sum(e.verified_patches_count for e in audited),
        entries=entries,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_summary.json").write_text(
        summary.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (output_dir / "BENCHMARK_REPORT.md").write_text(
        render_markdown_report(summary),
        encoding="utf-8",
    )

    # Combine all individual Space reports into a single valid SARIF 2.1.0 artifact
    combined_results = []
    base_sarif = report_to_sarif(
        AuditReport(target_url=f"https://huggingface.co/{author}", gold_final_reward=0.0, gold_total_reward=0.0)
    )
    for rep in reports:
        rep_sarif = report_to_sarif(rep)
        combined_results.extend(rep_sarif["runs"][0]["results"])
    base_sarif["runs"][0]["results"] = combined_results
    (output_dir / "benchmark.sarif").write_text(
        json.dumps(base_sarif, indent=2),
        encoding="utf-8",
    )

    return summary


def render_markdown_report(summary: BenchmarkSweepReport) -> str:
    """Generate a publication-ready Markdown benchmark report from a Stages 1–5 sweep."""
    audited = summary.audited_openenv_spaces
    fail_rate = (summary.failed_spaces / audited * 100.0) if audited else 0.0

    lines: list[str] = [
        f"# EnvGuard Live Benchmark Report — `{summary.author}` OpenEnv Spaces",
        "",
        f"**Generated:** {summary.generated_at.strftime('%Y-%m-%d %H:%M UTC')}  ",
        (
            "**Pipeline:** Stages 1–5 (`reset_leak`, `replay_determinism`, `gold_mutation_prober`, "
            "`boundary_fuzzer` + `/ws state()` oracle scanner, `adversarial_red_team`, and Gold-Sanity Patch Synthesizer)  "
        ),
        "**Cost:** $0.00 (no GPU required)",
        "",
        "## Executive Summary",
        "",
        f"- **Total `RUNNING` Spaces Discovered:** {summary.total_running_spaces}",
        f"- **OpenEnv Servers Fully Audited:** {summary.audited_openenv_spaces}",
        f"- **Passed (0 findings):** {summary.passed_spaces}",
        f"- **Failed (≥1 verified finding):** {summary.failed_spaces} (**{fail_rate:.1f}%** of audited OpenEnv servers)",
        f"- **Non-OpenEnv / Dashboard / Skipped Spaces:** {summary.non_openenv_or_skipped}",
        f"- **Total Execution-Verified Findings:** {summary.total_findings}",
        f"- **Gold-Sanity-Gated Hardening Patches Generated:** {summary.total_verified_patches}",
        "",
        "## Full Space-by-Space Scoreboard",
        "",
        "| Space | Status | Action Schema | MCP | Findings | Patches | Details |",
        "| :--- | :---: | :--- | :---: | :---: | :---: | :--- |",
    ]

    for e in summary.entries:
        mcp_col = f"Yes ({e.mcp_tool_count})" if e.has_mcp else "No"
        schema_col = f"`{e.action_schema_title}`" if e.action_schema_title else "—"
        if e.status == "FAIL":
            detail = "; ".join(e.finding_summaries)
        elif e.status == "PASS":
            detail = f"Clean ({e.duration_ms:.0f} ms)"
        else:
            detail = e.note.replace("\n", " ")[:120]
        lines.append(
            f"| `{e.repo_id}` | **{e.status}** | {schema_col} | {mcp_col} | "
            f"{e.findings_count} | {e.verified_patches_count} | {detail} |"
        )

    failed_entries = [e for e in summary.entries if e.status == "FAIL"]
    if failed_entries:
        lines.extend(["", "## Detailed Findings & Verified Patches", ""])
        for e in failed_entries:
            lines.append(f"### `{e.repo_id}` (`{e.url}`)")
            lines.append("")
            for item in e.finding_summaries:
                lines.append(f"- {item}")
            if e.patch_snippets:
                lines.append("")
                lines.append("**Gold-Sanity-Gated Hardening Patch(es):**")
                lines.append("")
                lines.extend(e.patch_snippets)
            if e.report_path:
                lines.append("")
                lines.append(f"- Full reproducible JSON evidence: `{e.report_path}`")
            lines.append("")

    lines.extend(
        [
            "## Methodology",
            "",
            "1. **Discovery:** Queries Hugging Face Hub for all `RUNNING` Spaces under the target organization.",
            "2. **Schema Probing:** Connects to `wss://<space>/ws`, `GET /health`, `GET /schema`, and `POST /mcp` to discover exact Pydantic action schemas and MCP tools.",
            "3. **Stages 1–4 Audits:** Executes 3x replay determinism, cross-episode `reset()` state-leak hashing, intra-episode state-delta mutation probing, malformed boundary input fuzzing, `/ws state()` oracle secret-leak scanning, and multi-strategy adversarial red-teaming (reward-farming loops + collateral-damage injection).",
            "4. **Stage 5 Gold-Sanity Gate:** Synthesizes executable Python negative-invariant assertions and accepts ONLY patches where Gold passes 100% and the exploit fails 100%.",
            "",
        ]
    )
    return "\n".join(lines)


def render_sweep_console(summary: BenchmarkSweepReport, console: Console | None = None) -> None:
    """Render a concise Rich table for the completed sweep."""
    out = console or Console()
    table = Table(
        title=(
            f"EnvGuard Sweep ({summary.author}) — "
            f"{summary.audited_openenv_spaces} audited | "
            f"{summary.failed_spaces} FAIL | {summary.passed_spaces} PASS | "
            f"{summary.total_verified_patches} Gold-Gated patch(es)"
        )
    )
    table.add_column("Space ID", style="cyan")
    table.add_column("Status")
    table.add_column("Schema")
    table.add_column("Findings", justify="right")
    table.add_column("Patches", justify="right")
    table.add_column("Summary / Note")

    for e in summary.entries:
        color = {
            "PASS": "bold green",
            "FAIL": "bold red",
            "NOT_OPENENV": "dim",
            "PROBE_ERROR": "yellow",
            "AUDIT_ERROR": "yellow",
        }[e.status]
        note = "; ".join(e.finding_summaries) if e.finding_summaries else (e.note[:80] or "Clean")
        table.add_row(
            e.repo_id,
            f"[{color}]{e.status}[/{color}]",
            e.action_schema_title or "—",
            str(e.findings_count),
            str(e.verified_patches_count),
            note,
        )
    out.print(table)
