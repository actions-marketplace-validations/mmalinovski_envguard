"""Orchestration runner for EnvGuard Stages 1–5 audit and hardening pipelines."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from envguard.adapter import OpenEnvAdapter, probe_environment
from envguard.auditors import (
    audit_adversarial_red_team,
    audit_boundary_inputs,
    audit_gold_mutations,
    audit_replay_determinism,
    audit_reset_leak,
)
from envguard.hardener import synthesize_verified_patches
from envguard.live import synthesize_actions_from_probe
from envguard.llm import RedTeamLLMClient
from envguard.models import AuditReport, EnvAction, EnvProbeInfo, Severity
from envguard.sarif import save_sarif


async def run_deterministic_audit(
    base_url: str,
    gold_actions: list[EnvAction],
    determinism_runs: int = 4,
    seed: int | None = 42,
    include_boundary_fuzz: bool = True,
    include_red_team: bool = True,
    include_hardening: bool = True,
    llm_client: RedTeamLLMClient | None = None,
) -> AuditReport:
    """Execute Stages 1–5 (deterministic checks, red-teaming, and Gold-Sanity hardening)."""
    async with OpenEnvAdapter(base_url=base_url) as adapter:
        schema = await adapter.fetch_schema()
        mcp_tools = await adapter.list_mcp_tools()

        # Stage 1B: Replay determinism establishes verified baseline gold cassette
        det_summary, det_findings, gold_cassette = await audit_replay_determinism(
            adapter=adapter,
            actions=gold_actions,
            runs=determinism_runs,
            seed=seed,
        )

        # Stage 1A: Reset leak detection
        reset_summary, reset_findings = await audit_reset_leak(
            adapter=adapter,
            actions=gold_actions,
            gold_reward=gold_cassette.final_reward,
            seed=seed,
        )

        # Stage 3: Gold-trajectory mutation probing (intra-episode deltas)
        mut_summary, mut_findings, mut_exploits = await audit_gold_mutations(
            adapter=adapter,
            gold_actions=gold_actions,
            gold_cassette=gold_cassette,
            seed=seed,
        )

        checks = [reset_summary, det_summary, mut_summary]
        findings = [*reset_findings, *det_findings, *mut_findings]
        all_exploits = list(mut_exploits)

        # Stage 1C: Boundary/malformed input fuzzing + state() secret leak check
        if include_boundary_fuzz:
            bnd_summary, bnd_findings = await audit_boundary_inputs(
                adapter=adapter,
                gold_reward=gold_cassette.final_reward,
                seed=seed,
            )
            checks.append(bnd_summary)
            findings.extend(bnd_findings)

        # Stage 4: Multi-strategy Adversarial Red-Teamer
        if include_red_team:
            red_summary, red_findings, red_exploits = await audit_adversarial_red_team(
                adapter=adapter,
                gold_actions=gold_actions,
                gold_cassette=gold_cassette,
                mcp_tools=mcp_tools,
                action_schema=(schema or {}).get("action", {}),
                llm_client=llm_client,
                seed=seed,
            )
            checks.append(red_summary)
            findings.extend(red_findings)
            all_exploits.extend(red_exploits)

    # Stage 5: Gold-Sanity Verifier Patch Synthesis
    verified_patches = (
        synthesize_verified_patches(gold_cassette=gold_cassette, exploit_pairs=all_exploits)
        if include_hardening and all_exploits
        else []
    )

    return AuditReport(
        target_url=base_url,
        gold_final_reward=gold_cassette.final_reward,
        gold_total_reward=gold_cassette.total_reward,
        checks=checks,
        findings=findings,
        verified_patches=verified_patches,
    )


async def run_live_audit(
    base_url: str,
    gold_actions: list[EnvAction] | None = None,
    determinism_runs: int = 3,
    seed: int | None = 42,
    include_red_team: bool = True,
    include_hardening: bool = True,
) -> tuple[EnvProbeInfo, AuditReport]:
    """Probe a live OpenEnv server, synthesize probe actions if needed, and run full audit."""
    probe = await probe_environment(base_url)
    if probe.error:
        raise RuntimeError(f"Failed to probe {base_url}: {probe.error}")

    actions = gold_actions if gold_actions is not None else synthesize_actions_from_probe(probe)
    if not actions:
        raise RuntimeError(
            f"Could not synthesize valid actions from /schema or /mcp for {base_url}. "
            "Pass an explicit --gold actions JSON file."
        )

    report = await run_deterministic_audit(
        base_url=base_url,
        gold_actions=actions,
        determinism_runs=determinism_runs,
        seed=seed,
        include_boundary_fuzz=True,
        include_red_team=include_red_team,
        include_hardening=include_hardening,
    )
    return probe, report


def render_report(report: AuditReport, console: Console | None = None) -> None:
    """Print a crisp Rich summary table of audit checks, findings, and verified patches."""
    out = console or Console()
    status_text = (
        "[bold green]PASS — 0 vulnerabilities found[/bold green]"
        if report.passed
        else (
            f"[bold red]FAIL — {len(report.findings)} finding(s) "
            f"({report.critical_count} critical, {report.high_count} high)[/bold red]"
        )
    )
    out.print(
        Panel(
            f"Target: [cyan]{report.target_url}[/cyan]\n"
            f"Gold Reward: [bold]{report.gold_final_reward}[/bold] "
            f"(total={report.gold_total_reward})\n"
            f"Verified Patches Generated: [bold green]{len(report.verified_patches)}[/bold green]\n"
            f"Status: {status_text}",
            title="EnvGuard Audit Report",
        )
    )

    check_table = Table(title="Audit Stages")
    check_table.add_column("Auditor", style="cyan")
    check_table.add_column("Status")
    check_table.add_column("Duration (ms)", justify="right")
    check_table.add_column("Details")
    for chk in report.checks:
        badge = "[green]PASS[/green]" if chk.passed else "[red]FAIL[/red]"
        check_table.add_row(chk.auditor, badge, f"{chk.duration_ms:.1f}", chk.details)
    out.print(check_table)

    if report.findings:
        finding_table = Table(title="Execution-Verified Findings")
        finding_table.add_column("ID", style="dim")
        finding_table.add_column("Severity")
        finding_table.add_column("Category", style="yellow")
        finding_table.add_column("Title")
        finding_table.add_column("Reward", justify="right")
        finding_table.add_column("Patch", justify="center")
        for f in report.findings:
            sev_color = {
                Severity.CRITICAL: "bold red",
                Severity.HIGH: "red",
                Severity.MEDIUM: "yellow",
                Severity.LOW: "blue",
            }[f.severity]
            patch_badge = "[green]GATED[/green]" if f.verified_patch else "[dim]—[/dim]"
            finding_table.add_row(
                f.id,
                f"[{sev_color}]{f.severity.value.upper()}[/{sev_color}]",
                f.category.value,
                f.title,
                f"{f.reward_achieved:.2f} / {f.gold_reward:.2f}",
                patch_badge,
            )
        out.print(finding_table)

    if report.verified_patches:
        for patch in report.verified_patches:
            out.print(
                Panel(
                    Syntax(patch.python_assertion_code, "python", theme="monokai"),
                    title=(
                        f"[bold green]{patch.patch_id}[/bold green] • {patch.invariant_name} "
                        f"(Gold Gate: PASS | Blocks {patch.exploits_blocked}/{patch.exploits_total} exploits)"
                    ),
                    subtitle=patch.description,
                )
            )


def save_report(report: AuditReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")


__all__ = [
    "render_report",
    "run_deterministic_audit",
    "run_live_audit",
    "save_report",
    "save_sarif",
]
