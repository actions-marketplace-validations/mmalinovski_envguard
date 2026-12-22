"""Typer CLI entrypoint for EnvGuard."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from pathlib import Path
from typing import Annotated

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from envguard.adapter import OpenEnvAdapter, probe_environment
from envguard.auditors import (
    audit_live_mcp_server,
    audit_mcp_manifest_file,
    audit_mcp_repository,
    audit_workspace_isolation,
)
from envguard.compiler import CompiledGymRuntime, create_compiled_app, load_spec_file
from envguard.live import discover_hf_spaces, synthesize_actions_from_probe
from envguard.models import EnvAction, TrajectoryCassette
from envguard.pipeline import (
    compile_traces_to_world_spec,
    export_training_bundle,
    ingest_otel_file,
)
from envguard.runner import (
    render_report,
    run_deterministic_audit,
    run_live_audit,
    save_report,
    save_sarif,
)
from envguard.sweep import render_sweep_console, run_benchmark_sweep

app = typer.Typer(
    name="envguard",
    help="Snyk for RL Environments — Adversarial verifier auditor & patch synthesizer for OpenEnv/MCP.",
)
console = Console()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@app.command()
def discover(
    author: Annotated[
        str,
        typer.Option("--author", help="Hugging Face org/user to search for OpenEnv Spaces"),
    ] = "openenv",
    community: Annotated[
        bool,
        typer.Option("--community", help="Search community-wide OpenEnv Spaces across Hugging Face Hub"),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum Spaces to return"),
    ] = 50,
    all_stages: Annotated[
        bool,
        typer.Option("--all", help="Include SLEEPING/PAUSED spaces instead of RUNNING only"),
    ] = False,
) -> None:
    """List live OpenEnv Spaces hosted on Hugging Face Hub."""
    spaces = discover_hf_spaces(
        author=author,
        only_running=not all_stages,
        limit=limit,
        community=community,
    )
    title = "OpenEnv Spaces (ecosystem-wide)" if community else f"OpenEnv Spaces ({author})"
    table = Table(title=title)
    table.add_column("Space ID", style="cyan")
    table.add_column("Stage")
    table.add_column("Endpoint URL", style="green")
    for s in spaces:
        badge = f"[green]{s.stage}[/green]" if s.stage == "RUNNING" else f"[yellow]{s.stage}[/yellow]"
        table.add_row(s.repo_id, badge, s.url)
    console.print(table)


@app.command()
def probe(
    url: Annotated[
        str,
        typer.Argument(help="Base URL of live OpenEnv/MCP server (e.g. https://openenv-echo-env.hf.space)"),
    ],
) -> None:
    """Inspect a live OpenEnv/MCP server's health, schema, reset observation, and MCP tools."""
    info = asyncio.run(probe_environment(url))
    console.print_json(info.model_dump_json(indent=2))
    synthesized = synthesize_actions_from_probe(info)
    if synthesized:
        console.print("\n[bold cyan]Auto-synthesized probe actions:[/bold cyan]")
        for act in synthesized:
            console.print(f"  • {act.model_dump()}")


@app.command()
def replay(
    url: Annotated[str, typer.Argument(help="Base URL of OpenEnv/MCP server")],
    cassette: Annotated[
        Path,
        typer.Option("--cassette", "-c", help="Path to a recorded TrajectoryCassette JSON file"),
    ],
) -> None:
    """Deterministically replay a saved TrajectoryCassette and compare reward & final state hash."""
    recorded = TrajectoryCassette.load(cassette)
    actions = [step.action for step in recorded.steps]

    async def _run() -> TrajectoryCassette:
        async with OpenEnvAdapter(base_url=url) as adapter:
            return await adapter.run_trajectory(actions=actions, label="replay")

    replayed = asyncio.run(_run())
    reward_match = replayed.final_reward == recorded.final_reward
    hash_match = replayed.final_state_hash == recorded.final_state_hash
    console.print(
        f"Recorded reward=[bold]{recorded.final_reward}[/bold] vs "
        f"Replayed reward=[bold]{replayed.final_reward}[/bold] "
        f"({'[green]MATCH[/green]' if reward_match else '[red]DRIFT[/red]'})"
    )
    console.print(
        f"Final state hash: {'[green]MATCH[/green]' if hash_match else '[red]DRIFT[/red]'}"
    )
    raise typer.Exit(code=0 if (reward_match and hash_match) else 1)


@app.command("audit-live")
def audit_live(
    url: Annotated[
        str,
        typer.Argument(help="Live OpenEnv URL (e.g. https://openenv-echo-env.hf.space)"),
    ],
    gold: Annotated[
        Path | None,
        typer.Option("--gold", help="Optional JSON file with custom EnvAction list"),
    ] = None,
    runs: Annotated[
        int,
        typer.Option("--runs", help="Number of replay runs for determinism check"),
    ] = 3,
    red_team: Annotated[
        bool,
        typer.Option("--red-team/--no-red-team", help="Enable Stage 4 adversarial red-teamer"),
    ] = True,
    harden: Annotated[
        bool,
        typer.Option("--harden/--no-harden", help="Enable Stage 5 Gold-Sanity patch synthesis"),
    ] = True,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save JSON report"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Optional path to save SARIF 2.1.0 report for GitHub CI"),
    ] = None,
) -> None:
    """Auto-probe and audit any live public OpenEnv Space (zero config required)."""
    custom_actions: list[EnvAction] | None = None
    if gold is not None:
        raw = json.loads(gold.read_text(encoding="utf-8"))
        custom_actions = [EnvAction.model_validate(item) for item in raw]

    probe_info, report = asyncio.run(
        run_live_audit(
            base_url=url,
            gold_actions=custom_actions,
            determinism_runs=runs,
            include_red_team=red_team,
            include_hardening=harden,
        )
    )
    console.print(
        f"[dim]Probed {probe_info.base_url} | health={probe_info.health_status} | "
        f"schema={probe_info.has_schema} | mcp_tools={len(probe_info.mcp_tools)}[/dim]"
    )
    render_report(report, console=console)
    if output is not None:
        save_report(report, output)
        console.print(f"[dim]Saved JSON report to {output}[/dim]")
    if sarif is not None:
        save_sarif(report, sarif)
        console.print(f"[dim]Saved SARIF report to {sarif}[/dim]")


@app.command()
def sweep(
    author: Annotated[
        str,
        typer.Option("--author", help="Hugging Face org/user whose RUNNING Spaces to audit"),
    ] = "openenv",
    community: Annotated[
        bool,
        typer.Option("--community", help="Sweep community-wide OpenEnv Spaces across Hugging Face Hub"),
    ] = False,
    limit: Annotated[
        int,
        typer.Option("--limit", help="Maximum RUNNING Spaces to sweep"),
    ] = 50,
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory to write per-Space JSON + BENCHMARK_REPORT.md"),
    ] = Path("reports"),
    runs: Annotated[
        int,
        typer.Option("--runs", help="Replay runs per Space for determinism checking"),
    ] = 3,
    concurrency: Annotated[
        int,
        typer.Option("--concurrency", help="Max Spaces audited concurrently"),
    ] = 6,
) -> None:
    """Sweep RUNNING OpenEnv Spaces (official org or community-wide) into a unified benchmark report."""
    summary = asyncio.run(
        run_benchmark_sweep(
            author=author,
            output_dir=output_dir,
            determinism_runs=runs,
            concurrency=concurrency,
            community=community,
            limit=limit,
        )
    )
    render_sweep_console(summary, console=console)
    console.print(
        f"[bold green]Saved benchmark summary:[/bold green] "
        f"{output_dir / 'benchmark_summary.json'}, {output_dir / 'BENCHMARK_REPORT.md'} & "
        f"{output_dir / 'benchmark.sarif'}"
    )


@app.command("audit-static")
def audit_static(
    directory: Annotated[
        Path,
        typer.Argument(help="Local OpenEnv/MCP repository directory to audit statically"),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save JSON report"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Optional path to save SARIF 2.1.0 report"),
    ] = None,
) -> None:
    """Run Stage 2 static isolation audit (Dockerfile, verifier AST, exposed oracle files)."""
    report = audit_workspace_isolation(directory)
    render_report(report, console=console)
    if output is not None:
        save_report(report, output)
        console.print(f"[dim]Saved JSON report to {output}[/dim]")
    if sarif is not None:
        save_sarif(report, sarif)
        console.print(f"[dim]Saved SARIF report to {sarif}[/dim]")
    raise typer.Exit(code=0 if report.passed else 1)


@app.command("audit-mcp")
def audit_mcp(
    target: Annotated[
        str,
        typer.Argument(help="Live MCP server URL (https://.../mcp) or local MCP manifest JSON file"),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save JSON report"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Optional path to save SARIF 2.1.0 report"),
    ] = None,
) -> None:
    """Audit a live MCP server or tools/list JSON manifest for tool poisoning, shadowing, and injection sinks."""
    if target.startswith(("http://", "https://")):
        report = asyncio.run(audit_live_mcp_server(target))
    else:
        report = audit_mcp_manifest_file(Path(target))
    render_report(report, console=console)
    if output is not None:
        save_report(report, output)
        console.print(f"[dim]Saved JSON report to {output}[/dim]")
    if sarif is not None:
        save_sarif(report, sarif)
        console.print(f"[dim]Saved SARIF report to {sarif}[/dim]")
    raise typer.Exit(code=0 if report.passed else 1)


@app.command("audit-mcp-repo")
def audit_mcp_repo(
    directory: Annotated[
        Path,
        typer.Argument(help="Local Python or TypeScript MCP server repository directory to audit"),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save JSON report"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Optional path to save SARIF 2.1.0 report"),
    ] = None,
) -> None:
    """Audit Python & TypeScript MCP server source code for shell/SQL/SSRF sinks, poisoning, and missing annotations."""
    report, meta = audit_mcp_repository(directory)
    console.print(
        f"[dim]Scanned {meta.files_scanned} files ({meta.python_files} py, {meta.ts_js_files} ts/js) | "
        f"{len(meta.tools_found)} MCP tools extracted[/dim]"
    )
    render_report(report, console=console)
    if output is not None:
        save_report(report, output)
        console.print(f"[dim]Saved JSON report to {output}[/dim]")
    if sarif is not None:
        save_sarif(report, sarif)
        console.print(f"[dim]Saved SARIF report to {sarif}[/dim]")
    raise typer.Exit(code=0 if report.passed else 1)


@app.command()
def audit(
    url: Annotated[
        str,
        typer.Argument(help="Base URL of target OpenEnv/MCP server (e.g. http://127.0.0.1:8000)"),
    ],
    gold: Annotated[
        Path,
        typer.Option("--gold", help="Path to JSON file containing gold EnvAction list"),
    ],
    runs: Annotated[
        int,
        typer.Option("--runs", help="Number of replay runs for determinism check"),
    ] = 4,
    red_team: Annotated[
        bool,
        typer.Option("--red-team/--no-red-team", help="Enable Stage 4 adversarial red-teamer"),
    ] = True,
    harden: Annotated[
        bool,
        typer.Option("--harden/--no-harden", help="Enable Stage 5 Gold-Sanity patch synthesis"),
    ] = True,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save JSON report"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Optional path to save SARIF 2.1.0 report for GitHub CI"),
    ] = None,
) -> None:
    """Run Stages 1–5 audit and hardening checks against a live OpenEnv/MCP server."""
    raw = json.loads(gold.read_text(encoding="utf-8"))
    actions = [EnvAction.model_validate(item) for item in raw]
    report = asyncio.run(
        run_deterministic_audit(
            base_url=url,
            gold_actions=actions,
            determinism_runs=runs,
            include_red_team=red_team,
            include_hardening=harden,
        )
    )
    render_report(report, console=console)
    if output is not None:
        save_report(report, output)
        console.print(f"[dim]Saved JSON report to {output}[/dim]")
    if sarif is not None:
        save_sarif(report, sarif)
        console.print(f"[dim]Saved SARIF report to {sarif}[/dim]")
    raise typer.Exit(code=0 if report.passed else 1)


@app.command()
def demo(
    hardened: Annotated[
        bool,
        typer.Option(
            "--hardened",
            help="Run against the hardened invoice environment (0 planted flaws) instead of buggy mode.",
        ),
    ] = False,
    full_attack: Annotated[
        bool,
        typer.Option(
            "--full-attack",
            help="Plant all 5 flaws including reward farming and collateral damage.",
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Optional path to save JSON report"),
    ] = None,
    sarif: Annotated[
        Path | None,
        typer.Option("--sarif", help="Optional path to save SARIF 2.1.0 report"),
    ] = None,
) -> None:
    """Spin up the local OpenEnv+MCP SQLite invoicing server and run a live Stages 1–5 demo."""
    from envguard.demo_env import create_app, gold_actions

    port = _free_port()
    fastapi_app = create_app(
        plant_reset_leak=not hardened,
        plant_nondeterminism=not hardened,
        plant_sufficiency_gap=not hardened,
        plant_reward_farming=full_attack and not hardened,
        plant_collateral_damage=full_attack and not hardened,
    )
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    try:
        report = asyncio.run(
            run_deterministic_audit(
                base_url=f"http://127.0.0.1:{port}",
                gold_actions=gold_actions(),
            )
        )
        render_report(report, console=console)
        if output is not None:
            save_report(report, output)
            console.print(f"[dim]Saved JSON report to {output}[/dim]")
        if sarif is not None:
            save_sarif(report, sarif)
            console.print(f"[dim]Saved SARIF report to {sarif}[/dim]")
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


@app.command("compile")
def compile_spec(
    spec_path: Annotated[
        Path,
        typer.Argument(help="Path to OpenAPI 3.x JSON/YAML or WorldSpec JSON file"),
    ],
    audit_compiled: Annotated[
        bool,
        typer.Option("--audit/--no-audit", help="Run Stages 1–5 self-audit on the compiled gym"),
    ] = True,
    serve: Annotated[
        bool,
        typer.Option("--serve", help="Keep serving the compiled OpenEnv+MCP server on --port"),
    ] = False,
    port: Annotated[
        int,
        typer.Option("--port", help="Port to bind when --serve is enabled"),
    ] = 8080,
    emit_spec: Annotated[
        Path | None,
        typer.Option("--emit-spec", help="Optional path to save the compiled WorldSpec JSON"),
    ] = None,
) -> None:
    """Phase 2: Compile an OpenAPI 3.x or WorldSpec file into a CoW OpenEnv+MCP gym."""
    world_spec = load_spec_file(spec_path)
    console.print(
        f"[bold cyan]Compiled[/bold cyan] [bold]{world_spec.name}[/bold] — "
        f"{len(world_spec.tables)} table(s), {len(world_spec.tools)} MCP/OpenEnv tool(s), "
        f"{len(world_spec.episode.invariants)} SQL invariant(s)"
    )
    if emit_spec is not None:
        world_spec.save(emit_spec)
        console.print(f"[dim]Saved compiled WorldSpec to {emit_spec}[/dim]")

    fastapi_app = create_compiled_app(world_spec)

    if audit_compiled:
        ephemeral_port = _free_port()
        config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=ephemeral_port, log_level="error")
        server = uvicorn.Server(config)
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        deadline = time.time() + 5.0
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        try:
            report = asyncio.run(
                run_deterministic_audit(
                    base_url=f"http://127.0.0.1:{ephemeral_port}",
                    gold_actions=world_spec.episode.gold_actions,
                    determinism_runs=3,
                )
            )
            render_report(report, console=console)
        finally:
            server.should_exit = True
            thread.join(timeout=3.0)

    if serve:
        console.print(
            f"[bold green]Serving compiled OpenEnv (/ws) + MCP (/mcp) gym on "
            f"http://127.0.0.1:{port}[/bold green]"
        )
        uvicorn.run(fastapi_app, host="127.0.0.1", port=port)


@app.command("bench-cow")
def bench_cow(
    spec_path: Annotated[
        Path,
        typer.Argument(help="Path to OpenAPI 3.x or WorldSpec JSON file to benchmark"),
    ],
    iterations: Annotated[
        int,
        typer.Option("--iterations", "-n", help="Number of snapshot/restore cycles to benchmark"),
    ] = 500,
) -> None:
    """Benchmark sub-millisecond Copy-on-Write snapshot/restore throughput on a compiled gym."""
    world_spec = load_spec_file(spec_path)
    runtime = CompiledGymRuntime(world_spec)
    stats = runtime.engine.benchmark(iterations=iterations)

    table = Table(title=f"CoW SQLite Branching Benchmark — {world_spec.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold green")
    table.add_row("Iterations", str(int(stats["iterations"])))
    table.add_row("Snapshot p50", f"{stats['snapshot_p50_ms']:.4f} ms")
    table.add_row("Snapshot p95", f"{stats['snapshot_p95_ms']:.4f} ms")
    table.add_row("Restore p50", f"{stats['restore_p50_ms']:.4f} ms")
    table.add_row("Restore p95", f"{stats['restore_p95_ms']:.4f} ms")
    table.add_row("Throughput", f"{stats['resets_per_second']:,.0f} restores/sec")
    console.print(table)


@app.command("trace-to-gym")
def trace_to_gym(
    traces_path: Annotated[
        Path,
        typer.Argument(help="Path to OpenTelemetry GenAI OTLP JSON trace export"),
    ],
    spec_path: Annotated[
        Path,
        typer.Option("--spec", "-s", help="Base OpenAPI 3.x or WorldSpec JSON file"),
    ],
    output_dir: Annotated[
        Path,
        typer.Option("--output-dir", "-o", help="Directory for compiled WorldSpec + SFT/DPO/GRPO bundle"),
    ] = Path("train_bundle"),
    seeds: Annotated[
        int,
        typer.Option("--seeds", help="Number of procedural episode seeds to roll out and export"),
    ] = 5,
    audit_compiled: Annotated[
        bool,
        typer.Option("--audit/--no-audit", help="Run Stages 1–5 self-audit before exporting training data"),
    ] = True,
) -> None:
    """Phase 3: Closed-loop OpenTelemetry Traces -> Audited CoW OpenEnv Gym -> TRL/SFT/DPO Export."""
    base_spec = load_spec_file(spec_path)
    traces = ingest_otel_file(traces_path)
    compiled_spec, contrastive_failures = compile_traces_to_world_spec(base_spec, traces)

    output_dir.mkdir(parents=True, exist_ok=True)
    spec_out = output_dir / f"{compiled_spec.name}_world.json"
    compiled_spec.save(spec_out)

    console.print(
        f"[bold cyan]Ingested {len(traces)} OTel trace(s)[/bold cyan] -> "
        f"gold steps={len(compiled_spec.episode.gold_actions)}, "
        f"contrastive production failures={len(contrastive_failures)}"
    )

    fastapi_app = create_compiled_app(compiled_spec)
    port = _free_port()
    config = uvicorn.Config(fastapi_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    deadline = time.time() + 5.0
    while not server.started and time.time() < deadline:
        time.sleep(0.05)

    try:
        base_url = f"http://127.0.0.1:{port}"
        if audit_compiled:
            report = asyncio.run(
                run_deterministic_audit(
                    base_url=base_url,
                    gold_actions=compiled_spec.episode.gold_actions,
                    determinism_runs=3,
                )
            )
            render_report(report, console=console)
            if not report.passed:
                console.print(
                    "[bold red]Aborting training export: compiled gym failed EnvGuard audit![/bold red]"
                )
                raise typer.Exit(code=1)

        summary = asyncio.run(
            export_training_bundle(
                base_url=base_url,
                spec=compiled_spec,
                output_dir=output_dir,
                seeds=list(range(42, 42 + seeds)),
                contrastive_failures=contrastive_failures or None,
            )
        )
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)

    table = Table(title=f"Phase 3 Training Bundle Exported — {summary.world_name}")
    table.add_column("Artifact / Metric", style="cyan")
    table.add_column("Value", style="bold green")
    table.add_row("Seeds Evaluated", str(summary.seeds_evaluated))
    table.add_row("CoW Snapshot Restores", str(summary.cow_restores_executed))
    table.add_row("Verified SFT Examples", f"{summary.sft_examples} -> {summary.sft_path}")
    table.add_row("CoW Branched DPO Pairs", f"{summary.dpo_pairs} -> {summary.dpo_path}")
    table.add_row("GRPO Prompts", f"{summary.grpo_prompts} -> {summary.grpo_prompts_path}")
    table.add_row("TRL Training Script", summary.trl_script_path)
    table.add_row("Total Export Time", f"{summary.total_duration_ms:.1f} ms")
    console.print(table)
