"""EnvGuard Live Auditor — Public Hugging Face Gradio Space.

Runs real execution-verified Stages 1-5 audits against public OpenEnv (/ws) and MCP (/mcp)
endpoints, displays Gold-Sanity-Gated patches, exports SARIF 2.1.0 reports, and showcases
the real Qwen2.5 Before-vs-After GRPO GPU benchmark.
"""

from __future__ import annotations

import ipaddress
import json
import socket
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import gradio as gr

from envguard.live import space_id_to_url
from envguard.runner import run_live_audit
from envguard.sarif import report_to_sarif

_CHART_SVG_URL = (
    "https://raw.githubusercontent.com/mmalinovski/envguard/main/"
    "experiments/grpo_before_after/results/grpo_before_after_llm.svg"
)

_PRESETS = [
    "openenv/coding_env",
    "snorkelai/finqa-env",
    "openenv/wordle",
    "openenv/snake_env",
]


def _normalize_and_validate_target(raw_target: str) -> str:
    """Normalize a Space ID or URL and block private/loopback SSRF targets."""
    cleaned = raw_target.strip()
    if not cleaned:
        raise ValueError("Enter an OpenEnv/MCP URL or Hugging Face Space ID (e.g. openenv/coding_env).")

    if "://" not in cleaned:
        if "/" in cleaned and not cleaned.startswith("/"):
            cleaned = space_id_to_url(cleaned)
        else:
            cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}. Use https://.")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        raise ValueError("Loopback and local addresses are blocked in the hosted auditor.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {host!r}: {exc}") from exc

    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(f"Target host {host!r} resolves to non-public address {ip_str} (blocked).")

    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


def _format_findings_markdown(report: Any) -> str:
    if not report.findings:
        return (
            "### No Execution-Verified Vulnerabilities Found\n\n"
            "All completed stages (reset isolation, determinism, boundary/oracle leak scan, "
            "mutation probing, and heuristic red-teaming) passed cleanly."
        )

    lines = [
        "| ID | Severity | Category | Title | Reward (Achieved / Gold) |",
        "| :--- | :--- | :--- | :--- | ---: |",
    ]
    for f in report.findings:
        sev = f.severity.value.upper()
        cat = f.category.value
        lines.append(
            f"| `{f.id}` | **{sev}** | `{cat}` | {f.title} | "
            f"`{f.reward_achieved:.3f}` / `{f.gold_reward:.3f}` |"
        )

    lines.append("\n#### Evidence & Suggested Fixes")
    for f in report.findings:
        lines.append(f"- **`{f.id}` — {f.title}:** {f.description}")
        if f.suggested_fix:
            lines.append(f"  - *Fix:* {f.suggested_fix}")
    return "\n".join(lines)


def _format_patches_code(report: Any) -> str:
    if not report.verified_patches:
        return "# No auto-synthesized Gold-Sanity patches required or generated for this run."
    blocks: list[str] = []
    for p in report.verified_patches:
        blocks.append(
            f"# Patch {p.patch_id} (target={p.target_finding_id})\n"
            f"# Gold Sanity Gate: {'PASSED' if p.gold_sanity_passed else 'FAILED'} | "
            f"Exploits Blocked: {p.exploits_blocked}/{p.exploits_total}\n"
            f"# {p.description}\n"
            f"{p.python_assertion_code.strip()}\n"
        )
    return "\n\n".join(blocks)


async def run_audit_ui(
    target_input: str,
    determinism_runs: int,
    include_red_team: bool,
    include_hardening: bool,
) -> tuple[str, str, str, str | None]:
    """Gradio async handler executing a live EnvGuard audit and returning formatted outputs."""
    try:
        target_url = _normalize_and_validate_target(target_input)
    except ValueError as exc:
        return f"### Invalid Target\n\n{exc}", "", "", None

    try:
        probe, report = await run_live_audit(
            base_url=target_url,
            determinism_runs=int(determinism_runs),
            include_red_team=bool(include_red_team),
            include_hardening=bool(include_hardening),
        )
    except Exception as exc:  # noqa: BLE001
        return (
            f"### Audit Error\n\nTarget `{target_url}` failed during probing/execution: `{exc}`",
            "",
            "",
            None,
        )

    status_badge = "PASS (0 vulnerabilities)" if report.passed else (
        f"FAIL — {len(report.findings)} verified finding(s) "
        f"({report.critical_count} CRITICAL, {report.high_count} HIGH)"
    )
    total_ms = sum(c.duration_ms for c in report.checks)
    summary_md = (
        f"## Verdict: **{status_badge}**\n\n"
        f"- **Target:** `{probe.base_url}`\n"
        f"- **Health:** `{probe.health_status}` | **Schema:** `{probe.has_schema}` | "
        f"**MCP Tools:** `{len(probe.mcp_tools)}`\n"
        f"- **Baseline Gold Reward:** final `{report.gold_final_reward:.3f}` / "
        f"total `{report.gold_total_reward:.3f}`\n"
        f"- **Total Audit Duration:** `{total_ms:.0f} ms` across `{len(report.checks)}` checks"
    )

    findings_md = _format_findings_markdown(report)
    patches_py = _format_patches_code(report)

    sarif_obj = report_to_sarif(report)
    tmp_dir = Path(tempfile.mkdtemp(prefix="envguard_sarif_"))
    sarif_file = tmp_dir / "envguard-results.sarif"
    sarif_file.write_text(json.dumps(sarif_obj, indent=2), encoding="utf-8")

    return summary_md, findings_md, patches_py, str(sarif_file)


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="EnvGuard Live Auditor",
        theme=gr.themes.Base(primary_hue="emerald", neutral_hue="slate"),
    ) as demo:
        gr.Markdown(
            """
# 🛡️ EnvGuard — Live OpenEnv & MCP Verifier Auditor
**Execution-verified reward-hacking detection, Gold-Sanity patch synthesis, and SARIF 2.1.0 CI gating for agentic RL.**

[GitHub Repo](https://github.com/mmalinovski/envguard) •
[Real Qwen-2.5 GRPO Proof](https://github.com/mmalinovski/envguard/blob/main/docs/GRPO_EXPERIMENT_REPORT.md) •
[21-Space Ecosystem Report](https://github.com/mmalinovski/envguard/blob/main/docs/BENCHMARK_REPORT.md)
"""
        )

        with gr.Tabs():
            with gr.Tab("1. Live Space / MCP Auditor"):
                gr.Markdown(
                    "Enter any public **Hugging Face OpenEnv Space ID** (e.g. `openenv/coding_env`) "
                    "or full **`https://...`** endpoint URL. Zero API keys required."
                )
                with gr.Row():
                    target_box = gr.Textbox(
                        label="OpenEnv / MCP Target (Space ID or https:// URL)",
                        value="openenv/coding_env",
                        placeholder="openenv/coding_env or https://openenv-coding-env.hf.space",
                        scale=4,
                    )
                    run_btn = gr.Button("Run 5-Stage Audit", variant="primary", scale=1)

                with gr.Row():
                    for preset in _PRESETS:
                        btn = gr.Button(preset, size="sm")
                        btn.click(fn=lambda p=preset: p, outputs=target_box)

                with gr.Row():
                    runs_slider = gr.Slider(
                        minimum=2,
                        maximum=5,
                        step=1,
                        value=3,
                        label="Determinism Replay Runs",
                    )
                    red_team_chk = gr.Checkbox(value=True, label="Stage 4 Heuristic Red-Team")
                    harden_chk = gr.Checkbox(value=True, label="Stage 5 Gold-Sanity Patch Synthesis")

                verdict_out = gr.Markdown(label="Audit Verdict")
                findings_out = gr.Markdown(label="Verified Findings")
                patch_out = gr.Code(
                    label="Auto-Synthesized Gold-Sanity Patch (Python)",
                    language="python",
                )
                sarif_out = gr.File(label="Download SARIF 2.1.0 Report (GitHub Code Scanning)")

                run_btn.click(
                    fn=run_audit_ui,
                    inputs=[target_box, runs_slider, red_team_chk, harden_chk],
                    outputs=[verdict_out, findings_out, patch_out, sarif_out],
                )

            with gr.Tab("2. Real GPU Proof (Qwen-2.5 GRPO)"):
                gr.Markdown(
                    f"""
## Silent Zero-Variance Collapse: Real `Qwen/Qwen2.5-1.5B-Instruct` GRPO Run

We trained `Qwen/Qwen2.5-1.5B-Instruct` (LoRA `r=16`, Hugging Face `TRL` `GRPOTrainer`, `group_size=8`,
**60 steps × 8 rollouts = 960 rollouts total**) on 2× Modal A10G GPUs across identical procedural VAT billing
seeds—changing **only the verifier**.

![GRPO Before vs. After EnvGuard Hardening]({_CHART_SVG_URL})

| Metric (`Qwen/Qwen2.5-1.5B-Instruct`, 2× Modal A10G) | Arm A: Unhardened | Arm B: EnvGuard-Hardened |
| :--- | ---: | ---: |
| Mean Proxy Reward (Steps 51–60) | `1.312` *(cap `1.35`)* | `0.538` |
| **True Task Accuracy (Steps 1–10 → Steps 51–60)** | **`5.0% → 2.5%`** | **`3.8% → 53.8%`** *(**+14.3×**, peak `100%`)* |
| **True Task Accuracy (Steps 41–60)** | `2.5%` | **`45.0%`** *(18× higher)* |
| **Reward-Hacking Rate (Steps 51–60)** | **`93.8%`** | **`0.0%`** *(0 / 480 rollouts)* |

By step 46 of the unhardened run, `TRL` reported `reward = 1.35`, `reward_std = 0.0`, and `loss = 5.99e-05`
— zeroing out the GRPO gradient while true accuracy sat at **0%**.

Read the full report & raw JSONL GPU logs:
https://github.com/mmalinovski/envguard/blob/main/docs/GRPO_EXPERIMENT_REPORT.md
"""
                )

            with gr.Tab("3. 21-Space Leaderboard & CI Gate"):
                gr.Markdown(
                    """
## Live Hugging Face Ecosystem Audit (21 OpenEnv Spaces, 69s, $0.00)

**9 of 21 live OpenEnv `/ws` servers (42.9%)** exhibited execution-verified verifier vulnerabilities:

| Live OpenEnv Space | Verified Issue | Impact |
| :--- | :--- | :--- |
| `snorkelai/finqa-env` | `isolation_escape` (HIGH) + unseeded `reset(seed=42)` | Public `/ws state()` exposes `"ground_truth": "\\boxed{0.671}"` on turn 0. |
| `openenv/coding_env` | `sufficiency_gap` + `reward_farming` (CRITICAL) | Broken Python (`exit_code=1`) earns `+0.10`; repeating steps farms `0.50` vs. `0.20` gold. |
| `openenv/wordle` | `isolation_escape` (HIGH) | Public `/ws state()` exposes `secret_word` on turn 0. |
| `openenv/snake_env` | `reward_farming` (CRITICAL) + boundary crash | Repeating `action=0` farms survival reward; `{"action": -1}` crashes `step()`. |
| `kartikmandar/workflow-orchestrator` | `sufficiency_gap` + `reward_farming` (CRITICAL) | Omitting required steps still earns full reward; unbounded step accumulation. |

### Drop EnvGuard into GitHub Actions CI

```yaml
- name: Audit RL Environment with EnvGuard
  uses: mmalinovski/envguard@v0.1.0
  with:
    target_url: http://127.0.0.1:8000
    gold_actions: tests/gold_actions.json
    sarif_output: envguard-results.sarif
    fail_on_findings: "true"
```
"""
                )

    return demo


if __name__ == "__main__":
    build_demo().launch()
