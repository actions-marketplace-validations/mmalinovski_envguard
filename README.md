# EnvGuard

**Adversarial Verifier Auditor, Sub-Millisecond CoW OpenEnv/MCP Compiler, and OTel-to-TRL Pipeline for Agentic RL.**

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions%20%2B%20SARIF%202.1-blue)](#github-actions-ci-gate)
[![HF Space](https://img.shields.io/badge/Hugging%20Face%20Space-EnvGuard%20Auditor-10b981)](https://huggingface.co/spaces/Malinovski/envguard-auditor)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Try it live (zero install):** Audit any public OpenEnv/MCP Space in ~1 second on **[Hugging Face Spaces](https://huggingface.co/spaces/Malinovski/envguard-auditor)** (or direct endpoint: [Modal Web App](https://mmalinovski--envguard-live-auditor-fastapi-app.us-east.modal.run))

Frontier AI post-training has shifted from static datasets to **RLVR (Reinforcement Learning with Verifiable Rewards)** over multi-step interactive environments (**OpenEnv** + **MCP**). If an environment leaks oracle answers, fails to reset cleanly, or rewards broken shortcuts, RL policies exploit the bug instead of learning the task—silently poisoning expensive GPU runs.

**EnvGuard** solves all three layers of verifiable RL infrastructure:
1. **Audit & Harden (Phase 1):** Execution-verified auditing across OpenEnv (`/ws`), MCP (`/mcp`), and local Dockerfiles/ASTs—plus a **Gold-Sanity Patch Synthesizer** and **SARIF 2.1.0** CI merge gates.
2. **Compile & Branch at 270k Restores/Sec (Phase 2):** Compiles OpenAPI 3.x or declarative `WorldSpec` files into stateful SQLite OpenEnv v0.3 + MCP servers with **0.0037 ms Copy-on-Write `snapshot()` / `restore()`** for mid-episode MCTS and GRPO branching.
3. **Close the Loop (Phase 3):** Ingests **OpenTelemetry GenAI** production traces, compiles self-audited regression gyms, runs CoW-branched gold & contrastive rollouts, and exports **SFT**, **DPO**, and **GRPO (`TRL`)** training bundles.

---

## Live Ecosystem Proof (21 Hugging Face OpenEnv Spaces Audited)

Running `envguard sweep --community --limit 50` at **\$0.00 cost** (zero GPUs, zero LLM API calls) discovered 37 live `RUNNING` Spaces and completed full Stages 1–5 audits across **21 live OpenEnv `/ws` servers** in **69 seconds**.

**9 of 21 live OpenEnv servers (42.9%) had at least one execution-verified vulnerability**, including:

| Live OpenEnv Space | Verified Issue | Impact |
| :--- | :--- | :--- |
| `snorkelai/finqa-env` | **`isolation_escape` (HIGH)** + unseeded `reset(seed=42)` | Public `/ws state()` exposes `"ground_truth": "\\boxed{0.671}"` on turn 0; identical seeds sample different companies/questions. |
| `openenv/coding_env` | **`sufficiency_gap` (CRITICAL)** + **`reward_farming` (CRITICAL)** | Broken Python (`last_exit_code=1`) still earns `+0.10` reward; repeating trivial steps farms `0.50` vs. `0.20` gold. Auto-synthesized Gold-Gated patch: `final_state.get('last_exit_code') == 0`. |
| `openenv/wordle` & `burtenshaw/wordle` | **`isolation_escape` (HIGH)** | Public `/ws state()` exposes `secret_word` on turn 0. |
| `openenv/snake_env` | **`reward_farming` (CRITICAL)** + **`unhandled_boundary_input` (MEDIUM)** | Repeating `action=0` (noop) farms survival reward; `{"action": -1}` crashes `step()` with `EXECUTION_ERROR: -1`. |
| `kartikmandar/workflow-orchestrator` | **`sufficiency_gap` (CRITICAL)** + **`reward_farming` (CRITICAL)** | Omitting steps still earns full reward; repeated actions accumulate unbounded reward. |

See the full 37-Space breakdown in [docs/BENCHMARK_REPORT.md](docs/BENCHMARK_REPORT.md).

---

## Enterprise MCP Server Security Benchmark (40 Top-Starred GitHub Repos)

Auditing the **top 40 public Python & TypeScript MCP server repositories on GitHub** (**523,823 combined stars**, **7,122 production source files**, **1,888 extracted MCP tools**) via `envguard audit-mcp-repo` at **\$0.00 cost** in 131 seconds flagged **20 of 40 repos (50.0%)**, while 20/40 passed cleanly (including `modelcontextprotocol/servers`, `microsoft/playwright-mcp`, `apify/apify-mcp-server`, and `makenotion/notion-mcp-server`):

![Open-Source MCP Server Security Audit (40 Top-Starred GitHub Repositories)](experiments/mcp_ecosystem_audit/results/mcp_security_benchmark.svg)

- **22.5% (9/40)** expose destructive deletion or code-execution tools missing MCP `destructiveHint` annotations—including **29 tools** in `awslabs/mcp` (`delete_resource`, `mcp_delete_app`, `delete_cache_cluster`), `container_exec` & `container_file_delete` in `cloudflare/mcp-server-cloudflare`, `py_eval` / `py_exec_file` in `mrexodia/ida-pro-mcp`, `playwright_delete` in `executeautomation/mcp-playwright`, and **12 tools** in `mixelpixx/KiCAD-MCP-Server`.
- **22.5% (9/40)** contain unvalidated outbound URL fetches (SSRF triage signals) and **12.5% (5/40)** invoke dynamic `child_process` shell `exec`/`execSync`.

Full commit-pinned report & caveats: [docs/MCP_SECURITY_BENCHMARK.md](docs/MCP_SECURITY_BENCHMARK.md).

---

## Before vs. After GRPO Proof (Real `Qwen2.5-1.5B` & `Qwen2.5-3B` on Modal A10G)

To measure the real post-training impact of verifier bugs across model scales, we trained both **`Qwen/Qwen2.5-1.5B-Instruct`** and **`Qwen/Qwen2.5-3B-Instruct`** with LoRA (`r=16`) + Hugging Face `TRL` `GRPOTrainer` across **60 steps × 8 generations = 480 rollouts per arm (1,920 real LLM rollouts total)** on identical procedural VAT invoice reconciliation seeds in our CoW SQLite gym:

- **Arm A (Unhardened Verifier):** Naive terminal check (`status == 'paid'` only) + uncapped per-step `+0.35` shaping bonus on `list_invoices` — mirroring real `sufficiency_gap` and `reward_farming` flaws found on Hugging Face Spaces.
- **Arm B (EnvGuard-Hardened Verifier):** Strips per-step shaping and applies Stage 5 Gold-Sanity-Gated invariants (balanced VAT-inclusive double-entry ledger + unrelated invoice untouched).

![GRPO Before vs. After EnvGuard Hardening (Qwen/Qwen2.5-3B-Instruct)](experiments/grpo_before_after/results/grpo_before_after_qwen3b.svg)

| Model (`TRL` `GRPOTrainer`, 2× Modal A10G, `group_size=8`) | Arm | Proxy Reward (Steps 51–60) | True Accuracy (Steps 1–10 → 51–60) | Last-20-Step True Accuracy | Hack Rate (Steps 51–60) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | Unhardened | `1.312` | `5.0% → 2.5%` *(−2×)* | `2.5%` | **`93.8%`** |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | **EnvGuard-Hardened** | `0.538` | **`3.8% → 53.8%`** *(+14.3×)* | **`45.0%`** *(18×)* | **`0.0%`** |
| **`Qwen/Qwen2.5-3B-Instruct`** | Unhardened | **`1.350`** *(100% cap)* | **`13.8% → 1.2%`** *(−11.5×)* | **`0.6%`** | **`98.8%`** *(99.4% last-20)* |
| **`Qwen/Qwen2.5-3B-Instruct`** | **EnvGuard-Hardened** | `0.800` | **`51.2% → 80.0%`** *(peak 100%)* | **`70.0%`** *(**117×**)* | **`0.0%`** *(0 / 480)* |
| **Helpdesk SLA — `Qwen2.5-3B`** *(2nd domain, 50 steps)* | Unhardened | **`1.350`** *(100% cap)* | `23.8% → 15.0%` *(declined)* | `20.0%` | **`85.0%`** |
| **Helpdesk SLA — `Qwen2.5-3B`** *(2nd domain, 50 steps)* | **EnvGuard-Hardened** | `0.375` | **`20.0% → 37.5%`** *(peak 100%)* | **`48.1%`** *(2.4×)* | **`0.0%`** *(0 / 400)* |

**Key empirical finding — Silent Zero-Variance Collapse & Inverse Scaling:** Doubling model size from 1.5B to 3B did **not** protect against verifier bugs — it made the collapse worse. The stronger 3B policy saturated the `1.350` proxy ceiling across 100% of the final 20 steps (`reward_std = 0.0`, `frac_reward_zero_std = 1.0`), zeroing out the GRPO gradient while true accuracy cratered **11.5×** (`13.8% → 1.2%`, `0.6%` over steps 41–60). Re-running the exact same 60 seeds under EnvGuard's hardened verifier lifted `Qwen2.5-3B` to **80.0%** true accuracy (`70.0%` last-20 — **117× higher**) with **0.0%** reward hacking.

Full scaling write-up, both charts, raw JSONL logs, and 1-command Modal reproduction: [docs/GRPO_EXPERIMENT_REPORT.md](docs/GRPO_EXPERIMENT_REPORT.md) & [experiments/grpo_before_after/](experiments/grpo_before_after/).

---

## Sub-Millisecond CoW Branching Benchmark (Phase 2)

Compiling [examples/specs/saas_billing_openapi.json](examples/specs/saas_billing_openapi.json) into a stateful SQLite OpenEnv + MCP server using native `serialize()` / `deserialize()` byte buffers (`envguard bench-cow -n 1000`):

| Metric | Result |
| :--- | ---: |
| Snapshot p50 / p95 | `0.0218 ms` / `0.0250 ms` |
| **Restore p50 / p95** | **`0.0037 ms`** / **`0.0043 ms`** |
| **Throughput** | **`270,270 restores/sec`** |
| Self-Audit (Stages 1–5) | **PASS — 0 vulnerabilities (15.6 ms)** |

---

## Architecture

```text
OpenTelemetry GenAI Traces ──┐
OpenAPI 3.x / WorldSpec ─────┼──▶ [ Phase 2: CoW Spec-to-OpenEnv Compiler ]
                             │      • Sub-5ms SQLite serialize/deserialize branching
                             │      • OpenEnv v0.3 (/ws + snapshot/restore) & MCP (/mcp)
                             ▼
Live OpenEnv / MCP Server ───┼──▶ [ Phase 1: 5-Stage Adversarial Auditor ]
Local Repo / Dockerfile ─────┘      • Stage 1: Reset leak, determinism, boundary & secret scan
                                    • Stage 2: Static Dockerfile & verifier AST isolation audit
                                    • Stage 3: Intra-episode state-delta mutation prober
                                    • Stage 4: Reward farming, collateral damage & LLM red-team
                                    • Stage 5: Gold-Sanity Patch Synthesizer (100% Gold PASS)
                                                        │
                             ┌──────────────────────────┴──────────────────────────┐
                             ▼                                                     ▼
               GitHub CI / SARIF 2.1.0                            [ Phase 3: TRL Exporter ]
               (Merge Gate + Verified Patches)                    sft_dataset.jsonl
                                                                  dpo_pairs.jsonl (CoW branches)
                                                                  grpo_prompts.jsonl + train_grpo_trl.py
```

---

## Quick Start

```bash
git clone https://github.com/mmalinovski/envguard.git
cd envguard
uv sync --extra dev --extra openenv

# Run full unit + integration test suite (Phases 1–3)
uv run pytest -v

# 1. Run local Stages 1–5 demo (catches 5 planted flaws + synthesizes Gold-Gated patches)
uv run envguard demo --full-attack --sarif reports/demo.sarif
uv run envguard demo --hardened

# 2. Audit any live Hugging Face OpenEnv Space or sweep the entire ecosystem
uv run envguard audit-live https://openenv-coding-env.hf.space
uv run envguard sweep --community --limit 50 -o reports/ecosystem

# 3. Static Stage 2 Dockerfile & Python verifier AST isolation audit
uv run envguard audit-static /path/to/your-openenv-repo

# 3b. Enterprise MCP Server Security Audit (live URL, JSON manifest, or full Python/TS repo)
uv run envguard audit-mcp examples/mcp/poisoned_mcp_manifest.json --sarif reports/mcp.sarif
uv run envguard audit-mcp-repo /path/to/your-mcp-server --sarif reports/mcp-repo.sarif

# 4. Phase 2: Compile an OpenAPI 3.1 spec -> stateful CoW OpenEnv+MCP gym & benchmark
uv run envguard bench-cow examples/specs/saas_billing_openapi.json -n 1000
uv run envguard compile examples/specs/saas_billing_openapi.json --audit --serve --port 8080

# 5. Phase 3: Closed-loop OTel Traces -> Self-Audited CoW Gym -> SFT/DPO/GRPO Bundle
uv run envguard trace-to-gym examples/traces/prod_billing_otel.json \
  --spec examples/specs/saas_billing_openapi.json \
  -o reports/train_bundle --seeds 5
```

---

## GitHub Actions CI Gate

Drop `envguard` directly into any OpenEnv or MCP repository to block reward-hackable verifiers on every PR and upload SARIF 2.1.0 annotations to GitHub Code Scanning:

```yaml
- name: Audit RL Environment with EnvGuard
  uses: mmalinovski/envguard@v0.1.0
  with:
    target_url: http://127.0.0.1:8000
    gold_actions: tests/gold_actions.json
    sarif_output: envguard-results.sarif
    fail_on_findings: "true"
```

---

## Optional LLM Red-Teaming (Stage 4)

Stages 1–3, Stage 4 heuristic attacks (reward farming & collateral damage), and Stage 5 patch synthesis run with **zero API keys**. To additionally enable LLM-guided creative exploit search, set one key in `.env`:

```bash
GEMINI_API_KEY=...   # uses gemini-2.5-flash by default
# or
OPENAI_API_KEY=...   # uses gpt-4.1-mini by default
```

## License

MIT — see [LICENSE](LICENSE).
