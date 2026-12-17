# EnvGuard

**Adversarial Verifier Auditor, Sub-Millisecond CoW OpenEnv/MCP Compiler, and OTel-to-TRL Pipeline for Agentic RL.**

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions%20%2B%20SARIF%202.1-blue)](#github-actions-ci-gate)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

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
git clone https://github.com/<your-handle>/envguard.git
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
  uses: <your-handle>/envguard@v0.1.0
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
