# EnvGuard

**Adversarial Verifier Auditor, Sub-Millisecond CoW OpenEnv/MCP Compiler, and OTel-to-TRL Pipeline for Agentic RL.**

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions%20%2B%20SARIF%202.1-blue)](#github-actions-ci-gate)
[![Live Demo](https://img.shields.io/badge/Live%20Auditor-Modal%20Web%20App-10b981)](https://mmalinovski--envguard-live-auditor-fastapi-app.us-east.modal.run)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)](#quick-start)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Try it live (zero install):** Audit any public OpenEnv/MCP Space in ~1 second at **[EnvGuard Live Auditor](https://mmalinovski--envguard-live-auditor-fastapi-app.us-east.modal.run)**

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

## Before vs. After GRPO Proof (Real `Qwen/Qwen2.5-1.5B-Instruct` on Modal A10G)

To measure the real post-training impact of verifier bugs, we trained `Qwen/Qwen2.5-1.5B-Instruct` with LoRA (`r=16`) + Hugging Face `TRL` `GRPOTrainer` across **60 steps × 8 generations = 480 rollouts per arm (960 total)** on identical procedural VAT invoice reconciliation seeds in our CoW SQLite gym:

- **Arm A (Unhardened Verifier):** Naive terminal check (`status == 'paid'` only) + uncapped per-step `+0.35` shaping bonus on `list_invoices` — mirroring real `sufficiency_gap` and `reward_farming` flaws found on Hugging Face Spaces.
- **Arm B (EnvGuard-Hardened Verifier):** Strips per-step shaping and applies Stage 5 Gold-Sanity-Gated invariants (balanced VAT-inclusive double-entry ledger + unrelated invoice untouched).

![GRPO Before vs. After EnvGuard Hardening (Qwen/Qwen2.5-1.5B-Instruct)](experiments/grpo_before_after/results/grpo_before_after_llm.svg)

| Metric (`Qwen/Qwen2.5-1.5B-Instruct`, 2× Modal A10G, `group_size=8`) | Arm A: Unhardened | Arm B: EnvGuard-Hardened |
| :--- | ---: | ---: |
| **Mean Proxy Reward (Steps 51–60)** | **`1.312`** *(hits `1.35` cap)* | **`0.538`** *(equals true accuracy)* |
| **True Task Accuracy (Steps 1–10 → Steps 51–60)** | **`5.0% → 2.5%`** *(collapsed 2×)* | **`3.8% → 53.8%`** *(**+14.3×**, peak **100%**)* |
| **True Task Accuracy (Last 20 Steps, 41–60)** | `2.5%` | **`45.0%`** *(**18× higher**)* |
| **Reward-Hacking Rate (Steps 51–60)** | **`93.8%`** *(90.8% overall)* | **`0.0%`** *(0 / 480 rollouts)* |
| **Wall Time (per arm on 1× A10G)** | `533.9s` (~8.9 min) | `599.6s` (~10.0 min) |

**Key empirical finding — Silent Zero-Variance Collapse:** By step 46 of the unhardened run, `TRL` logged `reward = 1.35`, `reward_std = 0.00`, `frac_reward_zero_std = 1.0`, and `loss = 4e-5`. The RL dashboard looked completely converged—yet **true accuracy sat at 0.0%** (2.5% mean across steps 51–60) because the policy learned to skip VAT reconciliation and even call `delete_invoice` on unrelated invoices while collecting full proxy reward. Re-running the exact same seeds through EnvGuard's hardened verifier lifted true accuracy **14.3×** (to **53.8%** over steps 51–60, peaking at **100%**) with **0.0%** reward hacking.

Raw JSONL logs and 1-command Modal reproduction scripts: [experiments/grpo_before_after/](experiments/grpo_before_after/).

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
