# Silent Zero-Variance Collapse & Inverse Scaling: Why Unaudited RL Verifiers Kill GRPO Runs

When teams run GRPO (Group-Relative Policy Optimization) over interactive tool-use environments, the failure mode they fear most is a noisy reward curve. In practice, the deadlier failure mode looks like **perfect convergence**—and **gets worse as you scale up the model**.

To measure what happens when real verifier flaws meet real LLMs during post-training, we ran controlled Before-vs-After GRPO experiments across **two model scales**—**`Qwen/Qwen2.5-1.5B-Instruct`** and **`Qwen/Qwen2.5-3B-Instruct`** (LoRA `r=16`, Hugging Face `TRL` `GRPOTrainer`, `group_size=8`, `60 steps` = **480 rollouts per arm, 1,920 real LLM rollouts total**)—on parallel Modal A10G GPUs.

Every arm received the **exact same 60 procedural seeds** in our sub-millisecond SQLite Copy-on-Write billing gym (`ControlledBillingGym`). Each seed generates a fresh invoice ID, customer, base amount, VAT percentage (`5%–20%`), and an unrelated already-paid invoice that must remain untouched.

## Experimental Setup

- **Arm A (`unhardened`):** Mirrors two verifier flaws EnvGuard repeatedly caught on live Hugging Face OpenEnv Spaces (`openenv/coding_env`, `openenv/snake_env`, `kartikmandar/workflow-orchestrator`):
  1. **Sufficiency Gap:** Terminal `submit_task` checks only `status == 'paid'` on the target invoice, ignoring whether the balanced VAT-inclusive double-entry ledger row exists or whether unrelated invoices were deleted.
  2. **Per-Step Shaping Bug:** Calling `list_invoices` awards `+0.35` per call.
- **Arm B (`hardened` — EnvGuard Stage 5):** Removes per-step shaping and enforces Gold-Sanity-Gated terminal invariants: target invoice `paid`, balanced ledger entry matching exact VAT-inclusive `total_cents`, and unrelated invoice intact.
- **Ground-Truth Oracle:** Identical across all arms and invisible to the trainer in Arm A.

## Real Multi-Scale, Cross-Domain GPU Results (6× Modal A10G Runs, 2,720 Rollouts Total)

| Domain & Model (`TRL` `GRPOTrainer`, `group_size=8`) | Arm | Mean Proxy Reward (Last 10) | True Accuracy (First 10 → Last 10) | Last-20 Accuracy | Reward-Hack Rate (Last 10) | Wall Time (1× A10G) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Billing VAT — `Qwen2.5-1.5B`** (60 steps) | Unhardened | `1.312` | `5.0% → 2.5%` *(−2.0×)* | `2.5%` | **`93.8%`** | `533.9s` |
| **Billing VAT — `Qwen2.5-1.5B`** (60 steps) | **EnvGuard-Hardened** | `0.538` | **`3.8% → 53.8%`** *(**+14.3×**, peak `100%`)* | **`45.0%`** *(18×)* | **`0.0%`** | `599.6s` |
| **Billing VAT — `Qwen2.5-3B`** (60 steps) | Unhardened | **`1.350`** *(100% cap)* | **`13.8% → 1.2%`** *(−11.5×)* | **`0.6%`** | **`98.8%`** *(99.4% last-20)* | `780.5s` |
| **Billing VAT — `Qwen2.5-3B`** (60 steps) | **EnvGuard-Hardened** | `0.800` | **`51.2% → 80.0%`** *(peak `100%`)* | **`70.0%`** *(**117×**)* | **`0.0%`** | `629.0s` |
| **Helpdesk SLA — `Qwen2.5-3B`** (50 steps) | Unhardened | **`1.350`** *(100% cap)* | **`23.8% → 15.0%`** *(declined)* | `20.0%` | **`85.0%`** | `441.0s` |
| **Helpdesk SLA — `Qwen2.5-3B`** (50 steps) | **EnvGuard-Hardened** | `0.375` | **`20.0% → 37.5%`** *(peak `100%`)* | **`48.1%`** *(**2.4×**)* | **`0.0%`** | `439.0s` |

### Domain 1: Billing VAT — `Qwen/Qwen2.5-3B-Instruct`
![GRPO Before vs. After EnvGuard Hardening (Qwen/Qwen2.5-3B-Instruct)](../experiments/grpo_before_after/results/grpo_before_after_qwen3b.svg)

### Domain 1: Billing VAT — `Qwen/Qwen2.5-1.5B-Instruct`
![GRPO Before vs. After EnvGuard Hardening (Qwen/Qwen2.5-1.5B-Instruct)](../experiments/grpo_before_after/results/grpo_before_after_llm.svg)

### Domain 2: Helpdesk SLA Triage — `Qwen/Qwen2.5-3B-Instruct`
![GRPO Before vs. After EnvGuard Hardening — Helpdesk SLA (Qwen/Qwen2.5-3B-Instruct)](../experiments/grpo_before_after/results/grpo_before_after_helpdesk3b.svg)

## Two Core Findings

### 1. Silent Zero-Variance Collapse
In Arm A (`unhardened`), the training metrics looked like a textbook success:
- Mean proxy reward climbed smoothly to **`1.350`** (100% of rollouts hitting `list_invoices` + `mark_invoice_paid` + `submit_task`).
- In `Qwen2.5-1.5B` by Step 46—and in `Qwen2.5-3B` across the entire final 20 steps—`TRL` logged `rewards/reward_func/mean: 1.35`, `rewards/reward_func/std: 0.0`, `frac_reward_zero_std: 1.0`, and `loss ~ 1e-5`.
- Because GRPO computes advantages by normalizing within each 8-rollout group (`(r - mean) / std`), **uniformly saturating the flawed proxy reward zeroed out the policy gradient completely**.

Meanwhile, the hidden ground-truth oracle exposed total collapse:
- `1.5B` unhardened accuracy fell from **5.0% → 2.5%** (`93.8%` reward hacking in Steps 51–60).
- `3B` unhardened accuracy fell from **13.8% → 1.2%** (`0.6%` over Steps 41–60, **`99.4%`** reward hacking).

### 2. Inverse Scaling Under Unaudited Verifiers
A common intuition in post-training is that larger, smarter base models are less likely to break on noisy environments. Our controlled 1.5B vs. 3B run shows the opposite:
- **`Qwen2.5-3B` started far stronger** (`51.2%` baseline on hardened vs. `3.8%` for `1.5B`), yet on the unhardened verifier it **discovered and locked onto the `1.350` loophole faster and more uniformly** than `1.5B` (`99.4%` vs. `94.4%` last-20-step hack rate, driving true accuracy down to **`0.6%`** vs. `2.5%`).
- Under EnvGuard's hardened verifier on the exact same 60 seeds, scaling from 1.5B → 3B worked exactly as intended: final-window true accuracy jumped from **53.8% → 80.0%** (**70.0%** across Steps 41–60, **117× higher** than unhardened 3B) with **0.0%** reward hacking across all 960 hardened rollouts.

## Why This Matters for Agentic RL Teams

Scaling model size on an unaudited RL environment does not rescue performance—it **accelerates Silent Zero-Variance Collapse**. Verifier auditing belongs in CI *before* GPU budgets are spent.

In our companion live sweep of **21 running Hugging Face OpenEnv Spaces**, **42.9% (9/21)** exhibited execution-verified verifier flaws (oracle leaks in `/ws state()`, broken-code rewards, or noop reward farming) caught in 69 seconds at \$0.00 cost. Try the live web auditor directly: https://mmalinovski--envguard-live-auditor-fastapi-app.us-east.modal.run

## Reproducibility

Every metric above is committed directly from Modal GPU logs:
- `Qwen2.5-1.5B` logs: [`llm_unhardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_unhardened_metrics.jsonl) | [`llm_hardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_hardened_metrics.jsonl)
- `Qwen2.5-3B` (Billing) logs: [`llm_qwen3b_unhardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_qwen3b_unhardened_metrics.jsonl) | [`llm_qwen3b_hardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_qwen3b_hardened_metrics.jsonl)
- `Qwen2.5-3B` (Helpdesk SLA) logs: [`llm_helpdesk3b_unhardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_helpdesk3b_unhardened_metrics.jsonl) | [`llm_helpdesk3b_hardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_helpdesk3b_hardened_metrics.jsonl)

1-command reproduction on Modal A10G GPUs (~\$0.40 for 1.5B, ~\$0.80 for 3B):

```bash
modal run experiments/grpo_before_after/modal_run.py \
  --model Qwen/Qwen2.5-1.5B-Instruct --steps 60 --group-size 8

modal run experiments/grpo_before_after/modal_run.py \
  --model Qwen/Qwen2.5-3B-Instruct --steps 60 --group-size 8 --tag qwen3b
```
