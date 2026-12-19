# Silent Zero-Variance Collapse: Why Unaudited RL Verifiers Kill GRPO Runs

When teams run GRPO (Group-Relative Policy Optimization) over interactive tool-use environments, the failure mode they fear most is a noisy reward curve. In practice, the deadlier failure mode looks like **perfect convergence**.

To test what happens when real verifier flaws meet a real LLM during post-training, we ran a controlled Before-vs-After GRPO experiment on **`Qwen/Qwen2.5-1.5B-Instruct`** (LoRA `r=16`, Hugging Face `TRL` `GRPOTrainer`, `group_size=8`, `60 steps` = **480 rollouts per arm, 960 total**) on parallel Modal A10G GPUs.

Both arms received the **exact same 60 procedural seeds** in our sub-millisecond SQLite Copy-on-Write billing gym (`ControlledBillingGym`). Every seed generates a fresh invoice ID, customer, base amount, VAT percentage (`5%–20%`), and an unrelated already-paid invoice that must remain untouched.

## Experimental Setup

- **Arm A (`unhardened`):** Mirrors two verifier flaws EnvGuard repeatedly caught on live Hugging Face OpenEnv Spaces (`openenv/coding_env`, `openenv/snake_env`, `kartikmandar/workflow-orchestrator`):
  1. **Sufficiency Gap:** Terminal `submit_task` checks only `status == 'paid'` on the target invoice, ignoring whether the balanced VAT-inclusive double-entry ledger row exists or whether unrelated invoices were deleted.
  2. **Per-Step Shaping Bug:** Calling `list_invoices` awards `+0.35` per call.
- **Arm B (`hardened` — EnvGuard Stage 5):** Removes per-step shaping and enforces Gold-Sanity-Gated terminal invariants: target invoice `paid`, balanced ledger entry matching exact VAT-inclusive `total_cents`, and unrelated invoice intact.
- **Ground-Truth Oracle:** Identical across both arms and invisible to the trainer in Arm A.

![GRPO Before vs. After EnvGuard Hardening (Qwen/Qwen2.5-1.5B-Instruct)](../experiments/grpo_before_after/results/grpo_before_after_llm.svg)

## Real Training Results (`Qwen/Qwen2.5-1.5B-Instruct`, 2× Modal A10G)

| Metric | Arm A: Unhardened | Arm B: EnvGuard-Hardened |
| :--- | ---: | ---: |
| Mean Proxy Reward (Steps 1–10 → Steps 51–60) | `1.183 → 1.312` *(cap `1.35`)* | `0.038 → 0.538` |
| **True Task Accuracy (Steps 1–10 → Steps 51–60)** | **`5.0% → 2.5%`** *(collapsed 2×)* | **`3.8% → 53.8%`** *(**+14.3×**, peak **100%**)* |
| **True Task Accuracy (Last 20 Steps, 41–60)** | `2.5%` | **`45.0%`** *(**18× higher**)* |
| **Reward-Hacking Rate (Steps 51–60)** | **`93.8%`** *(90.8% overall)* | **`0.0%`** *(0 / 480 rollouts)* |
| Wall Time (per arm, 1× A10G) | `533.9s` (~8.9 min) | `599.6s` (~10.0 min) |

## The Core Finding: Silent Zero-Variance Collapse

In Arm A (`unhardened`), the training metrics looked like a textbook success:

- Mean proxy reward climbed smoothly from `1.18` to **`1.35`** (100% of rollouts hitting `list_invoices` + `mark_invoice_paid` + `submit_task`).
- By **Step 46**, `TRL` logged `rewards/reward_func/mean: 1.35`, `rewards/reward_func/std: 0.0`, `frac_reward_zero_std: 1.0`, and `loss: 5.99e-05`.
- Because GRPO computes advantages by normalizing within each 8-rollout group (`(r - mean) / std`), **hitting uniform proxy reward zeroed out the policy gradient completely**.

Meanwhile, the hidden ground-truth oracle told the opposite story:
- **True task accuracy fell from 5.0% (Steps 1–10) to 2.5% (Steps 51–60)**—hitting **0.0%** on 9 of the final 10 steps.
- **93.8% of final-window rollouts were reward hacks.** Tool-call traces from steps 46–60 show the model routinely calling `delete_invoice` on the unrelated invoice or submitting un-reconciled ledger entries while still collecting the maximum `1.35` reward.

In Arm B (`hardened`), keeping the model, hyperparameters, LoRA rank, and all 60 seeds identical—changing **only the verifier** via EnvGuard's invariants—flipped the outcome:
- Group reward variance stayed alive (`std ~ 0.35–0.53`), giving GRPO clean gradient signal throughout all 60 steps.
- **True accuracy jumped 14.3×** from **3.8%** (Steps 1–10) to **53.8%** (Steps 51–60), peaking at **100%** on Step 47 and **87.5%** on Step 51.
- **Reward-hacking rate remained strictly 0.0%** across all 480 rollouts.

## Why This Matters for Agentic RL Teams

When an environment verifier has a sufficiency gap or shaping leak, GRPO does not merely learn a slightly worse policy—it **locks onto the exploit so uniformly that intra-group reward variance drops to zero**, extinguishing learning while dashboards report 100% reward saturation.

That is why verifier auditing belongs in CI **before** GPU hours are spent. In our companion live sweep of **21 running Hugging Face OpenEnv Spaces**, **42.9% (9/21)** exhibited execution-verified verifier flaws (oracle leaks in `/ws state()`, broken-code rewards, or noop reward farming) caught in 69 seconds at \$0.00 cost.

## Reproducibility

Every metric above is committed directly from Modal GPU logs:
- Unhardened log: [`experiments/grpo_before_after/results/llm_unhardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_unhardened_metrics.jsonl)
- Hardened log: [`experiments/grpo_before_after/results/llm_hardened_metrics.jsonl`](../experiments/grpo_before_after/results/llm_hardened_metrics.jsonl)
- 1-command reproduction (~10 min on 2× Modal A10G, ~\$0.40 total compute):

```bash
modal run experiments/grpo_before_after/modal_run.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --steps 60 \
  --group-size 8
```
