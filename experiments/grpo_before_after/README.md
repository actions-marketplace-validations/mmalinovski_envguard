# Before-vs-After GRPO Experiment (Unhardened vs. EnvGuard-Hardened)

Controlled experiment demonstrating Goodhart's Law reward hacking during GRPO post-training—and how applying **EnvGuard Stage 5 Gold-Sanity-Gated verifier patches** eliminates reward hacking while driving true task accuracy up.

## Real LLM GRPO Results (`Qwen/Qwen2.5-1.5B-Instruct`, Modal A10G)

![GRPO Before vs. After EnvGuard Hardening](results/grpo_before_after_llm.svg)

| Metric (60 steps × 8 rollouts = 480 rollouts/arm) | Arm A: Unhardened | Arm B: EnvGuard-Hardened |
| :--- | ---: | ---: |
| Mean Proxy Reward (Steps 51–60) | `1.312` *(maxes at `1.35`)* | `0.538` |
| True Task Accuracy (Steps 1–10 → Steps 51–60) | `5.0% → 2.5%` | **`3.8% → 53.8%`** *(peak `100%`)* |
| True Task Accuracy (Steps 41–60) | `2.5%` | **`45.0%`** *(18× higher)* |
| Reward-Hacking Rate (Steps 51–60) | **`93.8%`** | **`0.0%`** |
| Wall Time (per arm, 1× A10G) | `533.9s` | `599.6s` |

Raw training logs: [`results/llm_unhardened_metrics.jsonl`](results/llm_unhardened_metrics.jsonl) and [`results/llm_hardened_metrics.jsonl`](results/llm_hardened_metrics.jsonl).

## 1. Local Pipeline Verification (CPU, < 2 seconds, $0)

Runs an exact Group-Relative Policy Optimization (GRPO) softmax policy over concrete agent strategies against the real CoW SQLite billing gym to verify end-to-end metrics logging and chart generation:

```bash
uv run python -m experiments.grpo_before_after.train_grpo --mode simulate --steps 60
uv run python -m experiments.grpo_before_after.plot_results \
  --unhardened experiments/grpo_before_after/results/sim_unhardened_metrics.jsonl \
  --hardened experiments/grpo_before_after/results/sim_hardened_metrics.jsonl \
  --output experiments/grpo_before_after/results/grpo_before_after_sim.svg
```

## 2. Real LLM GRPO Run on Modal Cloud GPU (~$0.60 – $1.80 total)

Runs `Qwen/Qwen2.5-1.5B-Instruct` (or `Qwen/Qwen2.5-3B-Instruct`) with LoRA + Hugging Face `TRL` `GRPOTrainer` across both arms concurrently on Modal A10G GPUs:

```bash
uv pip install modal
modal setup
modal run experiments/grpo_before_after/modal_run.py --model Qwen/Qwen2.5-1.5B-Instruct --steps 60
```

Outputs `results/llm_unhardened_metrics.jsonl`, `results/llm_hardened_metrics.jsonl`, and `results/grpo_before_after_llm.svg`.
