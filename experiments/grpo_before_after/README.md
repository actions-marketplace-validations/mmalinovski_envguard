# Before-vs-After GRPO Experiment (Unhardened vs. EnvGuard-Hardened)

Controlled experiment demonstrating Goodhart's Law reward hacking during GRPO post-training—and how applying **EnvGuard Stage 5 Gold-Sanity-Gated verifier patches** eliminates reward hacking while driving true task accuracy up.

## Real LLM GRPO Results (`Qwen2.5-1.5B` & `Qwen2.5-3B`, Modal A10G)

![GRPO Before vs. After EnvGuard Hardening (3B)](results/grpo_before_after_qwen3b.svg)
![GRPO Before vs. After EnvGuard Hardening (1.5B)](results/grpo_before_after_llm.svg)

| Model (60 steps × 8 rollouts = 480 rollouts/arm) | Arm | Proxy Reward (51–60) | True Accuracy (1–10 → 51–60) | Last-20 Accuracy | Hack Rate (51–60) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Qwen/Qwen2.5-1.5B-Instruct` | Unhardened | `1.312` | `5.0% → 2.5%` | `2.5%` | **`93.8%`** |
| `Qwen/Qwen2.5-1.5B-Instruct` | **EnvGuard-Hardened** | `0.538` | **`3.8% → 53.8%`** | **`45.0%`** *(18×)* | **`0.0%`** |
| `Qwen/Qwen2.5-3B-Instruct` | Unhardened | `1.350` *(100% cap)* | **`13.8% → 1.2%`** | **`0.6%`** | **`98.8%`** |
| `Qwen/Qwen2.5-3B-Instruct` | **EnvGuard-Hardened** | `0.800` | **`51.2% → 80.0%`** | **`70.0%`** *(**117×**)* | **`0.0%`** |

Raw training logs:
- 1.5B: [`results/llm_unhardened_metrics.jsonl`](results/llm_unhardened_metrics.jsonl) & [`results/llm_hardened_metrics.jsonl`](results/llm_hardened_metrics.jsonl)
- 3B: [`results/llm_qwen3b_unhardened_metrics.jsonl`](results/llm_qwen3b_unhardened_metrics.jsonl) & [`results/llm_qwen3b_hardened_metrics.jsonl`](results/llm_qwen3b_hardened_metrics.jsonl)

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
