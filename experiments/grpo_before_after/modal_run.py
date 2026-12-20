"""1-Command Modal Cloud GPU Launcher for the Real LLM Before-vs-After GRPO Experiment.

Estimated cost: ~$0.60 - $1.80 total on a single Modal A10G (24 GB VRAM) for 60 steps x 2 arms.

Usage:
    pip install modal
    modal setup
    modal run experiments/grpo_before_after/modal_run.py --model Qwen/Qwen2.5-1.5B-Instruct --steps 60
"""

from __future__ import annotations

import sys
from pathlib import Path

import modal

APP_NAME = "envguard-grpo-before-after"
app = modal.App(APP_NAME)

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[2] if len(_THIS_FILE.parents) > 2 else _THIS_FILE.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.48.0",
        "trl>=0.14.0",
        "peft>=0.14.0",
        "datasets>=3.2.0",
        "accelerate>=1.3.0",
        "pydantic>=2.10.0",
        "pydantic-settings>=2.7.0",
    )
    .pip_install("fastapi>=0.115.0", "pyyaml>=6.0")
)
if modal.is_local():
    image = image.add_local_dir(
        str(REPO_ROOT / "src" / "envguard"), remote_path="/root/project/envguard"
    ).add_local_dir(
        str(REPO_ROOT / "experiments" / "grpo_before_after"),
        remote_path="/root/project/grpo_before_after",
    )


@app.function(image=image, gpu="A10G", timeout=3600)
def run_arm_remote(
    arm: str, model_name: str, steps: int, group_size: int, domain: str = "billing"
) -> str:
    """Execute one GRPO training arm on a Modal A10G GPU and return the JSONL metrics log."""
    import sys

    sys.path.insert(0, "/root/project")
    from grpo_before_after.train_grpo import run_llm_grpo

    out_path = Path(f"/tmp/llm_{domain}_{arm}_metrics.jsonl")
    run_llm_grpo(
        arm=arm,
        model_name=model_name,
        max_steps=steps,
        group_size=group_size,
        output_path=out_path,
        domain=domain,
    )
    return out_path.read_text(encoding="utf-8")


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    steps: int = 60,
    group_size: int = 8,
    tag: str = "",
    domain: str = "billing",
) -> None:
    """Run both `unhardened` and `hardened` arms in parallel on Modal and render SVG chart."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from experiments.grpo_before_after.plot_results import generate_comparison_svg

    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Launch both arms concurrently on separate A10G GPUs (~10-15 min wall time total)
    unhardened_handle = run_arm_remote.spawn("unhardened", model, steps, group_size, domain)
    hardened_handle = run_arm_remote.spawn("hardened", model, steps, group_size, domain)

    unhardened_jsonl = unhardened_handle.get()
    hardened_jsonl = hardened_handle.get()

    suffix = f"_{tag}" if tag else ""
    unhardened_path = results_dir / f"llm{suffix}_unhardened_metrics.jsonl"
    hardened_path = results_dir / f"llm{suffix}_hardened_metrics.jsonl"
    unhardened_path.write_text(unhardened_jsonl, encoding="utf-8")
    hardened_path.write_text(hardened_jsonl, encoding="utf-8")

    chart_name = f"grpo_before_after_{tag}.svg" if tag else "grpo_before_after_llm.svg"
    chart_path = results_dir / chart_name
    domain_label = "Billing VAT" if domain == "billing" else "Helpdesk SLA"
    generate_comparison_svg(
        unhardened_path=unhardened_path,
        hardened_path=hardened_path,
        output_svg=chart_path,
        title=f"GRPO Before vs. After EnvGuard — {domain_label} ({model})",
    )
    print(f"Saved real LLM metrics and chart to {chart_path}")
