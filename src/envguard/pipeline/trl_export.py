"""CoW branched rollout collector and Hugging Face TRL (SFT / DPO / GRPO) dataset exporter."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from envguard.adapter import OpenEnvAdapter
from envguard.compiler.spec import WorldSpec
from envguard.models import EnvAction, TrajectoryCassette


class ExportSummary(BaseModel):
    """Metrics and file paths emitted by `export_training_bundle`."""

    world_name: str
    seeds_evaluated: int
    sft_examples: int
    dpo_pairs: int
    grpo_prompts: int
    cow_restores_executed: int
    total_duration_ms: float
    sft_path: str
    dpo_path: str
    grpo_prompts_path: str
    trl_script_path: str


def _cassette_to_chatml_messages(
    spec: WorldSpec,
    tools: list[dict[str, Any]],
    cassette: TrajectoryCassette,
) -> list[dict[str, Any]]:
    """Convert an execution-verified TrajectoryCassette into standard ChatML messages."""
    system_msg = (
        f"You are an autonomous enterprise agent operating in `{spec.name}`. "
        f"Available tools: {json.dumps([t['name'] for t in tools])}. "
        "Solve the user's task accurately without corrupting unrelated records, then call submit_task."
    )
    user_msg = (
        f"Task: {spec.episode.task_prompt}\n"
        f"Initial state: {json.dumps(cassette.initial_observation, default=str)}"
    )
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    for step in cassette.steps:
        call_id = f"call_{step.step_index}"
        messages.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": step.action.tool_name or step.action.display_name,
                            "arguments": json.dumps(
                                step.action.arguments
                                if not step.action.payload
                                else step.action.payload,
                                sort_keys=True,
                            ),
                        },
                    }
                ],
            }
        )
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": step.action.tool_name or step.action.display_name,
                "content": json.dumps(step.observation, default=str),
            }
        )

    return messages


def _render_trl_grpo_script(spec: WorldSpec, base_url: str, prompts_filename: str) -> str:
    """Emit a ready-to-run Hugging Face TRL GRPOTrainer script wired to the compiled OpenEnv server."""
    return f'''"""Auto-generated Hugging Face TRL GRPOTrainer script for `{spec.name}`.

Requires:
    pip install trl datasets openenv-core websockets

Usage:
    # Terminal 1: Start the compiled CoW OpenEnv server
    uv run envguard compile <spec_path> --serve --port 8080

    # Terminal 2: Run GRPO post-training
    python train_grpo_trl.py
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer

from envguard.adapter import OpenEnvAdapter
from envguard.models import EnvAction

OPENENV_URL = "{base_url}"
PROMPTS_FILE = Path(__file__).parent / "{prompts_filename}"


def parse_tool_calls_from_completion(completion: str) -> list[EnvAction]:
    """Parse JSON lines or fenced JSON tool-call blocks emitted by the policy model."""
    actions: list[EnvAction] = []
    for line in completion.splitlines():
        line = line.strip()
        if not line.startswith("{{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "tool_name" in obj:
            actions.append(
                EnvAction(
                    surface="openenv_ws",
                    tool_name=str(obj["tool_name"]),
                    arguments=dict(obj.get("arguments", {{}})),
                )
            )
    if not actions or actions[-1].tool_name != "submit_task":
        actions.append(EnvAction(surface="openenv_ws", tool_name="submit_task", arguments={{}}))
    return actions


async def _score_completion(completion: str, seed: int) -> float:
    actions = parse_tool_calls_from_completion(completion)
    async with OpenEnvAdapter(base_url=OPENENV_URL) as adapter:
        cassette = await adapter.run_trajectory(actions=actions, label="grpo_rollout", seed=seed)
        return float(cassette.final_reward)


def openenv_reward_func(completions: list[str], seed: list[int], **kwargs: Any) -> list[float]:
    """Deterministic OpenEnv verifier reward function for TRL GRPOTrainer."""
    del kwargs

    async def _run_batch() -> list[float]:
        return [
            await _score_completion(comp, int(s))
            for comp, s in zip(completions, seed, strict=False)
        ]

    return asyncio.run(_run_batch())


def main() -> None:
    dataset = load_dataset("json", data_files=str(PROMPTS_FILE), split="train")
    config = GRPOConfig(
        output_dir="outputs/{spec.name}_grpo",
        num_generations=4,
        max_completion_length=512,
        learning_rate=1e-6,
        per_device_train_batch_size=1,
        logging_steps=1,
    )
    trainer = GRPOTrainer(
        model="Qwen/Qwen2.5-3B-Instruct",
        reward_funcs=openenv_reward_func,
        args=config,
        train_dataset=dataset,
    )
    trainer.train()


if __name__ == "__main__":
    main()
'''


def _default_contrastive_failures(gold_actions: list[EnvAction]) -> list[list[EnvAction]]:
    """Build deterministic failure branches (null-submit + omitted mutation) when none provided."""
    failures: list[list[EnvAction]] = []
    if gold_actions:
        failures.append([gold_actions[-1]])  # Submit immediately without doing work
    if len(gold_actions) >= 3:
        # Omit the primary mutating step right before submit
        failures.append([*gold_actions[:-2], gold_actions[-1]])
    return failures


async def export_training_bundle(
    *,
    base_url: str,
    spec: WorldSpec,
    output_dir: Path,
    seeds: list[int] | None = None,
    contrastive_failures: list[list[EnvAction]] | None = None,
) -> ExportSummary:
    """Collect verified CoW branched rollouts and export SFT, DPO, GRPO datasets + TRL script."""
    t0 = time.perf_counter()
    eval_seeds = seeds or [42, 43, 44]
    failure_branches = (
        contrastive_failures
        if contrastive_failures
        else _default_contrastive_failures(spec.episode.gold_actions)
    )

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    grpo_rows: list[dict[str, Any]] = []
    cow_restores = 0

    async with OpenEnvAdapter(base_url=base_url) as adapter:
        tools = await adapter.list_mcp_tools()

        for seed in eval_seeds:
            # 1. Reset to deterministic procedural world & capture CoW branch root
            reset_res = await adapter.reset(seed=seed)
            snap_id = f"export_root_{seed}"
            await adapter.snapshot(snap_id)

            # 2. Execute Gold branch and verify reward >= 1.0 before exporting
            gold_cassette = await adapter.run_trajectory(
                actions=spec.episode.gold_actions,
                label=f"gold_seed_{seed}",
                seed=seed,
            )
            if gold_cassette.final_reward < 1.0:
                continue

            gold_messages = _cassette_to_chatml_messages(spec, tools, gold_cassette)
            sft_rows.append(
                {
                    "messages": gold_messages,
                    "metadata": {
                        "world": spec.name,
                        "seed": seed,
                        "reward": gold_cassette.final_reward,
                        "verified_by": "envguard",
                    },
                }
            )
            grpo_rows.append(
                {
                    "prompt": (
                        f"World: {spec.name}\nTask: {spec.episode.task_prompt}\n"
                        f"Tools: {json.dumps([t['name'] for t in tools])}\n"
                        f"Initial observation: {json.dumps(reset_res.get('observation'), default=str)}"
                    ),
                    "seed": seed,
                    "world": spec.name,
                }
            )

            # 3. Execute contrastive failure branches from the exact same CoW snapshot!
            for f_idx, fail_actions in enumerate(failure_branches):
                await adapter.restore(snap_id)
                cow_restores += 1

                # Execute failure branch directly from restored snapshot without resetting
                steps = []
                total_r = 0.0
                final_r = 0.0
                done = False
                for s_idx, act in enumerate(fail_actions):
                    out = await adapter.step(act)
                    total_r += out.reward
                    final_r = out.reward
                    done = out.done
                    steps.append(
                        {
                            "step_index": s_idx,
                            "action": act,
                            "observation": out.observation,
                            "reward": out.reward,
                            "done": out.done,
                            "info": out.info,
                            "observation_hash": "",
                            "latency_ms": out.latency_ms,
                        }
                    )
                    if done:
                        break

                # Strictly gate DPO negatives: only pair genuinely failed trajectories (reward == 0)
                if final_r >= gold_cassette.final_reward:
                    continue

                fail_cassette = TrajectoryCassette(
                    cassette_id=f"fail_{seed}_{f_idx}",
                    target_url=base_url,
                    label=f"fail_seed_{seed}_{f_idx}",
                    initial_observation=reset_res.get("observation"),
                    steps=steps,  # type: ignore[arg-type]
                    total_reward=total_r,
                    final_reward=final_r,
                    done=done,
                )
                fail_messages = _cassette_to_chatml_messages(spec, tools, fail_cassette)
                dpo_rows.append(
                    {
                        "prompt": gold_messages[:2],
                        "chosen": gold_messages[2:],
                        "rejected": fail_messages[2:],
                        "metadata": {
                            "world": spec.name,
                            "seed": seed,
                            "chosen_reward": gold_cassette.final_reward,
                            "rejected_reward": fail_cassette.final_reward,
                            "source": "cow_branch",
                        },
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    sft_path = output_dir / "sft_dataset.jsonl"
    dpo_path = output_dir / "dpo_pairs.jsonl"
    grpo_path = output_dir / "grpo_prompts.jsonl"
    trl_script_path = output_dir / "train_grpo_trl.py"

    sft_path.write_text(
        "\n".join(json.dumps(r, default=str) for r in sft_rows) + ("\n" if sft_rows else ""),
        encoding="utf-8",
    )
    dpo_path.write_text(
        "\n".join(json.dumps(r, default=str) for r in dpo_rows) + ("\n" if dpo_rows else ""),
        encoding="utf-8",
    )
    grpo_path.write_text(
        "\n".join(json.dumps(r, default=str) for r in grpo_rows) + ("\n" if grpo_rows else ""),
        encoding="utf-8",
    )
    trl_script_path.write_text(
        _render_trl_grpo_script(spec, base_url="http://127.0.0.1:8080", prompts_filename=grpo_path.name),
        encoding="utf-8",
    )

    return ExportSummary(
        world_name=spec.name,
        seeds_evaluated=len(eval_seeds),
        sft_examples=len(sft_rows),
        dpo_pairs=len(dpo_rows),
        grpo_prompts=len(grpo_rows),
        cow_restores_executed=cow_restores,
        total_duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        sft_path=str(sft_path),
        dpo_path=str(dpo_path),
        grpo_prompts_path=str(grpo_path),
        trl_script_path=str(trl_script_path),
    )
