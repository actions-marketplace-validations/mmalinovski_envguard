"""Compile production OpenTelemetry GenAI traces + base WorldSpec into hardened RL tasks."""

from __future__ import annotations

from envguard.compiler.spec import WorldSpec
from envguard.models import EnvAction
from envguard.pipeline.otel_ingest import IngestedTrace


def compile_traces_to_world_spec(
    base_spec: WorldSpec,
    traces: list[IngestedTrace],
) -> tuple[WorldSpec, list[list[EnvAction]]]:
    """Bind ingested OTel production traces onto a base WorldSpec.

    - Selects the highest-scoring successful/corrected trace as the task's `gold_actions`
      (filtering strictly to tools declared in `base_spec`).
    - Extracts all failed/escalated traces as `contrastive_failure_actions` so downstream
      training export automatically turns real production mistakes into DPO negative pairs!
    """
    valid_tool_names = {t.name for t in base_spec.tools}

    def _filter_actions(trace: IngestedTrace) -> list[EnvAction]:
        raw = trace.to_env_actions(append_submit=True)
        return [a for a in raw if a.tool_name in valid_tool_names]

    successful = [t for t in traces if t.outcome == "success" and t.tool_calls]
    failed = [t for t in traces if t.outcome in ("failure", "escalated") and t.tool_calls]

    updated_spec = base_spec.model_copy(deep=True)

    if successful:
        # Pick highest-feedback successful trace as reference gold trajectory
        best_gold = max(
            successful,
            key=lambda t: (t.feedback_score if t.feedback_score is not None else 1.0),
        )
        gold_actions = _filter_actions(best_gold)
        if gold_actions:
            updated_spec.episode.gold_actions = gold_actions
        if best_gold.user_prompt:
            updated_spec.episode.task_prompt = best_gold.user_prompt

    contrastive_failures: list[list[EnvAction]] = []
    for fail_trace in failed:
        actions = _filter_actions(fail_trace)
        if actions:
            contrastive_failures.append(actions)

    return updated_spec, contrastive_failures
