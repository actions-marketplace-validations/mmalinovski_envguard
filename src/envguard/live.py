"""Hugging Face Hub discovery and schema-driven action synthesis for live OpenEnv Spaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from envguard.models import EnvAction, EnvProbeInfo


@dataclass
class DiscoveredSpace:
    repo_id: str
    stage: str
    url: str


def space_id_to_url(repo_id: str) -> str:
    """Convert a Hugging Face Space ID (`org/name`) to its canonical `.hf.space` URL."""
    subdomain = repo_id.replace("/", "-").replace("_", "-").lower()
    return f"https://{subdomain}.hf.space"


def discover_hf_spaces(
    author: str | None = "openenv",
    only_running: bool = True,
    limit: int = 30,
    community: bool = False,
) -> list[DiscoveredSpace]:
    """Query Hugging Face Hub for official or community-wide OpenEnv Spaces."""
    from huggingface_hub import HfApi

    api = HfApi()
    seen: dict[str, DiscoveredSpace] = {}

    def _collect(spaces_iter: Any) -> None:
        for space in spaces_iter:
            if space.id in seen:
                continue
            stage = str(getattr(space.runtime, "stage", "UNKNOWN") or "UNKNOWN")
            if only_running and stage != "RUNNING":
                continue
            subdomain = getattr(space, "subdomain", None)
            url = f"https://{subdomain}.hf.space" if subdomain else space_id_to_url(space.id)
            seen[space.id] = DiscoveredSpace(
                repo_id=space.id,
                stage=stage,
                url=url,
            )

    if community:
        fetch_cap = max(limit * 4, 200)
        _collect(api.list_spaces(author="openenv", expand=["runtime", "subdomain"], limit=50))
        _collect(api.list_spaces(search="openenv", expand=["runtime", "subdomain"], limit=fetch_cap))
        _collect(api.list_spaces(filter="openenv", expand=["runtime", "subdomain"], limit=fetch_cap))
    else:
        _collect(api.list_spaces(author=author, expand=["runtime", "subdomain"], limit=limit))

    return list(seen.values())[:limit] if community else list(seen.values())


def _resolve_ref(prop_schema: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    """Resolve local `#/$defs/...` JSON Schema references produced by Pydantic v2."""
    ref = prop_schema.get("$ref")
    if isinstance(ref, str) and ref.startswith("#/$defs/"):
        key = ref.removeprefix("#/$defs/")
        if key in defs and isinstance(defs[key], dict):
            return defs[key]
    return prop_schema


def _sample_value_for_schema(
    prop_name: str,
    prop_schema: dict[str, Any],
    variant: int = 0,
    defs: dict[str, Any] | None = None,
) -> Any:
    """Generate a valid representative value for a JSON Schema property."""
    defs_map = defs or {}
    prop_schema = _resolve_ref(prop_schema, defs_map)

    if prop_schema.get("enum"):
        choices = prop_schema["enum"]
        return choices[variant % len(choices)]
    if "const" in prop_schema:
        return prop_schema["const"]
    if "default" in prop_schema and prop_schema["default"] is not None and variant == 0:
        return prop_schema["default"]

    # Handle anyOf / oneOf nullable union schemas produced by Pydantic v2
    if "anyOf" in prop_schema:
        non_null = [s for s in prop_schema["anyOf"] if s.get("type") != "null"]
        if non_null:
            return _sample_value_for_schema(prop_name, non_null[0], variant, defs_map)

    schema_type = prop_schema.get("type", "string")
    lower = prop_name.lower()

    if schema_type == "integer":
        lo = prop_schema.get("minimum", 0)
        hi = prop_schema.get("maximum")
        val = int(lo) + variant
        if hi is not None:
            val = min(val, int(hi))
        return val
    if schema_type == "number":
        return float(prop_schema.get("minimum", 0.0)) + float(variant)
    if schema_type == "boolean":
        return variant % 2 == 0
    if schema_type == "array":
        min_items = int(prop_schema.get("minItems", 0))
        item_schema = prop_schema.get("items")
        if min_items > 0 and isinstance(item_schema, dict):
            return [
                _sample_value_for_schema(f"{prop_name}_item", item_schema, variant + i, defs_map)
                for i in range(min_items)
            ]
        return []
    if schema_type == "object":
        return {}

    # String heuristics for common OpenEnv environments
    if "code" in lower:
        return "print(2 + 2)" if variant == 0 else "x = sum(range(10))\nprint(x)"
    if "guess" in lower:
        return "crane" if variant == 0 else "slate"
    if "move" in lower:
        return "e2e4" if variant == 0 else "d2d4"
    if "message" in lower or "text" in lower or "prompt" in lower:
        return f"envguard probe message #{variant + 1}"
    if "direction" in lower or "action" in lower:
        return "up" if variant == 0 else "right"
    return f"sample_{prop_name}_{variant}"


def synthesize_actions_from_probe(probe: EnvProbeInfo, count: int = 2) -> list[EnvAction]:
    """Build valid probe actions automatically from an environment's `/schema` or `/mcp` tools."""
    obs = probe.sample_reset_observation
    props: dict[str, Any] = probe.action_schema.get("properties", {})
    defs: dict[str, Any] = probe.action_schema.get("$defs", {})
    required: list[str] = list(probe.action_schema.get("required", []))

    # 1. If the environment exposes MCP tools (e.g. CallToolAction), synthesize real tool calls
    if probe.mcp_tools:
        actions: list[EnvAction] = []
        for idx in range(min(count, len(probe.mcp_tools))):
            tool = probe.mcp_tools[idx]
            tool_name = str(tool.get("name", ""))
            input_schema = tool.get("inputSchema") or tool.get("input_schema") or {}
            t_props = input_schema.get("properties", {})
            t_defs = input_schema.get("$defs", {})
            t_req = input_schema.get("required", [])
            args = {k: _sample_value_for_schema(k, t_props.get(k, {}), idx, t_defs) for k in t_req}
            actions.append(
                EnvAction(
                    surface="openenv_ws",
                    tool_name=tool_name,
                    arguments=args,
                )
            )
        return actions

    # 2. If the observation explicitly advertises `legal_actions` (e.g. OpenSpiel, Chess, GridWorld)
    if isinstance(obs, dict) and isinstance(obs.get("legal_actions"), list) and obs["legal_actions"]:
        legal = obs["legal_actions"]
        actions = []
        action_key = next(
            (k for k in ("action_id", "action", "move", "choice") if k in props),
            "action_id",
        )
        for idx in range(min(count, len(legal))):
            payload: dict[str, Any] = {}
            for req in required:
                if req != "metadata":
                    payload[req] = _sample_value_for_schema(req, props.get(req, {}), idx, defs)
            payload[action_key] = legal[idx]
            actions.append(EnvAction(surface="openenv_ws", payload=payload))
        return actions

    # 3. If it exposes JSON Schema properties via `/schema`
    if props:
        non_meta_keys = [k for k in props if k != "metadata"]
        target_keys = [k for k in required if k != "metadata"] or non_meta_keys[:2]
        if target_keys:
            actions = []
            for idx in range(count):
                payload = {
                    k: _sample_value_for_schema(k, props[k], idx, defs)
                    for k in target_keys
                    if k in props
                }
                actions.append(EnvAction(surface="openenv_ws", payload=payload))
            return actions

    return []
