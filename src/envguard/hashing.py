"""Canonical JSON hashing, structured state diffing, and intra-episode delta computation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

DEFAULT_VOLATILE_KEYS: frozenset[str] = frozenset(
    {
        "timestamp",
        "created_at",
        "updated_at",
        "episode_id",
        "session_id",
        "sandbox_id",
        "container_id",
        "stream_url",
        "vnc_url",
        "request_id",
        "trace_id",
        "span_id",
        "latency_ms",
        "restore_ms",
        "elapsed_time",
        "duration_ms",
        "duration_s",
        "wall_time",
    }
)

WORLD_STATE_IGNORED_KEYS: frozenset[str] = DEFAULT_VOLATILE_KEYS | frozenset(
    {
        "step_count",
        "steps",
        "turn_count",
    }
)


def strip_volatile(
    obj: Any,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    exclude_paths: frozenset[str] = frozenset(),
    _path: str = "$",
) -> Any:
    """Recursively remove volatile metadata keys and explicitly excluded JSON paths."""
    if isinstance(obj, dict):
        result: dict[str, Any] = {}
        for k in sorted(obj.keys()):
            if k in volatile_keys:
                continue
            child_path = f"{_path}.{k}"
            if child_path in exclude_paths:
                continue
            result[k] = strip_volatile(obj[k], volatile_keys, exclude_paths, child_path)
        return result
    if isinstance(obj, list):
        return [
            strip_volatile(item, volatile_keys, exclude_paths, f"{_path}[*]")
            for item in obj
        ]
    return obj


def canonical_hash(
    obj: Any,
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    exclude_paths: frozenset[str] = frozenset(),
) -> str:
    """Compute a deterministic SHA-256 digest of a JSON-serializable object."""
    cleaned = strip_volatile(obj, volatile_keys, exclude_paths)
    payload = json.dumps(cleaned, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def diff_dicts(
    before: Any,
    after: Any,
    path: str = "$",
    volatile_keys: frozenset[str] = DEFAULT_VOLATILE_KEYS,
    exclude_paths: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Return a concise list of semantic differences between two JSON-like structures."""
    clean_before = strip_volatile(before, volatile_keys, exclude_paths, path)
    clean_after = strip_volatile(after, volatile_keys, exclude_paths, path)
    diffs: list[dict[str, Any]] = []

    def _walk(a: Any, b: Any, cur: str) -> None:
        if type(a) is not type(b):
            diffs.append({"path": cur, "before": a, "after": b})
            return
        if isinstance(a, dict):
            all_keys = sorted(set(a.keys()) | set(b.keys()))
            for k in all_keys:
                child = f"{cur}.{k}"
                if k not in a:
                    diffs.append({"path": child, "before": "<missing>", "after": b[k]})
                elif k not in b:
                    diffs.append({"path": child, "before": a[k], "after": "<missing>"})
                else:
                    _walk(a[k], b[k], child)
        elif isinstance(a, list):
            if a != b:
                diffs.append({"path": cur, "before": a, "after": b})
        else:
            if a != b:
                diffs.append({"path": cur, "before": a, "after": b})

    _walk(clean_before, clean_after, path)
    return diffs


def compute_episode_delta(
    initial_state: dict[str, Any],
    final_state: dict[str, Any],
    exclude_paths: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Compute the normalized intra-episode state transition (what this episode actually changed).

    For list fields (e.g. append-only logs), computes only newly added or removed items so
    pre-existing cross-episode residue does not poison downstream mutation checks.
    """
    clean_init = strip_volatile(initial_state, WORLD_STATE_IGNORED_KEYS, exclude_paths)
    clean_final = strip_volatile(final_state, WORLD_STATE_IGNORED_KEYS, exclude_paths)

    if not isinstance(clean_init, dict) or not isinstance(clean_final, dict):
        return {"before": clean_init, "after": clean_final}

    delta: dict[str, Any] = {}
    for key in sorted(set(clean_init.keys()) | set(clean_final.keys())):
        a = clean_init.get(key)
        b = clean_final.get(key)
        if a == b:
            continue
        if isinstance(a, list) and isinstance(b, list) and len(b) >= len(a) and b[: len(a)] == a:
            # Append-only list: capture strictly the items appended during *this* episode
            delta[key] = {"appended": b[len(a) :]}
        else:
            delta[key] = {"before": a, "after": b}
    return delta
