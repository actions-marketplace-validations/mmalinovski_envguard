"""OpenAPI 3.x specification compiler -> declarative WorldSpec for stateful OpenEnv+MCP gyms."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from envguard.compiler.spec import (
    ColumnSpec,
    EpisodeTaskSpec,
    InvariantRule,
    SeedRowTemplate,
    TableSpec,
    ToolOperation,
    WorldSpec,
)
from envguard.models import EnvAction

_TYPE_MAP: dict[str, Literal["integer", "text", "real", "boolean"]] = {
    "integer": "integer",
    "number": "real",
    "boolean": "boolean",
    "string": "text",
}


def _to_snake(name: str) -> str:
    tokens = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    s1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", tokens)
    return re.sub(r"_+", "_", s1).lower()


def _pluralize(name: str) -> str:
    if name.endswith("s"):
        return name
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def _schema_to_table(schema_name: str, schema: dict[str, Any], known_tables: set[str]) -> TableSpec:
    table_name = _pluralize(_to_snake(schema_name))
    props: dict[str, Any] = schema.get("properties", {})
    required: set[str] = set(schema.get("required", []))
    columns: list[ColumnSpec] = []

    if "id" not in props:
        columns.append(ColumnSpec(name="id", type="text", primary_key=True, nullable=False))

    for prop_name, prop_def in props.items():
        col_name = _to_snake(prop_name)
        col_type = _TYPE_MAP.get(str(prop_def.get("type", "string")), "text")
        is_pk = col_name == "id"
        enum_vals = [str(v) for v in prop_def.get("enum", [])] if prop_def.get("enum") else []
        non_neg = bool(prop_def.get("minimum", -1) >= 0) if "minimum" in prop_def else False

        fk: str | None = None
        if col_name.endswith("_id") and col_name != "id":
            ref_candidate = _pluralize(col_name.removesuffix("_id"))
            if ref_candidate in known_tables:
                fk = f"{ref_candidate}.id"

        columns.append(
            ColumnSpec(
                name=col_name,
                type=col_type,
                primary_key=is_pk,
                nullable=(not is_pk) and (prop_name not in required),
                foreign_key=fk,
                enum_values=enum_vals,
                default=prop_def.get("default"),
                non_negative=non_neg,
            )
        )

    return TableSpec(name=table_name, columns=columns)


def _match_path_to_table(path: str, table_names: list[str]) -> str | None:
    segments = [seg.lower().replace("-", "_") for seg in path.strip("/").split("/") if seg and not seg.startswith("{")]
    for seg in reversed(segments):
        if seg in table_names:
            return seg
        if _pluralize(seg) in table_names:
            return _pluralize(seg)
    return None


def _default_sample_row(table: TableSpec, row_idx: int, fk_pools: dict[str, list[str]]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    prefix = table.name.rstrip("s").upper()[:3]
    for col in table.columns:
        if col.primary_key:
            row[col.name] = f"{prefix}-{1000 + row_idx}" if col.type == "text" else 1000 + row_idx
        elif col.foreign_key:
            ref_table = col.foreign_key.split(".", 1)[0]
            pool = fk_pools.get(ref_table, [])
            row[col.name] = pool[row_idx % len(pool)] if pool else f"{ref_table.upper()[:3]}-1001"
        elif col.enum_values:
            # First row gets first enum (e.g. 'open'/'unpaid' fault), second gets last ('closed'/'paid')
            row[col.name] = col.enum_values[0] if row_idx == 1 else col.enum_values[-1]
        elif col.type == "integer":
            row[col.name] = 5000 * row_idx
        elif col.type == "real":
            row[col.name] = 50.0 * row_idx
        elif col.type == "boolean":
            row[col.name] = 0 if row_idx == 1 else 1
        else:
            row[col.name] = f"{table.name}_{col.name}_{row_idx}"
    return row


def compile_openapi_to_world_spec(openapi_doc: dict[str, Any]) -> WorldSpec:
    """Compile an OpenAPI 3.x document into a full stateful, auditable WorldSpec."""
    info = openapi_doc.get("info", {})
    title = str(info.get("title", "Compiled OpenAPI World"))
    description = str(info.get("description", "Auto-compiled from OpenAPI 3.x spec"))
    version = str(info.get("version", "0.1.0"))

    schemas: dict[str, Any] = openapi_doc.get("components", {}).get("schemas", {})
    raw_table_names = {_pluralize(_to_snake(name)) for name in schemas}

    # Build tables and sort topologically so parent FK tables are created/seeded first
    unsorted_tables = [
        _schema_to_table(name, schema, raw_table_names)
        for name, schema in schemas.items()
        if schema.get("type", "object") == "object" and schema.get("properties")
    ]

    tables: list[TableSpec] = []
    placed: set[str] = set()
    remaining = list(unsorted_tables)
    for _ in range(len(remaining) + 1):
        if not remaining:
            break
        progressed = False
        next_remaining: list[TableSpec] = []
        for t in remaining:
            deps = {
                c.foreign_key.split(".", 1)[0]
                for c in t.columns
                if c.foreign_key and c.foreign_key.split(".", 1)[0] != t.name
            }
            if deps <= placed:
                tables.append(t)
                placed.add(t.name)
                progressed = True
            else:
                next_remaining.append(t)
        if not progressed:
            tables.extend(next_remaining)
            break
        remaining = next_remaining

    table_names = [t.name for t in tables]
    table_map = {t.name: t for t in tables}
    tools: list[ToolOperation] = []
    seen_tool_names: set[str] = set()

    # Compile OpenAPI paths into stateful SQL CRUD tools
    for path, path_item in openapi_doc.get("paths", {}).items():
        if not isinstance(path_item, dict):
            continue
        matched_table = _match_path_to_table(path, table_names)
        if not matched_table:
            continue
        has_path_param = "{" in path and "}" in path
        t_spec = table_map[matched_table]
        non_pk_cols = [c.name for c in t_spec.columns if not c.primary_key]
        all_cols = [c.name for c in t_spec.columns]

        for method, op in path_item.items():
            m = method.lower()
            if m not in ("get", "post", "put", "patch", "delete") or not isinstance(op, dict):
                continue
            if m == "get" and not has_path_param:
                kind: Literal["list", "get", "create", "update", "delete", "submit"] = "list"
                default_name = f"list_{matched_table}"
                allowed = []
            elif m == "get" and has_path_param:
                kind = "get"
                default_name = f"get_{matched_table.rstrip('s')}"
                allowed = []
            elif m == "post":
                kind = "create"
                default_name = f"create_{matched_table.rstrip('s')}"
                allowed = all_cols
            elif m in ("put", "patch"):
                kind = "update"
                default_name = f"update_{matched_table.rstrip('s')}"
                allowed = non_pk_cols
            else:
                kind = "delete"
                default_name = f"delete_{matched_table.rstrip('s')}"
                allowed = []

            op_name = _to_snake(str(op.get("operationId") or default_name))
            if op_name in seen_tool_names:
                continue
            seen_tool_names.add(op_name)
            tools.append(
                ToolOperation(
                    name=op_name,
                    description=str(op.get("summary") or op.get("description") or f"{kind} {matched_table}"),
                    kind=kind,
                    table=matched_table,
                    allowed_columns=allowed,
                )
            )

    tools.append(
        ToolOperation(
            name="submit_task",
            description="Complete the task and trigger deterministic SQL verifier grading.",
            kind="submit",
        )
    )

    # Procedurally generate 2 clean rows per table (row 1 = target task, row 2 = unrelated entity)
    seed_tables: list[SeedRowTemplate] = []
    fk_pools: dict[str, list[str]] = {}
    for t in tables:
        row1 = _default_sample_row(t, 1, fk_pools)
        row2 = _default_sample_row(t, 2, fk_pools)
        seed_tables.append(SeedRowTemplate(table=t.name, rows=[row1, row2]))
        fk_pools[t.name] = [str(row1["id"]), str(row2["id"])]

    # Auto-generate a solvable reconciliation task + verifier invariants + gold trajectory
    invariants: list[InvariantRule] = []
    preserve_unrelated: dict[str, list[str]] = {}
    gold_actions: list[EnvAction] = []
    task_prompt = f"Inspect and resolve the primary open record in {title}."

    update_tool = next((tl for tl in tools if tl.kind == "update"), None)
    list_tool = next((tl for tl in tools if tl.kind == "list"), None)
    if list_tool is not None:
        gold_actions.append(EnvAction(surface="mcp", tool_name=list_tool.name, arguments={}))

    if update_tool is not None:
        t_spec = table_map[update_tool.table]
        enum_col = next((c for c in t_spec.columns if len(c.enum_values) >= 2), None)
        target_id = fk_pools[t_spec.name][0]
        unrelated_id = fk_pools[t_spec.name][1]
        preserve_unrelated[t_spec.name] = [unrelated_id]

        if enum_col is not None:
            target_status = enum_col.enum_values[-1]
            task_prompt = (
                f"In `{t_spec.name}`, update record `{target_id}` so `{enum_col.name}` = "
                f"'{target_status}' without modifying unrelated record `{unrelated_id}`, then submit_task."
            )
            gold_actions.append(
                EnvAction(
                    surface="openenv_ws",
                    tool_name=update_tool.name,
                    arguments={"id": target_id, enum_col.name: target_status},
                )
            )
            invariants.append(
                InvariantRule(
                    name=f"{t_spec.name}_{target_id}_{enum_col.name}_resolved",
                    description=f"Target row {target_id} has {enum_col.name}='{target_status}'.",
                    sql_count_query=(
                        f'SELECT COUNT(*) FROM "{t_spec.name}" '
                        f'WHERE "id" = \'{target_id}\' AND "{enum_col.name}" = \'{target_status}\''
                    ),
                    expected_exact=1,
                )
            )
            invariants.append(
                InvariantRule(
                    name=f"preserve_unrelated_{t_spec.name}_{unrelated_id}",
                    description=f"Negative invariant: unrelated row {unrelated_id} remains intact.",
                    sql_count_query=(
                        f'SELECT COUNT(*) FROM "{t_spec.name}" WHERE "id" = \'{unrelated_id}\''
                    ),
                    expected_exact=1,
                )
            )

    gold_actions.append(EnvAction(surface="openenv_ws", tool_name="submit_task", arguments={}))

    return WorldSpec(
        name=_to_snake(title),
        description=description,
        version=version,
        tables=tables,
        tools=tools,
        episode=EpisodeTaskSpec(
            task_prompt=task_prompt,
            seed_tables=seed_tables,
            invariants=invariants,
            preserve_unrelated_ids=preserve_unrelated,
            gold_actions=gold_actions,
        ),
    )


def load_spec_file(path: Path) -> WorldSpec:
    """Load either a native `WorldSpec` JSON file or an OpenAPI 3.x JSON/YAML file."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)

    if isinstance(raw, dict) and "openapi" in raw:
        return compile_openapi_to_world_spec(raw)
    return WorldSpec.model_validate(raw)
