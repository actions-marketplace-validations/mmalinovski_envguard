"""Declarative WorldSpec data contracts and deterministic procedural world seeder."""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from envguard.compiler.cow_db import CoWStateEngine
from envguard.models import EnvAction

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_identifier(name: str) -> str:
    """Strictly validate SQL table/column identifiers to prevent SQL injection."""
    if not _IDENT_RE.match(name):
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


class ColumnSpec(BaseModel):
    name: str
    type: Literal["integer", "text", "real", "boolean"] = "text"
    primary_key: bool = False
    nullable: bool = False
    foreign_key: str | None = None  # Format: "other_table.id"
    enum_values: list[str] = Field(default_factory=list)
    default: Any = None
    non_negative: bool = False


class TableSpec(BaseModel):
    name: str
    columns: list[ColumnSpec]

    def to_ddl(self) -> str:
        tname = validate_identifier(self.name)
        col_defs: list[str] = []
        fk_defs: list[str] = []
        sql_type_map = {
            "integer": "INTEGER",
            "text": "TEXT",
            "real": "REAL",
            "boolean": "INTEGER",
        }
        for col in self.columns:
            cname = validate_identifier(col.name)
            parts = [f'"{cname}"', sql_type_map[col.type]]
            if col.primary_key:
                parts.append("PRIMARY KEY")
            if not col.nullable and not col.primary_key:
                parts.append("NOT NULL")
            if col.non_negative and col.type in ("integer", "real"):
                parts.append(f'CHECK ("{cname}" >= 0)')
            if col.enum_values:
                escaped = ", ".join("'" + v.replace("'", "''") + "'" for v in col.enum_values)
                parts.append(f'CHECK ("{cname}" IN ({escaped}))')
            col_defs.append(" ".join(parts))

            if col.foreign_key:
                ref_table, ref_col = col.foreign_key.split(".", 1)
                fk_defs.append(
                    f'FOREIGN KEY ("{cname}") REFERENCES '
                    f'"{validate_identifier(ref_table)}"("{validate_identifier(ref_col)}")'
                )

        body = ", ".join([*col_defs, *fk_defs])
        return f'CREATE TABLE "{tname}" ({body})'


class ToolOperation(BaseModel):
    """Compiled stateful tool exposed over both OpenEnv (/ws) and MCP (/mcp)."""

    name: str
    description: str
    kind: Literal["list", "get", "create", "update", "delete", "submit"]
    table: str = ""
    id_column: str = "id"
    allowed_columns: list[str] = Field(default_factory=list)
    required_columns: list[str] = Field(default_factory=list)

    def to_mcp_tool(self, table_map: dict[str, TableSpec]) -> dict[str, Any]:
        if self.kind in ("list", "submit"):
            return {
                "name": self.name,
                "description": self.description,
                "inputSchema": {"type": "object", "properties": {}},
            }

        table = table_map.get(self.table)
        col_map = {c.name: c for c in table.columns} if table else {}
        json_type_map = {
            "integer": "integer",
            "text": "string",
            "real": "number",
            "boolean": "boolean",
        }

        properties: dict[str, Any] = {}
        required: list[str] = []

        if self.kind in ("get", "delete", "update"):
            id_col = col_map.get(self.id_column)
            properties[self.id_column] = {
                "type": json_type_map.get(id_col.type, "string") if id_col else "string"
            }
            required.append(self.id_column)

        if self.kind in ("create", "update"):
            cols = self.allowed_columns or [c.name for c in (table.columns if table else [])]
            for cname in cols:
                if self.kind == "update" and cname == self.id_column:
                    continue
                col = col_map.get(cname)
                prop: dict[str, Any] = {
                    "type": json_type_map.get(col.type, "string") if col else "string"
                }
                if col and col.enum_values:
                    prop["enum"] = list(col.enum_values)
                properties[cname] = prop

            if self.required_columns:
                required.extend(c for c in self.required_columns if c not in required)
            elif self.kind == "create":
                for cname in cols:
                    col = col_map.get(cname)
                    if col and not col.nullable and cname not in required:
                        required.append(cname)

        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        }


class InvariantRule(BaseModel):
    """Declarative SQL assertion checked at episode grading (positive or negative invariant)."""

    name: str
    description: str
    sql_count_query: str  # Must return a single integer in column 0 (e.g. SELECT COUNT(*) ...)
    expected_min: int | None = None
    expected_max: int | None = None
    expected_exact: int | None = None

    def evaluate(self, engine: CoWStateEngine) -> bool:
        rows = engine.query(self.sql_count_query)
        if not rows:
            return False
        first_val = next(iter(rows[0].values()))
        count = int(first_val or 0)
        if self.expected_exact is not None and count != self.expected_exact:
            return False
        if self.expected_min is not None and count < self.expected_min:
            return False
        return not (self.expected_max is not None and count > self.expected_max)


class SeedRowTemplate(BaseModel):
    table: str
    rows: list[dict[str, Any]] = Field(default_factory=list)


class EpisodeTaskSpec(BaseModel):
    """Procedural episode definition: base rows + injected fault + verifier invariants + gold."""

    task_prompt: str
    seed_tables: list[SeedRowTemplate] = Field(default_factory=list)
    invariants: list[InvariantRule] = Field(default_factory=list)
    preserve_unrelated_ids: dict[str, list[str]] = Field(default_factory=dict)
    gold_actions: list[EnvAction] = Field(default_factory=list)


class WorldSpec(BaseModel):
    """Complete declarative blueprint compiled into a sub-5ms CoW OpenEnv + MCP gym."""

    name: str
    description: str
    version: str = "0.1.0"
    tables: list[TableSpec]
    tools: list[ToolOperation]
    episode: EpisodeTaskSpec

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> WorldSpec:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


def seed_world_deterministically(
    engine: CoWStateEngine,
    spec: WorldSpec,
    seed: int = 42,
) -> dict[str, Any]:
    """Deterministically populate a CoWStateEngine from WorldSpec using an isolated RNG.

    Supports `{rand_int}` / `{seed}` template placeholders in seed rows for procedural variation
    while remaining 100% deterministic for any given `seed`.
    """
    rng = random.Random(seed)
    table_map = {t.name: t for t in spec.tables}

    for seed_table in spec.episode.seed_tables:
        tname = validate_identifier(seed_table.table)
        t_spec = table_map.get(tname)
        if t_spec is None:
            raise ValueError(f"Seed table '{tname}' not declared in WorldSpec.tables")

        for raw_row in seed_table.rows:
            row: dict[str, Any] = {}
            for col_name, val in raw_row.items():
                validate_identifier(col_name)
                if isinstance(val, str):
                    val = val.replace("{seed}", str(seed)).replace(
                        "{rand_int}", str(rng.randint(1000, 9999))
                    )
                row[col_name] = val

            cols_sql = ", ".join(f'"{k}"' for k in row)
            placeholders = ", ".join("?" for _ in row)
            engine.execute(
                f'INSERT INTO "{tname}" ({cols_sql}) VALUES ({placeholders})',
                tuple(row.values()),
            )

    return {
        "seed": seed,
        "world_name": spec.name,
        "task_prompt": spec.episode.task_prompt,
    }
