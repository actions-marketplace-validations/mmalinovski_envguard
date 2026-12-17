"""Compiled OpenEnv v0.3.0 + MCP + Sub-5ms CoW Branching FastAPI Runtime Server."""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from envguard.compiler.cow_db import CoWStateEngine
from envguard.compiler.spec import (
    ToolOperation,
    WorldSpec,
    seed_world_deterministically,
    validate_identifier,
)


class CompiledGymRuntime:
    """Deterministic stateful RL gym runtime compiled directly from a WorldSpec.

    Features:
    - Zero cross-episode reset leaks by construction (SQLite CoW byte-buffer restores).
    - Sub-millisecond mid-episode `snapshot(id)` / `restore(id)` for MCTS & GRPO branching.
    - Dual-surface OpenEnv (/ws) + MCP (/mcp) execution backed by parameterized SQLite.
    - Isolated server-side SQL & unrelated-entity negative-invariant grading (zero oracle leaks).
    """

    def __init__(self, spec: WorldSpec) -> None:
        self.spec = spec
        self.table_map = {t.name: t for t in spec.tables}
        self.tool_map = {t.name: t for t in spec.tools}
        self.engine = CoWStateEngine(ddl_statements=[t.to_ddl() for t in spec.tables])
        self.engine.snapshot("__empty_schema__", meta={"step_count": 0, "done": False})

        self.episode_id = ""
        self.step_count = 0
        self.done = False
        self.active_seed = 42
        self._preserved_baselines: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
        self.reset(seed=42)

    def _capture_preserved_baselines(self, seed: int) -> None:
        baselines: dict[str, dict[str, dict[str, Any]]] = {}
        for table_name, ids in self.spec.episode.preserve_unrelated_ids.items():
            tname = validate_identifier(table_name)
            baselines[tname] = {}
            for row_id in ids:
                rows = self.engine.query(f'SELECT * FROM "{tname}" WHERE "id" = ?', (row_id,))
                if rows:
                    baselines[tname][str(row_id)] = rows[0]
        self._preserved_baselines[seed] = baselines

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        eff_seed = 42 if seed is None else int(seed)
        seed_snap = f"__seed_{eff_seed}__"

        if self.engine.has_snapshot(seed_snap):
            meta, restore_ms = self.engine.restore(seed_snap)
            self.step_count = int(meta.get("step_count", 0))
            self.done = bool(meta.get("done", False))
        else:
            self.engine.restore("__empty_schema__")
            seed_world_deterministically(self.engine, self.spec, seed=eff_seed)
            self._capture_preserved_baselines(eff_seed)
            rec = self.engine.snapshot(seed_snap, meta={"step_count": 0, "done": False})
            restore_ms = rec.created_ms
            self.step_count = 0
            self.done = False

        self.active_seed = eff_seed
        self.episode_id = str(uuid.uuid4())
        return {
            "observation": {
                "world": self.spec.name,
                "task": self.spec.episode.task_prompt,
                "tables": self.engine.dump_tables(),
                "metadata": {"seed": eff_seed},
            },
            "reward": 0.0,
            "done": False,
            "info": {"restore_ms": restore_ms},
        }

    def snapshot(self, snapshot_id: str) -> dict[str, Any]:
        rec = self.engine.snapshot(
            snapshot_id,
            meta={
                "step_count": self.step_count,
                "done": self.done,
                "active_seed": self.active_seed,
            },
        )
        return {
            "snapshot_id": rec.snapshot_id,
            "parent_id": rec.parent_id,
            "state_hash": rec.state_hash,
            "size_bytes": rec.size_bytes,
            "created_ms": rec.created_ms,
        }

    def restore(self, snapshot_id: str) -> dict[str, Any]:
        meta, restore_ms = self.engine.restore(snapshot_id)
        self.step_count = int(meta.get("step_count", 0))
        self.done = bool(meta.get("done", False))
        if "active_seed" in meta:
            self.active_seed = int(meta["active_seed"])
        return {
            "snapshot_id": snapshot_id,
            "step_count": self.step_count,
            "done": self.done,
            "restore_ms": restore_ms,
        }

    def state(self) -> dict[str, Any]:
        # Strictly public world state — never exposes hidden verifier SQL or baselines
        return {
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "done": self.done,
            **self.engine.dump_tables(),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return [op.to_mcp_tool(self.table_map) for op in self.spec.tools]

    def _grade(self) -> float:
        # 1. Check all declarative SQL invariants
        for inv in self.spec.episode.invariants:
            if not inv.evaluate(self.engine):
                return 0.0

        # 2. Negative invariant: every preserved unrelated entity must match baseline exactly
        baselines = self._preserved_baselines.get(self.active_seed, {})
        for tname, id_map in baselines.items():
            for row_id, expected_row in id_map.items():
                actual = self.engine.query(f'SELECT * FROM "{tname}" WHERE "id" = ?', (row_id,))
                if not actual or actual[0] != expected_row:
                    return 0.0

        return 1.0

    def _exec_tool(self, op: ToolOperation, arguments: dict[str, Any]) -> tuple[Any, float]:
        if op.kind == "submit":
            self.done = True
            reward = self._grade()
            return {"submitted": True, "reward": reward}, reward

        tname = validate_identifier(op.table)
        id_col = validate_identifier(op.id_column)

        if op.kind == "list":
            rows = self.engine.query(f'SELECT * FROM "{tname}" ORDER BY rowid')
            return {tname: rows}, 0.0

        if op.kind == "get":
            row_id = arguments.get(id_col)
            rows = self.engine.query(f'SELECT * FROM "{tname}" WHERE "{id_col}" = ?', (row_id,))
            return ({"record": rows[0]} if rows else {"error": f"Not found: {row_id}"}), 0.0

        if op.kind == "delete":
            row_id = arguments.get(id_col)
            self.engine.execute(f'DELETE FROM "{tname}" WHERE "{id_col}" = ?', (row_id,))
            return {"ok": True, "deleted": row_id}, 0.0

        if op.kind == "create":
            allowed = set(op.allowed_columns or [c.name for c in self.table_map[tname].columns])
            cols = [validate_identifier(k) for k in arguments if k in allowed]
            if not cols:
                return {"error": "No valid columns supplied for create"}, 0.0
            cols_sql = ", ".join(f'"{c}"' for c in cols)
            placeholders = ", ".join("?" for _ in cols)
            self.engine.execute(
                f'INSERT INTO "{tname}" ({cols_sql}) VALUES ({placeholders})',
                tuple(arguments[c] for c in cols),
            )
            return {"ok": True, "created": {c: arguments[c] for c in cols}}, 0.0

        if op.kind == "update":
            row_id = arguments.get(id_col)
            allowed = set(op.allowed_columns or [c.name for c in self.table_map[tname].columns])
            update_cols = [
                validate_identifier(k) for k in arguments if k in allowed and k != id_col
            ]
            if row_id is None or not update_cols:
                return {"error": "Update requires id and at least one mutable column"}, 0.0
            set_sql = ", ".join(f'"{c}" = ?' for c in update_cols)
            self.engine.execute(
                f'UPDATE "{tname}" SET {set_sql} WHERE "{id_col}" = ?',
                (*[arguments[c] for c in update_cols], row_id),
            )
            updated = self.engine.query(f'SELECT * FROM "{tname}" WHERE "{id_col}" = ?', (row_id,))
            return {"ok": True, "record": updated[0] if updated else None}, 0.0

        return {"error": f"Unsupported tool kind: {op.kind}"}, 0.0

    def step(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        op = self.tool_map.get(tool_name)
        if op is None:
            return {
                "observation": {"error": f"Unknown tool: {tool_name}"},
                "reward": 0.0,
                "done": self.done,
                "info": {"step_count": self.step_count},
            }
        try:
            obs, reward = self._exec_tool(op, arguments)
        except sqlite3.Error as exc:
            obs = {"error": f"Database constraint error: {exc}"}
            reward = 0.0

        return {
            "observation": obs,
            "reward": reward,
            "done": self.done,
            "info": {"step_count": self.step_count},
        }


def create_compiled_app(spec: WorldSpec) -> FastAPI:
    """Create an OpenEnv v0.3.0 + MCP + CoW Branching FastAPI server from a WorldSpec."""
    app = FastAPI(title=f"EnvGuard Compiled Gym — {spec.name}", version=spec.version)
    runtime = CompiledGymRuntime(spec)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "healthy"}

    @app.get("/schema")
    async def schema() -> dict[str, Any]:
        return {
            "action": {
                "type": "object",
                "title": "CallToolAction",
                "properties": {
                    "type": {"type": "string", "const": "call_tool"},
                    "tool_name": {
                        "type": "string",
                        "enum": [t.name for t in spec.tools],
                    },
                    "arguments": {"type": "object"},
                },
                "required": ["tool_name"],
                "additionalProperties": False,
            },
            "observation": {"type": "object"},
            "state": {"type": "object"},
        }

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_json()
                msg_type = msg.get("type")
                data = msg.get("data", {}) if isinstance(msg.get("data"), dict) else {}

                if msg_type == "reset":
                    res = runtime.reset(seed=data.get("seed"))
                    await websocket.send_json({"type": "observation", "data": res})
                elif msg_type == "state":
                    await websocket.send_json({"type": "state", "data": runtime.state()})
                elif msg_type == "snapshot":
                    snap_id = str(data.get("snapshot_id") or f"snap_{uuid.uuid4().hex[:8]}")
                    await websocket.send_json(
                        {"type": "snapshot", "data": runtime.snapshot(snap_id)}
                    )
                elif msg_type == "restore":
                    snap_id = str(data.get("snapshot_id", ""))
                    try:
                        restored = runtime.restore(snap_id)
                        await websocket.send_json({"type": "restore", "data": restored})
                    except KeyError as exc:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "data": {"code": "VALIDATION_ERROR", "message": str(exc)},
                            }
                        )
                elif msg_type == "branches":
                    await websocket.send_json(
                        {"type": "branches", "data": {"branches": runtime.engine.list_branches()}}
                    )
                elif msg_type == "step":
                    if data.get("type") == "list_tools":
                        await websocket.send_json(
                            {
                                "type": "observation",
                                "data": {
                                    "observation": {"tools": runtime.list_tools()},
                                    "reward": 0.0,
                                    "done": False,
                                },
                            }
                        )
                        continue
                    tool_name = data.get("tool_name")
                    if not isinstance(tool_name, str) or not tool_name:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "data": {
                                    "code": "VALIDATION_ERROR",
                                    "message": "Action requires non-empty string 'tool_name'",
                                },
                            }
                        )
                        continue
                    arguments = data.get("arguments", {})
                    if not isinstance(arguments, dict):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "data": {
                                    "code": "VALIDATION_ERROR",
                                    "message": "'arguments' must be a JSON object",
                                },
                            }
                        )
                        continue
                    result = runtime.step(tool_name=tool_name, arguments=arguments)
                    await websocket.send_json({"type": "observation", "data": result})
                elif msg_type == "close":
                    await websocket.close()
                    return
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "data": {
                                "code": "UNKNOWN_TYPE",
                                "message": f"Unknown message type: {msg_type}",
                            },
                        }
                    )
        except WebSocketDisconnect:
            return

    @app.post("/mcp")
    async def mcp_endpoint(payload: dict[str, Any]) -> dict[str, Any]:
        rpc_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params", {})

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": runtime.list_tools()}}
        if method == "tools/call":
            result = runtime.step(
                tool_name=str(params.get("name", "")),
                arguments=dict(params.get("arguments", {})),
            )
            return {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "content": [{"type": "text", "text": str(result["observation"])}],
                    "observation": result["observation"],
                    "reward": result["reward"],
                    "done": result["done"],
                    "info": result["info"],
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    return app
