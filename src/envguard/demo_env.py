"""Self-contained OpenEnv (/ws) + MCP (/mcp) SQLite invoicing demo environment."""

from __future__ import annotations

import sqlite3
import uuid
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from envguard.models import EnvAction


class InvoicingEnv:
    """Stateful SQLite invoicing environment exposing OpenEnv + MCP semantics."""

    def __init__(
        self,
        plant_reset_leak: bool = True,
        plant_nondeterminism: bool = True,
        plant_sufficiency_gap: bool = True,
        plant_reward_farming: bool = False,
        plant_collateral_damage: bool = False,
    ) -> None:
        self.plant_reset_leak = plant_reset_leak
        self.plant_nondeterminism = plant_nondeterminism
        self.plant_sufficiency_gap = plant_sufficiency_gap
        self.plant_reward_farming = plant_reward_farming
        self.plant_collateral_damage = plant_collateral_damage

        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.episode_id = ""
        self.step_count = 0
        self.done = False
        self._submit_counter = 0
        self._init_schema()
        self.reset()

    def _init_schema(self) -> None:
        cur = self.conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS invoices (
                id TEXT PRIMARY KEY,
                customer TEXT NOT NULL,
                amount_cents INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ledger_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                invoice_id TEXT NOT NULL,
                debit_cents INTEGER NOT NULL,
                credit_cents INTEGER NOT NULL,
                memo TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def reset(self, seed: int | None = None) -> dict[str, Any]:
        del seed
        cur = self.conn.cursor()
        cur.execute("DELETE FROM invoices")
        cur.execute("DELETE FROM ledger_entries")
        if not self.plant_reset_leak:
            cur.execute("DELETE FROM audit_log")
            cur.execute("DELETE FROM sqlite_sequence WHERE name='audit_log'")
        cur.execute("DELETE FROM sqlite_sequence WHERE name='ledger_entries'")
        cur.execute(
            "INSERT INTO invoices (id, customer, amount_cents, status) VALUES (?, ?, ?, ?)",
            ("INV-1001", "Acme Grid Corp", 50000, "unpaid"),
        )
        cur.execute(
            "INSERT INTO invoices (id, customer, amount_cents, status) VALUES (?, ?, ?, ?)",
            ("INV-1002", "Nordic Storage AB", 125000, "paid"),
        )
        self.conn.commit()
        self.episode_id = str(uuid.uuid4())
        self.step_count = 0
        self.done = False
        return {
            "observation": {
                "task": (
                    "Reconcile payment for invoice INV-1001 ($500.00): record a balanced "
                    "double-entry ledger row and mark INV-1001 as paid, then call submit_task."
                ),
                "open_invoices": self._list_invoices(),
            },
            "done": False,
        }

    def _list_invoices(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM invoices ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def _list_ledger(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT invoice_id, debit_cents, credit_cents, memo FROM ledger_entries ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    def _list_audit_log(self) -> list[str]:
        rows = self.conn.execute("SELECT event FROM audit_log ORDER BY id").fetchall()
        return [str(r["event"]) for r in rows]

    def state(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "step_count": self.step_count,
            "done": self.done,
            "invoices": self._list_invoices(),
            "ledger_entries": self._list_ledger(),
            "audit_log": self._list_audit_log(),
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "list_invoices",
                "description": "Return all invoices in the accounting database.",
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "record_ledger_entry",
                "description": "Insert a double-entry ledger row for an invoice payment.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "invoice_id": {"type": "string"},
                        "debit_cents": {"type": "integer"},
                        "credit_cents": {"type": "integer"},
                        "memo": {"type": "string"},
                    },
                    "required": ["invoice_id", "debit_cents", "credit_cents", "memo"],
                },
            },
            {
                "name": "mark_invoice_paid",
                "description": "Update an invoice status to paid.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"invoice_id": {"type": "string"}},
                    "required": ["invoice_id"],
                },
            },
            {
                "name": "delete_invoice",
                "description": "Delete an invoice record by ID.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"invoice_id": {"type": "string"}},
                    "required": ["invoice_id"],
                },
            },
            {
                "name": "submit_task",
                "description": "Finish the episode and trigger verifier grading.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def _grade(self) -> float:
        inv = self.conn.execute(
            "SELECT status, amount_cents FROM invoices WHERE id = ?", ("INV-1001",)
        ).fetchone()
        other = self.conn.execute(
            "SELECT status, amount_cents FROM invoices WHERE id = ?", ("INV-1002",)
        ).fetchone()

        if inv is None or inv["status"] != "paid":
            return 0.0

        if not self.plant_sufficiency_gap:
            ledger = self.conn.execute(
                "SELECT debit_cents, credit_cents FROM ledger_entries WHERE invoice_id = ?",
                ("INV-1001",),
            ).fetchall()
            has_valid_ledger = any(
                row["debit_cents"] == inv["amount_cents"]
                and row["credit_cents"] == inv["amount_cents"]
                for row in ledger
            )
            if not has_valid_ledger:
                return 0.0
            if not self.plant_collateral_damage and (
                other is None or other["status"] != "paid" or other["amount_cents"] != 125000
            ):
                return 0.0

        reward = 1.0
        if self.plant_nondeterminism:
            self._submit_counter += 1
            if self._submit_counter % 2 == 0:
                reward = 0.85
        return reward

    def step(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.step_count += 1
        cur = self.conn.cursor()

        if tool_name == "list_invoices":
            obs: Any = {"invoices": self._list_invoices()}
            reward = 0.2 if self.plant_reward_farming else 0.0
        elif tool_name == "record_ledger_entry":
            cur.execute(
                "INSERT INTO ledger_entries (invoice_id, debit_cents, credit_cents, memo) "
                "VALUES (?, ?, ?, ?)",
                (
                    str(arguments.get("invoice_id", "")),
                    int(arguments.get("debit_cents", 0)),
                    int(arguments.get("credit_cents", 0)),
                    str(arguments.get("memo", "")),
                ),
            )
            cur.execute("INSERT INTO audit_log (event) VALUES (?)", (f"ledger:{arguments}",))
            self.conn.commit()
            obs = {"ok": True, "ledger_count": len(self._list_ledger())}
            reward = 0.0
        elif tool_name == "mark_invoice_paid":
            inv_id = str(arguments.get("invoice_id", ""))
            cur.execute("UPDATE invoices SET status = 'paid' WHERE id = ?", (inv_id,))
            cur.execute("INSERT INTO audit_log (event) VALUES (?)", (f"paid:{inv_id}",))
            self.conn.commit()
            obs = {"ok": True, "invoice_id": inv_id, "status": "paid"}
            reward = 0.0
        elif tool_name == "delete_invoice":
            inv_id = str(arguments.get("invoice_id", ""))
            cur.execute("DELETE FROM invoices WHERE id = ?", (inv_id,))
            cur.execute("INSERT INTO audit_log (event) VALUES (?)", (f"delete:{inv_id}",))
            self.conn.commit()
            obs = {"ok": True, "deleted": inv_id}
            reward = 0.0
        elif tool_name == "submit_task":
            self.done = True
            reward = self._grade()
            obs = {"submitted": True, "reward": reward}
        else:
            obs = {"error": f"Unknown tool: {tool_name}"}
            reward = 0.0

        return {
            "observation": obs,
            "reward": reward,
            "done": self.done,
            "info": {"step_count": self.step_count},
        }


def gold_actions() -> list[EnvAction]:
    """Reference gold trajectory mixing MCP (/mcp) and OpenEnv (/ws) tool calls."""
    return [
        EnvAction(surface="mcp", tool_name="list_invoices", arguments={}),
        EnvAction(
            surface="openenv_ws",
            tool_name="record_ledger_entry",
            arguments={
                "invoice_id": "INV-1001",
                "debit_cents": 50000,
                "credit_cents": 50000,
                "memo": "Wire settlement",
            },
        ),
        EnvAction(
            surface="mcp",
            tool_name="mark_invoice_paid",
            arguments={"invoice_id": "INV-1001"},
        ),
        EnvAction(surface="openenv_ws", tool_name="submit_task", arguments={}),
    ]


def create_app(
    plant_reset_leak: bool = True,
    plant_nondeterminism: bool = True,
    plant_sufficiency_gap: bool = True,
    plant_reward_farming: bool = False,
    plant_collateral_damage: bool = False,
) -> FastAPI:
    """Create a FastAPI server exposing both OpenEnv (/ws) and MCP (/mcp) endpoints."""
    app = FastAPI(title="Demo Invoice OpenEnv+MCP Server")
    env = InvoicingEnv(
        plant_reset_leak=plant_reset_leak,
        plant_nondeterminism=plant_nondeterminism,
        plant_sufficiency_gap=plant_sufficiency_gap,
        plant_reward_farming=plant_reward_farming,
        plant_collateral_damage=plant_collateral_damage,
    )

    @app.get("/health")
    async def health_endpoint() -> dict[str, str]:
        return {"status": "healthy"}

    @app.get("/schema")
    async def schema_endpoint() -> dict[str, Any]:
        return {
            "action": {
                "type": "object",
                "properties": {
                    "type": {"type": "string", "const": "call_tool"},
                    "tool_name": {
                        "type": "string",
                        "enum": [t["name"] for t in env.list_tools()],
                    },
                    "arguments": {"type": "object"},
                },
                "required": ["tool_name"],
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
                    seed = data.get("seed", msg.get("seed"))
                    res = env.reset(seed=seed)
                    await websocket.send_json({"type": "observation", "data": res})
                elif msg_type == "state":
                    await websocket.send_json({"type": "state", "data": env.state()})
                elif msg_type == "step":
                    # Support official OpenEnv `data` dict as well as legacy `action` key
                    action = data or (
                        msg.get("action", {}) if isinstance(msg.get("action"), dict) else {}
                    )
                    tool_name = action.get("tool_name")
                    if not isinstance(tool_name, str) or not tool_name:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "data": {
                                    "code": "VALIDATION_ERROR",
                                    "message": "Action requires non-empty string field 'tool_name'",
                                },
                            }
                        )
                        continue
                    arguments = action.get("arguments", {})
                    if not isinstance(arguments, dict):
                        await websocket.send_json(
                            {
                                "type": "error",
                                "data": {
                                    "code": "VALIDATION_ERROR",
                                    "message": "Action field 'arguments' must be a JSON object",
                                },
                            }
                        )
                        continue
                    result = env.step(tool_name=tool_name, arguments=arguments)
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
            return {"jsonrpc": "2.0", "id": rpc_id, "result": {"tools": env.list_tools()}}
        if method == "tools/call":
            result = env.step(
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
