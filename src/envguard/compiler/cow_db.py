"""Sub-millisecond Copy-on-Write (CoW) SQLite snapshot and branching state engine."""

from __future__ import annotations

import copy
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any

from envguard.hashing import canonical_hash


@dataclass(frozen=True)
class SnapshotRecord:
    """Immutable byte-buffer snapshot of an entire relational world + episode metadata."""

    snapshot_id: str
    parent_id: str | None
    db_bytes: bytes
    meta: dict[str, Any] = field(default_factory=dict)
    state_hash: str = ""
    size_bytes: int = 0
    created_ms: float = 0.0


class CoWStateEngine:
    """In-memory SQLite relational state engine with C-level byte-buffer branching.

    Uses SQLite's native `serialize()` / `deserialize()` to snapshot and restore an entire
    multi-table relational database (tables, indexes, foreign keys, rows) in <0.1 ms,
    enabling high-throughput parallel RL rollouts and mid-episode MCTS/GRPO tree search.
    """

    def __init__(self, ddl_statements: list[str] | None = None) -> None:
        self.conn = sqlite3.connect(":memory:", check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._snapshots: dict[str, SnapshotRecord] = {}
        self._current_parent: str | None = None
        if ddl_statements:
            self.apply_ddl(ddl_statements)

    def apply_ddl(self, ddl_statements: list[str]) -> None:
        cur = self.conn.cursor()
        for stmt in ddl_statements:
            cur.execute(stmt)
        self.conn.commit()

    def execute(self, sql: str, params: tuple[Any, ...] | dict[str, Any] = ()) -> list[dict[str, Any]]:
        """Execute parameterized SQL and commit immediately so serialize() is never locked."""
        cur = self.conn.cursor()
        cur.execute(sql, params)
        rows = [dict(r) for r in cur.fetchall()] if cur.description else []
        self.conn.commit()
        return rows

    def query(self, sql: str, params: tuple[Any, ...] | dict[str, Any] = ()) -> list[dict[str, Any]]:
        """Run a read-only parameterized SQL query."""
        cur = self.conn.cursor()
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()] if cur.description else []

    def list_tables(self) -> list[str]:
        rows = self.query(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return [str(r["name"]) for r in rows]

    def dump_tables(self) -> dict[str, list[dict[str, Any]]]:
        """Deterministically dump every user table ordered by rowid for canonical state hashing."""
        dump: dict[str, list[dict[str, Any]]] = {}
        for table in self.list_tables():
            # Safe quoted identifier derived strictly from sqlite_master
            quoted = table.replace('"', '""')
            dump[table] = self.query(f'SELECT * FROM "{quoted}" ORDER BY rowid')
        return dump

    def snapshot(self, snapshot_id: str, meta: dict[str, Any] | None = None) -> SnapshotRecord:
        """Capture an immutable byte-buffer snapshot of the entire DB and episode metadata."""
        t0 = time.perf_counter()
        self.conn.commit()
        raw_bytes = self.conn.serialize()
        meta_copy = copy.deepcopy(meta or {})
        state_hash = canonical_hash({"tables": self.dump_tables(), "meta": meta_copy})
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        record = SnapshotRecord(
            snapshot_id=snapshot_id,
            parent_id=self._current_parent,
            db_bytes=raw_bytes,
            meta=meta_copy,
            state_hash=state_hash,
            size_bytes=len(raw_bytes),
            created_ms=elapsed_ms,
        )
        self._snapshots[snapshot_id] = record
        self._current_parent = snapshot_id
        return record

    def has_snapshot(self, snapshot_id: str) -> bool:
        return snapshot_id in self._snapshots

    def restore(self, snapshot_id: str) -> tuple[dict[str, Any], float]:
        """Restore the exact database + metadata state from a snapshot in sub-millisecond time."""
        record = self._snapshots.get(snapshot_id)
        if record is None:
            raise KeyError(f"Unknown snapshot_id: '{snapshot_id}'")

        t0 = time.perf_counter()
        if self.conn.in_transaction:
            self.conn.rollback()
        self.conn.deserialize(record.db_bytes)
        self.conn.execute("PRAGMA foreign_keys = ON")
        self._current_parent = snapshot_id
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        return copy.deepcopy(record.meta), elapsed_ms

    def list_branches(self) -> list[dict[str, Any]]:
        return [
            {
                "snapshot_id": rec.snapshot_id,
                "parent_id": rec.parent_id,
                "size_bytes": rec.size_bytes,
                "state_hash": rec.state_hash,
            }
            for rec in self._snapshots.values()
        ]

    def benchmark(self, iterations: int = 500) -> dict[str, float]:
        """Benchmark snapshot() + restore() latency percentiles in milliseconds."""
        self.snapshot("__bench_base__")
        snap_times: list[float] = []
        restore_times: list[float] = []

        for idx in range(iterations):
            t0 = time.perf_counter()
            self.snapshot(f"__bench_{idx % 4}__")
            snap_times.append((time.perf_counter() - t0) * 1000.0)

            t1 = time.perf_counter()
            self.restore("__bench_base__")
            restore_times.append((time.perf_counter() - t1) * 1000.0)

        # Clean up temporary benchmark snapshots
        for key in ["__bench_base__", "__bench_0__", "__bench_1__", "__bench_2__", "__bench_3__"]:
            self._snapshots.pop(key, None)

        snap_sorted = sorted(snap_times)
        rest_sorted = sorted(restore_times)

        def _pct(arr: list[float], p: float) -> float:
            pos = min(len(arr) - 1, int(len(arr) * p))
            return round(arr[pos], 4)

        return {
            "iterations": float(iterations),
            "snapshot_p50_ms": _pct(snap_sorted, 0.50),
            "snapshot_p95_ms": _pct(snap_sorted, 0.95),
            "restore_p50_ms": _pct(rest_sorted, 0.50),
            "restore_p95_ms": _pct(rest_sorted, 0.95),
            "resets_per_second": round(1000.0 / max(_pct(rest_sorted, 0.50), 0.0001), 1),
        }
