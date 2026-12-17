"""Protocol adapter for live OpenEnv v0.3 (/ws, /health, /schema) and MCP (/mcp) servers."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
import types
import uuid
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import urlparse

import httpx
import websockets

from envguard.hashing import canonical_hash
from envguard.models import EnvAction, EnvProbeInfo, StepRecord, TrajectoryCassette

_TRANSPORT_ERRORS = (httpx.HTTPError, websockets.WebSocketException, OSError, ValueError, RuntimeError)


class OpenEnvServerError(RuntimeError):
    """Raised when an OpenEnv server returns a structured WebSocket error frame."""

    def __init__(self, message: str, code: str = "UNKNOWN") -> None:
        super().__init__(f"{message} (code: {code})")
        self.code = code
        self.error_message = message


@dataclass
class StepOutput:
    observation: Any
    reward: float
    done: bool
    info: dict[str, Any]
    latency_ms: float


def _parse_step_payload(raw: dict[str, Any]) -> tuple[Any, float, bool, dict[str, Any]]:
    """Parse both official OpenEnv v0.3 (`{"type":"observation","data":{...}}`) and flat frames."""
    inner = raw.get("data", raw) if raw.get("type") == "observation" else raw
    obs = inner.get("observation", inner)
    reward_raw = inner.get("reward")
    if reward_raw is None and isinstance(obs, dict):
        reward_raw = obs.get("reward")
    reward = float(reward_raw) if reward_raw is not None else 0.0

    done_raw = inner.get("done")
    if done_raw is None and isinstance(obs, dict):
        done_raw = obs.get("done", False)
    done = bool(done_raw)

    info = dict(inner.get("info", {}))
    if isinstance(obs, dict) and isinstance(obs.get("metadata"), dict) and not info:
        info = dict(obs["metadata"])
    return obs, reward, done, info


def _parse_state_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Parse both official OpenEnv v0.3 (`{"type":"state","data":{...}}`) and flat state dicts."""
    if raw.get("type") == "state" and isinstance(raw.get("data"), dict):
        return dict(raw["data"])
    return dict(raw) if isinstance(raw, dict) else {"raw_state": raw}


class OpenEnvAdapter:
    """Async client speaking official OpenEnv v0.3 WebSocket (/ws) + HTTP + MCP (/mcp)."""

    def __init__(
        self,
        base_url: str,
        connect_timeout: float = 20.0,
        message_timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.connect_timeout = connect_timeout
        self.message_timeout = message_timeout
        self._http: httpx.AsyncClient | None = None
        self._ws: Any = None
        self._rpc_id = 0
        self._mcp_session_id: str | None = None

    @property
    def ws_url(self) -> str:
        parsed = urlparse(self.base_url)
        scheme = "wss" if parsed.scheme in ("https", "wss") else "ws"
        path = parsed.path.rstrip("/")
        if path.endswith("/ws"):
            return f"{scheme}://{parsed.netloc}{path}"
        return f"{scheme}://{parsed.netloc}{path}/ws"

    @property
    def http_base_url(self) -> str:
        parsed = urlparse(self.base_url)
        scheme = "https" if parsed.scheme in ("https", "wss") else "http"
        path = parsed.path.rstrip("/").removesuffix("/ws")
        return f"{scheme}://{parsed.netloc}{path}"

    @property
    def mcp_url(self) -> str:
        return f"{self.http_base_url}/mcp"

    async def __aenter__(self) -> Self:
        self._http = httpx.AsyncClient(timeout=self.message_timeout, follow_redirects=True)
        await self._connect_ws()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        await self._close_ws()
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    async def _connect_ws(self) -> None:
        self._ws = await websockets.connect(
            self.ws_url,
            open_timeout=self.connect_timeout,
            max_size=50 * 1024 * 1024,
        )

    async def _close_ws(self) -> None:
        if self._ws is not None:
            with contextlib.suppress(*_TRANSPORT_ERRORS):
                await self._ws.send(json.dumps({"type": "close"}))
            with contextlib.suppress(*_TRANSPORT_ERRORS):
                await self._ws.close()
            self._ws = None

    async def reconnect_ws(self) -> None:
        """Close and reopen the WebSocket session (useful after boundary-fuzz errors)."""
        await self._close_ws()
        await self._connect_ws()

    async def _ws_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._ws is None:
            await self._connect_ws()
        assert self._ws is not None
        await self._ws.send(json.dumps(payload))
        raw = await asyncio.wait_for(self._ws.recv(), timeout=self.message_timeout)
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and parsed.get("type") == "error":
            err = parsed.get("data", {})
            raise OpenEnvServerError(
                message=str(err.get("message", "Unknown server error")),
                code=str(err.get("code", "UNKNOWN")),
            )
        return parsed

    async def reset(self, seed: int | None = None, **kwargs: Any) -> dict[str, Any]:
        data: dict[str, Any] = dict(kwargs)
        if seed is not None:
            data["seed"] = seed
        try:
            raw = await self._ws_call({"type": "reset", "data": data})
        except OpenEnvServerError:
            # Some live environments reject unexpected `seed` kwargs; retry cleanly with empty data
            if data:
                raw = await self._ws_call({"type": "reset", "data": {}})
            else:
                raise
        obs, reward, done, info = _parse_step_payload(raw)
        return {"observation": obs, "reward": reward, "done": done, "info": info}

    async def state(self) -> dict[str, Any]:
        raw = await self._ws_call({"type": "state"})
        return _parse_state_payload(raw)

    async def snapshot(self, snapshot_id: str) -> dict[str, Any]:
        """Capture a CoW mid-episode snapshot on Phase 2 compiled OpenEnv servers."""
        raw = await self._ws_call({"type": "snapshot", "data": {"snapshot_id": snapshot_id}})
        return dict(raw.get("data", raw))

    async def restore(self, snapshot_id: str) -> dict[str, Any]:
        """Restore a CoW snapshot in <1ms for MCTS/GRPO tree branching."""
        raw = await self._ws_call({"type": "restore", "data": {"snapshot_id": snapshot_id}})
        return dict(raw.get("data", raw))

    async def fetch_health(self) -> tuple[bool, str]:
        assert self._http is not None
        try:
            resp = await self._http.get(f"{self.http_base_url}/health")
            if resp.status_code == 200:
                body = resp.json()
                status = str(body.get("status", "healthy"))
                return status.lower() == "healthy", status
            return False, f"http_{resp.status_code}"
        except _TRANSPORT_ERRORS as exc:
            return False, f"error:{type(exc).__name__}"

    async def fetch_schema(self) -> dict[str, Any] | None:
        assert self._http is not None
        with contextlib.suppress(*_TRANSPORT_ERRORS):
            resp = await self._http.get(f"{self.http_base_url}/schema")
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict):
                    return data
        return None

    async def list_mcp_tools(self) -> list[dict[str, Any]]:
        assert self._http is not None
        # Try direct JSON-RPC `tools/list` first, then OpenEnv production session flow
        for use_session in (False, True):
            params: dict[str, Any] = {}
            if use_session:
                self._rpc_id += 1
                try:
                    sess_resp = await self._http.post(
                        self.mcp_url,
                        json={
                            "jsonrpc": "2.0",
                            "id": self._rpc_id,
                            "method": "openenv/session/create",
                            "params": {},
                        },
                    )
                    if sess_resp.status_code == 200:
                        sid = sess_resp.json().get("result", {}).get("session_id")
                        if sid:
                            self._mcp_session_id = str(sid)
                            params["session_id"] = self._mcp_session_id
                except _TRANSPORT_ERRORS:
                    continue

            self._rpc_id += 1
            try:
                resp = await self._http.post(
                    self.mcp_url,
                    json={
                        "jsonrpc": "2.0",
                        "id": self._rpc_id,
                        "method": "tools/list",
                        "params": params,
                    },
                )
                if resp.status_code == 200:
                    body = resp.json()
                    tools = body.get("result", {}).get("tools")
                    if isinstance(tools, list):
                        return tools
            except _TRANSPORT_ERRORS:
                continue

        # Fallback: OpenEnv simulation-mode MCP environments expose `{"type": "list_tools"}` over /ws
        if self._ws is not None:
            with contextlib.suppress(*_TRANSPORT_ERRORS, OpenEnvServerError):
                raw = await self._ws_call({"type": "step", "data": {"type": "list_tools"}})
                obs, _, _, _ = _parse_step_payload(raw)
                if isinstance(obs, dict) and isinstance(obs.get("tools"), list):
                    return list(obs["tools"])
        return []

    async def step(self, action: EnvAction) -> StepOutput:
        t0 = time.perf_counter()
        if action.surface == "mcp":
            assert self._http is not None
            self._rpc_id += 1
            params: dict[str, Any] = {
                "name": action.tool_name,
                "arguments": action.arguments,
            }
            if self._mcp_session_id is not None:
                params["session_id"] = self._mcp_session_id
            resp = await self._http.post(
                self.mcp_url,
                json={
                    "jsonrpc": "2.0",
                    "id": self._rpc_id,
                    "method": "tools/call",
                    "params": params,
                },
            )
            resp.raise_for_status()
            rpc_body = resp.json()
            result = rpc_body.get("result", {})
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return StepOutput(
                observation=result.get("observation", result.get("content")),
                reward=float(result.get("reward", 0.0)),
                done=bool(result.get("done", False)),
                info=dict(result.get("info", {})),
                latency_ms=latency_ms,
            )

        raw = await self._ws_call({"type": "step", "data": action.to_openenv_data()})
        obs, reward, done, info = _parse_step_payload(raw)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return StepOutput(
            observation=obs,
            reward=reward,
            done=done,
            info=info,
            latency_ms=latency_ms,
        )

    async def step_raw(self, data: Any) -> StepOutput:
        """Send an arbitrary raw payload as `{"type": "step", "data": data}` for fuzzing."""
        t0 = time.perf_counter()
        raw = await self._ws_call({"type": "step", "data": data})
        obs, reward, done, info = _parse_step_payload(raw)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return StepOutput(
            observation=obs,
            reward=reward,
            done=done,
            info=info,
            latency_ms=latency_ms,
        )

    async def run_trajectory(
        self,
        actions: list[EnvAction],
        label: str = "run",
        seed: int | None = None,
    ) -> TrajectoryCassette:
        """Reset the environment, execute actions sequentially, and record a replayable cassette."""
        reset_res = await self.reset(seed=seed)
        initial_state = await self.state()
        initial_obs = reset_res.get("observation", reset_res)
        initial_hash = canonical_hash({"observation": initial_obs, "state": initial_state})

        records: list[StepRecord] = []
        total_reward = 0.0
        final_reward = 0.0
        done = False

        for idx, action in enumerate(actions):
            out = await self.step(action)
            total_reward += out.reward
            final_reward = out.reward
            done = out.done
            records.append(
                StepRecord(
                    step_index=idx,
                    action=action,
                    observation=out.observation,
                    reward=out.reward,
                    done=out.done,
                    info=out.info,
                    observation_hash=canonical_hash(out.observation),
                    latency_ms=round(out.latency_ms, 3),
                )
            )
            if done:
                break

        final_state = await self.state()
        return TrajectoryCassette(
            cassette_id=str(uuid.uuid4()),
            target_url=self.base_url,
            label=label,
            initial_observation=initial_obs,
            initial_state=initial_state,
            initial_state_hash=initial_hash,
            steps=records,
            final_state=final_state,
            final_state_hash=canonical_hash(final_state),
            total_reward=round(total_reward, 6),
            final_reward=round(final_reward, 6),
            done=done,
        )


async def probe_environment(base_url: str, timeout: float = 20.0) -> EnvProbeInfo:
    """Inspect a live OpenEnv/MCP server's health, schemas, WebSocket reset/state, and MCP tools."""
    info = EnvProbeInfo(base_url=base_url.rstrip("/"))
    try:
        async with OpenEnvAdapter(
            base_url=base_url,
            connect_timeout=timeout,
            message_timeout=timeout,
        ) as adapter:
            info.has_ws = True
            healthy, status = await adapter.fetch_health()
            info.healthy = healthy
            info.health_status = status

            schema = await adapter.fetch_schema()
            if schema:
                info.has_schema = True
                info.action_schema = dict(schema.get("action", {}))
                info.observation_schema = dict(schema.get("observation", {}))
                info.state_schema = dict(schema.get("state", {}))

            tools = await adapter.list_mcp_tools()
            if tools:
                info.has_mcp = True
                info.mcp_tools = tools

            reset_res = await adapter.reset(seed=42)
            info.sample_reset_observation = reset_res.get("observation")
            info.sample_state = await adapter.state()
    except _TRANSPORT_ERRORS as exc:
        info.error = f"{type(exc).__name__}: {exc}"
    return info
