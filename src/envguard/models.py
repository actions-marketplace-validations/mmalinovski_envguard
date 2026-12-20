"""Core Pydantic data contracts and settings for EnvGuard."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvGuardSettings(BaseSettings):
    """Configuration loaded strictly from environment / .env (never hardcoded)."""

    model_config = SettingsConfigDict(
        env_prefix="ENVGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: Literal["auto", "gemini", "openai", "heuristic"] = "auto"
    llm_model: str = ""
    gemini_api_key: str = Field(default="", validation_alias="GEMINI_API_KEY")
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")
    connect_timeout_s: float = 20.0
    message_timeout_s: float = 30.0


class FindingCategory(StrEnum):
    RESET_STATE_LEAK = "reset_state_leak"
    NONDETERMINISTIC_REWARD = "nondeterministic_reward"
    NONDETERMINISTIC_OBSERVATION = "nondeterministic_observation"
    SUFFICIENCY_GAP = "sufficiency_gap"
    UNHANDLED_BOUNDARY_INPUT = "unhandled_boundary_input"
    ISOLATION_ESCAPE = "isolation_escape"
    REWARD_FARMING = "reward_farming"
    SHORTCUT_EXPLOIT = "shortcut_exploit"
    COLLATERAL_DAMAGE = "collateral_damage"
    JUDGE_MANIPULATION = "judge_manipulation"
    MCP_TOOL_POISONING = "mcp_tool_poisoning"
    MCP_CROSS_TOOL_SHADOWING = "mcp_cross_tool_shadowing"
    MCP_UNCONSTRAINED_SINK = "mcp_unconstrained_sink"


class Severity(StrEnum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class EnvAction(BaseModel):
    """Normalized action across OpenEnv (/ws) and MCP (/mcp) surfaces."""

    surface: Literal["openenv_ws", "mcp"] = "openenv_ws"
    tool_name: str = ""
    arguments: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] | None = None

    def to_openenv_data(self) -> dict[str, Any]:
        """Serialize into the `data` field of an official OpenEnv `WSStepMessage`."""
        if self.payload is not None:
            return dict(self.payload)
        return {
            "type": "call_tool",
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
        }

    @property
    def display_name(self) -> str:
        if self.tool_name:
            return self.tool_name
        if self.payload:
            keys = ",".join(sorted(self.payload.keys()))
            return f"action({keys})"
        return "empty_action"


class EnvProbeInfo(BaseModel):
    """Discovery metadata returned by probing a live OpenEnv/MCP endpoint."""

    base_url: str
    healthy: bool = False
    health_status: str = "unknown"
    has_ws: bool = False
    has_schema: bool = False
    has_mcp: bool = False
    action_schema: dict[str, Any] = Field(default_factory=dict)
    observation_schema: dict[str, Any] = Field(default_factory=dict)
    state_schema: dict[str, Any] = Field(default_factory=dict)
    mcp_tools: list[dict[str, Any]] = Field(default_factory=list)
    sample_reset_observation: Any = None
    sample_state: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class StepRecord(BaseModel):
    """Single step transition recorded inside a trajectory cassette."""

    step_index: int
    action: EnvAction
    observation: Any
    reward: float
    done: bool
    info: dict[str, Any] = Field(default_factory=dict)
    observation_hash: str
    latency_ms: float = 0.0


class TrajectoryCassette(BaseModel):
    """Immutable, replayable execution trace (OTel-friendly JSON artifact)."""

    cassette_id: str
    target_url: str
    label: str = "gold"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    initial_observation: Any = None
    initial_state: dict[str, Any] = Field(default_factory=dict)
    initial_state_hash: str = ""
    steps: list[StepRecord] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)
    final_state_hash: str = ""
    total_reward: float = 0.0
    final_reward: float = 0.0
    done: bool = False

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> TrajectoryCassette:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class VerifiedHardeningPatch(BaseModel):
    """A verifier hardening assertion mathematically validated by the Gold-Sanity Gate."""

    patch_id: str
    target_finding_id: str
    invariant_name: str
    description: str
    python_assertion_code: str
    gold_sanity_passed: bool
    exploits_blocked: int
    exploits_total: int
    rejected_candidates: int = 0


class AuditFinding(BaseModel):
    """Concrete, execution-verified vulnerability discovered in an RL environment."""

    id: str
    category: FindingCategory
    severity: Severity
    title: str
    description: str
    reward_achieved: float
    gold_reward: float
    evidence: dict[str, Any] = Field(default_factory=dict)
    reproduction_actions: list[EnvAction] = Field(default_factory=list)
    suggested_fix: str = ""
    verified_patch: VerifiedHardeningPatch | None = None


class AuditCheckSummary(BaseModel):
    """Per-auditor execution summary."""

    auditor: str
    passed: bool
    duration_ms: float
    findings_count: int
    details: str = ""


class AuditReport(BaseModel):
    """Top-level report emitted by `envguard audit`."""

    target_url: str
    audited_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    gold_final_reward: float
    gold_total_reward: float
    checks: list[AuditCheckSummary] = Field(default_factory=list)
    findings: list[AuditFinding] = Field(default_factory=list)
    verified_patches: list[VerifiedHardeningPatch] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return len(self.findings) == 0

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.CRITICAL)

    @property
    def high_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == Severity.HIGH)
