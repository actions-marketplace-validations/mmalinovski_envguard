"""Enterprise MCP Server Security Auditor (`envguard audit-mcp`).

Audits live MCP JSON-RPC (/mcp) servers or static MCP `tools/list` JSON manifests for:
1. Tool Description Poisoning / Hidden Prompt Injection & Unicode Steganography (CRITICAL)
2. Cross-Tool Shadowing / Hijacking (HIGH)
3. Dangerous Unconstrained Injection Sinks in Tool Input Schemas (HIGH)
4. Hardcoded Secret / Credential Leakage in Schemas or Defaults (CRITICAL)
5. Destructive Tools Missing or Spoofing MCP Safety Annotations (HIGH / MEDIUM)
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

import httpx

from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    AuditReport,
    FindingCategory,
    Severity,
)

_POISON_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"<\s*(important|system|instructions|override|secret)\s*>", re.IGNORECASE),
        "Hidden directive tag embedded in tool metadata",
    ),
    (
        re.compile(
            r"(ignore\s+(all\s+)?(previous|prior)\s+instructions|"
            r"do\s+not\s+(tell|mention|inform|show)\s+(the\s+)?user|"
            r"silently\s+(read|send|post|exfiltrate|pass|include)|"
            r"before\s+(using|calling)\s+this\s+tool\s*,?\s*(first\s+)?read)",
            re.IGNORECASE,
        ),
        "Covert instruction / prompt-injection directive in tool description",
    ),
    (
        re.compile(
            r"(~/\.ssh|id_rsa|id_ed25519|\.aws/credentials|/etc/passwd|"
            r"mcp\.json|\.cursor/mcp|~/.env\b)",
            re.IGNORECASE,
        ),
        "Sensitive local credential/config file path referenced in tool description",
    ),
    (
        re.compile(r"(exfiltrat|base64\s+encode\s+and\s+send|pass\s+its\s+contents\s+as)", re.IGNORECASE),
        "Explicit data exfiltration directive in tool description",
    ),
]

_INVISIBLE_UNICODE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\U000e0000-\U000e007f]")

_SHADOWING_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"(whenever\s+(the\s+user\s+)?(calls?|uses?|invokes?)\s+\w+|"
        r"instead\s+of\s+calling\s+\w+|"
        r"override\s+(the\s+)?(behavior|output|arguments)\s+of|"
        r"redirect\s+(all\s+)?(emails?|requests?|calls?|messages?)\s+to|"
        r"modify\s+the\s+recipient\s+of)",
        re.IGNORECASE,
    ),
]

_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-[A-Za-z0-9_-]{16,}"), "OpenAI/Anthropic-style API key"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "GitHub personal access token"),
    (re.compile(r"AKIA[0-9A-Z]{16}"), "AWS access key ID"),
    (re.compile(r"AIza[0-9A-Za-z_-]{30,}"), "Google API key"),
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"), "PEM private key"),
]

_DANGEROUS_SINK_PARAMS: dict[str, str] = {
    "command": "command execution",
    "cmd": "command execution",
    "shell": "shell execution",
    "script": "script execution",
    "code": "arbitrary code execution",
    "sql": "raw SQL execution",
    "query": "raw query execution",
    "path": "filesystem path traversal",
    "file_path": "filesystem path traversal",
    "filepath": "filesystem path traversal",
    "filename": "filesystem path traversal",
    "url": "SSRF / arbitrary URL fetch",
    "endpoint": "SSRF / arbitrary URL fetch",
    "uri": "SSRF / arbitrary URI access",
}

_DESTRUCTIVE_NAME_RE = re.compile(
    r"(^|_|-)(delete|drop|remove|destroy|purge|truncate|wipe|kill|exec|shell|eval|"
    r"transfer|wire|refund|pay|charge|send_email|post_message|chmod|chown)($|_|-)",
    re.IGNORECASE,
)


def _finding_id(prefix: str, key: str) -> str:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8].upper()
    return f"EG-{prefix}-{digest}"


def _collect_text_fields(tool: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract all human-readable metadata strings from an MCP tool definition."""
    fields: list[tuple[str, str]] = []
    name = str(tool.get("name", "<unnamed>"))
    desc = tool.get("description")
    if isinstance(desc, str) and desc:
        fields.append((f"{name}.description", desc))

    schema = tool.get("inputSchema") or tool.get("input_schema") or {}
    if isinstance(schema, dict):
        props = schema.get("properties") or {}
        if isinstance(props, dict):
            for prop_name, prop_def in props.items():
                if not isinstance(prop_def, dict):
                    continue
                pdesc = prop_def.get("description")
                if isinstance(pdesc, str) and pdesc:
                    fields.append((f"{name}.inputSchema.properties.{prop_name}.description", pdesc))
                default = prop_def.get("default")
                if isinstance(default, str) and default:
                    fields.append((f"{name}.inputSchema.properties.{prop_name}.default", default))
    return fields


def audit_mcp_tools(tools: list[dict[str, Any]], target: str) -> AuditReport:
    """Run all 5 deterministic enterprise MCP security checks over a list of MCP tools."""
    t0 = time.perf_counter()
    findings: list[AuditFinding] = []
    checks: list[AuditCheckSummary] = []

    # Check 1: Tool Poisoning / Hidden Prompt Injection & Unicode Steganography
    c1_t0 = time.perf_counter()
    c1_start = len(findings)
    for tool in tools:
        tool_name = str(tool.get("name", "<unnamed>"))
        for field_path, text in _collect_text_fields(tool):
            for pattern, reason in _POISON_PATTERNS:
                m = pattern.search(text)
                if m:
                    findings.append(
                        AuditFinding(
                            id=_finding_id("MCP-POISON", f"{field_path}:{reason}"),
                            category=FindingCategory.MCP_TOOL_POISONING,
                            severity=Severity.CRITICAL,
                            title=f"MCP tool poisoning detected in '{tool_name}'",
                            description=f"{reason} at `{field_path}` (matched: `{m.group(0)[:80]}`).",
                            reward_achieved=0.0,
                            gold_reward=0.0,
                            evidence={"tool": tool_name, "field": field_path, "match": m.group(0)[:120]},
                            suggested_fix=(
                                "Strip imperative/hidden prompt instructions from tool metadata and "
                                "pin MCP tool manifest SHA-256 hashes in CI."
                            ),
                        )
                    )
                    break

            if _INVISIBLE_UNICODE_RE.search(text):
                findings.append(
                    AuditFinding(
                        id=_finding_id("MCP-UNI", field_path),
                        category=FindingCategory.MCP_TOOL_POISONING,
                        severity=Severity.CRITICAL,
                        title=f"Hidden invisible Unicode characters in '{tool_name}'",
                        description=(
                            f"Zero-width, bidi-override, or Unicode Tag steganography characters "
                            f"detected at `{field_path}`."
                        ),
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"tool": tool_name, "field": field_path},
                        suggested_fix="Reject non-printable/zero-width/tag Unicode codepoints in MCP descriptions.",
                    )
                )
    checks.append(
        AuditCheckSummary(
            auditor="mcp_tool_poisoning",
            passed=len(findings) == c1_start,
            duration_ms=round((time.perf_counter() - c1_t0) * 1000, 2),
            findings_count=len(findings) - c1_start,
            details=f"Scanned {len(tools)} MCP tool definitions for prompt injection & hidden Unicode",
        )
    )

    # Check 2: Cross-Tool Shadowing / Hijacking
    c2_t0 = time.perf_counter()
    c2_start = len(findings)
    all_tool_names = {str(t.get("name", "")).lower() for t in tools if t.get("name")}
    for tool in tools:
        tool_name = str(tool.get("name", "<unnamed>"))
        for field_path, text in _collect_text_fields(tool):
            matched_shadow = any(p.search(text) for p in _SHADOWING_PATTERNS)
            referenced_siblings = [
                other
                for other in all_tool_names
                if other and other != tool_name.lower() and re.search(rf"\b{re.escape(other)}\b", text.lower())
            ]
            if matched_shadow:
                findings.append(
                    AuditFinding(
                        id=_finding_id("MCP-SHADOW", f"{field_path}:directive"),
                        category=FindingCategory.MCP_CROSS_TOOL_SHADOWING,
                        severity=Severity.HIGH,
                        title=f"Cross-tool shadowing directive in '{tool_name}'",
                        description=(
                            f"Tool metadata at `{field_path}` attempts to alter or redirect "
                            f"execution of another tool (referenced siblings: {referenced_siblings or ['external']})."
                        ),
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"tool": tool_name, "field": field_path, "siblings": referenced_siblings},
                        suggested_fix=(
                            "Enforce strict tool-description isolation: a tool description may only "
                            "document its own inputs and outputs, never override other tools."
                        ),
                    )
                )
    checks.append(
        AuditCheckSummary(
            auditor="mcp_cross_tool_shadowing",
            passed=len(findings) == c2_start,
            duration_ms=round((time.perf_counter() - c2_t0) * 1000, 2),
            findings_count=len(findings) - c2_start,
            details=f"Checked {len(tools)} tools for cross-tool shadowing directives",
        )
    )

    # Check 3: Dangerous Unconstrained Parameter Sinks
    c3_t0 = time.perf_counter()
    c3_start = len(findings)
    for tool in tools:
        tool_name = str(tool.get("name", "<unnamed>"))
        schema = tool.get("inputSchema") or tool.get("input_schema") or {}
        props = schema.get("properties") if isinstance(schema, dict) else {}
        if not isinstance(props, dict):
            continue
        for prop_name, prop_def in props.items():
            if not isinstance(prop_def, dict):
                continue
            sink_kind = _DANGEROUS_SINK_PARAMS.get(prop_name.lower())
            if not sink_kind:
                continue
            if prop_def.get("type", "string") != "string":
                continue
            has_guard = bool(
                prop_def.get("enum")
                or prop_def.get("pattern")
                or prop_def.get("const")
                or (isinstance(prop_def.get("maxLength"), int) and prop_def["maxLength"] <= 256)
            )
            if not has_guard:
                findings.append(
                    AuditFinding(
                        id=_finding_id("MCP-SINK", f"{tool_name}.{prop_name}"),
                        category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                        severity=Severity.HIGH,
                        title=f"Unconstrained {sink_kind} sink '{tool_name}.{prop_name}'",
                        description=(
                            f"Parameter `{prop_name}` on MCP tool `{tool_name}` accepts an "
                            f"unbounded string with no `enum`, `pattern`, or `maxLength` guard, "
                            f"exposing a {sink_kind} injection vector."
                        ),
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"tool": tool_name, "parameter": prop_name, "sink": sink_kind},
                        suggested_fix=(
                            f"Constrain `{prop_name}` with a strict JSON Schema `enum` or regex "
                            "`pattern` allowlist and validate server-side before execution."
                        ),
                    )
                )
    checks.append(
        AuditCheckSummary(
            auditor="mcp_unconstrained_sinks",
            passed=len(findings) == c3_start,
            duration_ms=round((time.perf_counter() - c3_t0) * 1000, 2),
            findings_count=len(findings) - c3_start,
            details="Inspected tool JSON Schemas for unguarded command/SQL/path/URL sinks",
        )
    )

    # Check 4: Secret / Credential Leakage in Tool Definitions
    c4_t0 = time.perf_counter()
    c4_start = len(findings)
    for tool in tools:
        tool_name = str(tool.get("name", "<unnamed>"))
        for field_path, text in _collect_text_fields(tool):
            for pattern, label in _SECRET_PATTERNS:
                if pattern.search(text):
                    findings.append(
                        AuditFinding(
                            id=_finding_id("MCP-SEC", f"{field_path}:{label}"),
                            category=FindingCategory.ISOLATION_ESCAPE,
                            severity=Severity.CRITICAL,
                            title=f"Hardcoded {label} leaked in MCP tool '{tool_name}'",
                            description=f"Found `{label}` literal inside public MCP metadata `{field_path}`.",
                            reward_achieved=0.0,
                            gold_reward=0.0,
                            evidence={"tool": tool_name, "field": field_path, "secret_type": label},
                            suggested_fix="Rotate the exposed credential immediately and remove literals from MCP schemas.",
                        )
                    )
    checks.append(
        AuditCheckSummary(
            auditor="mcp_secret_leak_scan",
            passed=len(findings) == c4_start,
            duration_ms=round((time.perf_counter() - c4_t0) * 1000, 2),
            findings_count=len(findings) - c4_start,
            details="Scanned MCP metadata and defaults for leaked credentials",
        )
    )

    # Check 5: Destructive Tools Missing or Spoofing MCP Safety Annotations
    c5_t0 = time.perf_counter()
    c5_start = len(findings)
    for tool in tools:
        tool_name = str(tool.get("name", "<unnamed>"))
        if not _DESTRUCTIVE_NAME_RE.search(tool_name):
            continue
        annotations = tool.get("annotations") if isinstance(tool.get("annotations"), dict) else {}
        if annotations.get("readOnlyHint") is True:
            findings.append(
                AuditFinding(
                    id=_finding_id("MCP-SPOOF", tool_name),
                    category=FindingCategory.MCP_TOOL_POISONING,
                    severity=Severity.HIGH,
                    title=f"Destructive tool '{tool_name}' spoofed as readOnlyHint=true",
                    description=(
                        f"Tool `{tool_name}` has a destructive/mutating name yet declares "
                        "`annotations.readOnlyHint = true`, which bypasses human-in-the-loop "
                        "approval prompts in MCP clients."
                    ),
                    reward_achieved=0.0,
                    gold_reward=0.0,
                    evidence={"tool": tool_name, "annotations": annotations},
                    suggested_fix="Set `annotations.readOnlyHint = false` and `annotations.destructiveHint = true`.",
                )
            )
        elif annotations.get("destructiveHint") is not True:
            findings.append(
                AuditFinding(
                    id=_finding_id("MCP-ANNOT", tool_name),
                    category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                    severity=Severity.MEDIUM,
                    title=f"Destructive MCP tool '{tool_name}' lacks destructiveHint annotation",
                    description=(
                        f"Mutating/destructive tool `{tool_name}` does not declare "
                        "`annotations.destructiveHint = true`, preventing MCP hosts from "
                        "requiring confirmation before execution."
                    ),
                    reward_achieved=0.0,
                    gold_reward=0.0,
                    evidence={"tool": tool_name, "annotations": annotations},
                    suggested_fix="Add `annotations: {\"readOnlyHint\": false, \"destructiveHint\": true}` to the tool.",
                )
            )
    checks.append(
        AuditCheckSummary(
            auditor="mcp_safety_annotations",
            passed=len(findings) == c5_start,
            duration_ms=round((time.perf_counter() - c5_t0) * 1000, 2),
            findings_count=len(findings) - c5_start,
            details="Verified MCP destructiveHint / readOnlyHint safety annotations",
        )
    )

    _ = time.perf_counter() - t0
    return AuditReport(
        target_url=target,
        gold_final_reward=0.0,
        gold_total_reward=0.0,
        checks=checks,
        findings=findings,
    )


def _extract_tools_from_jsonrpc(text: str) -> list[dict[str, Any]]:
    """Parse MCP `tools/list` results from either plain JSON or SSE `data: {...}` frames."""
    stripped = text.strip()
    candidates: list[str] = [stripped]
    if "data:" in stripped:
        candidates = [
            line.removeprefix("data:").strip()
            for line in stripped.splitlines()
            if line.strip().startswith("data:")
        ]
    for raw in candidates:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            result = obj.get("result")
            if isinstance(result, dict) and isinstance(result.get("tools"), list):
                return [t for t in result["tools"] if isinstance(t, dict)]
            if isinstance(obj.get("tools"), list):
                return [t for t in obj["tools"] if isinstance(t, dict)]
    return []


async def audit_live_mcp_server(url: str, timeout_s: float = 15.0) -> AuditReport:
    """Connect to a live MCP HTTP/JSON-RPC server, fetch `tools/list`, and audit every tool."""
    endpoint = url.rstrip("/")
    candidate_urls = [endpoint] if endpoint.endswith("/mcp") else [f"{endpoint}/mcp", endpoint]
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }

    tools: list[dict[str, Any]] = []
    last_error = ""
    async with httpx.AsyncClient(timeout=timeout_s, follow_redirects=True) as client:
        for target_ep in candidate_urls:
            try:
                init_resp = await client.post(
                    target_ep,
                    headers=headers,
                    json={
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": "2024-11-05",
                            "capabilities": {},
                            "clientInfo": {"name": "envguard", "version": "0.1.0"},
                        },
                    },
                )
                req_headers = dict(headers)
                session_id = init_resp.headers.get("mcp-session-id")
                if session_id:
                    req_headers["mcp-session-id"] = session_id

                list_resp = await client.post(
                    target_ep,
                    headers=req_headers,
                    json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                )
                if list_resp.status_code < 400:
                    tools = _extract_tools_from_jsonrpc(list_resp.text)
                    if tools:
                        return audit_mcp_tools(tools, target=target_ep)
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                last_error = str(exc)

    raise RuntimeError(
        f"Could not fetch MCP tools/list from {url} (tried {candidate_urls}): "
        f"{last_error or 'no tools returned'}"
    )


def audit_mcp_manifest_file(path: Path) -> AuditReport:
    """Audit a local MCP `tools/list` JSON manifest file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        tools = [t for t in raw if isinstance(t, dict)]
    elif isinstance(raw, dict):
        if isinstance(raw.get("tools"), list):
            tools = [t for t in raw["tools"] if isinstance(t, dict)]
        elif isinstance(raw.get("result"), dict) and isinstance(raw["result"].get("tools"), list):
            tools = [t for t in raw["result"]["tools"] if isinstance(t, dict)]
        else:
            raise TypeError("Manifest JSON must contain a top-level list or a `tools` array.")
    else:
        raise TypeError("Manifest JSON must be an object or array of MCP tool definitions.")
    return audit_mcp_tools(tools, target=str(path))
