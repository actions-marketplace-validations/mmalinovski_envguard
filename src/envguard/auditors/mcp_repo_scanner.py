"""Static Security Auditor for Python & TypeScript MCP Server Repositories.

Scans production MCP server source code (excluding tests, node_modules, dist, build) for:
1. Shell / Command Injection Sinks (`subprocess(..., shell=True)`, `os.system`, `child_process.exec/execSync`)
2. Unparameterized SQL Query Construction (f-strings / template literals / string concat in SQL calls)
3. SSRF / Unvalidated Outbound URL Fetch (`fetch(url)` / `httpx` / `requests` with no private-IP guard)
4. Tool Description Poisoning / Hidden Prompt Directives & Invisible Unicode Steganography
5. Hardcoded Secrets / API Credentials in Server Code
6. Destructive / Mutating MCP Tools Missing `destructiveHint` Safety Annotations
"""

from __future__ import annotations

import ast
import hashlib
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from envguard.auditors.mcp_security import (
    _DESTRUCTIVE_NAME_RE,
    _INVISIBLE_UNICODE_RE,
    _POISON_PATTERNS,
    _SECRET_PATTERNS,
)
from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    AuditReport,
    FindingCategory,
    Severity,
)

_SKIP_DIRS = {
    ".git",
    ".github",
    ".agents",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    "dist",
    "build",
    ".next",
    "coverage",
    "test",
    "tests",
    "__tests__",
    "snapshot-tests",
    "spec",
    "specs",
    "fixtures",
    "mocks",
    "docs",
    "doc",
    "scripts",
    "script",
    "examples",
    "example",
    "e2e",
    "evals",
    "eval",
    "benchmark",
    "benchmarks",
    "migrations",
    "alembic",
    "challenge",
    "demo",
    "demos",
    "demo-day",
}

_TEST_FILE_RE = re.compile(
    r"(^test_.*|_test\.py$|\.test\.[jt]sx?$|\.spec\.[jt]sx?$|\.d\.ts$|^run-tests\.|^roll\.js$)",
    re.IGNORECASE,
)

_READONLY_TOOL_PREFIX_RE = re.compile(
    r"^(get|list|describe|read|fetch|show|check|search|find|view|count|query|inspect|lookup)[_-]",
    re.IGNORECASE,
)

# TypeScript / JS tool registration patterns
_TS_TOOL_CALL_RE = re.compile(
    r"""(?:\.tool|\.registerTool)\s*\(\s*["']([A-Za-z0-9_.:-]+)["']\s*,\s*(?:["'`]([^"'`]{0,500})["'`])?""",
)
_TS_TOOL_OBJ_RE = re.compile(
    r"""name\s*:\s*["']([A-Za-z0-9_.:-]+)["']\s*,\s*description\s*:\s*["'`]([^"'`]{0,500})["'`]""",
)
_TS_EXEC_RE = re.compile(
    r"""\b(?:child_process\.)?(exec|execSync)\s*\(([^)]{1,200})\)"""
)
_TS_SQL_INTERP_RE = re.compile(
    r"""\.(?:query|execute|exec|all|run|raw)\s*\(\s*`[^`]*(?:SELECT|INSERT|UPDATE|DELETE|DROP|ALTER)\b[^`]*\$\{[^}]+\}""",
    re.IGNORECASE,
)
_TS_SSRF_FETCH_RE = re.compile(
    r"""\b(?:fetch|axios\.(?:get|post|request)|got)\s*\(\s*(?:args\.|params\.|input\.)?(?:url|uri|endpoint|targetUrl)\b""",
    re.IGNORECASE,
)
_SSRF_GUARD_RE = re.compile(
    r"""(is_private|is_loopback|ipaddress|169\.254|ssrf|allowedDomains|allowedHosts|blockPrivate|privateIp|dns\.lookup|BASE_URL|API_BASE|api\.github\.com|https://api\.)""",
    re.IGNORECASE,
)
_ANNOTATIONS_RE = re.compile(
    r"""(destructiveHint|readOnlyHint|ToolAnnotations)""",
)

# Python patterns
_PY_SQL_VERB_RE = re.compile(r"""\b(SELECT|INSERT|UPDATE|DELETE|DROP|ALTER)\b""", re.IGNORECASE)
_PY_SSRF_RE = re.compile(
    r"""\b(?:httpx|requests|aiohttp|urllib\.request)\.(?:get|post|put|delete|urlopen)\s*\(\s*(?:url|uri|endpoint|target_url)\b""",
    re.IGNORECASE,
)


@dataclass
class ExtractedMcpTool:
    name: str
    description: str
    file_path: str
    line: int
    has_annotations: bool = False


@dataclass
class RepoScanMetadata:
    files_scanned: int = 0
    python_files: int = 0
    ts_js_files: int = 0
    tools_found: list[ExtractedMcpTool] = field(default_factory=list)
    has_any_annotations: bool = False


def _fid(prefix: str, key: str) -> str:
    return f"EG-{prefix}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:8].upper()}"


def _iter_source_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part.lower() in _SKIP_DIRS for part in path.relative_to(root).parts[:-1]):
            continue
        if _TEST_FILE_RE.search(path.name):
            continue
        if path.suffix.lower() in {".py", ".ts", ".tsx", ".js", ".mjs", ".cjs"}:
            files.append(path)
    return sorted(files)


def _line_number_at(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _scan_python_file(
    path: Path,
    rel: str,
    text: str,
    meta: RepoScanMetadata,
    findings: list[AuditFinding],
) -> None:
    meta.python_files += 1
    file_has_annotations = bool(_ANNOTATIONS_RE.search(text))
    if file_has_annotations:
        meta.has_any_annotations = True

    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError:
        return

    # Extract @mcp.tool() / @server.tool() functions and docstrings
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_mcp_tool = False
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec) if hasattr(ast, "unparse") else ""
                if ".tool" in dec_src or dec_src.endswith("tool") or "call_tool" in dec_src:
                    is_mcp_tool = True
                    break
            if is_mcp_tool:
                doc = ast.get_docstring(node) or ""
                meta.tools_found.append(
                    ExtractedMcpTool(
                        name=node.name,
                        description=doc,
                        file_path=rel,
                        line=node.lineno,
                        has_annotations=file_has_annotations,
                    )
                )

        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                if isinstance(node.func.value, ast.Name):
                    fn_name = f"{node.func.value.id}.{node.func.attr}"
                else:
                    fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id

            # 1. Shell injection: subprocess(..., shell=True) or os.system
            if fn_name in {"os.system", "os.popen"}:
                findings.append(
                    AuditFinding(
                        id=_fid("MCPR-SH", f"{rel}:{node.lineno}:{fn_name}"),
                        category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                        severity=Severity.CRITICAL,
                        title=f"Shell command execution via `{fn_name}` in {rel}:{node.lineno}",
                        description=(
                            f"`{fn_name}()` invokes a system shell directly; if reachable from an MCP "
                            "tool argument, prompt injection leads directly to arbitrary RCE."
                        ),
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"file": rel, "line": node.lineno, "call": fn_name},
                        suggested_fix="Replace with `subprocess.run([...], shell=False)` and strict argument allowlists.",
                    )
                )
            elif fn_name.startswith("subprocess.") or fn_name in {"run", "Popen", "call", "check_output", "check_call"}:
                for kw in node.keywords:
                    if (
                        kw.arg == "shell"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                    ):
                        findings.append(
                            AuditFinding(
                                id=_fid("MCPR-SH", f"{rel}:{node.lineno}:shell_true"),
                                category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                                severity=Severity.CRITICAL,
                                title=f"Subprocess `shell=True` sink in {rel}:{node.lineno}",
                                description=(
                                    f"MCP server invokes `{fn_name}(..., shell=True)` at `{rel}:{node.lineno}`. "
                                    "Shell interpolation turns tool arguments into command injection."
                                ),
                                reward_achieved=0.0,
                                gold_reward=0.0,
                                evidence={"file": rel, "line": node.lineno, "call": fn_name},
                                suggested_fix="Pass an explicit argv list with `shell=False` and validate inputs via JSON Schema.",
                            )
                        )

            # 2. Unparameterized SQL query via f-string / BinOp in .execute/.query
            if fn_name.endswith(("execute", "executemany", "executescript", "query", "raw")) and node.args:
                arg0 = node.args[0]
                is_dynamic = isinstance(arg0, (ast.JoinedStr, ast.BinOp))
                if is_dynamic:
                    snippet = ast.unparse(arg0) if hasattr(ast, "unparse") else ""
                    if _PY_SQL_VERB_RE.search(snippet) and "quote_ident" not in snippet.lower() and "_quote_identifier" not in snippet.lower():
                        findings.append(
                            AuditFinding(
                                id=_fid("MCPR-SQL", f"{rel}:{node.lineno}"),
                                category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                                severity=Severity.CRITICAL,
                                title=f"Dynamic SQL string interpolation in {rel}:{node.lineno}",
                                description=(
                                    f"SQL query built via string interpolation/concatenation passed to "
                                    f"`{fn_name}()` at `{rel}:{node.lineno}`."
                                ),
                                reward_achieved=0.0,
                                gold_reward=0.0,
                                evidence={"file": rel, "line": node.lineno, "snippet": snippet[:120]},
                                suggested_fix="Use parameterized SQL placeholders (`?` or `%s`) instead of string interpolation.",
                            )
                        )

    # 3. Unvalidated outbound URL fetch (SSRF)
    if not _SSRF_GUARD_RE.search(text):
        m = _PY_SSRF_RE.search(text)
        if m:
            line = _line_number_at(text, m.start())
            findings.append(
                AuditFinding(
                    id=_fid("MCPR-SSRF", f"{rel}:{line}"),
                    category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                    severity=Severity.HIGH,
                    title=f"Unvalidated outbound URL fetch (SSRF sink) in {rel}:{line}",
                    description=(
                        f"HTTP client fetches variable URL (`{m.group(0)}`) at `{rel}:{line}` with no "
                        "private-IP, loopback, or cloud-metadata (`169.254.169.254`) block detected."
                    ),
                    reward_achieved=0.0,
                    gold_reward=0.0,
                    evidence={"file": rel, "line": line, "match": m.group(0)},
                    suggested_fix="Resolve DNS and reject private/loopback/link-local IP ranges before fetching user/LLM URLs.",
                )
            )


def _scan_ts_js_file(
    path: Path,
    rel: str,
    text: str,
    meta: RepoScanMetadata,
    findings: list[AuditFinding],
) -> None:
    meta.ts_js_files += 1
    file_has_annotations = bool(_ANNOTATIONS_RE.search(text))
    if file_has_annotations:
        meta.has_any_annotations = True

    seen_tools: set[str] = set()
    for regex in (_TS_TOOL_CALL_RE, _TS_TOOL_OBJ_RE):
        for m in regex.finditer(text):
            tname = m.group(1)
            tdesc = (m.group(2) or "").strip()
            if tname not in seen_tools:
                seen_tools.add(tname)
                meta.tools_found.append(
                    ExtractedMcpTool(
                        name=tname,
                        description=tdesc,
                        file_path=rel,
                        line=_line_number_at(text, m.start()),
                        has_annotations=file_has_annotations,
                    )
                )

    # 1. child_process exec / execSync (shell invocation) — require child_process import
    if "child_process" in text:
        for m in _TS_EXEC_RE.finditer(text):
            start = m.start()
            before = text[max(0, start - 24) : start]
            if start > 0 and text[start - 1] == "." and not before.endswith("child_process."):
                continue
            full_args = m.group(2).strip()
            # Extract first argument (up to first comma outside quotes)
            first_arg = full_args.split(",", 1)[0].strip()
            is_static_literal = (
                (first_arg.startswith('"') and first_arg.endswith('"') and "+" not in first_arg)
                or (first_arg.startswith("'") and first_arg.endswith("'") and "+" not in first_arg)
                or (
                    first_arg.startswith("`")
                    and first_arg.endswith("`")
                    and "${" not in first_arg
                )
            )
            if not is_static_literal:
                line = _line_number_at(text, start)
                findings.append(
                    AuditFinding(
                        id=_fid("MCPR-SH", f"{rel}:{line}:{m.group(1)}"),
                        category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                        severity=Severity.CRITICAL,
                        title=f"Dynamic shell `{m.group(1)}()` sink in {rel}:{line}",
                        description=(
                            f"MCP server calls `{m.group(1)}()` with dynamic input at `{rel}:{line}` "
                            "(spawns `/bin/sh -c`, enabling command injection via LLM tool arguments)."
                        ),
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"file": rel, "line": line, "snippet": m.group(0)[:120]},
                        suggested_fix="Replace `exec`/`execSync` with `execFile`/`spawn` using an explicit argv array and `shell: false`.",
                    )
                )
                break  # 1 representative shell sink per file to prevent noise

    # 2. Dynamic SQL template literal interpolation
    for m in _TS_SQL_INTERP_RE.finditer(text):
        line = _line_number_at(text, m.start())
        findings.append(
            AuditFinding(
                id=_fid("MCPR-SQL", f"{rel}:{line}"),
                category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                severity=Severity.CRITICAL,
                title=f"Dynamic SQL template interpolation in {rel}:{line}",
                description=(
                    f"SQL query constructed with JS template literal interpolation `${{...}}` at `{rel}:{line}`."
                ),
                reward_achieved=0.0,
                gold_reward=0.0,
                evidence={"file": rel, "line": line, "snippet": m.group(0)[:120]},
                suggested_fix="Use parameterized SQL queries (`$1`, `?`) instead of template-literal interpolation.",
            )
        )
        break

    # 3. Unvalidated outbound URL fetch (SSRF)
    if not _SSRF_GUARD_RE.search(text):
        m = _TS_SSRF_FETCH_RE.search(text)
        if m:
            line = _line_number_at(text, m.start())
            findings.append(
                AuditFinding(
                    id=_fid("MCPR-SSRF", f"{rel}:{line}"),
                    category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                    severity=Severity.HIGH,
                    title=f"Unvalidated outbound URL fetch (SSRF sink) in {rel}:{line}",
                    description=(
                        f"MCP tool handler calls `{m.group(0)}` at `{rel}:{line}` with no private-IP "
                        "or cloud-metadata (`169.254.169.254`) SSRF guard detected."
                    ),
                    reward_achieved=0.0,
                    gold_reward=0.0,
                    evidence={"file": rel, "line": line, "match": m.group(0)},
                    suggested_fix="Validate destination hostname & resolved IP against private/loopback/link-local CIDRs.",
                )
            )


def audit_mcp_repository(repo_dir: Path, label: str | None = None) -> tuple[AuditReport, RepoScanMetadata]:
    """Run static security audit over a local Python/TypeScript MCP server repository."""
    root = repo_dir.resolve()
    target_label = label or str(root)
    t0 = time.perf_counter()
    meta = RepoScanMetadata()
    findings: list[AuditFinding] = []

    files = _iter_source_files(root)
    for path in files:
        if path.stat().st_size > 512_000:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue

        rel = str(path.relative_to(root))
        meta.files_scanned += 1

        if path.suffix.lower() == ".py":
            _scan_python_file(path, rel, text, meta, findings)
        else:
            _scan_ts_js_file(path, rel, text, meta, findings)

        # Secret scan across source files (skip obvious placeholder strings)
        for sec_re, sec_label in _SECRET_PATTERNS:
            m = sec_re.search(text)
            if m:
                matched = m.group(0)
                if any(tok in matched.lower() for tok in ("example", "placeholder", "your_", "xxxx", "0000", "test", "dummy")):
                    continue
                line = _line_number_at(text, m.start())
                findings.append(
                    AuditFinding(
                        id=_fid("MCPR-SEC", f"{rel}:{line}:{sec_label}"),
                        category=FindingCategory.ISOLATION_ESCAPE,
                        severity=Severity.CRITICAL,
                        title=f"Hardcoded {sec_label} in {rel}:{line}",
                        description=f"Detected credential literal (`{sec_label}`) inside MCP server source `{rel}:{line}`.",
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"file": rel, "line": line, "secret_type": sec_label},
                        suggested_fix="Load credentials strictly from environment variables and rotate exposed keys.",
                    )
                )
                break

    # Scan extracted tool descriptions for poisoning / Unicode steganography & missing destructiveHint
    destructive_without_annotations: list[str] = []
    for tool in meta.tools_found:
        for pat, reason in _POISON_PATTERNS:
            m = pat.search(tool.description)
            if m:
                findings.append(
                    AuditFinding(
                        id=_fid("MCPR-POISON", f"{tool.file_path}:{tool.line}:{tool.name}"),
                        category=FindingCategory.MCP_TOOL_POISONING,
                        severity=Severity.CRITICAL,
                        title=f"Potential MCP tool poisoning in '{tool.name}' ({tool.file_path}:{tool.line})",
                        description=f"{reason} (matched: `{m.group(0)[:80]}`).",
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"tool": tool.name, "file": tool.file_path, "line": tool.line},
                        suggested_fix="Remove hidden prompt directives from MCP tool descriptions.",
                    )
                )
                break
        if _INVISIBLE_UNICODE_RE.search(tool.description):
            findings.append(
                AuditFinding(
                    id=_fid("MCPR-UNI", f"{tool.file_path}:{tool.line}:{tool.name}"),
                    category=FindingCategory.MCP_TOOL_POISONING,
                    severity=Severity.CRITICAL,
                    title=f"Invisible Unicode characters in tool '{tool.name}' ({tool.file_path}:{tool.line})",
                    description="Zero-width or Unicode Tag characters detected in MCP tool description.",
                    reward_achieved=0.0,
                    gold_reward=0.0,
                    evidence={"tool": tool.name, "file": tool.file_path, "line": tool.line},
                    suggested_fix="Strip invisible/zero-width Unicode codepoints from tool metadata.",
                )
            )
        if (
            _DESTRUCTIVE_NAME_RE.search(tool.name)
            and not _READONLY_TOOL_PREFIX_RE.search(tool.name)
            and not tool.has_annotations
        ):
            destructive_without_annotations.append(f"{tool.name} ({tool.file_path}:{tool.line})")

    if destructive_without_annotations:
        sample_list = ", ".join(destructive_without_annotations[:5])
        extra = f" (+{len(destructive_without_annotations) - 5} more)" if len(destructive_without_annotations) > 5 else ""
        findings.append(
            AuditFinding(
                id=_fid("MCPR-ANNOT", target_label),
                category=FindingCategory.MCP_UNCONSTRAINED_SINK,
                severity=Severity.MEDIUM,
                title=f"{len(destructive_without_annotations)} destructive MCP tool(s) missing `destructiveHint` annotations",
                description=(
                    f"Mutating/destructive MCP tools lack `ToolAnnotations` (`destructiveHint: true`), "
                    f"preventing MCP hosts from enforcing approval prompts: {sample_list}{extra}."
                ),
                reward_achieved=0.0,
                gold_reward=0.0,
                evidence={"tools": destructive_without_annotations[:10]},
                suggested_fix="Declare `annotations: { readOnlyHint: false, destructiveHint: true }` on all mutating MCP tools.",
            )
        )

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    checks = [
        AuditCheckSummary(
            auditor="mcp_repo_security_scan",
            passed=len(findings) == 0,
            duration_ms=elapsed_ms,
            findings_count=len(findings),
            details=(
                f"Scanned {meta.files_scanned} source files "
                f"({meta.python_files} py, {meta.ts_js_files} ts/js), "
                f"{len(meta.tools_found)} MCP tools extracted"
            ),
        )
    ]
    report = AuditReport(
        target_url=target_label,
        gold_final_reward=0.0,
        gold_total_reward=0.0,
        checks=checks,
        findings=findings,
    )
    return report, meta
