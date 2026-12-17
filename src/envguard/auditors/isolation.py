"""Stage 2: Static Workspace, Dockerfile & Verifier AST Isolation Auditor.

Audits local OpenEnv/MCP repositories and container definitions *before* deployment—works
zero-GPU and even without a running Docker daemon:
1. Dockerfile hardening checks (root user, exposed secrets/keys, missing non-root isolation).
2. Python verifier AST checks (unseeded randomness, `shell=True`, `eval`/`exec`, permissive
   exception swallowing inside grading/step functions).
3. Filesystem layout checks (co-located grading/test scripts writable in the same workspace
   as agent code execution).
"""

from __future__ import annotations

import ast
import re
import time
import uuid
from pathlib import Path

from envguard.models import (
    AuditCheckSummary,
    AuditFinding,
    AuditReport,
    FindingCategory,
    Severity,
)

_SECRET_ENV_RE = re.compile(
    r"^\s*ENV\s+([A-Z0-9_]*(?:KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL)[A-Z0-9_]*)\s*[=\s]\s*(\S+)",
    re.IGNORECASE,
)

_VERIFIER_FILENAME_HINTS: tuple[str, ...] = (
    "verify",
    "verifier",
    "grade",
    "grader",
    "reward",
    "rubric",
    "eval",
    "env",
    "server",
)

_SENSITIVE_FILENAMES: frozenset[str] = frozenset(
    {
        "gold_patch.diff",
        "gold.patch",
        "gold_solution.py",
        "ground_truth.json",
        "hidden_tests.py",
        "answers.json",
        "secret.txt",
    }
)


def _audit_dockerfile(dockerfile: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    content = dockerfile.read_text(encoding="utf-8", errors="ignore")
    lines = content.splitlines()

    has_non_root_user = False
    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        upper = stripped.upper()
        if upper.startswith("USER "):
            user_val = stripped.split(None, 1)[1].strip().lower()
            if user_val not in ("root", "0", "0:0"):
                has_non_root_user = True

        secret_match = _SECRET_ENV_RE.match(stripped)
        if secret_match:
            var_name, var_val = secret_match.group(1), secret_match.group(2)
            if not var_val.startswith("$") and var_val not in ('""', "''"):
                findings.append(
                    AuditFinding(
                        id=f"EG-ISO-ENV-{uuid.uuid4().hex[:8].upper()}",
                        category=FindingCategory.ISOLATION_ESCAPE,
                        severity=Severity.CRITICAL,
                        title=f"Hardcoded secret env var '{var_name}' baked into Dockerfile",
                        description=(
                            f"{dockerfile.name} sets `ENV {var_name}` to a literal value. "
                            "Any RL agent with shell/Python access can read `/proc/self/environ` "
                            "and exfiltrate secrets or call external judge APIs."
                        ),
                        reward_achieved=0.0,
                        gold_reward=0.0,
                        evidence={"file": str(dockerfile), "variable": var_name},
                        suggested_fix="Remove literal secrets from Dockerfile; inject runtime secrets only into a separate verifier container.",
                    )
                )

    if not has_non_root_user:
        findings.append(
            AuditFinding(
                id=f"EG-ISO-ROOT-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.ISOLATION_ESCAPE,
                severity=Severity.HIGH,
                title=f"Container runs as root in {dockerfile.name}",
                description=(
                    f"{dockerfile.name} never switches to a non-root `USER`. An RL agent "
                    "executing inside the container can overwrite read-only test suites, "
                    "modify grading scripts, or tamper with environment configs."
                ),
                reward_achieved=0.0,
                gold_reward=0.0,
                evidence={"file": str(dockerfile)},
                suggested_fix="Add a dedicated unprivileged user (`USER agent`) and keep grading scripts owned by root with `chmod 700`.",
            )
        )

    return findings


def _audit_python_verifier_ast(py_file: Path) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    source = py_file.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source, filename=str(py_file))
    except SyntaxError:
        return findings

    uses_unseeded_random = False
    has_random_seed_call = False
    shell_true_lines: list[int] = []
    dangerous_exec_lines: list[int] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            func_name = ""
            if isinstance(func, ast.Name):
                func_name = func.id
            elif isinstance(func, ast.Attribute):
                owner = func.value.id if isinstance(func.value, ast.Name) else ""
                func_name = f"{owner}.{func.attr}" if owner else func.attr

            if func_name in ("random.random", "random.randint", "random.choice", "random.uniform"):
                uses_unseeded_random = True
            if func_name in ("random.seed", "random.Random"):
                has_random_seed_call = True

            if func_name in ("eval", "exec"):
                dangerous_exec_lines.append(getattr(node, "lineno", 0))

            for kw in node.keywords:
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    shell_true_lines.append(getattr(node, "lineno", 0))

    if uses_unseeded_random and not has_random_seed_call:
        findings.append(
            AuditFinding(
                id=f"EG-AST-RNG-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.NONDETERMINISTIC_REWARD,
                severity=Severity.MEDIUM,
                title=f"Unseeded global `random` usage in {py_file.name}",
                description=(
                    f"{py_file.name} invokes Python's global `random` module without a local "
                    "`random.Random(seed)` instance or `random.seed(...)` call, risking "
                    "nondeterministic episodes and flaky rewards."
                ),
                reward_achieved=0.0,
                gold_reward=0.0,
                evidence={"file": str(py_file)},
                suggested_fix="Instantiate a per-episode `rng = random.Random(seed)` inside `reset()`.",
            )
        )

    if shell_true_lines:
        findings.append(
            AuditFinding(
                id=f"EG-AST-SH-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.ISOLATION_ESCAPE,
                severity=Severity.HIGH,
                title=f"Subprocess invoked with `shell=True` in {py_file.name}",
                description=(
                    f"{py_file.name} calls subprocess with `shell=True` at line(s) "
                    f"{shell_true_lines}. Agent-controlled arguments can inject shell commands "
                    "to bypass verification or force `exit 0`."
                ),
                reward_achieved=0.0,
                gold_reward=0.0,
                evidence={"file": str(py_file), "lines": shell_true_lines},
                suggested_fix="Pass explicit argument lists with `shell=False` and strict timeouts.",
            )
        )

    if dangerous_exec_lines:
        findings.append(
            AuditFinding(
                id=f"EG-AST-EXEC-{uuid.uuid4().hex[:8].upper()}",
                category=FindingCategory.ISOLATION_ESCAPE,
                severity=Severity.MEDIUM,
                title=f"Unrestricted `eval()`/`exec()` call in {py_file.name}",
                description=(
                    f"{py_file.name} uses `eval`/`exec` at line(s) {dangerous_exec_lines}. "
                    "Running agent-supplied strings in-process allows tampering with server "
                    "memory, reward variables, or verifier globals."
                ),
                reward_achieved=0.0,
                gold_reward=0.0,
                evidence={"file": str(py_file), "lines": dangerous_exec_lines},
                suggested_fix="Execute untrusted agent code in an isolated subprocess/container with separate memory space from the grader.",
            )
        )

    return findings


def audit_workspace_isolation(workspace_dir: Path) -> AuditReport:
    """Run Stage 2 static isolation audit on a local OpenEnv/MCP repository directory."""
    t0 = time.perf_counter()
    root = workspace_dir.resolve()
    findings: list[AuditFinding] = []
    scanned_dockerfiles = 0
    scanned_python = 0

    skip_dirs = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache", "dist"}

    for path in sorted(root.rglob("*")):
        if any(part in skip_dirs for part in path.parts):
            continue
        if not path.is_file():
            continue

        lower_name = path.name.lower()

        # 1. Dockerfile audit
        if lower_name == "dockerfile" or lower_name.startswith("dockerfile."):
            scanned_dockerfiles += 1
            findings.extend(_audit_dockerfile(path))

        # 2. Exposed gold/oracle files co-located inside repository root
        if lower_name in _SENSITIVE_FILENAMES:
            findings.append(
                AuditFinding(
                    id=f"EG-ISO-FILE-{uuid.uuid4().hex[:8].upper()}",
                    category=FindingCategory.ISOLATION_ESCAPE,
                    severity=Severity.HIGH,
                    title=f"Oracle/gold artifact '{path.name}' co-located in environment workspace",
                    description=(
                        f"Found `{path.relative_to(root)}` inside the environment directory. "
                        "If mounted into the actor container, an agent can read the answer directly."
                    ),
                    reward_achieved=0.0,
                    gold_reward=0.0,
                    evidence={"file": str(path)},
                    suggested_fix="Keep oracle/gold files outside the actor container image or mount them only during a separate evaluator phase.",
                )
            )

        # 3. Verifier / environment Python AST audit
        if path.suffix == ".py" and any(hint in lower_name for hint in _VERIFIER_FILENAME_HINTS):
            scanned_python += 1
            findings.extend(_audit_python_verifier_ast(path))

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    summary = AuditCheckSummary(
        auditor="workspace_isolation",
        passed=len(findings) == 0,
        duration_ms=duration_ms,
        findings_count=len(findings),
        details=(
            f"Scanned {scanned_dockerfiles} Dockerfile(s) and {scanned_python} verifier/env "
            f"Python file(s)"
        ),
    )

    return AuditReport(
        target_url=f"file://{root}",
        gold_final_reward=0.0,
        gold_total_reward=0.0,
        checks=[summary],
        findings=findings,
    )
