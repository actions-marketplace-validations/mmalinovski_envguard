"""Serverless Scale-to-Zero Modal Web Endpoint for EnvGuard Live Auditor.

Deploy for free (scales to zero when idle, covered by Modal's $30/mo Starter credits):
    modal deploy space/modal_web.py
"""

import ipaddress
import socket
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import modal

APP_NAME = "envguard-live-auditor"
app = modal.App(APP_NAME)

_THIS_FILE = Path(__file__).resolve()
REPO_ROOT = _THIS_FILE.parents[1] if len(_THIS_FILE.parents) > 1 else _THIS_FILE.parent

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "fastapi>=0.115.0",
    "httpx>=0.28.0",
    "pydantic>=2.10.0",
    "pydantic-settings>=2.7.0",
    "pyyaml>=6.0",
    "rich>=13.9.0",
    "typer>=0.15.0",
    "websockets>=14.0",
)
if modal.is_local():
    image = image.add_local_dir(
        str(REPO_ROOT / "src" / "envguard"), remote_path="/root/project/envguard"
    ).add_local_file(
        str(REPO_ROOT / "space" / "index.html"), remote_path="/root/project/index.html"
    )


def _normalize_and_validate_target(raw_target: str) -> str:
    """Normalize a Space ID or URL and block private/loopback SSRF targets."""
    from envguard.live import space_id_to_url

    cleaned = raw_target.strip()
    if not cleaned:
        raise ValueError(
            "Enter an OpenEnv/MCP URL or Hugging Face Space ID (e.g. openenv/coding_env)."
        )

    if "://" not in cleaned:
        if "/" in cleaned and not cleaned.startswith("/"):
            cleaned = space_id_to_url(cleaned)
        else:
            cleaned = f"https://{cleaned}"

    parsed = urlparse(cleaned)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}. Use https://.")
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain"):
        raise ValueError("Loopback and local addresses are blocked in the hosted auditor.")

    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve host {host!r}: {exc}") from exc

    for info in infos:
        ip_str = info[4][0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError(
                f"Target host {host!r} resolves to non-public address {ip_str} (blocked)."
            )

    return f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")


@app.function(image=image, scaledown_window=60, timeout=180)
@modal.asgi_app()
def fastapi_app() -> Any:
    """Serve the interactive EnvGuard Live Auditor web UI and CORS-enabled /api/audit endpoint."""
    sys.path.insert(0, "/root/project")

    from fastapi import FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse, Response
    from pydantic import BaseModel, Field, ValidationError

    from envguard.auditors.mcp_security import audit_live_mcp_server, audit_mcp_tools
    from envguard.runner import run_live_audit
    from envguard.sarif import report_to_sarif

    web = FastAPI(title="EnvGuard Live Auditor", version="0.1.0")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    class AuditRequest(BaseModel):
        target: str = Field(..., min_length=1, max_length=256)
        determinism_runs: int = Field(default=3, ge=2, le=5)
        include_red_team: bool = True
        include_hardening: bool = True

    class McpAuditRequest(BaseModel):
        url: str = Field(default="", max_length=256)
        manifest_json: str = Field(default="", max_length=200_000)

    @web.get("/", response_class=HTMLResponse)
    async def index() -> str:
        html_path = Path("/root/project/index.html")
        return html_path.read_text(encoding="utf-8")

    @web.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "envguard-live-auditor", "version": "0.1.4"}

    @web.get("/badge.svg")
    async def badge_svg(status: str = "pass", findings: int = 0) -> Response:
        is_pass = status.lower() == "pass" and findings == 0
        right_text = "PASS (0 issues)" if is_pass else f"FAIL ({max(findings, 1)} issues)"
        right_color = "#10B981" if is_pass else "#EF4444"
        left_w = 78
        right_w = 104 if is_pass else 112
        total_w = left_w + right_w
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="20" '
            f'role="img" aria-label="EnvGuard: {right_text}">'
            f'<clipPath id="r"><rect width="{total_w}" height="20" rx="3" fill="#fff"/></clipPath>'
            f'<g clip-path="url(#r)">'
            f'<rect width="{left_w}" height="20" fill="#0F172A"/>'
            f'<rect x="{left_w}" width="{right_w}" height="20" fill="{right_color}"/>'
            f"</g>"
            f'<g fill="#fff" text-anchor="middle" font-family="Verdana,Geneva,sans-serif" font-size="11">'
            f'<text x="{left_w / 2:.1f}" y="14">EnvGuard</text>'
            f'<text x="{left_w + right_w / 2:.1f}" y="14" font-weight="700">{right_text}</text>'
            f"</g></svg>"
        )
        return Response(
            content=svg,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=300"},
        )

    @web.post("/api/audit")
    async def audit_endpoint(request: Request) -> dict[str, Any]:
        try:
            payload = await request.json()
            req = AuditRequest.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request body: {exc}") from exc

        try:
            target_url = _normalize_and_validate_target(req.target)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            probe, report = await run_live_audit(
                base_url=target_url,
                determinism_runs=req.determinism_runs,
                include_red_team=req.include_red_team,
                include_hardening=req.include_hardening,
            )
        except Exception as exc:
            raise HTTPException(
                status_code=502,
                detail=f"Audit failed against {target_url}: {exc}",
            ) from exc

        sarif_obj = report_to_sarif(report)
        total_ms = sum(c.duration_ms for c in report.checks)
        patches_code = "\n\n".join(
            f"# Patch {p.patch_id} (target={p.target_finding_id})\n"
            f"# Gold Sanity Gate: {'PASSED' if p.gold_sanity_passed else 'FAILED'} | "
            f"Exploits Blocked: {p.exploits_blocked}/{p.exploits_total}\n"
            f"# {p.description}\n"
            f"{p.python_assertion_code.strip()}"
            for p in report.verified_patches
        )

        return {
            "passed": report.passed,
            "target_url": probe.base_url,
            "health_status": probe.health_status,
            "has_schema": probe.has_schema,
            "mcp_tools_count": len(probe.mcp_tools),
            "gold_final_reward": report.gold_final_reward,
            "gold_total_reward": report.gold_total_reward,
            "critical_count": report.critical_count,
            "high_count": report.high_count,
            "duration_ms": round(total_ms, 1),
            "checks_count": len(report.checks),
            "findings": [
                {
                    "id": f.id,
                    "severity": f.severity.value.upper(),
                    "category": f.category.value,
                    "title": f.title,
                    "description": f.description,
                    "reward_achieved": f.reward_achieved,
                    "gold_reward": f.gold_reward,
                    "suggested_fix": f.suggested_fix,
                }
                for f in report.findings
            ],
            "patches_code": patches_code,
            "sarif": sarif_obj,
        }

    @web.post("/api/audit-mcp")
    async def audit_mcp_endpoint(request: Request) -> dict[str, Any]:
        import json

        try:
            payload = await request.json()
            req = McpAuditRequest.model_validate(payload)
        except (ValueError, ValidationError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request body: {exc}") from exc

        url_in = req.url.strip()
        manifest_in = req.manifest_json.strip()
        if not url_in and not manifest_in:
            raise HTTPException(
                status_code=400,
                detail="Provide either a public MCP server URL or a tools/list JSON manifest.",
            )

        tools_scanned = 0
        if manifest_in:
            try:
                parsed = json.loads(manifest_in)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid JSON manifest: {exc}") from exc
            if isinstance(parsed, list):
                tools = [t for t in parsed if isinstance(t, dict)]
            elif isinstance(parsed, dict) and isinstance(parsed.get("tools"), list):
                tools = [t for t in parsed["tools"] if isinstance(t, dict)]
            elif (
                isinstance(parsed, dict)
                and isinstance(parsed.get("result"), dict)
                and isinstance(parsed["result"].get("tools"), list)
            ):
                tools = [t for t in parsed["result"]["tools"] if isinstance(t, dict)]
            else:
                raise HTTPException(
                    status_code=400,
                    detail="Manifest JSON must be a list of tools or an object containing `tools`.",
                )
            tools_scanned = len(tools)
            report = audit_mcp_tools(tools, target="inline://mcp-manifest.json")
        else:
            try:
                target_url = _normalize_and_validate_target(url_in)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            try:
                report = await audit_live_mcp_server(target_url, timeout_s=15.0)
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"MCP audit failed against {target_url}: {exc}",
                ) from exc

        sarif_obj = report_to_sarif(report)
        total_ms = sum(c.duration_ms for c in report.checks)
        return {
            "passed": report.passed,
            "target_url": report.target_url,
            "tools_scanned": tools_scanned,
            "critical_count": report.critical_count,
            "high_count": report.high_count,
            "duration_ms": round(total_ms, 2),
            "checks": [
                {
                    "auditor": c.auditor,
                    "passed": c.passed,
                    "duration_ms": c.duration_ms,
                    "findings_count": c.findings_count,
                    "details": c.details,
                }
                for c in report.checks
            ],
            "findings": [
                {
                    "id": f.id,
                    "severity": f.severity.value.upper(),
                    "category": f.category.value,
                    "title": f.title,
                    "description": f.description,
                    "suggested_fix": f.suggested_fix,
                }
                for f in report.findings
            ],
            "sarif": sarif_obj,
        }

    return web
