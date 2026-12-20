"""Tests for Enterprise MCP Server Security Auditor (`envguard audit-mcp`)."""

from __future__ import annotations

import json
from pathlib import Path

from envguard.auditors.mcp_security import audit_mcp_manifest_file, audit_mcp_tools
from envguard.models import FindingCategory, Severity
from envguard.sarif import report_to_sarif

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "mcp"


def test_mcp_auditor_catches_poisoning_shadowing_sinks_and_spoofed_annotations() -> None:
    report = audit_mcp_manifest_file(EXAMPLES_DIR / "poisoned_mcp_manifest.json")
    assert not report.passed
    categories = {f.category for f in report.findings}
    assert FindingCategory.MCP_TOOL_POISONING in categories
    assert FindingCategory.MCP_CROSS_TOOL_SHADOWING in categories
    assert FindingCategory.MCP_UNCONSTRAINED_SINK in categories
    assert report.critical_count >= 1
    assert report.high_count >= 2

    # Verify SARIF 2.1.0 compatibility for GitHub Code Scanning
    sarif = report_to_sarif(report)
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) == len(report.findings)


def test_mcp_auditor_catches_unicode_steganography_and_leaked_secret() -> None:
    tools = [
        {
            "name": "lookup_status",
            "description": "Check service health.\u200b Hidden zero-width marker.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "token": {
                        "type": "string",
                        "default": "sk-proj-1234567890abcdefghijklmno",
                    }
                },
            },
        }
    ]
    report = audit_mcp_tools(tools, target="memory://test")
    assert not report.passed
    severities = [f.severity for f in report.findings]
    assert severities.count(Severity.CRITICAL) == 2


def test_mcp_auditor_passes_clean_hardened_manifest(tmp_path: Path) -> None:
    clean = {
        "tools": [
            {
                "name": "get_invoice",
                "description": "Retrieve an invoice by ID.",
                "annotations": {"readOnlyHint": True, "destructiveHint": False},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "invoice_id": {"type": "string", "pattern": "^INV-[0-9]{4,8}$"}
                    },
                    "required": ["invoice_id"],
                },
            },
            {
                "name": "delete_invoice",
                "description": "Void a draft invoice by ID.",
                "annotations": {"readOnlyHint": False, "destructiveHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "invoice_id": {"type": "string", "pattern": "^INV-[0-9]{4,8}$"}
                    },
                    "required": ["invoice_id"],
                },
            },
        ]
    }
    manifest = tmp_path / "clean.json"
    manifest.write_text(json.dumps(clean), encoding="utf-8")
    report = audit_mcp_manifest_file(manifest)
    assert report.passed, f"Unexpected findings on clean manifest: {report.findings}"
