"""SARIF 2.1.0 exporter for native GitHub Code Scanning and CI merge gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from envguard import __version__
from envguard.models import AuditReport, FindingCategory, Severity

SARIF_SCHEMA = (
    "https://raw.githubusercontent.com/oasis-tcs/sarif-spec/main/sarif-2.1/schema/sarif-schema-2.1.0.json"
)

_SEVERITY_TO_SARIF_LEVEL: dict[Severity, str] = {
    Severity.CRITICAL: "error",
    Severity.HIGH: "error",
    Severity.MEDIUM: "warning",
    Severity.LOW: "note",
}


def report_to_sarif(report: AuditReport) -> dict[str, Any]:
    """Convert an EnvGuard AuditReport into a valid SARIF 2.1.0 document."""
    rules: list[dict[str, Any]] = [
        {
            "id": f"ENVGUARD-{cat.value.upper()}",
            "name": cat.value,
            "shortDescription": {"text": f"RL Environment Integrity: {cat.value.replace('_', ' ')}"},
        }
        for cat in FindingCategory
    ]

    results: list[dict[str, Any]] = []
    for finding in report.findings:
        msg = f"{finding.title}: {finding.description}"
        if finding.verified_patch is not None:
            msg += (
                f"\n\nVerified Hardening Patch ({finding.verified_patch.patch_id}, "
                f"gold_sanity=PASS, blocks {finding.verified_patch.exploits_blocked}/"
                f"{finding.verified_patch.exploits_total} exploits):\n"
                f"{finding.verified_patch.python_assertion_code}"
            )
        results.append(
            {
                "ruleId": f"ENVGUARD-{finding.category.value.upper()}",
                "level": _SEVERITY_TO_SARIF_LEVEL[finding.severity],
                "message": {"text": msg},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": report.target_url},
                        }
                    }
                ],
                "properties": {
                    "finding_id": finding.id,
                    "severity": finding.severity.value,
                    "reward_achieved": finding.reward_achieved,
                    "gold_reward": finding.gold_reward,
                },
            }
        )

    return {
        "$schema": SARIF_SCHEMA,
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "EnvGuard",
                        "version": __version__,
                        "informationUri": "https://github.com/mmalinovski/envguard",
                        "rules": rules,
                    }
                },
                "results": results,
            }
        ],
    }


def save_sarif(report: AuditReport, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report_to_sarif(report), indent=2), encoding="utf-8")
