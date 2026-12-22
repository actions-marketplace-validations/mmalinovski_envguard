"""Reproducible Read-Only Security Benchmark Sweep of Popular Open-Source MCP Servers.

Discovers top-starred public Python & TypeScript MCP server repositories on GitHub,
clones them shallowly (read-only `--depth 1`) into a temporary directory, audits each
with `envguard.auditors.mcp_repo_scanner.audit_mcp_repository`, and saves verified
JSON metrics (pinned to exact commit SHAs) + a publication-grade SVG breakdown chart.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import httpx

from envguard.auditors.mcp_repo_scanner import audit_mcp_repository

_EXCLUDE_NAME_TOKENS = (
    "awesome",
    "list",
    "tutorial",
    "guide",
    "course",
    "roadmap",
    "client",
    "inspector",
    "proxy",
    "gateway",
    "registry",
    "marketplace",
    "sdk",
    "spec",
    "specification",
    "docs",
    "example",
    "starter",
    "template",
    "boilerplate",
    "for-beginners",
    "handbook",
)


def discover_top_mcp_repos(limit: int = 40) -> list[dict[str, Any]]:
    """Query GitHub Search API for top-starred public Python & TypeScript MCP server repos."""
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "EnvGuard-Security-Research/0.1",
    }
    queries = [
        "mcp-server in:name language:TypeScript stars:>150",
        "mcp-server in:name language:Python stars:>150",
        "mcp in:name language:TypeScript stars:>300",
        "mcp in:name language:Python stars:>300",
    ]
    seen: dict[str, dict[str, Any]] = {}

    with httpx.Client(timeout=20.0, headers=headers) as client:
        # Always include official reference servers repo first
        ref_resp = client.get("https://api.github.com/repos/modelcontextprotocol/servers")
        if ref_resp.status_code == 200:
            r = ref_resp.json()
            seen[r["full_name"]] = {
                "full_name": r["full_name"],
                "clone_url": r["clone_url"],
                "stars": r["stargazers_count"],
                "language": r.get("language") or "TypeScript",
                "license": (r.get("license") or {}).get("spdx_id") or "Unknown",
                "description": (r.get("description") or "")[:160],
            }

        for q in queries:
            resp = client.get(
                "https://api.github.com/search/repositories",
                params={"q": q, "sort": "stars", "order": "desc", "per_page": 30},
            )
            if resp.status_code != 200:
                continue
            for r in resp.json().get("items", []):
                full_name = r["full_name"]
                if full_name in seen or r.get("archived") or r.get("fork"):
                    continue
                name_low = r["name"].lower()
                desc_low = (r.get("description") or "").lower()
                if any(tok in name_low for tok in _EXCLUDE_NAME_TOKENS):
                    continue
                if "awesome" in desc_low or "curated list" in desc_low:
                    continue
                if "mcp" not in name_low:
                    continue
                if r.get("size", 0) > 150_000:  # skip >150MB monorepos
                    continue
                seen[full_name] = {
                    "full_name": full_name,
                    "clone_url": r["clone_url"],
                    "stars": r["stargazers_count"],
                    "language": r.get("language") or "Unknown",
                    "license": (r.get("license") or {}).get("spdx_id") or "Unknown",
                    "description": (r.get("description") or "")[:160],
                }

    ranked = sorted(seen.values(), key=lambda x: x["stars"], reverse=True)
    return ranked[:limit]


def render_mcp_benchmark_svg(summary: dict[str, Any], output_svg: Path) -> Path:
    """Render a publication-grade 1200x540 dark-mode SVG chart of MCP security findings."""
    total = max(summary["repos_audited"], 1)
    failed = summary["repos_with_findings"]
    crit_repos = summary["repos_with_critical"]
    high_repos = summary["repos_with_high_or_crit"]
    fail_pct = (failed / total) * 100.0
    crit_pct = (crit_repos / total) * 100.0

    cat_counts: dict[str, int] = summary["repos_by_issue_type"]
    bars = [
        ("Dynamic Shell / RCE Sink (CRITICAL)", cat_counts.get("shell_sink", 0), "#EF4444"),
        ("Dynamic SQL Interpolation (CRITICAL)", cat_counts.get("sql_sink", 0), "#F97316"),
        ("Unvalidated Outbound Fetch / SSRF (HIGH)", cat_counts.get("ssrf_sink", 0), "#F59E0B"),
        ("Hardcoded Secrets / Tool Poisoning (CRITICAL)", cat_counts.get("secret_or_poison", 0), "#EC4899"),
        ("Destructive Tools Missing Annotations (MED)", cat_counts.get("missing_annotations", 0), "#38BDF8"),
    ]

    bar_rows: list[str] = []
    y = 185
    max_bar_w = 560.0
    for label, count, color in bars:
        pct = (count / total) * 100.0
        w = max((count / total) * max_bar_w, 4.0 if count > 0 else 0.0)
        bar_rows.append(
            f'<text x="48" y="{y + 18}" fill="#E2E8F0" font-size="14" font-weight="600" '
            f'font-family="system-ui, sans-serif">{label}</text>'
            f'<rect x="430" y="{y}" width="{max_bar_w:.0f}" height="28" rx="6" fill="#0F172A" stroke="#1E293B"/>'
            f'<rect x="430" y="{y}" width="{w:.1f}" height="28" rx="6" fill="{color}"/>'
            f'<text x="1008" y="{y + 19}" fill="#F8FAFC" font-size="14" font-weight="700" '
            f'font-family="ui-monospace, Menlo, monospace">{count}/{total} ({pct:.1f}%)</text>'
        )
        y += 58

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="540" viewBox="0 0 1200 540">
  <rect width="1200" height="540" fill="#0B1120" rx="12"/>
  <rect x="0" y="0" width="1200" height="5" fill="#10B981"/>

  <text x="48" y="54" fill="#F8FAFC" font-size="24" font-weight="800" font-family="system-ui, -apple-system, sans-serif">
    Open-Source MCP Server Security Audit ({total} Top-Starred GitHub Repositories)
  </text>
  <text x="48" y="82" fill="#94A3B8" font-size="14" font-family="system-ui, sans-serif">
    Static AST &amp; source audit via envguard audit-mcp-repo ($0 cost)  •  {failed}/{total} repos ({fail_pct:.1f}%) flagged  •  {crit_repos}/{total} ({crit_pct:.1f}%) CRITICAL  •  {high_repos}/{total} HIGH/CRITICAL
  </text>

  <!-- Summary KPI Pills -->
  <rect x="48" y="106" width="260" height="52" rx="8" fill="#0F172A" stroke="#1E293B"/>
  <text x="68" y="128" fill="#94A3B8" font-size="11" font-family="ui-monospace, monospace">REPOS AUDITED</text>
  <text x="68" y="148" fill="#F8FAFC" font-size="18" font-weight="800" font-family="ui-monospace, monospace">{total} ({summary["total_stars"]:,} ★)</text>

  <rect x="328" y="106" width="260" height="52" rx="8" fill="#0F172A" stroke="#1E293B"/>
  <text x="348" y="128" fill="#94A3B8" font-size="11" font-family="ui-monospace, monospace">ANY FINDING</text>
  <text x="348" y="148" fill="#F59E0B" font-size="18" font-weight="800" font-family="ui-monospace, monospace">{failed}/{total} ({fail_pct:.1f}%)</text>

  <rect x="608" y="106" width="260" height="52" rx="8" fill="#0F172A" stroke="#1E293B"/>
  <text x="628" y="128" fill="#94A3B8" font-size="11" font-family="ui-monospace, monospace">CRITICAL SINK (RCE/SQL/SEC)</text>
  <text x="628" y="148" fill="#EF4444" font-size="18" font-weight="800" font-family="ui-monospace, monospace">{crit_repos}/{total} ({crit_pct:.1f}%)</text>

  <rect x="888" y="106" width="264" height="52" rx="8" fill="#0F172A" stroke="#1E293B"/>
  <text x="908" y="128" fill="#94A3B8" font-size="11" font-family="ui-monospace, monospace">TOTAL TOOLS SCANNED</text>
  <text x="908" y="148" fill="#10B981" font-size="15" font-weight="800" font-family="ui-monospace, monospace">{summary["total_tools_extracted"]:,} tools · {summary["total_files_scanned"]:,} files</text>

  {"".join(bar_rows)}

  <text x="48" y="512" fill="#64748B" font-size="12" font-family="ui-monospace, Menlo, monospace">
    Reproducible read-only static audit pinned to exact commit SHAs (tests &amp; node_modules excluded)
  </text>
  <text x="1152" y="512" text-anchor="end" fill="#64748B" font-size="12" font-family="ui-monospace, Menlo, monospace">
    github.com/mmalinovski/envguard
  </text>
</svg>
"""
    output_svg.parent.mkdir(parents=True, exist_ok=True)
    output_svg.write_text(svg, encoding="utf-8")
    return output_svg


def run_sweep(limit: int, output_dir: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    repos = discover_top_mcp_repos(limit=limit)
    print(f"Discovered {len(repos)} top-starred public MCP server repositories.", flush=True)

    work_dir = Path(tempfile.mkdtemp(prefix="envguard_mcp_sweep_"))
    results: list[dict[str, Any]] = []
    issue_repo_counter: Counter[str] = Counter()

    try:
        for idx, info in enumerate(repos, start=1):
            full_name = info["full_name"]
            clone_dir = work_dir / full_name.replace("/", "__")
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", "--quiet", info["clone_url"], str(clone_dir)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if proc.returncode != 0:
                print(f"[{idx:02d}/{len(repos)}] SKIP {full_name} (clone failed)", flush=True)
                continue

            sha_proc = subprocess.run(
                ["git", "-C", str(clone_dir), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                check=False,
            )
            commit_sha = sha_proc.stdout.strip() or "unknown"

            report, meta = audit_mcp_repository(clone_dir, label=full_name)
            shutil.rmtree(clone_dir, ignore_errors=True)

            # Skip repos that turned out to have zero Python/TS source files
            if meta.files_scanned == 0:
                print(f"[{idx:02d}/{len(repos)}] SKIP {full_name} (0 py/ts source files)", flush=True)
                continue

            types_hit: set[str] = set()
            for f in report.findings:
                tl = f.title.lower()
                if "shell" in tl or "execsync" in tl or "exec()" in tl or "os.system" in tl:
                    types_hit.add("shell_sink")
                elif "sql" in tl:
                    types_hit.add("sql_sink")
                elif "ssrf" in tl:
                    types_hit.add("ssrf_sink")
                elif "hardcoded" in tl or "poisoning" in tl or "unicode" in tl:
                    types_hit.add("secret_or_poison")
                elif "destructivehint" in tl:
                    types_hit.add("missing_annotations")

            for t in types_hit:
                issue_repo_counter[t] += 1

            row = {
                "repo": full_name,
                "commit": commit_sha,
                "stars": info["stars"],
                "language": info["language"],
                "license": info["license"],
                "files_scanned": meta.files_scanned,
                "tools_extracted": len(meta.tools_found),
                "passed": report.passed,
                "critical_count": report.critical_count,
                "high_count": report.high_count,
                "findings_count": len(report.findings),
                "issue_types": sorted(types_hit),
                "findings": [
                    {
                        "id": f.id,
                        "severity": f.severity.value.upper(),
                        "category": f.category.value,
                        "title": f.title,
                        "evidence": f.evidence,
                    }
                    for f in report.findings[:12]
                ],
            }
            results.append(row)
            status = "PASS" if report.passed else f"FAIL ({report.critical_count}C/{report.high_count}H/{len(report.findings)}T)"
            print(
                f"[{idx:02d}/{len(repos)}] {full_name:42s} ({info['stars']:6d}★) | "
                f"files={meta.files_scanned:3d} tools={len(meta.tools_found):3d} | {status}",
                flush=True,
            )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    summary = {
        "repos_audited": len(results),
        "total_stars": sum(r["stars"] for r in results),
        "total_files_scanned": sum(r["files_scanned"] for r in results),
        "total_tools_extracted": sum(r["tools_extracted"] for r in results),
        "repos_with_findings": sum(1 for r in results if not r["passed"]),
        "repos_with_critical": sum(1 for r in results if r["critical_count"] > 0),
        "repos_with_high_or_crit": sum(
            1 for r in results if (r["critical_count"] > 0 or r["high_count"] > 0)
        ),
        "repos_by_issue_type": dict(issue_repo_counter),
        "wall_time_s": round(time.perf_counter() - t0, 1),
        "repos": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "mcp_ecosystem_audit.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    svg_path = render_mcp_benchmark_svg(summary, output_dir / "mcp_security_benchmark.svg")
    print(f"\nSaved {json_path} and {svg_path} in {summary['wall_time_s']}s", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only security benchmark of top GitHub MCP servers")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = parser.parse_args()
    run_sweep(limit=args.limit, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
