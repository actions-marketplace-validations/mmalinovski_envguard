# Open-Source MCP Server Security Benchmark (40 Top-Starred GitHub Repos)

**50.0% (20 of 40)** of the most-starred Python and TypeScript MCP server repositories on GitHub (**523,823 combined stars**, **7,122 production source files**, **1,888 extracted MCP tool definitions**) triggered at least one static security or safety-annotation finding when audited with `envguard audit-mcp-repo` at **\$0.00 cost** (131 seconds total).

![Open-Source MCP Server Security Audit (40 Top-Starred GitHub Repositories)](../experiments/mcp_ecosystem_audit/results/mcp_security_benchmark.svg)

---

## Executive Summary

| Metric | Value |
| :--- | ---: |
| **Repositories Audited** | **40** (top-starred public Python & TypeScript MCP servers) |
| **Combined GitHub Stars** | **523,823 ★** |
| **Production Source Files Scanned** | **7,122** *(tests, CI/release scripts, examples, migrations, and `.d.ts` excluded)* |
| **MCP Tool Definitions Extracted** | **1,888** |
| **Repos Passing Cleanly (0 findings)** | **20 / 40 (50.0%)** *(incl. `modelcontextprotocol/servers`, `microsoft/playwright-mcp`, `apify/apify-mcp-server`, `makenotion/notion-mcp-server`, `exa-labs/exa-mcp-server`, `googleanalytics/google-analytics-mcp`)* |
| **Repos Flagged (Any Finding)** | **20 / 40 (50.0%)** |
| **Repos with HIGH / CRITICAL Signals** | **15 / 40 (37.5%)** *(7 CRITICAL, 8 HIGH)* |
| **Total Runtime / API Cost** | **131.0 seconds / \$0.00** |

### Findings Breakdown by Risk Class

| Risk Class | Severity | Repos Flagged | Share of 40 |
| :--- | :--- | ---: | ---: |
| **Destructive MCP tools missing `destructiveHint` annotations** | `MEDIUM` | **9** | **22.5%** |
| **Unvalidated outbound URL fetch (potential SSRF sink)** | `HIGH` | **9** | **22.5%** |
| **Dynamic `child_process` shell `exec`/`execSync` sink** | `CRITICAL` | **5** | **12.5%** |
| **Dynamic SQL string / template interpolation** | `CRITICAL` | **2** | **5.0%** |
| **Hardcoded credential literal / tool-description directive** | `CRITICAL` | **2** | **5.0%** |

---

## Notable Verified Findings (Exact Commits & Line Numbers)

### 1. Destructive Production Tools Missing MCP `destructiveHint` Annotations (Deterministic, 0% FP)
Under the MCP specification, mutating/destructive tools should declare `ToolAnnotations` (`destructiveHint: true`, `readOnlyHint: false`) so MCP hosts (Claude Desktop, Cursor, enterprise gateways) enforce human-in-the-loop approval prompts. Across the top 40 repos, **9 major projects (22.5%)** expose live deletion or arbitrary code-execution tools without `destructiveHint`:

| Repository | Stars | Commit | Examples of Unannotated Destructive Tools (`file:line`) |
| :--- | ---: | :--- | :--- |
| `awslabs/mcp` | 10,058 ★ | `ac981a9` | **29 tools** incl. `delete_resource` (`ccapi-mcp-server/.../server.py:435`), `mcp_delete_app` (`ecs-mcp-server/.../express.py:244`), `delete_cache_cluster` (`elasticache-mcp-server/.../delete.py:26`), `rabbitmq_broker_purge_queue` (`amazon-mq-mcp-server/.../module.py:309`) |
| `mrexodia/ida-pro-mcp` | 13,837 ★ | `127f4da` | `py_eval` (`api_python.py:116`), `py_exec_file` (`api_python.py:225`), `dbg_delete_bp` (`api_debug.py:581`), `delete_stack` (`api_stack.py:111`) |
| `homeassistant-ai/ha-mcp` | 8,531 ★ | `9b2c2a5` | `ha_eval_template` (`src/ha_mcp/tools/tools_utility.py:418`) |
| `executeautomation/mcp-playwright` | 5,686 ★ | `2349c28` | `playwright_delete` (`src/tools.ts:342`) |
| `cloudflare/mcp-server-cloudflare` | 4,552 ★ | `a21972e` | `container_exec` (`apps/sandbox-container/server/container-tools.ts:60`), `container_file_delete` (`container-tools.ts:72`) |
| `mixelpixx/KiCAD-MCP-Server` | 4,058 ★ | `e3370b6` | **12 tools** incl. `delete_component` (`src/tools/component.ts:200`), `delete_trace` (`src/tools/routing.ts:187`), `delete_graphic` (`src/tools/board.ts:410`), `remove_library_table_entry` (`src/tools/library.ts:241`) |
| `neka-nat/freecad-mcp` | 3,836 ★ | `987dfb4` | `delete_object` (`src/freecad_mcp/server.py:515`), `delete_spatial_comment` (`server.py:1048`) |

### 2. Static Sink & Credential Triage Signals (`CRITICAL` / `HIGH`)
Static SAST checks also flagged shell, SQL, SSRF, and credential patterns requiring security review or CI allowlisting:

| Repository | Stars | Commit | Static Signal (`file:line`) |
| :--- | ---: | :--- | :--- |
| `ChromeDevTools/chrome-devtools-mcp` | 64,066 ★ | `3e49c2a` | Dynamic shell template in `src/BrowserManager.ts:204` (`execSync`); Google API key pattern in `src/tools/performance.ts:375` (requires public/private key triage). |
| `GLips/Figma-Context-MCP` | 16,471 ★ | `7591d31` | Outbound `fetch(url)` without private-IP/SSRF guard in `src/utils/fetch-json.ts:65`. |
| `mobile-next/mobile-mcp` | 11,519 ★ | `c080f10` | Outbound `fetch(url)` without private-IP/SSRF guard in `src/server.ts:261` and `src/webdriver-agent.ts:33`. |
| `getsentry/MobileBuildMCP` | 6,682 ★ | `2998ac7` | Dynamic `execSync(\`ps -o command= -p ${parentPid}\`)` shell invocation in `src/utils/environment.ts:31` (prefer `execFileSync` with argv array). |
| `samuelgursky/davinci-resolve-mcp` | 4,928 ★ | `77f981d` | Dynamic SQL template interpolation in `resolve-advanced/server/reverse-clip-db.mjs:106` and `src/utils/analysis_store.py:1175` (`f'SELECT COUNT(*) AS n FROM {table}'`). |
| `54yyyu/zotero-mcp` | 6,528 ★ | `896282d` | Dynamic SQL string construction in `src/zotero_mcp/chroma_client.py` (includes internal fragment constants & `{marks}` placeholder lists—flag for parameterization review). |

### 3. Clean Reference Implementations (`PASS — 0 Findings`)
Half of the audited top-40 ecosystem (**20 / 40**) passed every check cleanly, demonstrating strong hygiene across leading official servers:
- `modelcontextprotocol/servers` (93,084 ★), `microsoft/playwright-mcp` (41,334 ★), `ahujasid/mcp-for-blender` (40,664 ★), `apify/apify-mcp-server` (22,021 ★), `CursorTouch/Windows-MCP` (13,146 ★), `tadata-org/fastapi_mcp` (12,036 ★), `BeehiveInnovations/pal-mcp-server` (11,930 ★), `lastmile-ai/mcp-agent` (8,611 ★), `sooperset/mcp-atlassian` (6,239 ★), `excalidraw/excalidraw-mcp` (5,778 ★), `exa-labs/exa-mcp-server` (5,359 ★), `makenotion/notion-mcp-server` (4,757 ★), `googleanalytics/google-analytics-mcp` (4,031 ★), and 7 others.

---

## Methodology & Static-Analysis Caveats

- **100% Read-Only Static Analysis:** No live servers were probed or exploited. Every repository was shallow-cloned (`git clone --depth 1`) and analyzed locally via Python AST + TypeScript/JS pattern analysis (`src/envguard/auditors/mcp_repo_scanner.py`).
- **Noise Filtering:** Test suites, CI/release scripts (`.github/`, `scripts/`), examples, benchmarks, migrations, and TypeScript declaration files (`*.d.ts`) were excluded. Read-only tool prefixes (`get_*`, `list_*`, `describe_*`, `read_*`, `fetch_*`, `search_*`) were excluded from destructive-annotation checks.
- **Triage Guidance:** Missing `destructiveHint` annotations on deletion/eval tools are deterministic spec gaps. Shell, SQL, SSRF, and API-key matches are static SAST signals (for example, an `execSync` using an internal PID or a public Google client key may be benign after review)—in CI, teams inspect SARIF 2.1.0 alerts in GitHub Code Scanning and suppress verified safe call sites while blocking new regressions.

---

## Reproduce in One Command

```bash
git clone https://github.com/mmalinovski/envguard.git
cd envguard
uv sync --extra dev

# Audit your own MCP server repository locally (SARIF 2.1.0 for GitHub Code Scanning):
uv run envguard audit-mcp-repo /path/to/your-mcp-server --sarif mcp-results.sarif

# Re-run the full 40-repository GitHub ecosystem sweep:
uv run python experiments/mcp_ecosystem_audit/sweep_mcp_repos.py --limit 40
```

- **Raw Commit-Pinned JSON Dataset:** [`experiments/mcp_ecosystem_audit/results/mcp_ecosystem_audit.json`](../experiments/mcp_ecosystem_audit/results/mcp_ecosystem_audit.json)
- **Live Zero-Install MCP & OpenEnv Web Scanner:** https://huggingface.co/spaces/Malinovski/envguard-auditor
