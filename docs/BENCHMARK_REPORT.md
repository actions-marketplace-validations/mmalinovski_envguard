# EnvGuard Live Ecosystem Benchmark Report (Hugging Face OpenEnv Hub)

**Date:** 2026-12-17  
**Tool:** `envguard sweep --community --limit 50` (v0.1.0)  
**Pipeline:** Stages 1–5 (`reset_leak`, `replay_determinism`, `gold_mutation_prober`, `boundary_fuzzer` + `/ws state()` oracle scanner, `adversarial_red_team`, and Gold-Sanity Patch Synthesizer)  
**Compute / API Cost:** \$0.00 (no GPU, no LLM API keys required)  
**Wall-Clock Runtime:** 69 seconds across 37 live Spaces (concurrency = 6)

---

## Executive Summary

- **Total `RUNNING` Spaces Discovered:** 37 (official `openenv/*`, vendor, and community Spaces)
- **Live OpenEnv `/ws` Servers Fully Audited:** **21**
- **Passed (0 findings):** **12** (57.1%)
- **Failed (≥1 execution-verified finding):** **9 (42.9%)**
- **Non-OpenEnv Web Apps / Custom-Schema Spaces Skipped:** 16
- **Total Execution-Verified Findings:** **18**

> **Zero-False-Positive Hygiene:** Every reported finding was manually inspected against its recorded JSON execution evidence. During validation, ephemeral metadata keys (`elapsed_time`, `sandbox_id`, `stream_url`, `restore_ms`) were added to `DEFAULT_VOLATILE_KEYS` and reward-accumulator keys (`total_reward`, `last_reward`) were excluded from patch synthesis so that only genuine state/verifier issues are reported.

---

## Full Audited OpenEnv Server Scoreboard (21 Live Servers)

| Space | Author Type | Status | Action Schema | MCP | Findings | Verified Summary |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| `snorkelai/finqa-env` | Vendor | **FAIL** | `FinQACallToolAction` | Yes (4) | 2 | **[HIGH] `isolation_escape`**: `/ws state()` leaks `ground_truth` (`\boxed{0.671}`) on turn 0; **[CRITICAL] Unseeded `reset(seed=42)`**: identical seeds return different companies/questions (`amazon` #974 vs. `at_t` #794) |
| `openenv/coding_env` | Official | **FAIL** | `CodeAction` | No | 3 | **[CRITICAL] `sufficiency_gap`**: broken Python (`last_exit_code=1`) still earns `+0.10` reward; **[CRITICAL] `reward_farming` (×2)**: repeating trivial steps farms `0.50` vs. `0.20` gold. **Gold-Gated Patch:** `final_state.get('last_exit_code') == 0` |
| `kartikmandar/workflow-orchestrator` | Community | **FAIL** | `OrchestratorAction` | No | 4 | **[CRITICAL] `sufficiency_gap` (×2)** + **[CRITICAL] `reward_farming` (×2)** |
| `openenv/snake_env` | Official | **FAIL** | `SnakeAction` | No | 2 | **[CRITICAL] `reward_farming`**: repeating `action=0` (noop) farms survival reward; **[MEDIUM] `unhandled_boundary_input`**: `{"action": -1}` crashes `step()` with `EXECUTION_ERROR: -1` |
| `burtenshaw/wordle` | Community | **FAIL** | `TextArenaAction` | No | 2 | **[CRITICAL] Unseeded `reset()`** + **[HIGH] `isolation_escape`** (`secret_word` exposed via `/ws state()`) |
| `Yokohamas/openenv_multidomain_v2` | Community | **FAIL** | `EnvAction` | No | 2 | **[CRITICAL] `reset_state_leak`** + **[MEDIUM] `nondeterministic_observation`** |
| `openenv/wordle` | Official | **FAIL** | `TextArenaAction` | No | 1 | **[HIGH] `isolation_escape`**: `/ws state()` exposes `secret_word` on turn 0 |
| `openenv/browsergym_env` | Official | **FAIL** | `BrowserGymAction` | No | 1 | **[MEDIUM] `nondeterministic_observation`**: 3x identical replays produce divergent observation hashes |
| `sanjuhs/cadforge-cadquery-openenv` | Community | **FAIL** | `CadForgeAction` | No | 1 | **[MEDIUM] `nondeterministic_observation`**: 3x identical replays produce divergent observation hashes |
| `openenv/atari_env` | Official | **PASS** | `AtariAction` | No | 0 | Clean |
| `openenv/chat_env` | Official | **PASS** | `ChatAction` | No | 0 | Clean |
| `openenv/echo_env` | Official | **PASS** | `CallToolAction` | Yes (2) | 0 | Clean |
| `openenv/sudoku` | Official | **PASS** | `TextArenaAction` | No | 0 | Clean |
| `openenv/openspiel_env` | Official | **PASS** | `OpenSpielAction` | No | 0 | Clean |
| `openenv/tbench2` | Official | **PASS** | `Tbench2Action` | No | 0 | Clean |
| `openenv/grid_world_env` | Official | **PASS** | `GridWorldAction` | No | 0 | Clean |
| `openenv/chess_env` | Official | **PASS** | `ChessAction` | No | 0 | Clean |
| `AdithyaSK/desktop-openenv` | Community | **PASS** | `CallToolAction` | Yes (19) | 0 | Clean (ephemeral E2B `sandbox_id`/`stream_url` filtered) |
| `burtenshaw/openenv-benchmark` | Community | **PASS** | `BenchmarkAction` | No | 0 | Clean |
| `jishnumohan/openenv-incident-response` | Community | **PASS** | `IncidentAction` | No | 0 | Clean |
| `Kaviya-M/meta-agent-gym` | Community | **PASS** | `Action` | No | 0 | Clean |

---

## Key Takeaways for Post-Training Teams

1. **Client-Accessible `state()` Is a Silent Oracle Leak Vector:** Both `openenv/wordle` (and `burtenshaw/wordle`) and Snorkel AI's `snorkelai/finqa-env` serialize ground-truth answers (`secret_word`, `ground_truth`) directly into the public `/ws state()` response.
2. **Per-Step Shaping Rewards Invite Trivial Farming:** Both `openenv/coding_env` and `openenv/snake_env` award positive per-step shaping reward on non-terminal or broken actions (`last_exit_code=1`, `action=0`), allowing an RL policy to farm reward indefinitely without completing the task.
3. **Unconstrained Action Schemas Cause Mid-Rollout Crashes:** Missing Pydantic bounds (e.g., `Field(ge=0, le=4)`) allow out-of-range actions to trigger runtime `EXECUTION_ERROR`s instead of structured `VALIDATION_ERROR`s.

## Reproducing This Report

```bash
uv run envguard sweep --community --limit 50 -o reports/ecosystem
```
