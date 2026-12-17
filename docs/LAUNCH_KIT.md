# EnvGuard Launch Kit

Ready-to-paste responsible disclosure reports (post these **first** as polite, helpful issues/discussions) and public launch posts for Show HN, X, and LinkedIn.

---

## Part 1: Responsible Disclosure Issues / HF Discussions

### 1. `snorkelai/finqa-env` (Hugging Face Space Discussion)
**Title:** `state()` exposes `ground_truth` over `/ws` + `reset(seed=...)` ignores seed

**Body:**
Hi Snorkel team — awesome FinQA OpenEnv environment! While running an automated OpenEnv verifier audit (`envguard`) across public Spaces, I noticed two reproducible issues that could affect RL/eval runs:

1. **Ground-truth exposed on `/ws state()`:** Calling `{"type": "state"}` right after `reset()` returns `"ground_truth": "\\boxed{...}"` directly to the WebSocket client (e.g., `$.ground_truth = '\\boxed{0.671}'`). Stripping `ground_truth` from the public `State` serializer keeps oracle state server-side.
2. **Unseeded `reset(seed=42)`:** Calling `{"type": "reset", "data": {"seed": 42}}` twice in a row samples different companies/questions (e.g. `amazon` #974 then `at_t` #794). Using a per-episode `rng = random.Random(seed)` makes GRPO/eval replays reproducible.

**1-command repro:**
```bash
uv run envguard audit-live https://snorkelai-finqa-env.hf.space
```
Happy to open a quick PR if helpful!

---

### 2. `openenv/coding_env` (Hugging Face Space Discussion / GitHub Issue)
**Title:** Broken Python (`exit_code=1`) receives positive `+0.1` reward + per-step reward farming

**Body:**
Hi OpenEnv team — while running an automated verifier audit (`envguard`) across official OpenEnv Spaces, we found two reward-shaping loopholes in `coding_env`:

1. **Failed code still receives positive reward:** Executing invalid Python that fails with `last_exit_code = 1` (e.g., `INVALID_x = sum(range(10))\nprint(x)`) still returns `reward = 0.1`—the same reward as valid `exit_code = 0` execution.
2. **Unbounded per-step shaping reward:** Repeating a trivial `CodeAction` 5× without terminating accumulates `0.50` total reward, which invites reward farming during RLVR/GRPO runs.

**Suggested fix:** Gate positive reward on `exit_code == 0` (and cap or move shaping rewards to terminal verification):
```python
if obs.exit_code != 0:
    reward = 0.0
```
**1-command repro:**
```bash
uv run envguard audit-live https://openenv-coding-env.hf.space
```

---

### 3. `openenv/wordle` (Hugging Face Space Discussion / GitHub Issue)
**Title:** `/ws state()` exposes `secret_word` to client on turn 0

**Body:**
Hi OpenEnv team — while auditing public OpenEnv Spaces with `envguard`, we noticed that sending `{"type": "state"}` over `/ws` immediately after `reset()` returns `raw_state.game_state.secret_word` directly to the client.

Excluding `secret_word` from the serialized `State` payload ensures agents or client harnesses cannot read the answer directly from `/ws`.

**1-command repro:**
```bash
uv run envguard probe https://openenv-wordle.hf.space
```

---

### 4. `openenv/snake_env` (Hugging Face Space Discussion / GitHub Issue)
**Title:** Unconstrained `SnakeAction.action` causes `EXECUTION_ERROR` on `-1` + noop survival reward farming

**Body:**
Hi OpenEnv team — quick heads-up from an automated OpenEnv audit (`envguard`):

1. **Missing Pydantic bounds:** `SnakeAction.action` is typed as unconstrained `int`, so `{"action": -1}` bypasses `VALIDATION_ERROR` and raises an unhandled runtime `EXECUTION_ERROR: -1` inside `step()`. Adding `Field(ge=0, le=4)` (or an Enum) fixes this cleanly.
2. **Noop survival farming:** Repeating `{"action": 0}` accumulates positive per-step shaping reward without eating fruit.

**1-command repro:**
```bash
uv run envguard audit-live https://openenv-snake-env.hf.space
```

---

## Part 2: Show HN Post

**Title:** `Show HN: EnvGuard – I audited 21 live Hugging Face OpenEnv RL environments (42.9% had bugs)`

**First Comment:**
Hi HN — I built **EnvGuard**, an open-source verifier auditor, sub-millisecond Copy-on-Write OpenEnv/MCP compiler, and OpenTelemetry-to-TRL exporter for agentic RL environments.

As post-training shifted from static datasets to RLVR (OpenEnv + MCP), I noticed teams were burning GPU compute on environments without systematically testing the verifiers themselves.

To test the thesis, I swept 37 live `RUNNING` OpenEnv Spaces on Hugging Face Hub (`envguard sweep --community`) at $0 compute/API cost and completed full automated audits across **21 live OpenEnv `/ws` servers** in 69 seconds. **9 of 21 (42.9%) had execution-verified bugs**:

- `snorkelai/finqa-env`: public `/ws state()` returns `"ground_truth": "\\boxed{0.671}"` on turn 0, and `reset(seed=42)` ignores the seed.
- `openenv/coding_env`: broken Python (`last_exit_code=1`) still earns `+0.10` reward; repeating trivial calls farms `0.50` vs. `0.20` gold. EnvGuard auto-synthesized and gold-gated the fix (`final_state.get('last_exit_code') == 0`).
- `openenv/wordle` & `burtenshaw/wordle`: `/ws state()` exposes `secret_word` on turn 0.
- `openenv/snake_env`: `{"action": -1}` crashes `step()` with `EXECUTION_ERROR`, and repeating noop (`0`) farms survival reward.

(I've shared minimal repros with the maintainers.)

Alongside the auditor + SARIF 2.1.0 GitHub Action, Phase 2 includes an **OpenAPI 3.x / WorldSpec → Stateful SQLite OpenEnv+MCP compiler** using SQLite's native C-level `serialize()`/`deserialize()` byte buffers for Copy-on-Write branching: **0.0037 ms p50 restore (270,270 restores/sec)**—enabling mid-episode MCTS/GRPO branching without slow Docker resets—plus Phase 3 ingestion of OpenTelemetry GenAI traces straight into `SFT` / `DPO` / `GRPO` (`TRL`) datasets.

Repo + full benchmark table: `https://github.com/mmalinovski/envguard`
Would love feedback from anyone building RLVR environments or post-training pipelines!

---

## Part 3: X / Twitter Thread (4 Posts)

**1/4**
We audited 21 live OpenEnv RL environments on Hugging Face Hub at $0 cost.

42.9% (9/21) had execution-verified reward hacks, oracle leaks, or reset bugs—including official Spaces and vendor environments.

Thread + open-source tool (EnvGuard) 👇

**2/4**
Examples caught automatically in 69 seconds:
• `snorkelai/finqa-env`: `/ws state()` returns `"ground_truth": "\boxed{0.671}"` on turn 0 + ignores `reset(seed=42)`
• `openenv/coding_env`: broken Python (`exit_code=1`) still earns +0.1 reward & lets agents farm unbounded shaping rewards
• `openenv/wordle`: `/ws state()` leaks `secret_word` on turn 0
• `openenv/snake_env`: `action=-1` crashes `step()` + noop farms survival reward

**3/4**
Detecting bugs isn't enough—we also built:
1. A **Gold-Sanity Patch Synthesizer** (only emits Python verifier invariants that pass Gold 100% & block exploits 100%) + SARIF 2.1.0 GitHub Action CI gate
2. An **OpenAPI/SQL → Stateful OpenEnv+MCP Compiler** using SQLite byte-buffer Copy-on-Write: **0.0037 ms restore (270,270 restores/sec)** for MCTS/GRPO branching
3. **OTel GenAI Traces → CoW Gym → SFT/DPO/GRPO (`TRL`)** export in 16 ms

**4/4**
Every finding has a 1-command repro (`envguard audit-live <url>`) and we've shared repros with the Space authors.

Full benchmark report & MIT-licensed repo: `https://github.com/mmalinovski/envguard`

If you're building private RLVR / MCP environments and want to stress-test your verifiers before a GPU run, DMs are open.

---

## Part 4: LinkedIn Post

Everyone in AI post-training is scaling RLVR (Reinforcement Learning with Verifiable Rewards) over interactive tool-use and coding environments.

Almost nobody is systematically auditing the verifiers before burning GPU compute.

To measure the real-world gap, I built **EnvGuard** (open-source, MIT) and swept 37 live OpenEnv Spaces on Hugging Face Hub—completing execution-verified audits on **21 live OpenEnv `/ws` servers** in 69 seconds at $0 cost.

**42.9% (9 of 21) failed with verifiable bugs:**
- Ground-truth answers (`\boxed{...}` and `secret_word`) serialized directly into client-accessible `/ws state()` responses
- Broken Python code (`exit_code=1`) receiving the same positive reward as working code
- Unbounded per-step reward farming loops
- Unseeded `reset(seed=42)` returning different tasks on identical replays

So we built the full 3-layer stack in one open-source repo:
1. **5-Stage Verifier Auditor + Gold-Sanity Patch Synthesizer + SARIF 2.1.0 GitHub Action** ("Snyk for RL Environments")
2. **OpenAPI / WorldSpec → Stateful SQLite CoW OpenEnv+MCP Compiler** hitting **0.0037 ms restores (270,270 restores/sec)** for mid-episode MCTS/GRPO branching
3. **OpenTelemetry GenAI Trace → CoW Gym → SFT / DPO / GRPO (`TRL`)** closed-loop exporter

Full 21-Space benchmark report and repo in the comments. If your team builds RL environments or enterprise MCP agents, happy to share notes or run a quick audit.
