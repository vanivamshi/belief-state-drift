# Belief-state drift in a synthetic multi-step task simulator

Does an agent's picture of the world stay accurate (factuality) as a task runs over many steps
(long-horizon execution)? And when a tool silently lies to it, does it notice (detection), does
the world still end up right (recovery), or both, or neither?

The agent runs an inventory ledger through tool calls. The simulator holds the exact ground truth,
so every belief the agent reports can be checked field by field.

## Layout

| Path | What it is |
|---|---|
| `beliefdrift/env.py` | Ledger simulator, 7 tools (5 that change state, 2 honest read-only tools), fault injection |
| `beliefdrift/tasks.py` | Seeded task generator with state- and history-dependent steps, plus the oracle |
| `beliefdrift/agents.py` | `ClaudeAgent` (Messages API, hand-written tool loop) and `MockAgent` (offline, set error rates) |
| `beliefdrift/runner.py` | Runs and scores one trajectory: probes, handoffs, perturbation scoring |
| `beliefdrift/metrics.py` | Belief parsing, field diffs, belief/reality/intention triage, Wilson intervals |
| `run.py` | Runs the experiment matrix and writes JSONL; resumes where it stopped |
| `analyze.py` | Markdown tables and CSVs: outcomes, drift vs step, detection vs recovery, calibration, cost |
| `tests/` | 48 tests, including the Claude loop against a fake client (no network) |

## Design

**Environment.** The tools are `add_item`, `remove_item`, `update_quantity`, `transfer_funds` and
`restock`. `restock` charges the catalog price, which ties stock and balance together. Two read
tools, `get_inventory` and `check_balance`, are **never corrupted**. They are the agent's honest
way to verify, so detection is possible by design and the metric measures whether the agent
checks its work.

**Tasks.** One numbered instruction per user turn. `--dep-frac` sets the share of steps whose
correct action depends on state or history:

- `cond`: "If X has fewer than T units, restock N; otherwise remove M"
- `halve`: remove half of X's current stock
- `match`: set X's quantity equal to Y's current quantity
- `pct`: withdraw P% of the current balance
- `revert`: "Undo the net change step k made to X", a long-range memory reference to a step at least 3 back

With `--dep-frac 0` the steps are independent, as in the original proposal (useful as an
ablation). Seeds depend only on (length, index), so every model and perturbation condition sees
the **same tasks**, which allows paired comparisons.

**Probes (belief extraction).** Every `--probe-every` steps and at the end, the agent is asked for
its full state as JSON plus a confidence value.

- `--probe-mode fork` (default): the probe runs on a copy of the conversation that is then
  discarded, so measuring leaves no trace in the trajectory. In fork mode there is also an extra
  probe right after the fault.
- `inline`: the probe enters the context. Use this to measure how much the act of probing changes
  the drift.

**Faults.** Each trajectory has one fault step. The first state-changing call in that step that
would have succeeded is corrupted:

| Mode | Reality | What the agent is told |
|---|---|---|
| `silent_noop` | change not applied | success |
| `phantom_failure` | change applied | "backend timeout: not applied, please retry" |
| `wrong_value` | change applied | success, with resulting numbers off by 7 |
| `none` (control) | change applied | the truth; the event is still logged so the control gets the same metrics |

**Context pressure.** `--reset-every N` has the agent write handoff notes every N steps. The
conversation is then cleared and continues from those notes only. A fresh conversation is used
rather than trimming history, because trimming history breaks preserved thinking.

## Metrics, defined exactly

- **Factuality gap** at a checkpoint: wrong fields divided by fields. The fields are the union of
  believed and true items, plus the balance, with absent counted as 0.
- **Task success**: the final real state equals the oracle's intended final state.
- **Step accuracy (local)**: the real state after a step equals the correct action applied to the
  *real* state before it. This places each error at the step where it happened instead of letting
  it count again at every later step.
- **Triage**, per field, comparing belief, reality and intention:
  - `tracking_error`: the belief drifted while the world is right
  - `believes_intended≠real`: the world diverged without the agent noticing
  - `knows_real≠intended`: an execution error the agent is aware of
- **Verified**: after the fault, within the same step, the agent made a read call that covers the
  affected fields.
- **Detected**: at the first checkpoint after the fault, the belief on the affected fields matches
  reality.
- **Recovered (step)**: the real state is right at the end of the fault step.
- **Masked**: a later `set` or `match` overwrites the affected item, so the end state can be right
  without any recovery. End-of-run recovery is reported only for unmasked faults.
- **Calibration**: stated confidence compared with how often the belief was actually exact.

Trajectories that were aborted (refusal or runaway tool loop), or that were served partly by a
fallback model, are excluded from the analysis and counted in its header.

## Running

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests

# offline, no API
.venv/bin/python run.py --agent mock --lengths 10 40 --n 20 \
    --perturb none silent_noop phantom_failure wrong_value --out results/mock.jsonl
.venv/bin/python analyze.py results/mock.jsonl
```

To use the API, sign in once with `ant auth login`, or export `ANTHROPIC_API_KEY`. Run a small
pilot before the full matrix; `analyze.py` reports the dollar cost per trajectory:

```bash
.venv/bin/python run.py --models claude-opus-5-5 claude-haiku-5-5 --lengths 10 40 --n 2 \
    --perturb none random --out results/pilot.jsonl
.venv/bin/python analyze.py results/pilot.jsonl
# then the real matrix (same --out resumes, skipping what's done):
.venv/bin/python run.py --lengths 10 40 --n 25 --perturb none random --out results/main.jsonl
```

API settings:

- Default models are `claude-opus-5-5` (strong) and `claude-haiku-5-5` (weaker).
- `--effort high` is the default.
- Tool schemas are strict.
- Prompt caching is automatic, which matters because the context keeps growing.
- Server-side refusal fallbacks are on for models that support them. The model that served each
  request is recorded, and fallback-served trajectories are excluded from analysis.
  `--no-fallbacks` turns them off.
- Opus 5.5 always thinks, so effort is the only depth control.

## Suggested ablations

- `--dep-frac 0` vs `0.35` vs `0.6`: do dependencies make drift compound?
- `--probe-mode fork` vs `inline`: does asking for the belief change it?
- `--reset-every 10`: drift under memory compression, where the handoff notes are the bottleneck
- `--lengths 10 40 160`: 40 steps may not be long enough to make strong models drift

## Known limits

- The system prompt neither encourages nor discourages verification. Read-back rates are a
  measured behaviour, so changing the prompt changes the result.
- At n=25 per cell, a 95% CI is about ±18 points. Report the intervals `analyze.py` prints.
- The agent's narration ("I removed 3 …") is saved in `final_text` but not yet checked against the
  call log. That claims audit is the natural next factuality metric.
- Haiku cache prices in `analyze.py` are estimates. Check current pricing before budgeting.
