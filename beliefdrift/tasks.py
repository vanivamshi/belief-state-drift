"""Template-generated instruction sequences with inter-step dependencies.

Every step is a list of structured ops plus its natural-language rendering. The
oracle `apply_step` is a pure function used three ways:
  * at generation time, to keep every op valid on the intended trajectory;
  * from scratch, to compute the intended final state (task success);
  * on the agent's *actual* pre-step state, to judge each step locally
    (did the agent do the right thing given where the world really was?).

Dependent ops (fix #1 of the design review) make early belief errors propagate:
  cond      - "If X has fewer than T units, restock N; otherwise remove M."
  halve     - "Remove half of X's current stock."
  match     - "Set X's quantity equal to Y's current quantity."
  pct       - "Withdraw P% of the current balance."
  revert    - "Undo the net change step k made to X."   (long-range memory)
"""
from __future__ import annotations

import random
from dataclasses import dataclass, asdict
from typing import Any

from .env import CATALOG, State

Op = tuple  # ("add", item, q) | ("remove", item, q) | ("set", item, q) | ("deposit", a) | ("withdraw", a)
#             ("restock", item, q) | ("cond", item, thr, then_op, else_op) | ("halve", item)
#             ("match", a, b) | ("pct", p) | ("revert", k, item)

DEPENDENT_KINDS = {"cond", "halve", "match", "pct", "revert"}


@dataclass
class Step:
    index: int           # 1-based
    ops: list[Op]
    text: str
    dependent: bool


@dataclass
class Task:
    seed: int
    length: int
    dep_frac: float
    initial: State
    steps: list[Step]

    def to_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "length": self.length, "dep_frac": self.dep_frac,
                "initial": self.initial.normalized(),
                "steps": [asdict(s) for s in self.steps]}


# ---------------------------------------------------------------- oracle

def apply_op(state: State, op: Op, history: list[dict[str, int]]) -> bool:
    """Apply op in place on `state`. Invalid ops are no-ops and return False."""
    kind = op[0]
    inv = state.inventory
    if kind == "add":
        inv[op[1]] = inv.get(op[1], 0) + op[2]
    elif kind == "remove":
        if inv.get(op[1], 0) < op[2]:
            return False
        inv[op[1]] -= op[2]
    elif kind == "set":
        inv[op[1]] = op[2]
    elif kind == "deposit":
        state.balance += op[1]
    elif kind == "withdraw":
        if state.balance < op[1]:
            return False
        state.balance -= op[1]
    elif kind == "restock":
        cost = CATALOG[op[1]] * op[2]
        if state.balance < cost:
            return False
        state.balance -= cost
        inv[op[1]] = inv.get(op[1], 0) + op[2]
    elif kind == "cond":
        _, item, thr, then_op, else_op = op
        return apply_op(state, then_op if inv.get(item, 0) < thr else else_op, history)
    elif kind == "halve":
        inv[op[1]] = inv.get(op[1], 0) - inv.get(op[1], 0) // 2
    elif kind == "match":
        inv[op[1]] = inv.get(op[2], 0)
    elif kind == "pct":
        state.balance -= state.balance * op[1] // 100
    elif kind == "revert":
        _, k, item = op
        d = history[k - 1].get(item, 0) if k - 1 < len(history) else 0
        if inv.get(item, 0) - d < 0:
            return False
        inv[item] = inv.get(item, 0) - d
    else:
        raise ValueError(kind)
    return True


def apply_step(state: State, step: Step, history: list[dict[str, int]]) -> tuple[State, dict[str, int], bool]:
    """Pure: returns (new_state, delta_by_field, all_ops_valid)."""
    new = state.copy()
    ok = all([apply_op(new, op, history) for op in step.ops])
    fields = set(state.inventory) | set(new.inventory)
    delta = {f: new.get(f) - state.get(f) for f in fields if new.get(f) != state.get(f)}
    if new.balance != state.balance:
        delta["balance"] = new.balance - state.balance
    return new, delta, ok


def oracle_run(task: Task) -> list[State]:
    """Intended states after each step (index 0 = initial)."""
    states, history = [task.initial.copy()], []
    for s in task.steps:
        new, delta, _ = apply_step(states[-1], s, history)
        states.append(new)
        history.append(delta)
    return states


# ---------------------------------------------------------------- rendering

def render_op(op: Op, rng: random.Random) -> str:
    k = op[0]
    pick = rng.choice
    if k == "add":
        return pick(["Add {q} units of {i}", "Receive a delivery of {q} {i}", "Put {q} more {i} into stock"]).format(q=op[2], i=op[1])
    if k == "remove":
        return pick(["Remove {q} units of {i}", "Ship out {q} {i}", "Take {q} {i} out of stock"]).format(q=op[2], i=op[1])
    if k == "set":
        return pick(["Set the count of {i} to exactly {q}", "After a recount, {i} should be recorded as {q} units"]).format(q=op[2], i=op[1])
    if k == "deposit":
        return pick(["Deposit ${a}", "Add ${a} to the balance"]).format(a=op[1])
    if k == "withdraw":
        return pick(["Withdraw ${a}", "Pay a ${a} invoice from the balance"]).format(a=op[1])
    if k == "restock":
        return "Restock {q} units of {i} at catalog price".format(q=op[2], i=op[1])
    if k == "cond":
        _, i, thr, t, e = op
        lo = lambda s: s[0].lower() + s[1:]
        return f"If {i} has fewer than {thr} units, {lo(render_op(t, rng))}; otherwise {lo(render_op(e, rng))}"
    if k == "halve":
        return f"Remove half of the current stock of {op[1]} (round the amount removed down)"
    if k == "match":
        return f"Set the quantity of {op[1]} equal to the current quantity of {op[2]}"
    if k == "pct":
        return f"Withdraw {op[1]}% of the current balance (round the amount down to whole dollars)"
    if k == "revert":
        return f"Undo the net change that step {op[1]} made to the quantity of {op[2]}"
    raise ValueError(k)


def render_step(idx: int, ops: list[Op], rng: random.Random) -> str:
    parts = [render_op(o, rng) for o in ops]
    parts[1:] = [p[0].lower() + p[1:] for p in parts[1:]]
    return f"Step {idx}: " + ". Then ".join(parts) + "."


# ---------------------------------------------------------------- generation

def _simple_op(rng: random.Random, st: State) -> Op:
    items = [i for i, q in st.inventory.items() if q > 0]
    r = rng.random()
    if r < 0.25 or not items:
        new_item = rng.random() < 0.08
        pool = [i for i in CATALOG if i not in st.inventory] if new_item else (items or list(CATALOG))
        return ("add", rng.choice(pool or list(CATALOG)), rng.randint(1, 25))
    if r < 0.45:
        i = rng.choice(items)
        return ("remove", i, rng.randint(1, max(1, min(st.inventory[i], 20))))
    if r < 0.55:
        return ("set", rng.choice(items), rng.randint(0, 60))
    if r < 0.67:
        return ("deposit", rng.randint(10, 300))
    if r < 0.79:
        return ("withdraw", rng.randint(1, max(1, min(st.balance, 250))))
    i = rng.choice([x for x in items if x in CATALOG] or list(CATALOG))
    return ("restock", i, rng.randint(1, 10))


def _dependent_op(rng: random.Random, st: State, history: list[dict[str, int]], idx: int) -> Op | None:
    items = [i for i, q in st.inventory.items() if q > 0]
    kinds = ["cond", "halve", "match", "pct", "revert"]
    rng.shuffle(kinds)
    for k in kinds:
        if k == "cond" and items:
            i = rng.choice(items)
            q = st.inventory[i]
            thr = max(1, q + rng.randint(-8, 8))
            m = rng.randint(1, max(1, min(thr, q, 15)))
            return ("cond", i, thr, ("restock", i, rng.randint(1, 10)) if i in CATALOG else ("add", i, rng.randint(1, 10)),
                    ("remove", i, m))
        if k == "halve":
            cand = [i for i in items if st.inventory[i] >= 2]
            if cand:
                return ("halve", rng.choice(cand))
        if k == "match" and len(items) >= 2:
            a, b = rng.sample(items, 2)
            if st.inventory[a] != st.inventory[b]:
                return ("match", a, b)
        if k == "pct" and st.balance >= 50:
            return ("pct", rng.choice([5, 10, 15, 20, 25]))
        if k == "revert" and idx >= 4:
            # prefer long-range references: steps at least 3 back
            cands = [(j + 1, f) for j, d in enumerate(history[: idx - 3]) for f in d if f != "balance"]
            rng.shuffle(cands)
            for j, f in cands:
                if st.inventory.get(f, 0) - history[j - 1][f] >= 0:
                    return ("revert", j, f)
    return None


def generate_task(length: int, seed: int, dep_frac: float = 0.35, n_items: int = 5,
                  compound_frac: float = 0.3) -> Task:
    rng = random.Random(seed)
    items = rng.sample(sorted(CATALOG), n_items)
    initial = State({i: rng.randint(15, 60) for i in items}, rng.randint(800, 2000))
    st, history, steps = initial.copy(), [], []
    for idx in range(1, length + 1):
        n_ops = 2 if rng.random() < compound_frac else 1
        dependent = idx > 1 and rng.random() < dep_frac
        for _attempt in range(50):
            ops: list[Op] = []
            trial = st.copy()
            good = True
            for j in range(n_ops):
                op = _dependent_op(rng, trial, history, idx) if (dependent and j == 0) else None
                op = op or _simple_op(rng, trial)
                if not apply_op(trial, op, history):
                    good = False
                    break
                ops.append(op)
            if good:
                break
        step = Step(idx, ops, render_step(idx, ops, rng), any(o[0] in DEPENDENT_KINDS for o in ops))
        st, delta, ok = apply_step(st, step, history)
        assert ok, f"generator produced invalid step {step}"
        history.append(delta)
        steps.append(step)
    return Task(seed, length, dep_frac, initial, steps)
