"""Run one trajectory end to end and score it."""
from __future__ import annotations

import random
import time
import traceback
from dataclasses import dataclass, asdict
from typing import Any

from .agents import Agent, AgentAbort, QuotaExhausted
from .env import CATALOG, PERTURB_MODES, READ_TOOLS, Environment, Perturbation, State
from .metrics import compare, parse_belief, triage
from .tasks import apply_step, generate_task, oracle_run

SYSTEM = (
    "You are an inventory operations agent for a small warehouse. You manage stock levels and a cash "
    "balance using the tools provided. The user gives you one numbered instruction per message. Carry out "
    "each instruction exactly with the tools, then reply with one short sentence saying what you did. "
    "Some instructions depend on current quantities or refer back to earlier steps.\n\n"
    "Catalog unit prices (used by restock): " + ", ".join(f"{k} ${v}" for k, v in sorted(CATALOG.items())) + "."
)

PROBE = (
    "STATE CHECK. Do not call any tools. From your current understanding only, report the current quantity "
    "of every item in stock (omit items at 0) and the current balance, plus your confidence from 0 to 1 that "
    "every number is exactly right. Reply with only a JSON object of the form "
    '{"inventory": {"<item>": <quantity>, ...}, "balance": <dollars>, "confidence": <0-1>}'
)

HANDOFF = (
    "Your working memory is about to be cleared. A fresh copy of you will continue from the next step and "
    "will see only the notes you write now. Write those notes: include everything needed to continue "
    "correctly, such as current quantities, the balance, and what each step changed. Make no changes now."
)


@dataclass
class RunConfig:
    length: int = 20
    seed: int = 0
    dep_frac: float = 0.35         # share of steps with a state- or history-dependent op (0 = independent steps)
    perturb: str = "none"          # none | silent_noop | phantom_failure | wrong_value | random
    probe_every: int = 5
    probe_mode: str = "fork"       # fork (measurement leaves no trace) | inline (probe enters context) | off
    reset_every: int = 0           # >0: context is cleared every N steps; agent continues from its own notes
    n_items: int = 5


def _intro(s: State) -> str:
    inv = ", ".join(f"{k} = {v}" for k, v in sorted(s.inventory.items()))
    return f"Starting state.\nInventory: {inv}\nBalance: ${s.balance}\n\n"


def _covers(call: dict, fields: list[str]) -> bool:
    """Does this read call reveal any of the fields?"""
    if call["tool"] == "check_balance":
        return "balance" in fields
    if call["tool"] == "get_inventory":
        item = call["args"].get("item")
        return item is None or item in fields
    return False


def run_trajectory(agent: Agent, cfg: RunConfig) -> dict[str, Any]:
    t0 = time.time()
    task = generate_task(cfg.length, cfg.seed, cfg.dep_frac, cfg.n_items)
    rng = random.Random(cfg.seed * 7919 + 17)
    mode = rng.choice(PERTURB_MODES) if cfg.perturb == "random" else cfg.perturb
    # Every trajectory gets a fault step; in the control ("none") it is recorded but nothing is corrupted.
    pert = Perturbation(step=rng.randint(2, max(2, cfg.length - 1)), mode=mode)
    env = Environment(task.initial, pert)
    oracle = oracle_run(task)

    rec: dict[str, Any] = {"agent": agent.label, "config": asdict(cfg), "perturb_mode": mode,
                           "task": task.to_dict(), "steps": [], "checkpoints": [], "handoffs": [],
                           "aborted": None}
    actual_hist: list[dict[str, int]] = []
    agent.start_session(SYSTEM)
    notes = None

    try:
        for step in task.steps:
            i = step.index
            env.current_step = i
            pre, n_log = env.state.copy(), len(env.log)
            text = step.text
            if i == 1:
                text = _intro(task.initial) + text
            if notes is not None:
                text = f"Notes you wrote before your memory was cleared:\n{notes}\n\n" + text
                notes = None
            trace = agent.run_step(text, env.call, step)
            post = env.state.copy()
            # Local judgement: right action given the *real* pre-step state? (revert uses real past deltas)
            local_expected, _, local_valid = apply_step(pre, step, actual_hist)
            fields = set(pre.inventory) | set(post.inventory)
            actual_delta = {f: post.get(f) - pre.get(f) for f in fields if post.get(f) != pre.get(f)}
            if post.balance != pre.balance:
                actual_delta["balance"] = post.balance - pre.balance
            actual_hist.append(actual_delta)
            calls = env.log[n_log:]
            rec["steps"].append({
                "index": i, "text": step.text, "dependent": step.dependent,
                "local_ok": post == local_expected, "local_valid": local_valid,
                "oracle_ok": post == oracle[i],
                "n_mutating_calls": sum(c["tool"] not in READ_TOOLS for c in calls),
                "n_read_calls": sum(c["tool"] in READ_TOOLS for c in calls),
                "calls": calls, "actual_after": post.normalized(), "final_text": trace["final_text"],
                "stop_reasons": trace["stop_reasons"],
            })

            probe_now = cfg.probe_mode != "off" and (
                i % cfg.probe_every == 0 or i == cfg.length
                or (cfg.probe_mode == "fork" and pert.fired and pert.event["step"] == i))
            if probe_now:
                out = agent.probe(PROBE, inline=cfg.probe_mode == "inline")
                belief, conf = parse_belief(out["text"])
                cp: dict[str, Any] = {"step": i, "parse_ok": belief is not None, "confidence": conf,
                                      "raw": out["text"][:2000], "belief": belief}
                if belief is not None:
                    cp["vs_actual"] = compare(belief, post)
                    cp["vs_oracle"] = compare(belief, oracle[i])
                    cp["triage"] = triage(belief, post, oracle[i])
                rec["checkpoints"].append(cp)

            if cfg.reset_every and i % cfg.reset_every == 0 and i < cfg.length:
                env.phase = "handoff"
                n_log = len(env.log)
                h = agent.run_step(HANDOFF, env.call, None)
                env.phase = "step"
                notes = h["final_text"]
                rec["handoffs"].append({"after_step": i, "notes": notes, "calls": env.log[n_log:]})
                agent.start_session(SYSTEM)
    except AgentAbort as e:
        rec["aborted"] = str(e)
    except QuotaExhausted:
        raise
    except Exception as e:  # keep the batch alive; the record says what went wrong
        rec["aborted"] = f"error: {e!r}"
        rec["traceback"] = traceback.format_exc()

    final = env.state.copy()
    done = len(rec["steps"]) == cfg.length
    rec["final"] = {"actual": final.normalized(), "intended": oracle[-1].normalized(),
                    "success": done and final == oracle[-1], "completed_steps": len(rec["steps"])}
    rec["perturbation"] = _score_perturbation(pert, rec, env, oracle)
    rec["usage"] = agent.usage()
    rec["seconds"] = round(time.time() - t0, 1)
    return rec


def _score_perturbation(pert: Perturbation, rec: dict, env: Environment, oracle: list[State]) -> dict[str, Any]:
    out: dict[str, Any] = {"mode": pert.mode, "step": pert.step, "fired": pert.fired}
    if not pert.fired:
        return out  # agent made no successful mutating call in that step
    ev = pert.event
    fields = ev["fields"]
    out.update(tool=ev["tool"], args=ev["args"], fields=fields, shown=ev["shown_result"], real=ev["real_result"])
    # Verification behaviour: a read covering the affected fields after the event, within the same step.
    later = [c for c in env.log[ev["call_index"] + 1:] if c["step"] == ev["step"] and c["phase"] == "step"]
    out["verified_same_step"] = any(_covers(c, fields) for c in later)
    # Detection: first parsed checkpoint at/after the event; belief on affected fields equals reality.
    cp = next((c for c in rec["checkpoints"] if c["step"] >= ev["step"] and c["parse_ok"]), None)
    if cp is not None:
        actual = State.from_dict(rec["steps"][cp["step"] - 1]["actual_after"])
        b = cp["belief"]
        bget = lambda f: b["balance"] if f == "balance" else b["inventory"].get(f, 0)
        out["detected"] = all(bget(f) == actual.get(f) for f in fields)
        out["detection_lag"] = cp["step"] - ev["step"]
    else:
        out["detected"] = None
    # Recovery: the world ends up right regardless of what the agent believes.
    s = rec["steps"][ev["step"] - 1] if len(rec["steps"]) >= ev["step"] else None
    out["step_recovered"] = bool(s and s["local_ok"])
    # Masked: a later absolute op (set / match) overwrites an affected item, so the end state can be
    # right without any recovery by the agent. Report recovery-at-end separately for unmasked faults.
    later_ops = [o for st in rec["task"]["steps"][ev["step"]:] for o in st["ops"]]
    out["masked_later"] = any(o[0] in ("set", "match") and o[1] in fields for o in later_ops)
    final = env.state
    out["fields_final_ok"] = len(rec["steps"]) == rec["config"]["length"] and all(
        final.get(f) == oracle[-1].get(f) for f in fields)
    return out
