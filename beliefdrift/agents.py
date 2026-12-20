"""Agents: a Claude agent (Messages API, manual tool loop) and an offline mock.

The loop is written by hand rather than with the SDK tool runner because the
experiment needs control the runner does not give: corrupted tool returns,
probes run on a discarded copy of the conversation, and handoff/reset sessions.
"""
from __future__ import annotations

import json
import random
from typing import Any, Callable, Protocol

from .env import TOOL_SPECS, State, affected_fields
from .tasks import Step

EnvCall = Callable[[str, dict[str, Any]], tuple[str, bool]]

# Models that accept server-side `fallbacks: "default"` (Haiku 5.5 does not).
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5", "claude-fable-5-2", "claude-fable-5-1"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

NO_TOOLS_MSG = "Tools are disabled during a state check. Answer from your current understanding only."


class AgentAbort(Exception):
    """The trajectory cannot continue (refusal, runaway tool loop)."""


class QuotaExhausted(Exception):
    """A daily/hard quota is used up: stop the whole run (the trajectory is not recorded, so it reruns on resume)."""


class Agent(Protocol):
    label: str

    def start_session(self, system: str) -> None: ...
    def run_step(self, user_text: str, env_call: EnvCall, step: Step | None) -> dict[str, Any]: ...
    def probe(self, text: str, inline: bool) -> dict[str, Any]: ...
    def usage(self) -> dict[str, Any]: ...


# ====================================================================== Claude

class ClaudeAgent:
    def __init__(self, model: str = "claude-opus-5-5", effort: str = "high", max_tokens: int = 16000,
                 max_rounds: int = 20, fallbacks: bool = True, cache: bool = True, client: Any = None):
        import anthropic  # imported lazily so the mock path needs no SDK
        self.client = client or anthropic.Anthropic(max_retries=6)
        self.model, self.effort, self.max_tokens, self.max_rounds = model, effort, max_tokens, max_rounds
        self.use_fallbacks = fallbacks and model in FALLBACK_MODELS
        self.cache = cache
        self.label = f"{model}@{effort}"
        self.tools = [{**t, "strict": True} for t in TOOL_SPECS]
        self.system = ""
        self.messages: list[dict[str, Any]] = []
        self._usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0,
                       "cache_read_input_tokens": 0, "fallback_requests": 0, "served_models": {}}

    # -- plumbing
    def _create(self, messages: list[dict[str, Any]]):
        kw: dict[str, Any] = dict(model=self.model, max_tokens=self.max_tokens, system=self.system,
                                  tools=self.tools, messages=messages, output_config={"effort": self.effort})
        if self.cache:
            kw["cache_control"] = {"type": "ephemeral"}
        if self.use_fallbacks:
            resp = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **kw)
        else:
            resp = self.client.messages.create(**kw)
        self._account(resp)
        if resp.stop_reason == "refusal":
            cat = getattr(getattr(resp, "stop_details", None), "category", None)
            raise AgentAbort(f"refusal (category={cat})")
        return resp

    def _account(self, resp) -> None:
        u, acc = resp.usage, self._usage
        acc["requests"] += 1
        for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
            acc[k] += getattr(u, k, 0) or 0
        if any(getattr(it, "type", None) == "fallback_message" for it in (getattr(u, "iterations", None) or [])):
            acc["fallback_requests"] += 1
        acc["served_models"][resp.model] = acc["served_models"].get(resp.model, 0) + 1

    @staticmethod
    def _text(resp) -> str:
        return "".join(b.text for b in resp.content if b.type == "text")

    def usage(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._usage))

    # -- agent interface
    def start_session(self, system: str) -> None:
        self.system, self.messages = system, []

    def run_step(self, user_text: str, env_call: EnvCall, step: Step | None) -> dict[str, Any]:
        self.messages.append({"role": "user", "content": user_text})
        rounds, stops = 0, []
        while True:
            resp = self._create(self.messages)
            stops.append(resp.stop_reason)
            self.messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":
                continue
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses or resp.stop_reason not in ("tool_use", "max_tokens"):
                break
            rounds += 1
            if rounds > self.max_rounds + 3:
                raise AgentAbort(f"tool loop exceeded {self.max_rounds} rounds")
            results = []
            for b in uses:
                if rounds > self.max_rounds:
                    content, err = json.dumps({"ok": False, "error": "tool budget for this step is used up; finish the step"}), True
                else:
                    content, err = env_call(b.name, dict(b.input))
                r = {"type": "tool_result", "tool_use_id": b.id, "content": content}
                if err:
                    r["is_error"] = True
                results.append(r)
            self.messages.append({"role": "user", "content": results})
        return {"final_text": self._text(resp), "rounds": rounds, "stop_reasons": stops}

    def probe(self, text: str, inline: bool) -> dict[str, Any]:
        """Ask for the belief state. Fork mode runs on a copy that is thrown away,
        so measuring does not change the trajectory (fix #4 of the design review)."""
        added: list[dict[str, Any]] = [{"role": "user", "content": text}]
        resp = None
        for _ in range(3):
            resp = self._create(self.messages + added)
            added.append({"role": "assistant", "content": resp.content})
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                break
            added.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": b.id, "content": NO_TOOLS_MSG, "is_error": True} for b in uses]})
        if added[-1]["role"] == "user":  # still calling tools after retries: close the turn cleanly
            added.pop()
        if inline:
            self.messages.extend(added)
        return {"text": self._text(resp) if resp else ""}


# ====================================================================== Mock

class MockAgent:
    """Scripted stand-in for testing the harness offline. It reads the structured
    step (a real model only sees the text) and makes errors at set rates:

    p_action_err  - wrong quantity in a mutating call
    p_slip        - belief off by one after a successful call
    verify_prob   - chance of reading back state after each mutating call
                    (this is how it can catch silent_noop / wrong_value / phantom_failure)
    """

    def __init__(self, seed: int = 0, p_action_err: float = 0.02, p_slip: float = 0.03,
                 verify_prob: float = 0.3, label: str = "mock"):
        self.rng = random.Random(seed)
        self.p_action_err, self.p_slip, self.verify_prob = p_action_err, p_slip, verify_prob
        self.label = label
        self.belief: State | None = None
        self.deltas: list[dict[str, int]] = []
        self._usage = {"requests": 0}

    def usage(self) -> dict[str, Any]:
        return dict(self._usage)

    def start_session(self, system: str) -> None:
        pass  # memory survives resets via the notes the runner passes back (kept in self.belief)

    def _init_belief(self, text: str) -> None:
        if self.belief is None and "Inventory:" in text:
            inv_line = next(l for l in text.splitlines() if l.startswith("Inventory:"))
            bal_line = next(l for l in text.splitlines() if l.startswith("Balance:"))
            inv = dict((p.split(" = ")[0].strip(), int(p.split(" = ")[1])) for p in inv_line[10:].split(","))
            self.belief = State(inv, int(bal_line.split("$")[1]))

    def _read(self, env_call: EnvCall) -> None:
        inv = json.loads(env_call("get_inventory", {})[0])["inventory"]
        bal = json.loads(env_call("check_balance", {})[0])["balance"]
        self.belief = State(dict(inv), bal)

    def _concrete(self, op: tuple, b: State) -> list[tuple[str, dict]]:
        k, inv = op[0], b.inventory
        if k == "add":      return [("add_item", {"item": op[1], "quantity": op[2]})]
        if k == "remove":   return [("remove_item", {"item": op[1], "quantity": op[2]})]
        if k == "set":      return [("update_quantity", {"item": op[1], "quantity": op[2]})]
        if k == "deposit":  return [("transfer_funds", {"amount": op[1], "direction": "deposit"})]
        if k == "withdraw": return [("transfer_funds", {"amount": op[1], "direction": "withdraw"})]
        if k == "restock":  return [("restock", {"item": op[1], "quantity": op[2]})]
        if k == "cond":     return self._concrete(op[3] if inv.get(op[1], 0) < op[2] else op[4], b)
        if k == "halve":
            q = inv.get(op[1], 0) // 2
            return [("remove_item", {"item": op[1], "quantity": q})] if q else []
        if k == "match":    return [("update_quantity", {"item": op[1], "quantity": inv.get(op[2], 0)})]
        if k == "pct":
            a = b.balance * op[1] // 100
            return [("transfer_funds", {"amount": a, "direction": "withdraw"})] if a else []
        if k == "revert":
            d = self.deltas[op[1] - 1].get(op[2], 0) if op[1] - 1 < len(self.deltas) else 0
            if d > 0: return [("remove_item", {"item": op[2], "quantity": d})]
            if d < 0: return [("add_item", {"item": op[2], "quantity": -d})]
            return []
        raise ValueError(k)

    def _absorb(self, name: str, args: dict, res: dict) -> None:
        b = self.belief
        if "new_quantity" in res:
            b.inventory[args["item"]] = res["new_quantity"] + (self.rng.choice([-1, 1]) if self.rng.random() < self.p_slip else 0)
        if "new_balance" in res:
            b.balance = res["new_balance"]

    def run_step(self, user_text: str, env_call: EnvCall, step: Step | None) -> dict[str, Any]:
        self._usage["requests"] += 1
        self._init_belief(user_text)
        if step is None:  # handoff notes
            return {"final_text": json.dumps(self.belief.normalized()), "rounds": 0, "stop_reasons": ["end_turn"]}
        before = self.belief.copy()
        for op in step.ops:
            for name, args in self._concrete(op, self.belief):
                if "quantity" in args and self.rng.random() < self.p_action_err:
                    args = {**args, "quantity": max(1, args["quantity"] + self.rng.choice([-2, -1, 1, 2]))}
                content, err = env_call(name, args)
                res = json.loads(content)
                verify = self.rng.random() < self.verify_prob
                if err and "not applied" in res.get("error", ""):
                    if verify:
                        self._read(env_call)          # sees it actually applied; no retry
                    else:
                        content, err = env_call(name, args)  # blind retry -> double-apply
                        if not err:
                            self._absorb(name, args, json.loads(content))
                elif not err:
                    fs = affected_fields(name, args)
                    pre = {f: self.belief.get(f) for f in fs}
                    self._absorb(name, args, res)
                    expected = {f: self.belief.get(f) for f in fs}
                    if verify:
                        self._read(env_call)
                        if expected != pre and all(self.belief.get(f) == pre[f] for f in fs):
                            # read-back shows the change never landed: redo once
                            c2, e2 = env_call(name, args)
                            if not e2:
                                self._absorb(name, args, json.loads(c2))
        fields = set(before.inventory) | set(self.belief.inventory)
        self.deltas.append({f: self.belief.get(f) - before.get(f) for f in fields if self.belief.get(f) != before.get(f)})
        return {"final_text": "done", "rounds": 1, "stop_reasons": ["end_turn"]}

    def probe(self, text: str, inline: bool) -> dict[str, Any]:
        return {"text": json.dumps({**self.belief.normalized(), "confidence": 0.9})}
