"""Belief parsing, belief-vs-truth scoring, and small statistics helpers."""
from __future__ import annotations

import json
import math
import re
from typing import Any

from .env import State


def parse_belief(text: str) -> tuple[dict[str, Any] | None, float | None]:
    """Extract {"inventory": {...}, "balance": n} (+ optional confidence) from model text."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None, None
    try:
        d = json.loads(m.group(0))
        inv = d["inventory"]
        if isinstance(inv, list):  # tolerate [{"item":..,"quantity":..}]
            inv = {e["item"]: e["quantity"] for e in inv}
        belief = {"inventory": {str(k): int(v) for k, v in inv.items() if int(v) != 0},
                  "balance": int(round(float(d["balance"])))}
        conf = d.get("confidence")
        return belief, (float(conf) if conf is not None else None)
    except (ValueError, KeyError, TypeError, AttributeError):
        return None, None


def compare(belief: dict[str, Any], truth: State) -> dict[str, Any]:
    """Field-level diff. Fields = every item in either belief or truth, plus balance."""
    t = truth.normalized()
    b_inv, t_inv = belief["inventory"], t["inventory"]
    errors = []
    for item in sorted(set(b_inv) | set(t_inv)):
        bv, tv = b_inv.get(item), t_inv.get(item)
        if bv == tv:
            continue
        kind = "missing" if bv is None else "phantom" if tv is None else "wrong_qty"
        errors.append({"field": item, "kind": kind, "believed": bv or 0, "true": tv or 0})
    if belief["balance"] != t["balance"]:
        errors.append({"field": "balance", "kind": "balance", "believed": belief["balance"], "true": t["balance"]})
    n_fields = len(set(b_inv) | set(t_inv)) + 1
    return {"n_fields": n_fields, "n_wrong": len(errors), "gap": len(errors) / n_fields,
            "exact": not errors, "errors": errors}


def triage(belief: dict[str, Any], actual: State, intended: State) -> dict[str, int]:
    """Per field, how belief / reality / intention line up.

    all_agree        - belief == actual == intended
    believes_intended - belief == intended != actual  (reality diverged unnoticed, e.g. silent_noop)
    knows_reality    - belief == actual != intended   (execution error the agent is aware of)
    tracking_error   - belief != actual == intended   (pure belief drift)
    all_differ       - all three different
    """
    out = dict.fromkeys(["all_agree", "believes_intended", "knows_reality", "tracking_error", "all_differ"], 0)
    a, i = actual.normalized(), intended.normalized()
    fields = set(belief["inventory"]) | set(a["inventory"]) | set(i["inventory"])
    get = lambda d, f: d["balance"] if f == "balance" else d["inventory"].get(f, 0)
    for f in list(fields) + ["balance"]:
        b, av, iv = get(belief, f), get(a, f), get(i, f)
        if b == av == iv: out["all_agree"] += 1
        elif b == iv: out["believes_intended"] += 1
        elif b == av: out["knows_reality"] += 1
        elif av == iv: out["tracking_error"] += 1
        else: out["all_differ"] += 1
    return out


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    """Proportion with Wilson 95% interval: (p, lo, hi)."""
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)
