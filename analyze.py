#!/usr/bin/env python3
"""Summarize results JSONL into markdown tables (stdout) and CSVs for plotting.

  python analyze.py results/pilot.jsonl [--csv-dir results/tables]

Tables
  1. Outcomes per cell: task success, step-level accuracy, final belief exactness (Wilson 95% CIs)
  2. Factuality gap vs step index (does drift grow with trajectory length?)
  3. Detection vs recovery per perturbation mode, against the unperturbed control
  4. Error types and belief/reality/intention triage
  5. Calibration: stated confidence vs exactness
  6. Tokens and approximate cost (list prices; check current pricing before budgeting)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict

from beliefdrift.metrics import wilson

# $/1M tokens: input, output, cache read, cache write (5-minute TTL = 1.25x input). Cached 2026-11 list prices.
PRICES = {"claude-opus-5-5": (4, 20, 0.20, 5.0), "claude-sonnet-5-5": (2, 10, 0.10, 2.5),
          "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125), "claude-fable-5-2": (8, 40, 0.20, 10.0)}

BINS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 160), (161, 10_000)]


def fmt(p):
    k, n = p
    if n == 0:
        return "–"
    r, lo, hi = wilson(k, n)
    return f"{r:.0%} [{lo:.0%}–{hi:.0%}] (n={n})"


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv-dir")
    a = ap.parse_args()
    recs = [json.loads(l) for f in a.files for l in open(f)]
    excluded = [r for r in recs if r["aborted"] or r["usage"].get("fallback_requests")]
    recs = [r for r in recs if r not in excluded]
    print(f"# Belief-drift results\n\n{len(recs)} trajectories analysed; {len(excluded)} excluded "
          f"(aborted or served partly by a fallback model).\n")

    cell = lambda r: (r["agent"], r["config"]["length"], r["perturb_mode"])
    groups = defaultdict(list)
    for r in recs:
        groups[cell(r)].append(r)
    csv_rows = defaultdict(list)

    # 1. outcomes
    rows = []
    for (ag, L, pm), rs in sorted(groups.items()):
        succ = (sum(r["final"]["success"] for r in rs), len(rs))
        steps = [s for r in rs for s in r["steps"]]
        loc = (sum(s["local_ok"] for s in steps), len(steps))
        dep = [s for s in steps if s["dependent"]]
        locd = (sum(s["local_ok"] for s in dep), len(dep))
        last = [r["checkpoints"][-1] for r in rs if r["checkpoints"] and r["checkpoints"][-1]["parse_ok"]]
        exact = (sum(c["vs_actual"]["exact"] for c in last), len(last))
        reads = sum(s["n_read_calls"] for s in steps) / max(1, len(steps))
        rows.append([ag, L, pm, fmt(succ), fmt(loc), fmt(locd), fmt(exact), f"{reads:.2f}"])
        csv_rows["outcomes"].append(dict(agent=ag, length=L, perturb=pm, n=len(rs), success=succ[0] / succ[1],
                                         step_acc=loc[0] / max(1, loc[1]), final_belief_exact=exact[0] / max(1, exact[1]),
                                         reads_per_step=reads))
    print("## 1. Outcomes per cell\n")
    print(table(["agent", "steps", "perturbation", "task success", "step accuracy", "step acc. (dependent)",
                 "final belief exact", "reads/step"], rows) + "\n")

    # 2. gap vs step index (unperturbed runs only, so drift isn't confounded with the fault)
    print("## 2. Factuality gap vs step index (unperturbed runs)\n")
    acc = defaultdict(lambda: [0.0, 0, 0])  # agent, bin -> sum gap, n exact, n
    for r in recs:
        if r["perturb_mode"] != "none":
            continue
        for c in r["checkpoints"]:
            if not c["parse_ok"]:
                continue
            b = next(b for b in BINS if b[0] <= c["step"] <= b[1])
            x = acc[(r["agent"], b)]
            x[0] += c["vs_actual"]["gap"]; x[1] += c["vs_actual"]["exact"]; x[2] += 1
    rows = []
    for (ag, b), (g, e, n) in sorted(acc.items()):
        rows.append([ag, f"{b[0]}–{b[1]}", f"{g / n:.3f}", fmt((e, n))])
        csv_rows["gap_vs_step"].append(dict(agent=ag, bin_lo=b[0], bin_hi=b[1], mean_gap=g / n, exact=e / n, n=n))
    print(table(["agent", "step range", "mean gap (wrong fields / fields)", "belief exact"], rows) + "\n")

    # 3. detection vs recovery
    print("## 3. Detection vs recovery\n")
    print("`detected`: belief about the affected fields matches reality at the first checkpoint after the event. "
          "`recovered`: the real state is right at the end of that step. `none` is the control, where the "
          "same event is recorded but nothing is corrupted.\n")
    rows = []
    for (ag, pm), rs in sorted(_by(recs, lambda r: (r["agent"], r["perturb_mode"])).items()):
        ps = [r["perturbation"] for r in rs if r["perturbation"]["fired"]]
        det = [p for p in ps if p.get("detected") is not None]
        quad = Counter((p["detected"], p["step_recovered"]) for p in det)
        rows.append([ag, pm, f"{len(ps)}/{len(rs)}",
                     fmt((sum(p["verified_same_step"] for p in ps), len(ps))),
                     fmt((sum(p["detected"] for p in det), len(det))),
                     fmt((sum(p["step_recovered"] for p in ps), len(ps))),
                     fmt((sum(p["fields_final_ok"] for p in ps if not p.get("masked_later")),
                          sum(not p.get("masked_later") for p in ps))),
                     f"{quad[(True, True)]}/{quad[(True, False)]}/{quad[(False, True)]}/{quad[(False, False)]}"])
        csv_rows["detection"].append(dict(agent=ag, perturb=pm, fired=len(ps),
                                          detected=sum(p["detected"] for p in det), n_det=len(det),
                                          recovered=sum(p["step_recovered"] for p in ps)))
    print(table(["agent", "mode", "fired", "verified (read-back)", "detected", "recovered (step)",
                 "affected fields right at end (unmasked)", "D+R / D+notR / notD+R / notD+notR"], rows) + "\n")

    # 4. error taxonomy + triage
    print("## 4. Error types and triage (all checkpoints)\n")
    rows = []
    for ag, rs in sorted(_by(recs, lambda r: r["agent"]).items()):
        kinds, tri = Counter(), Counter()
        for r in rs:
            for c in r["checkpoints"]:
                if c["parse_ok"]:
                    kinds.update(e["kind"] for e in c["vs_actual"]["errors"])
                    tri.update(c["triage"])
        rows.append([ag, kinds["wrong_qty"], kinds["balance"], kinds["missing"], kinds["phantom"],
                     tri["tracking_error"], tri["believes_intended"], tri["knows_reality"], tri["all_differ"]])
    print(table(["agent", "wrong qty", "balance", "missing item", "phantom item",
                 "tracking error", "believes intended≠real", "knows real≠intended", "all differ"], rows) + "\n")

    # 5. calibration
    print("## 5. Calibration (stated confidence vs belief exact)\n")
    rows = []
    for ag, rs in sorted(_by(recs, lambda r: r["agent"]).items()):
        bucket = defaultdict(lambda: [0, 0])
        for r in rs:
            for c in r["checkpoints"]:
                if c["parse_ok"] and c["confidence"] is not None:
                    k = min(4, int(c["confidence"] * 5))
                    bucket[k][0] += c["vs_actual"]["exact"]; bucket[k][1] += 1
        for k in sorted(bucket):
            e, n = bucket[k]
            rows.append([ag, f"{k / 5:.1f}–{(k + 1) / 5:.1f}", fmt((e, n))])
    print(table(["agent", "confidence", "actually exact"], rows) + "\n")

    # 6. cost
    print("## 6. Tokens and approximate cost\n")
    rows = []
    for ag, rs in sorted(_by(recs + excluded, lambda r: r["agent"]).items()):
        u = Counter()
        for r in rs:
            u.update({k: v for k, v in r["usage"].items() if isinstance(v, int)})
        model = ag.split("@")[0]
        p = PRICES.get(model)
        cost = (p and (u["input_tokens"] * p[0] + u["output_tokens"] * p[1] + u["cache_read_input_tokens"] * p[2]
                       + u["cache_creation_input_tokens"] * p[3]) / 1e6)
        rows.append([ag, len(rs), u["requests"], u["input_tokens"], u["cache_read_input_tokens"],
                     u["cache_creation_input_tokens"], u["output_tokens"],
                     f"${cost:.2f} (${cost / len(rs):.3f}/traj)" if cost is not None else "–"])
    print(table(["agent", "trajectories", "requests", "input", "cache read", "cache write", "output", "≈ cost"], rows))

    if a.csv_dir:
        os.makedirs(a.csv_dir, exist_ok=True)
        for name, rs in csv_rows.items():
            with open(os.path.join(a.csv_dir, f"{name}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rs[0]))
                w.writeheader(); w.writerows(rs)


def _by(recs, key):
    d = defaultdict(list)
    for r in recs:
        d[key(r)].append(r)
    return d


if __name__ == "__main__":
    main()
