#!/usr/bin/env python3
"""Run the experiment matrix and append one JSON line per trajectory.

Examples
  # offline smoke test, no API calls
  python run.py --agent mock --lengths 10 20 --n 5 --perturb none silent_noop --out results/mock.jsonl

  # pilot on Gemini (key read from GEMINI_API_KEY or .env): 2 trajectories per cell
  python run.py --agent gemini --lengths 10 40 --n 2 \
      --perturb none random --out results/pilot.jsonl

Re-running with the same --out skips cells/seeds already present, so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from beliefdrift.agents import ClaudeAgent, MockAgent, QuotaExhausted
from beliefdrift.gemini_agent import GeminiAgent, load_dotenv
from beliefdrift.runner import RunConfig, run_trajectory


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["gemini", "claude", "mock"], default="gemini")
    ap.add_argument("--models", nargs="+", help="default: gemini-3.8-flash gemini-2.5-flash-lite (gemini), claude-opus-5-5 claude-haiku-5-5 (claude)")
    ap.add_argument("--effort", default="high", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[10, 40])
    ap.add_argument("--perturb", nargs="+", default=["none", "random"],
                    help="any of: none silent_noop phantom_failure wrong_value random")
    ap.add_argument("--n", type=int, default=25, help="trajectories per cell")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--dep-frac", type=float, default=0.35)
    ap.add_argument("--probe-every", type=int, default=5)
    ap.add_argument("--probe-mode", default="fork", choices=["fork", "inline", "off"])
    ap.add_argument("--reset-every", type=int, default=0)
    ap.add_argument("--n-items", type=int, default=5)
    ap.add_argument("--no-fallbacks", action="store_true",
                    help="disable server-side refusal fallbacks (on by default; served model is recorded either way)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    load_dotenv()  # GEMINI_API_KEY / ANTHROPIC_API_KEY from .env (existing env vars win)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add(_key(r["agent"], r["config"]))

    defaults = {"gemini": ["gemini-3.8-flash", "gemini-2.5-flash-lite"],
                "claude": ["claude-opus-5-5", "claude-haiku-5-5"], "mock": ["mock"]}
    models = a.models or defaults[a.agent]
    if a.agent == "mock":
        models = ["mock"]
    jobs = []
    for model, L, pm, k in itertools.product(models, a.lengths, a.perturb, range(a.n)):
        # Same seed across models/perturbation -> identical task per (length, k): paired comparisons.
        cfg = RunConfig(length=L, seed=a.seed0 + 100 * L + k, dep_frac=a.dep_frac, perturb=pm,
                        probe_every=a.probe_every, probe_mode=a.probe_mode, reset_every=a.reset_every,
                        n_items=a.n_items)
        label = {"mock": "mock", "gemini": model}.get(a.agent, f"{model}@{a.effort}")
        if _key(label, cfg.__dict__) not in done:
            jobs.append((model, cfg))
    print(f"{len(jobs)} trajectories to run ({len(done)} already in {a.out})", file=sys.stderr)

    def make_agent(model: str, seed: int):
        if a.agent == "mock":
            return MockAgent(seed=seed)
        if a.agent == "gemini":
            return GeminiAgent(model=model)
        return ClaudeAgent(model=model, effort=a.effort, fallbacks=not a.no_fallbacks)

    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=a.workers) as pool, open(a.out, "a") as f:
        futs = {pool.submit(lambda m, c: run_trajectory(make_agent(m, c.seed), c), m, c): (m, c) for m, c in jobs}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                r = fut.result()
            except QuotaExhausted as e:
                print(f"STOPPING: {e}. Finished trajectories are saved; rerun the same command to resume.",
                      file=sys.stderr)
                for f2 in futs:
                    f2.cancel()
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit(2)
            with lock:
                f.write(json.dumps(r) + "\n")
                f.flush()
            fin = r["final"]
            print(f"[{n}/{len(jobs)}] {r['agent']} L={r['config']['length']} {r['perturb_mode']:<15} "
                  f"seed={r['config']['seed']} success={fin['success']} "
                  f"{'ABORT ' + r['aborted'] if r['aborted'] else ''}", file=sys.stderr)


def _key(label: str, cfg: dict) -> str:
    return json.dumps([label, cfg], sort_keys=True)


if __name__ == "__main__":
    main()
