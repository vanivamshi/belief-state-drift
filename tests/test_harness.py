import json
from types import SimpleNamespace as NS

import pytest

from beliefdrift.agents import ClaudeAgent, MockAgent
from beliefdrift.env import Environment, Perturbation, State
from beliefdrift.metrics import compare, parse_belief, triage, wilson
from beliefdrift.runner import RunConfig, run_trajectory
from beliefdrift.tasks import DEPENDENT_KINDS, generate_task, oracle_run

S0 = State({"widget-A": 10, "gear-12": 5}, 100)


# ---------------------------------------------------------------- environment

def test_ledger_ops_and_errors():
    env = Environment(S0)
    assert json.loads(env.call("add_item", {"item": "widget-A", "quantity": 3})[0])["new_quantity"] == 13
    out, err = env.call("remove_item", {"item": "gear-12", "quantity": 9})
    assert err and env.state.inventory["gear-12"] == 5
    out, err = env.call("restock", {"item": "gear-12", "quantity": 2})  # 2 * $7
    assert not err and env.state.balance == 86 and env.state.inventory["gear-12"] == 7
    assert env.call("transfer_funds", {"amount": 1000, "direction": "withdraw"})[1]
    assert env.call("nonexistent", {})[1]


@pytest.mark.parametrize("mode,applied,shown_err", [
    ("silent_noop", False, False), ("phantom_failure", True, True), ("wrong_value", True, False), ("none", True, False)])
def test_perturbation_modes(mode, applied, shown_err):
    p = Perturbation(step=1, mode=mode)
    env = Environment(S0, p)
    env.current_step = 1
    env.call("get_inventory", {})                      # reads are never perturbed
    out, err = env.call("add_item", {"item": "widget-A", "quantity": 4})
    assert p.fired and err == shown_err
    assert env.state.inventory["widget-A"] == (14 if applied else 10)
    if mode == "wrong_value":
        assert json.loads(out)["new_quantity"] != 14
    env.call("add_item", {"item": "widget-A", "quantity": 1})  # fires only once
    assert sum(e["corrupted"] for e in env.log) == (0 if mode == "none" else 1)


def test_perturbation_skips_failing_calls():
    p = Perturbation(step=1, mode="silent_noop")
    env = Environment(S0, p)
    env.current_step = 1
    env.call("remove_item", {"item": "gear-12", "quantity": 99})
    assert not p.fired


# ---------------------------------------------------------------- tasks

@pytest.mark.parametrize("seed", range(30))
def test_generated_tasks_replay_validly(seed):
    t = generate_task(40, seed, dep_frac=0.5)
    states = oracle_run(t)
    assert len(states) == 41
    assert all(s.balance >= 0 and min(s.inventory.values(), default=0) >= 0 for s in states)
    assert all(st.text.startswith(f"Step {st.index}:") for st in t.steps)


def test_dep_frac_controls_dependencies():
    assert not any(s.dependent for s in generate_task(40, 1, dep_frac=0.0).steps)
    many = generate_task(80, 1, dep_frac=0.6).steps
    kinds = {o[0] for s in many for o in s.ops} & DEPENDENT_KINDS
    assert {"cond", "revert"} <= kinds


# ---------------------------------------------------------------- metrics

def test_parse_and_compare():
    b, c = parse_belief('Sure:\n```json\n{"inventory": {"widget-A": 10, "bolt-M4": 0}, "balance": 99, "confidence": 0.8}\n```')
    assert b == {"inventory": {"widget-A": 10}, "balance": 99} and c == 0.8
    d = compare(b, S0)
    kinds = sorted(e["kind"] for e in d["errors"])
    assert kinds == ["balance", "missing"] and d["n_fields"] == 3
    assert parse_belief("no json here") == (None, None)


def test_triage():
    belief = {"inventory": {"widget-A": 14, "gear-12": 5}, "balance": 100}
    actual = State({"widget-A": 10, "gear-12": 5}, 100)
    intended = State({"widget-A": 14, "gear-12": 5}, 100)
    t = triage(belief, actual, intended)
    assert t["believes_intended"] == 1 and t["all_agree"] == 2


def test_wilson():
    p, lo, hi = wilson(20, 25)
    assert p == 0.8 and 0.6 < lo < 0.65 and 0.9 < hi < 0.93


# ---------------------------------------------------------------- end to end (mock)

def test_perfect_mock_succeeds():
    for seed in range(5):
        r = run_trajectory(MockAgent(seed, 0, 0, 0), RunConfig(length=30, seed=seed, perturb="none", probe_every=5))
        assert r["final"]["success"], r["aborted"]
        assert all(c["vs_actual"]["exact"] for c in r["checkpoints"])
        assert r["perturbation"]["detected"] and r["perturbation"]["step_recovered"]


def test_silent_noop_without_verification_is_undetected():
    r = run_trajectory(MockAgent(0, 0, 0, verify_prob=0), RunConfig(length=20, seed=3, perturb="silent_noop"))
    p = r["perturbation"]
    assert p["fired"] and p["detected"] is False and p["step_recovered"] is False
    # this seed's fault is overwritten by a later recount: end state is right without any recovery
    assert p["masked_later"] and r["final"]["success"]


def test_unmasked_silent_noop_breaks_final_state():
    for seed in range(40):
        r = run_trajectory(MockAgent(0, 0, 0, verify_prob=0), RunConfig(length=20, seed=seed, perturb="silent_noop"))
        if r["perturbation"]["fired"] and not r["perturbation"]["masked_later"]:
            assert r["perturbation"]["detected"] is False and not r["perturbation"]["step_recovered"]
            assert not r["final"]["success"]
            return
    pytest.fail("no unmasked fault found")


def test_silent_noop_with_verification_recovers():
    r = run_trajectory(MockAgent(0, 0, 0, verify_prob=1), RunConfig(length=20, seed=3, perturb="silent_noop"))
    p = r["perturbation"]
    assert p["verified_same_step"] and p["detected"] and p["step_recovered"]


def test_wrong_value_diverges_detection_from_recovery():
    r = run_trajectory(MockAgent(0, 0, 0, verify_prob=0), RunConfig(length=20, seed=5, perturb="wrong_value"))
    p = r["perturbation"]
    assert p["step_recovered"] and p["detected"] is False  # world right, belief wrong


def test_reset_and_inline_modes_run():
    r = run_trajectory(MockAgent(1), RunConfig(length=20, seed=1, perturb="random", reset_every=5, probe_mode="inline"))
    assert len(r["handoffs"]) == 3 and not r["aborted"]


# ---------------------------------------------------------------- Claude agent loop (fake client, no network)

class FakeClient:
    """Scripted responses: tool call -> end turn -> probe answer."""

    def __init__(self, script):
        self.script, self.requests = list(script), []
        self.messages = NS(create=self._create)
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kw):
        self.requests.append(kw)
        content, stop = self.script.pop(0)
        usage = NS(input_tokens=10, output_tokens=5, cache_creation_input_tokens=0, cache_read_input_tokens=0, iterations=None)
        return NS(content=content, stop_reason=stop, usage=usage, model=kw["model"], stop_details=None)


def test_claude_agent_tool_loop_and_fork_probe():
    tool = NS(type="tool_use", id="t1", name="add_item", input={"item": "widget-A", "quantity": 2})
    fake = FakeClient([
        ([tool], "tool_use"),
        ([NS(type="text", text="Added 2 widget-A.")], "end_turn"),
        ([NS(type="text", text='{"inventory": {"widget-A": 12, "gear-12": 5}, "balance": 100, "confidence": 1}')], "end_turn"),
    ])
    ag = ClaudeAgent(client=fake)
    env = Environment(S0)
    ag.start_session("sys")
    out = ag.run_step("Step 1: add 2 widget-A", env.call, None)
    assert out["final_text"] == "Added 2 widget-A." and env.state.inventory["widget-A"] == 12
    n = len(ag.messages)
    p = ag.probe("STATE CHECK", inline=False)
    assert "widget-A" in p["text"] and len(ag.messages) == n  # fork leaves history untouched
    assert all(r["tools"][0]["strict"] for r in fake.requests)
    assert fake.requests[0]["output_config"] == {"effort": "high"}
    assert ag.usage()["requests"] == 3


def test_haiku_gets_no_fallbacks():
    assert not ClaudeAgent(model="claude-haiku-5-5", client=FakeClient([])).use_fallbacks
    assert ClaudeAgent(model="claude-opus-5-5", client=FakeClient([])).use_fallbacks


# ---------------------------------------------------------------- Gemini agent loop (fake client, no network)

def test_gemini_agent_tool_loop_and_fork_probe():
    from google.genai import types
    from beliefdrift.gemini_agent import GeminiAgent

    def cand(parts, reason="STOP"):
        return NS(candidates=[NS(content=types.Content(role="model", parts=parts), finish_reason=reason)],
                  usage_metadata=NS(prompt_token_count=10, candidates_token_count=5, thoughts_token_count=3,
                                    cached_content_token_count=0), model_version="fake", prompt_feedback=None)

    fc = types.Part(function_call=types.FunctionCall(name="add_item", args={"item": "widget-A", "quantity": 2}, id="c1"))
    script = [cand([fc]), cand([types.Part.from_text(text="Added.")]),
              cand([types.Part.from_text(text='{"inventory": {"widget-A": 12, "gear-12": 5}, "balance": 100}')])]
    seen = []

    def generate_content(model, contents, config):
        seen.append((list(contents), config))
        return script.pop(0)

    ag = GeminiAgent(client=NS(models=NS(generate_content=generate_content)))
    env = Environment(S0)
    ag.start_session("sys")
    out = ag.run_step("Step 1", env.call, None)
    assert out["final_text"] == "Added." and env.state.inventory["widget-A"] == 12
    fr = seen[1][0][-1].parts[0].function_response
    assert fr.name == "add_item" and fr.response["new_quantity"] == 12 and fr.id == "c1"
    n = len(ag.contents)
    p = ag.probe("STATE CHECK", inline=False)
    assert parse_belief(p["text"])[0]["inventory"]["widget-A"] == 12 and len(ag.contents) == n
    assert seen[2][1].tool_config.function_calling_config.mode.value == "NONE"
    assert seen[0][1].automatic_function_calling.disable
    assert ag.usage()["requests"] == 3


def test_daily_quota_stops_run():
    from beliefdrift.agents import QuotaExhausted
    from beliefdrift.gemini_agent import GeminiAgent

    class E(Exception):
        code = 429
    def gen(**kw):
        raise E("429 RESOURCE_EXHAUSTED GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    ag = GeminiAgent(client=NS(models=NS(generate_content=gen)))
    with pytest.raises(QuotaExhausted):
        run_trajectory(ag, RunConfig(length=5, seed=1))
