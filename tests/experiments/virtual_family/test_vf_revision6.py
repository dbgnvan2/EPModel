"""Revision 6 (owner, 2026-12-17, T-346): level as feeling, belief and pause; manner and conviction; the probe.

Purpose: R6.1–R6.6 and the calibration probe of docs/virtual_family_spec.md (revision 6) on a stub transport.
Spec:    docs/virtual_family_spec.md#VF.11, #VF.13, #VF.20, #VF.50
Tests:   this file
"""

import pytest

from experiments.llm_agents.budget import OverCap
from experiments.llm_agents.cache import ResponseCache
from experiments.virtual_family import agent, bench as B, checks, probe as P
from experiments.virtual_family.config import load_bench, load_cards, load_llm, load_wording
from src.bowen.engine.identifiers import PersonId
from vf_stub import StubTransport

BENCH, CARDS, SETTINGS = load_bench(), load_cards("phase_c"), load_llm()
MODEL = SETTINGS.listed("candidates")[0]


@pytest.fixture(scope="module")
def snap():
    return B.snapshot(BENCH.integer("snapshot_seed"), BENCH.integer("snapshot_weeks"))


def caller(transport):
    return agent.Caller(SETTINGS, ResponseCache(None), "test", transport, sleep=lambda s: None)


def ravi_brief(snap, arm):
    state = B.probed(snap, "ravi", BENCH.arms[arm].probe, BENCH)
    names = {PersonId(k): v for k, v in snap.names.items()}
    return agent.brief(state, PersonId("ravi"), snap.params, names, frozenset(CARDS), BENCH.arms[arm].variant)


def test_r6_1_gate_tells_feeling_and_belief_words_adds_pause(snap):
    w = load_wording()
    for band, low_or_high in (("low", "v4_low"), ("high", "v4_high")):
        gate, words = ravi_brief(snap, low_or_high), ravi_brief(snap, "v4w" + low_or_high[2:])
        for part in ("feel", "belief"):
            assert w[f"{part}.{band}"] in gate and w[f"{part}.{band}"] in words
        assert w[f"pause.{band}"] not in gate and w[f"pause.{band}"] in words


def test_r6_3_v4_arms_probe_level_under_strain(snap):
    w = load_wording()
    for arm in ("v4_low", "v4_high", "v4w_low", "v4w_high"):
        state = B.probed(snap, "ravi", BENCH.arms[arm].probe, BENCH)
        me = state.people[PersonId("ravi")]
        assert me.functional_level == BENCH.number(BENCH.arms[arm].probe.split("+")[0])
        assert w["anxiety.very_high"] in ravi_brief(snap, arm)


def test_r6_2_and_5_manner_reaches_hearer_coder_and_judge_conviction_only_the_judge(snap):
    out = {"thought": "SECRET", "says": "line", "does": "stay", "aimed_at": "Marta", "manner": "flatly",
           "conviction": "pressing"}
    t = StubTransport(turn=lambda body, n: out, reflect=lambda body: {"decision": "keep", **out})
    play = B.play(caller(t), snap, CARDS, BENCH, BENCH.arms["v4_high"], 1, MODEL, MODEL, MODEL)
    assert play["turns"][1]["manner"] == "flatly" and play["turns"][1]["conviction"] == "pressing"
    props = lambda b: b["output_config"]["format"]["schema"]["properties"]
    users = {role: [b["messages"][0]["content"] for b in t.bodies if role in props(b)] for role in ("pairs", "turns")}
    hearer = [b["messages"][0]["content"] for b in t.bodies[2:] if "manner" in props(b) and "decision" not in props(b)]
    assert any("Ravi, flatly:" in u for u in hearer)
    assert all("Ravi, flatly:" in u and "SECRET" not in u and "pressing" not in u for u in users["pairs"])
    assert all("Ravi, flatly:" in u and "pressing" in u for u in users["turns"])


def test_r6_4_a_changed_first_reaction_keeps_its_manner(snap):
    t = StubTransport(turn=lambda body, n: {"thought": "", "says": "fine", "does": "stay", "aimed_at": "Marta",
                                            "manner": "through his teeth", "conviction": "pressing"},
                      reflect=lambda body: {"decision": "change", "thought": "", "says": "calmer", "does": "stay",
                                            "aimed_at": "Marta", "manner": "quietly", "conviction": "settled"})
    seat = B.seats(snap.state, snap, CARDS, BENCH.arms["v4_high"], ("ravi", "marta"), MODEL, 1)["ravi"]
    rec = agent.turn(caller(t), seat, 2, "u", True)
    assert "through his teeth" in rec["held_back"] and rec["manner"] == "quietly"
    assert "through his teeth" in t.bodies[1]["messages"][0]["content"]


def test_probe_conditions_readout_and_rule(snap, tmp_path):
    def coding(body):
        user = body["messages"][0]["content"]
        kind = "CONFLICT" if "sharp" in user else "STAY-IN-CONTACT"
        return {"pairs": [{"actor": "Ravi", "target": "Marta", "acts": [
            {"kind": kind, "intensity": 0.6, "turn": 2, "position": False}], "held_back": []},
            {"actor": "Marta", "target": "Ravi", "acts": [], "held_back": []}]}

    w = load_wording()

    def turn(body, n):  # sharp when told the low level, or the own level in a tense week
        sharp = w["feel.low"] in body["system"] or (w["feel.mid"] in body["system"]
                                                     and w["anxiety.very_high"] in body["system"])
        return {"thought": "", "says": "x", "does": "stay", "aimed_at": "Marta",
                "manner": "sharp" if sharp else "evenly", "conviction": "pressing" if sharp else "settled"}

    out = P.run_probe("t", MODEL, transport=StubTransport(turn=turn, coding=coding), runs=tmp_path)
    conds = out["conditions"]
    assert len(conds) == 6 and all(c["n"] == BENCH.integer("probe.samples") for c in conds.values())
    assert conds["told.anxiety.high.level.low"]["reactive"] == 1.0
    assert conds["told.anxiety.high.level.high"]["reactive"] == 0.0
    assert conds["told.anxiety.low.level.own"]["reactive"] == 0.0
    assert conds["told.anxiety.high.level.low"]["conviction"] == {"pressing": BENCH.integer("probe.samples")}
    assert out["gap"] == 1.0 and out["week_gap"] == 1.0 and out["calm_gap"] == 1.0 and out["pass"] is True
    assert (tmp_path / "bench" / f"probe-t-{MODEL}" / "probe.json").exists()


def test_r7_4_probe_fails_when_the_week_does_not_move_the_own_level():
    def s(cond, hot): return {"condition": cond, "turn": {"failed": False, "conviction": "none"},
                              "coding": {"ok": True, "pairs": {"ravi>marta": {"acts": [
                                  {"kind": "CONFLICT" if hot else "STAY-IN-CONTACT", "intensity": 0.5}]}}}}
    n = BENCH.integer("probe.samples")
    hot = {"told.anxiety.high.level.low", "told.anxiety.low.level.own", "told.anxiety.high.level.own"}
    samples = [s(f"told.{a}.{lv}", f"told.{a}.{lv}" in hot) for a in P.ANXIETY for lv in P.LEVELS for _ in range(n)]
    r = P.readout(samples, BENCH)
    assert r["gap"] == 1.0 and r["week_gap"] == 0.0 and r["pass"] is False


def test_probe_texts_pass_v10(snap):
    assert checks.v10(P.agent_texts(snap))["hits"] == []


def test_probe_over_cap_refused(tmp_path):
    low = load_llm()
    low = type(low)({**low.values, "cap_stage12_usd": "0.0001"})
    with pytest.raises(OverCap):
        P.run_probe("t", MODEL, transport=StubTransport(), settings=low, runs=tmp_path)


def test_probe_inconclusive_when_too_few_coded():
    bench = BENCH
    def s(cond, ok): return {"condition": cond, "turn": {"failed": not ok, "conviction": "none"},
                             "coding": {"ok": ok, "pairs": {}}}
    samples = [s("told.anxiety.high.level.low", i < 2) for i in range(10)] + \
        [s(c, True) for c in P.GATED[1:] for _ in range(10)]
    r = P.readout(samples, bench)
    assert r["pass"] is None and r["status"] == "inconclusive"
