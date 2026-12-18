"""B1 (T-346, `docs/vf_revision6.md` §8): an arm may show each agent its own earlier thoughts and held-back reactions.

Owner, 2026-12-17: run as a pair of arms, not adopted. No model call is made here; the stub answers every call.
"""

import dataclasses

import pytest

from experiments.llm_agents.cache import ResponseCache
from experiments.virtual_family import agent, bench as B, checks
from experiments.virtual_family.config import load_bench, load_cards, load_llm, load_prompts
from test_vf_checks import rec
from vf_stub import StubTransport

BENCH, CARDS, SETTINGS = load_bench(), load_cards("phase_c"), load_llm()
MODEL = SETTINGS.listed("candidates")[0]


@pytest.fixture(scope="module")
def snap():
    return B.snapshot(BENCH.integer("snapshot_seed"), BENCH.integer("snapshot_weeks"))


def turn_users(arm, snap):
    """Each agent turn's user text in one stubbed play of ``arm``, in call order, and every other call's."""
    t = StubTransport(turn=lambda body, n: {"thought": f"SECRET{n}", "says": f"line {n}", "does": "stay",
                                            "aimed_at": "everyone", "held_back": f"HELD{n}"})
    caller = agent.Caller(SETTINGS, ResponseCache(None), "test", t, sleep=lambda s: None)
    B.play(caller, snap, CARDS, BENCH, BENCH.arms[arm], 1, MODEL, MODEL, MODEL)
    props = lambda b: b["output_config"]["format"]["schema"]["properties"]
    users = [(b["messages"][0]["content"], "held_back" in props(b)) for b in t.bodies]
    return [u for u, is_turn in users if is_turn], [u for u, is_turn in users if not is_turn]


def test_b1_own_arms_differ_from_their_pair_in_one_setting():
    pairs = BENCH.own_pairs()
    assert {own for _, own in pairs} == {a.name for a in BENCH.arms.values() if a.own} and len(pairs) >= 2
    for base, own in pairs:
        assert dataclasses.replace(BENCH.arms[own], name=base, own=False) == BENCH.arms[base]
        assert BENCH.seeds_of(own) == BENCH.seeds_of(base)


def test_b1_a_thought_reaches_its_owner_and_no_one_else(snap):
    (base, own), = [p for p in BENCH.own_pairs() if BENCH.arms[p[0]].variant == "words"]
    turns, others = turn_users(own, snap)
    # S2 opens with a fixed line, so calls 1, 3, 5 are one speaker's and 2, 4 the other's.
    assert "SECRET1" in turns[2] and "HELD1" in turns[2] and "SECRET3" in turns[4]
    assert "SECRET2" not in turns[2] and "HELD2" not in turns[2] and "SECRET1" not in turns[3]
    assert "SECRET2" in turns[3] and not any("SECRET" in u for u in others)
    assert not any("SECRET" in u or "HELD" in u for u in turn_users(base, snap)[0])


def test_b1_gate_shows_the_first_reaction_it_held_once():
    p, names = load_prompts(), {"ravi": "Ravi", "marta": "Marta"}
    mine = {"person": "ravi", "thought": "T", "says": "calmer", "manner": "", "does": "stay", "decision": "change",
            "held_back": agent.reaction_text({"says": "HOT", "manner": "sharply", "does": "stay"}, p)}
    text = agent.user_text("ravi", "premise", ["ravi", "marta"], [mine], names, p, own=True)
    assert text.count("HOT") == 1 and mine["held_back"] in text and p["agent.own_thought"].format(thought="T") in text
    assert p["agent.own_held_back"].split("{")[0] not in text
    assert "HOT" not in agent.user_text("marta", "premise", ["ravi", "marta"], [mine], names, p, own=True)


def test_b1_readout_counts_each_direction_and_gives_no_verdict():
    base, own = BENCH.own_pairs()[0]
    probe = BENCH.scenes[BENCH.arms[base].scene].probe
    speakers = BENCH.scenes[BENCH.arms[base].scene].speakers
    hot, calm = [("CONFLICT", 0.8, 2), ("PURSUE", 0.6, 4)], [("STAY-IN-CONTACT", 0.5, 2)]
    mk = lambda arm, seed, acts, **kw: rec(arm, seed, acts, speakers=speakers, probe=probe, **kw)
    plays = [mk(base, 1, calm), mk(own, 1, hot),                      # more acted on with own thoughts
             mk(base, 2, hot), mk(own, 2, calm, held=hot),            # fewer: both impulses held back
             mk(base, 3, hot), mk(own, 3, hot),                       # the same
             mk(base, 4, hot), mk(own, 4, hot, ok=False),             # a failed coding counts nowhere
             mk(base, 5, calm), mk(own, 5, hot)]                      # more again, so the two directions differ
    out = checks.own_pair(plays, BENCH, base, own)
    assert (out["more"], out["fewer"], out["same"]) == (2, 1, 1) and "pass" not in out
    assert out["seeds"][2] == ((0, 2), (2, 2)) and out["seeds"][4][1] is None


def test_b1_own_plays_move_no_check():
    base, own = BENCH.own_pairs()[0]
    probe, speakers = BENCH.scenes[BENCH.arms[base].scene].probe, BENCH.scenes[BENCH.arms[base].scene].speakers
    good = rec(base, 1, [("CONFLICT", 0.8, 2)], speakers=speakers, probe=probe)
    good["judge"] = {"ok": True, "turns": {"2": True}}
    off = rec(own, 1, [("CONFLICT", 0.8, 2)], speakers=speakers, probe=probe)
    off["judge"] = {"ok": True, "turns": {"2": False, "4": False}}
    out = checks.report({"complete": True, "plays": [good, off]}, BENCH)
    assert out["judge"]["share"] == 1.0 and out["judge"]["rated"] == 1 and out["B1"][0]["same"] == 1
