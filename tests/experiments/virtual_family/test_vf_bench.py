"""Stage 1 bench, offline: cards, brief, prompts, turns, scene end, coding, snapshot, replay and cap (plan §3).

Purpose: S1.1–S1.11 of docs/plan_vf_stage1.md on a stub transport; no live call anywhere.
Spec:    docs/virtual_family_spec.md#VF.10–#VF.22, #VF.38, #VF.40, #VF.47, #VF.48; docs/plan_vf_stage1.md#3
Tests:   this file
"""

import dataclasses
import json
import re

import pytest

from experiments.llm_agents.budget import BudgetStop, OverCap
from experiments.llm_agents.cache import ResponseCache
from experiments.llm_agents.client import NotReplayable
from experiments.virtual_family import agent, bench as B, checks, scheduler
from experiments.virtual_family.config import (HOLDS, Scene, Settings, load_bench, load_cards, load_guide, load_llm,
                                               load_schema, load_wording)
from src.bowen.ensemble.criteria import FAMILIES
from src.bowen.engine import observe
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.objects import TieState
from src.bowen.io.load import load_event_kinds, load_family
from src.bowen.scenario.family import Relation
from vf_stub import StubTransport

BENCH, CARDS, SETTINGS = load_bench(), load_cards("phase_c"), load_llm()
MODEL = SETTINGS.listed("candidates")[0]


@pytest.fixture
def stub():
    return StubTransport


@pytest.fixture(scope="module")
def snap():
    return B.snapshot(BENCH.integer("snapshot_seed"), BENCH.integer("snapshot_weeks"))


def caller(transport=None, cache=None):
    return agent.Caller(SETTINGS, cache or ResponseCache(None), "test", transport, sleep=lambda s: None)


def play(snap, transport, arm="v3_low", seed=1, bench=BENCH):
    return B.play(caller(transport), snap, CARDS, bench, bench.arms[arm], seed, MODEL, MODEL, MODEL)


def _names(snap):
    return {PersonId(k): v for k, v in snap.names.items()}


# S1.1 -------------------------------------------------------------------------------------------------------------

WORDS = {("spouse", "male"): "husband", ("spouse", "female"): "wife", ("child", "male"): "son",
         ("child", "female"): "daughter", ("parent", "male"): "father", ("parent", "female"): "mother",
         ("sibling", "male"): "brother", ("sibling", "female"): "sister", ("grandparent", "female"): "grandmother",
         ("grandparent", "male"): "grandfather", ("grandchild", "female"): "granddaughter",
         ("grandchild", "male"): "grandson", ("uncle", "male"): "uncle", ("niece", "female"): "niece"}


def test_vf10_cards_match_the_family_file():
    fam = load_family(FAMILIES["phase_c"])
    sex = {p.value: fam.people[p].sex.value for p in fam.people}
    rel, parents = {}, {}  # rel[(x, y)]: what x is to y
    for tie, kind in fam.relations.items():
        a, b = (m.value for m in tie.members())
        if kind is Relation.PARENT_OF:
            par = fam.parent_on_tie[tie].value
            kid = b if par == a else a
            parents.setdefault(kid, set()).add(par)
            rel[(par, kid)], rel[(kid, par)] = "parent", "child"
        elif kind in (Relation.SPOUSE, Relation.SIBLING):
            rel[(a, b)] = rel[(b, a)] = kind.value
    for kid, ps in parents.items():
        for par in ps:
            for grand in parents.get(par, ()):
                rel[(grand, kid)], rel[(kid, grand)] = "grandparent", "grandchild"
            for (x, y), r in list(rel.items()):
                if y == par and r == "sibling":
                    rel[(x, kid)], rel[(kid, x)] = "uncle", "niece"
    assert set(CARDS) == {p.value for p in fam.people} - {"halim"}
    for pid, card in CARDS.items():
        person = fam.people[PersonId(pid)]
        assert card.name == fam.display_names[PersonId(pid)]
        assert int(card.header["age"]) == fam.ages_years[PersonId(pid)]
        held = load_cards("phase_c", holds=True)[pid]  # B3: Stage 2's card is the bench's card and one section more
        assert held.text.split(f"\n\n## {HOLDS}\n")[0] == card.text and 2 <= held.section(HOLDS).count("- ") <= 3
        assert card.header["sex"] == person.sex.value
        assert card.header["household"] == person.household_id
        assert set(card.relatives) == set(CARDS) - {pid}
        for other, word in card.relatives.items():
            if (other, pid) in rel:
                assert word == WORDS[(rel[(other, pid)], sex[other])], (pid, other)
        assert 5 <= card.section("Fixed facts").count("\n- ") + 1 <= 8, pid


# S1.2 -------------------------------------------------------------------------------------------------------------

def test_v10_no_banned_term_in_any_agent_prompt(snap):
    texts = checks.agent_texts(snap, CARDS, BENCH)
    assert len(texts) > 4 * len(BENCH.arms)
    assert checks.v10(texts) == {"check": "V10", "hits": [], "pass": True}


def test_v10_a_planted_term_is_caught(snap):
    planted = dataclasses.replace(CARDS["marta"], text=CARDS["marta"].text + "\nShe is the family's pursuer.")
    texts = checks.agent_texts(snap, {**CARDS, "marta": planted}, BENCH)
    assert checks.v10(texts)["hits"] == ["pursuer"]


# S1.3 -------------------------------------------------------------------------------------------------------------

def test_vf11_brief_shows_no_number(snap):
    names = _names(snap)
    for pid in CARDS:
        for variant in ("gate", "words"):
            text = agent.brief(snap.state, PersonId(pid), snap.params, names, frozenset(CARDS), variant)
            assert not re.search(r"\d", text), (pid, text)


def test_vf11_every_band_has_words(snap):
    w = load_wording()
    phrases = {agent._anxiety(x, snap.params, w) for x in (0, 10, 30, 80)}
    assert len(phrases) == 4
    assert agent._anxiety(BENCH.number("anxiety.low"), snap.params, w) == w["anxiety.low"]
    assert agent._anxiety(BENCH.number("anxiety.high"), snap.params, w) == w["anxiety.very_high"]
    assert len({tuple(agent._levels(x, w, "words")) for x in (10, 45, 90)}) == 3
    assert all(f"{r}.{k}" in w for k in load_event_kinds().mechanisms for r in ("got", "saw"))
    text = agent.brief(snap.state, PersonId("marta"), snap.params, _names(snap), frozenset(CARDS), "gate")
    assert w["tie.too_little"].format(other="Ana") in text and w["tie.too_much"].format(other="Nadia") in text


def test_vf11_own_state_reaches_the_brief_only_when_asked():
    """Stage 2, B2: each row is shown from its threshold, and the bench's brief has none of them."""
    snap = B.snapshot.__wrapped__(BENCH.integer("snapshot_seed"), 1)  # its own state, for it is changed here
    w, state, pid = load_wording(), snap.state, PersonId("marta")
    brief = lambda own: agent.brief(state, pid, snap.params, _names(snap), frozenset(CARDS), "gate", own=own)  # noqa: E731
    me, ties = state.people[pid], {next(m.value for m in t.id.members() if m != pid): t for t in state.ties_of(pid)}
    me.attribution, me.reactive_state = {}, {"critical_urge": 0.0, "inside_other_problem": 0.0, "evaluating": 0.0}
    assert brief(True) == brief(False)
    me.attribution = {pid: 0.9, PersonId("ravi"): 0.6}
    me.reactive_state = {"critical_urge": 1.5, "inside_other_problem": 0.5, "evaluating": 0.0}
    for other in state.people.values():
        other.acute_anxiety = other.chronic_anxiety + (40 if other.id == PersonId("pia") else 0)
    ties["ana"].tie_state, ties["ana"].rejection = TieState.CUT_OFF, {pid: 0.4}
    ties["ravi"].felt_danger[pid] = 0.9
    added = set(brief(True).splitlines()) - set(brief(False).splitlines())
    assert added == {w["blame.other"].format(other="Ravi"), w["urge.critical"], w["mind.other"].format(other="Pia"),
                     w["tie.shut_out"].format(other="Ana"), w["tie.dread"].format(other="Ravi")}
    assert w["tie.apart"].format(other="Ana") in brief(False) and not re.search(r"\d", brief(True))


# S1.4 -------------------------------------------------------------------------------------------------------------

def test_vf18_card_and_brief_in_every_call(snap, stub):
    t = stub()
    rec = play(snap, t, arm="m6")
    names = _names(snap)
    briefs = {p: agent.brief(snap.state, PersonId(p), snap.params, names, frozenset(CARDS), "gate")
              for p in rec["speakers"]}
    agent_bodies = [b for b in t.bodies if "aimed_at" in json.dumps(b["output_config"])]
    assert len(agent_bodies) >= len(rec["turns"])
    for b in agent_bodies:
        who = re.match(r"You are (\w+)[.,]", b["system"]).group(1).lower()
        assert CARDS[who].text in b["system"] and briefs[who] in b["system"]


def test_vf16_no_other_agents_thought(snap, stub):
    t = stub(turn=lambda body, n: {"thought": f"SECRET{n}", "says": f"line {n}", "does": "stay", "aimed_at": "x"})
    play(snap, t, arm="m6")
    assert not any("SECRET" in json.dumps(b) for b in t.bodies)


# S1.5 -------------------------------------------------------------------------------------------------------------

def test_vf12_reflect_draw_is_keyed():
    args = (3, 3, "marta", "S1", 2, 0.5)
    first = [scheduler.reflect_open(*args) for _ in range(3)]
    assert len(set(first)) == 1
    keys = [(s, 3, p, "S1", n, 0.5) for s in range(1, 6) for p in ("marta", "nadia") for n in range(1, 7)]
    assert [scheduler.reflect_open(*k) for k in keys] == [scheduler.reflect_open(*k) for k in reversed(keys)][::-1]


def test_vf12_reflect_rate_matches_weight():
    for weight in (0.06, 0.18, 0.72):
        rate = sum(scheduler.reflect_open(s, 3, "ravi", "S2", 1, weight) for s in range(20_000)) / 20_000
        assert abs(rate - weight) < 0.015, (weight, rate)


# S1.6 -------------------------------------------------------------------------------------------------------------

def test_vf13_turn_schema(snap, stub):
    bad = {"thought": "t", "says": "x", "does": "shout", "aimed_at": "y"}
    t = stub(turn=lambda body, n: "not json" if n == 1 else bad if n == 2 else default(n))
    c = caller(t)
    seat = B.seats(snap.state, snap, CARDS, BENCH.arms["v3_low"], ("marta", "nadia"), MODEL, 1)["marta"]
    assert agent.turn(c, seat, 1, "u", False)["failed"]
    rec = agent.turn(c, seat, 2, "u", False)
    assert not rec["failed"] and rec["says"] == "line 3"


def default(n):
    return {"thought": "t", "says": f"line {n}", "does": "stay", "aimed_at": "everyone"}


def test_vf47_failed_turn_is_go_quiet(snap, stub):
    c = caller(stub(turn=lambda body, n: "{}"))
    seat = B.seats(snap.state, snap, CARDS, BENCH.arms["v3_low"], ("marta", "nadia"), MODEL, 1)["marta"]
    rec = agent.turn(c, seat, 1, "u", False)
    assert rec["failed"] and rec["does"] == agent.QUIET and rec["says"] == ""
    assert c.failures and c.failures[0]["role"] == "turn"
    held = caller(stub(reflect=lambda body: {"decision": "hold", "thought": "", "says": "", "does": "go_quiet",
                                             "aimed_at": ""}))
    rec = agent.turn(held, seat, 1, "u", True)
    assert rec["first"]["says"] and rec["first"]["says"] in rec["held_back"] and rec["says"] == ""
    changed = caller(stub(reflect=lambda body: {"decision": "change", "thought": "", "says": "calmer", "does": "stay",
                                                "aimed_at": ""}))
    rec = agent.turn(changed, seat, 1, "u", True)  # a changed first reaction is held back too (T-314)
    assert rec["first"]["says"] in rec["held_back"] and rec["says"] == "calmer"


def test_vf12_first_reaction_asked_only_in_the_gate_variant(snap, stub):
    """Revision 1: the gate's first call asks for the immediate reaction; the words-only turn does not."""
    line = agent.load_prompts()["agent.first_reaction"]
    for arm, asked in (("v4_high", True), ("v4w_high", False)):
        t = stub()
        seat = B.seats(snap.state, snap, CARDS, BENCH.arms[arm], ("ravi", "marta"), MODEL, 1)["ravi"]
        agent.turn(caller(t), seat, 1, "u", True)
        assert (line in t.bodies[0]["messages"][0]["content"]) is asked, arm


# S1.7 -------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("arm,pattern,end,turns", [
    ("v3_low", "leave", "left", 1), ("v3_low", "stay", "turns", 6), ("v3_low", "go_quiet", "quiet", 4),
    ("v3_low", "go_quiet go_quiet stay go_quiet go_quiet go_quiet stay stay", "turns", 8),  # a spoken round resets
    ("v3_low", "go_quiet stay go_quiet go_quiet go_quiet stay", "turns", 6),
    ("m5", "leave stay stay stay stay stay", "turns", 6),                          # three speakers: play goes on
    ("v3_low", "bad", "quiet", 4)])                                                 # failed turns are go quiet
def test_vf47_scene_end_rules(snap, stub, arm, pattern, end, turns):
    seq = pattern.split()

    def turn(body, n):
        does = seq[(n - 1) % len(seq)]
        return "{}" if does == "bad" else {"thought": "", "says": "", "does": does, "aimed_at": ""}

    def reflect(body):  # keep the first reaction, whatever it was
        said = re.search(r"You were about to: (.+)\.", body["messages"][0]["content"])
        does = said.group(1).replace(" ", "_") if said else "stay"
        return {"decision": "keep", "thought": "", "says": "", "does": does, "aimed_at": ""}

    bench = dataclasses.replace(BENCH, values={**BENCH.values, "max_turns": str(max(turns, 6))})
    rec = play(snap, stub(turn=turn, reflect=reflect), arm=arm, bench=bench)
    assert (rec["end"], len(rec["turns"])) == (end, turns)
    if arm == "m5":
        assert [r["person"] for r in rec["turns"]][1:3] == ["ravi", "pia"]


@pytest.mark.parametrize("arm", ["v4_high", "v4w_high"])
def test_vf12_reflect_calls_follow_the_draw(snap, stub, arm):
    t = stub()
    rec = play(snap, t, arm=arm, seed=2)
    reflects = sum(1 for b in t.bodies if "decision" in b["output_config"]["format"]["schema"]["properties"])
    a = BENCH.arms[arm]
    w = 0.0 if a.variant == "words" else None
    expected = sum(1 for r in rec["turns"] if w is None and scheduler.reflect_open(
        2, snap.week, r["person"], a.scene, r["turn"], observe.self_channel_weight(
            B.probed(snap, "ravi", a.probe, BENCH).people[PersonId(r["person"])].functional_level, snap.params,
            0.0)))
    assert reflects == expected == sum(r["room"] for r in rec["turns"])
    assert a.variant == "words" or expected > 0


# S1.8 -------------------------------------------------------------------------------------------------------------

def test_vf19_no_iposition():
    enum = load_schema("coding")["properties"]["pairs"]["items"]["properties"]["acts"]["items"]["properties"]
    assert "I-POSITION" not in enum["kind"]["enum"]
    assert "I-POSITION" not in {r["kind"] for r in load_guide()}


def test_vf20_guide_covers_every_kind():
    enum = load_schema("coding")["properties"]["pairs"]["items"]["properties"]["acts"]["items"]["properties"]
    guide = load_guide()
    assert {r["kind"] for r in guide} == set(enum["kind"]["enum"]) | {"NONE"}
    assert len(guide) == len(enum["kind"]["enum"]) + 1
    assert all(r["definition"] and r["example_1"] and r["example_2"] for r in guide)


def test_vf20_coder_sees_no_state(snap, stub):
    t = stub(turn=lambda body, n: {"thought": f"SECRET{n}", "says": f"line {n}", "does": "stay", "aimed_at": ""})
    play(snap, t)
    w = load_wording()
    coder = [b for b in t.bodies if "pairs" in b["output_config"]["format"]["schema"]["properties"]]
    assert len(coder) == B.CODINGS
    for b in coder:
        text = json.dumps(b)
        assert w["heading.state"] not in text and "SECRET" not in text and CARDS["marta"].text[:60] not in text


def test_vf22_failed_coding_is_not_a_hold(snap, stub):
    t = stub(coding=lambda body: {"pairs": []})
    rec = play(snap, t)
    assert all(c == {"ok": False, "pairs": {}} for c in rec["codings"])
    assert "WITHHOLD" not in json.dumps(rec)


# S1.9 -------------------------------------------------------------------------------------------------------------

def test_vf48_snapshot_is_never_ticked(snap, stub):
    def fields(x):
        return {k: repr(v) for k, v in vars(x).items()}

    before = {p: fields(x) for p, x in snap.state.people.items()}
    tick, events = snap.state.tick, len(snap.state.store.events())
    state = B.probed(snap, "ravi", "level.high", BENCH)
    after = fields(state.people[PersonId("ravi")])
    changed = {k for k in after if after[k] != before[PersonId("ravi")][k]}
    assert changed == {"functional_level"}
    play(snap, stub(), arm="v3_high")
    assert {p: fields(x) for p, x in snap.state.people.items()} == before
    assert (snap.state.tick, len(snap.state.store.events())) == (tick, events)


# S1.10, S1.11 -----------------------------------------------------------------------------------------------------

def test_vf38_bench_replays(tmp_path, stub):
    t = stub()
    live = B.run_round("t", MODEL, transport=t, arms=["v3_low"], runs=tmp_path, sleep=lambda s: None)
    calls = len(t.bodies)
    replay = B.run_round("t", MODEL, arms=["v3_low"], runs=tmp_path)
    assert replay == live and calls == len(t.bodies) > 0
    assert (tmp_path / "bench" / f"t-{MODEL}" / "plays.json").exists()


def test_vf38_changed_prompt_not_replayable(tmp_path, stub):
    B.run_round("t", MODEL, transport=stub(), arms=["v3_low"], runs=tmp_path, sleep=lambda s: None)
    s1 = BENCH.scenes["S1"]
    moved = dataclasses.replace(BENCH, scenes={**BENCH.scenes, "S1": Scene(s1.name, s1.speakers, s1.premise + " Late.",
                                                                           s1.probe, s1.opening)})
    with pytest.raises(NotReplayable):
        B.run_round("t", MODEL, bench=moved, arms=["v3_low"], runs=tmp_path)


def test_vf40_round_over_cap_refused(tmp_path, stub):
    t = stub()
    est = B.play_estimate(SETTINGS, BENCH, BENCH.arms["v3_low"], MODEL) * len(BENCH.seeds_of("v3_low"))
    low = Settings({**SETTINGS.values, "cap_stage12_usd": str(est / 2)})
    with pytest.raises(OverCap):
        B.run_round("t", MODEL, transport=t, settings=low, arms=["v3_low"], runs=tmp_path)
    worst = B.play_worst(SETTINGS, BENCH, BENCH.arms["v3_low"], MODEL, CARDS)
    assert worst > est
    tight = Settings({**SETTINGS.values, "cap_stage12_usd": str((est + worst) / 2)})
    with pytest.raises(BudgetStop):
        B.run_round("t", MODEL, transport=t, settings=tight, arms=["v3_low"], runs=tmp_path)
    assert t.bodies == []
    # Mid-round: room for one play's worst case and a hair more, so the first play's spend leaves too little for a
    # second. One play runs, is saved, then the stop.
    mid = Settings({**SETTINGS.values, "cap_stage12_usd": str(worst + 1e-6)})
    with pytest.raises(BudgetStop):
        B.run_round("m", MODEL, transport=t, settings=mid, arms=["v3_low"], runs=tmp_path)
    record = json.loads((tmp_path / "bench" / f"m-{MODEL}" / "plays.json").read_text())
    assert (len(record["plays"]), record["complete"]) == (1, False)
    assert 0 < B.spent(SETTINGS, tmp_path) < float(mid.values["cap_stage12_usd"])
