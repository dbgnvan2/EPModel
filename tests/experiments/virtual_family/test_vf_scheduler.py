"""Stage 2 steps 1 and 4: the shared turn loop, and the scheduler's rules (docs/plan_vf_stage2.md §2).

Purpose: the turn loop moved out of the bench replays round r14 unchanged (VF.38); one test per rule of VF.46.
Spec:    docs/virtual_family_spec.md#VF.38, #VF.46, #VF.47
Tests:   this file
"""

import hashlib
import json

import pytest

from experiments.llm_agents.cache import ResponseCache
from experiments.virtual_family import agent, bench as B, scheduler as S
from experiments.virtual_family.config import VF_RUNS, load_cards, load_llm, load_rules, load_test
from experiments.virtual_family.family import build_family
from vf_stub import StubTransport

CARDS = load_cards("phase_c")
NAMES = {p: c.name for p, c in CARDS.items()}
HOME = {p: c.header["household"] for p, c in CARDS.items()}


def _digest(plays):
    return hashlib.sha256(json.dumps(plays, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def test_vf38_r14_replays_after_the_move():
    """Compared by hash, so a failure never prints how a turn was coded (V8 is being hand-coded blind)."""
    model = "claude-sonnet-5-5"
    saved = json.loads((VF_RUNS / "bench" / f"r14-{model}" / "plays.json").read_text(encoding="utf-8"))["plays"]
    arms = list(dict.fromkeys(p["arm"] for p in saved))
    assert _digest(B.run_round("r14", model, arms=arms)) == _digest(saved)


def plan(contact=(), avoid=(), people=tuple(CARDS), week=1, **kw):
    """``contact`` and ``avoid`` are (who, whom) pairs."""
    intents = [{"person": q, "failed": False, "contact": [{"person": b, "about": "the bill"} for a, b in contact if a == q],
                "avoid": [b for a, b in avoid if a == q]} for q in people]
    return S.plan_week(intents, HOME, NAMES, seed=1, week=week, **kw)


def of(scenes, kind):
    return [s for s in scenes if s.kind == kind]


def test_vf46_a_wish_makes_one_scene_and_only_the_asker_knows_why():
    (scene,) = of(plan(contact=[("ana", "marta"), ("marta", "ana")])[0], S.CONTACT)
    assert set(scene.speakers) == {"ana", "marta"}
    first, other = scene.speakers
    assert "the bill" in scene.premises[first] and "the bill" not in scene.premises[other]


def test_vf46_avoidance_leaves_the_attempt_unanswered():
    (scene,) = of(plan(contact=[("ana", "marta")], avoid=[("marta", "ana")])[0], S.UNANSWERED)
    assert scene.speakers == ("ana", "marta")
    run, t = build_family(load_test(), "base", 1), StubTransport()
    caller = agent.Caller(load_llm(), ResponseCache(None), "t", t, sleep=lambda s: None)
    table = {q: agent.Seat(q, "card", "claude-haiku-5-5", "base", 1, 0, scene.id, "gate") for q in scene.speakers}
    turns, end = S.play_scene(caller, scene, table, run.state, run.params, NAMES)
    assert [(r["person"], r["fixed"]) for r in turns] == [("ana", False), ("marta", True)] and end == S.UNANSWERED


@pytest.mark.parametrize("avoid, together", [([], True), ([("nadia", "pia")], True),
                                             ([("nadia", "pia"), ("pia", "nadia")], False)])
def test_vf46_a_household_shares_a_scene_unless_both_keep_away(avoid, together):
    scenes, _ = plan(avoid=avoid)
    assert any({"nadia", "pia"} <= set(s.speakers) for s in scenes) is together
    for pair in ({"ravi", "marta"}, {"ravi", "pia"}, {"marta", "nadia"}):
        assert any(pair <= set(s.speakers) for s in of(scenes, S.HOME))
    assert all(HOME[q] == "ravi_marta" for s in of(scenes, S.HOME) for q in s.speakers)


def test_vf46_at_most_four_speakers(monkeypatch):
    monkeypatch.setitem(HOME, "sofia", "ravi_marta")  # five at home
    scenes, _ = plan()
    home = of(scenes, S.HOME)
    assert max(len(s.speakers) for s in home) == load_rules()["max_speakers"]
    five = [q for q in CARDS if HOME[q] == "ravi_marta"]
    assert all(any({a, b} <= set(s.speakers) for s in home) for a in five for b in five)


def test_vf46_at_most_nine_scenes_and_the_rest_are_logged():
    asks = [(a, b) for a in CARDS for b in CARDS if a < b and HOME[a] != HOME[b]]
    scenes, dropped = plan(contact=asks)
    assert len(scenes) == load_rules()["max_scenes"] and scenes[0].kind == S.HOME
    made = {frozenset(s.speakers) for s in of(scenes, S.CONTACT)}
    assert made | {frozenset(d["speakers"]) for d in dropped} == {frozenset(x) for x in asks}


def test_vf46_witnesses_are_the_engines():
    run = build_family(load_test(), "base", 1)
    seen = lambda *s: S.witnesses(run.state, run.parts.visibility, s)  # noqa: E731
    assert seen("ravi", "marta") == ["nadia", "pia"]  # at home and tied to one of them
    assert seen("ana", "bruno") == []                 # each lives alone
    assert seen("nadia", "pia") == []                 # no tie in the engine, so no act and no witness


def test_vf7_intent_names_only_known_people():
    card = CARDS["pia"]
    others = {q: n for q, n in NAMES.items() if q != "pia"}
    ask = lambda out: agent.intent(  # noqa: E731
        agent.Caller(load_llm(), ResponseCache(None), "t", StubTransport(intent=lambda body: out), sleep=lambda s: None),
        card, "card", "", others, 2, model="claude-haiku-5-5", arm="base", seed=1, week=0)
    good = ask({"contact": [{"person": "Nadia", "about": "x"}], "avoid": ["Ravi"]})
    assert (good["contact"], good["avoid"], good["failed"]) == ([{"person": "nadia", "about": "x"}], ["ravi"], False)
    for bad in ({"contact": [{"person": "Sam", "about": "x"}], "avoid": []}, {"contact": [], "avoid": ["Pia"]}):
        assert ask(bad)["failed"] and ask(bad)["contact"] == []
