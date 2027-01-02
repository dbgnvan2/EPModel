"""Stage 2 step 5: memory and the way back from the engine (docs/plan_vf_stage2.md §2).

Purpose: retrieval keeps to its budget (VF.14); felt change is the engine's (VF.15); nobody remembers what they did not
         see, or reads another's thought (VF.16); symptoms and events reach the next brief (VF.23).
Spec:    docs/virtual_family_spec.md#VF.14, #VF.15, #VF.16, #VF.23
Tests:   this file
"""

import json

from experiments.llm_agents.cache import ResponseCache
from experiments.llm_agents.source import step
from experiments.virtual_family import agent, memory as M
from experiments.virtual_family.config import load_cards, load_llm, load_test, load_wording
from experiments.virtual_family.family import build_family
from experiments.virtual_family.source import FamilySource
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.objects import SymptomChannel
from vf_stub import StubTransport

NAMES = {p: c.name for p, c in load_cards("phase_c").items()}
AT = dict(model="claude-haiku-5-5", arm="base", seed=1)


def caller(t):
    return agent.Caller(load_llm(), ResponseCache(None), "t", t, sleep=lambda s: None)


def turn(n, person, says, thought):
    return {"turn": n, "person": person, "says": says, "does": "stay", "thought": thought, "held_back": "",
            "decision": None, "manner": ""}


def scene(sid, speakers, witnesses=(), turns=()):
    return {"id": sid, "speakers": list(speakers), "witnesses": list(witnesses), "premises": {q: "A day." for q in speakers},
            "turns": list(turns)}


def test_vf14_retrieval_stays_in_budget():
    mem = M.Memory(notes={"ravi": "A note."})
    mem.episodes = [M.Episode(w, ("ravi",) if w % 2 else ("pia",), f"scene {w} " + "x" * 60) for w in range(40)]
    for chars in (10, 300, 1200):
        text = M.recall(mem, ["ravi"], NAMES, week=40, recent=1, chars=chars, felt=True)
        assert len(text) <= chars and bool(text) == (chars > 10)
    assert "A note." in text and "scene 39 " in text and "scene 38 " not in text  # the newest, and those with Ravi
    assert "scene 1 " not in text  # the oldest go first when the budget is short


def test_vf14_notes_are_rewritten_from_memory():
    mem, t = M.Memory(notes={"ana": "old"}), StubTransport()
    M.remember(caller(t), mem, "marta", "card", [scene("s1", ["marta", "ravi"])], NAMES, week=3, **AT)
    rows = M.take_stock(caller(t), mem, "marta", "card", NAMES, since=0, recent=4, chars=2000, felt=True, week=3, **AT)
    assert [r["about"] for r in rows] == ["ravi"] and mem.notes == {"ana": "old", "ravi": "note on Ravi"}
    assert "gist of s1" in t.bodies[-1]["messages"][0]["content"]


def test_vf15_felt_change_comes_from_the_engine():
    run = build_family(load_test(), "base", 1)
    memories, ravi, w = {"ravi": M.Memory()}, run.state.people[PersonId("ravi")], load_wording()
    for week, rise in enumerate((0, 10, -10, 0)):
        run.state.tick = week
        ravi.acute_anxiety += rise
        M.feel_all(memories, run.state)
    mem = memories["ravi"]
    assert mem.felt == {0: "tenser", 1: "calmer", 2: "same"}
    mem.episodes = [M.Episode(0, ("marta",), "We talked.")]
    with_state, blind = (M.recall(mem, ["marta"], NAMES, week=3, recent=4, chars=2000, felt=f) for f in (True, False))
    assert w["felt.tenser"] in with_state and not any(w[f"felt.{k}"] in blind for k in ("calmer", "same", "tenser"))


def test_vf16_no_memory_of_an_unwitnessed_scene():
    scenes = [scene("s1", ["ana", "bruno"], turns=[turn(1, "ana", "BETWEENUS", "ANATHOUGHT")]),
              scene("s2", ["ravi", "marta"], ["pia"], [turn(1, "ravi", "HEARD", "RAVITHOUGHT")])]
    t, memories = StubTransport(), {q: M.Memory() for q in NAMES}
    for q in NAMES:
        M.remember(caller(t), memories[q], q, f"card of {q}", scenes, NAMES, week=0, **AT)
    sent = {b["system"]: json.dumps(b["messages"]) for b in t.bodies}
    assert set(sent) == {f"card of {q}" for q in ("ana", "bruno", "ravi", "marta", "pia")}
    assert [e.others for e in memories["pia"].episodes] == [("ravi", "marta")] and memories["sofia"].episodes == []
    for q in ("ravi", "marta", "pia"):
        text = sent[f"card of {q}"]
        assert "HEARD" in text and "BETWEENUS" not in text and ("RAVITHOUGHT" in text) is (q == "ravi")


def test_vf23_symptom_and_event_reach_the_brief():
    run, w, seen = build_family(load_test(), "base", 1), load_wording(), {}
    names = {PersonId(k): v for k, v in NAMES.items()}

    def play_week(week, agents, state):
        seen[week] = agent.brief(state, PersonId("ana"), run.params, names, frozenset(NAMES), "gate", week=week)
        return {"scenes": []}

    run.source = FamilySource(run.source, run.params, frozenset(NAMES), play_week)
    for week in range(10):
        if week == 9:
            run.state.people[PersonId("ana")].symptom_active[SymptomChannel.PHYSICAL] = True
        step(run)
    assert [k for k, text in seen.items() if w["got.OWN_ILLNESS"] in text] == [8]
    assert [k for k, text in seen.items() if w["symptom.physical"] in text] == [9]
