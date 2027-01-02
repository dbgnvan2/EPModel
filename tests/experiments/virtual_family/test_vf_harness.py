"""Stage 2 step 6: the year's run, its record, resume, replay and cap (docs/plan_vf_stage2.md §2).

Purpose: a stub year replays (VF.38); a stopped run resumes to the same end, and a dead person stops (VF.49); no week
         starts that the cap may not cover (VF.40).
Spec:    docs/virtual_family_spec.md#VF.38, #VF.39, #VF.40, #VF.49
Tests:   this file
"""

import dataclasses
import json
import random
import re

import pytest

from experiments.llm_agents.budget import Budget, OverCap
from experiments.llm_agents.client import PermanentError
from experiments.virtual_family import harness as H, sidecar
from experiments.virtual_family.config import load_cards, load_llm, load_test
from src.bowen.engine.identifiers import PersonId
from vf_stub import StubTransport

TEST, SETTINGS = load_test(), load_llm()
NAMES = [c.name for c in load_cards("phase_c").values()]
KINDS = ("PURSUE", "CONFLICT", "STAY-IN-CONTACT", "DISTANCE")


def lively(**kw):
    """A stub family that does different things each week, as a function of what it is sent."""
    def pick(body, options):
        return random.Random(json.dumps(body, sort_keys=True)).choice(options)

    def intent(body):
        known = re.search(r"The people you can name: ([^.]+)\.", body["messages"][0]["content"]).group(1)
        who = pick(body, [n for n in NAMES if f"{n} (" in known])
        return {"contact": [{"person": who, "about": "the week"}], "avoid": []}

    def coding(body):
        pairs = re.findall(r"(\w+) -> (\w+)", body["messages"][0]["content"].rsplit("\n\n", 1)[-1])
        return {"pairs": [{"actor": a, "target": b, "acts": [{"kind": pick([a, b, body], KINDS), "intensity": 0.5, "turn": 1,
                                                              "position": False}], "held_back": []} for a, b in pairs]}

    def turn(body, n):  # n counts calls across scenes played together, so it is not used
        return {"thought": "t", "says": pick(body, ["Fine.", "Not now.", "Tell me."]), "does": "stay", "aimed_at": "everyone"}
    return StubTransport(turn=turn, intent=intent, coding=coding, **kw)


def budget(cap=1e9):
    return Budget(pool_cap=cap, total_cap=cap)


def live(tmp_path, transport, arm="base", weeks=None, cap=1e9):
    return H.play_run(TEST, arm, 1, 1, settings=SETTINGS, transport=transport, budget=budget(cap), weeks=weeks,
                      runs=tmp_path, sleep=lambda s: None)


def test_vf38_52_week_stub_run_replays(tmp_path):
    played = live(tmp_path, lively())
    assert played.record["status"] == H.COMPLETE and played.record["weeks_completed"] == 52
    assert played.record["outcomes"]["entered"] > 300 and played.summary["patterns"]["weeks"] == 52
    out = H.write_run(played, tmp_path)
    why, again = H.replay(out, TEST, tmp_path)
    assert why is None and [repr(r) for r in again.run.records] == [repr(r) for r in played.run.records]
    weeks = sidecar.read(out / "sidecar.jsonl.gz")  # a changed word is caught
    weeks[3]["scenes"][0]["turns"][0]["says"] = "something else"
    sidecar.write(out / "sidecar.jsonl.gz", weeks, runs=tmp_path)
    assert "differ" in H.replay(out, TEST, tmp_path)[0]


def test_vf49_resume_equals_unbroken_run(tmp_path):
    class Breaks:
        """Fails for good partway through a week."""
        def __init__(self, n):
            self.inner, self.left = lively(), n

        def send(self, body):
            self.left -= 1
            if self.left < 0:
                raise PermanentError("the key was refused")
            return self.inner.send(body)

    whole = live(tmp_path / "a", lively(), weeks=8)
    broken = live(tmp_path / "b", Breaks(150), weeks=8)
    assert broken.record["status"] == H.PERMANENT and 0 < broken.record["weeks_completed"] < 8 and broken.summary is None
    rest = lively()
    resumed = live(tmp_path / "b", rest, weeks=8)
    assert resumed.weeks == whole.weeks and resumed.summary == whole.summary
    assert 0 < len(rest.bodies) < sum(whole.record["calls"].values())


def test_vf49_a_dead_person_stops(tmp_path, monkeypatch):
    real = H.step

    def with_death(run):
        if run.state.tick == 3:
            run.state.people[PersonId("ana")].alive = False
        real(run)

    monkeypatch.setattr(H, "step", with_death)
    weeks = live(tmp_path, lively(), weeks=6).weeks
    there = [any("ana" in s["speakers"] for s in w["scenes"]) or any(i["person"] == "ana" for i in w["intents"])
             for w in weeks]
    assert there == [True] * 3 + [False] * 3


def test_vf40_stops_before_the_cap(tmp_path):
    worst = H.week_worst(SETTINGS, TEST, TEST.values["model"])
    one = live(tmp_path / "a", lively(), weeks=1).record["usd"]
    assert 0 < one < worst
    t = lively()
    stopped = live(tmp_path / "b", t, cap=worst + 1.5 * one)  # room for two weeks' real cost under a worst week
    assert stopped.record["status"] == H.AT_BUDGET and stopped.record["weeks_completed"] == 2
    assert stopped.record["usd"] <= worst + 1.5 * one
    sent = len(t.bodies)
    again = live(tmp_path / "b", t, cap=0.0)  # cached weeks cost nothing, so no cap stops them
    assert again.record["weeks_completed"] == 2 and len(t.bodies) == sent


def test_vf40_a_set_over_the_cap_is_refused(tmp_path):
    values = {**SETTINGS.values, "cap_stage2_usd": "0.01"}
    t = lively()
    with pytest.raises(OverCap):
        H.run_set(TEST, H.gate_set(TEST), transport=t, settings=dataclasses.replace(SETTINGS, values=values), runs=tmp_path)
    assert t.bodies == [] and len(H.gate_set(TEST)) == 15


def test_vf22_a_family_that_cannot_speak_is_not_a_valid_run(tmp_path):
    t = lively()
    t.turn = lambda body, n: "not json"
    record = live(tmp_path, t, weeks=2).record
    assert record["status"] == H.INVALID and "turn" in record["status_detail"] and record["invalid_share"] == 0


def test_vf40_an_interrupt_stops_the_spending(tmp_path, monkeypatch):
    """Ctrl-C while two runs play: both stop sending at once, and keep what was paid for."""
    t, real, seen = lively(), H.play_run, []

    def interrupted(test, arm, seed, repeat, **kw):
        if seed == 1:
            raise KeyboardInterrupt
        kw["stop"].wait(10)
        seen.append(real(test, arm, seed, repeat, **kw).record)
        raise AssertionError("seen")
    monkeypatch.setattr(H, "play_run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        H.run_set(TEST, [("base", 1, 1), ("base", 2, 1), ("base", 3, 1)], transport=t, together=2, runs=tmp_path)
    # a worker may take the third run just before the stop: it too sends nothing
    assert {r["status"] for r in seen} == {H.INTERRUPTED} and t.bodies == []


def test_vf40_one_live_process_at_a_time(tmp_path):
    with H.alone(tmp_path), pytest.raises(RuntimeError, match="another live"):
        with H.alone(tmp_path):
            pass
    with H.alone(tmp_path):
        pass
