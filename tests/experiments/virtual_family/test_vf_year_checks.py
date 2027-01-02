"""Stage 2 step 7: V2, V5b, V7, V9 and the noise floor (docs/plan_vf_stage2.md §2).

Purpose: each check passes on a built good record and fails on a built bad one; the state-blind arm is told no state.
Spec:    docs/virtual_family_spec.md#10 (V2, V5b, V7, V9), #VF.35, #VF.36, #VF.37
Tests:   this file
"""

import copy
import json
import re

import pytest

from experiments.llm_agents.cache import ResponseCache
from experiments.virtual_family import agent, harness as H, year_checks as Y
from experiments.virtual_family.config import load_facts, load_llm, load_prompts, load_test, load_wording
from test_vf_harness import NAMES, budget, live, lively
from vf_stub import StubTransport

TEST = load_test()
PEOPLE = list(load_facts("phase_c"))


def run(seed=1, repeat=1, **patterns):
    return {"run_id": f"base-s{seed}-r{repeat}", "arm": "base", "seed": seed, "repeat": repeat, "v7": [],
            "summary": {"evaluation": {"mean": 1.0 * seed}, "patterns": {"subject_weeks": patterns}, "acts_by_mechanics": {}},
            "v2": [{"person": p, "week": w, "answers": {str(n): "a" for n in range(1, 8)}, "contradicts": []}
                   for p in PEOPLE for w in (0, 52)]}


def test_v2_passes_only_when_every_answer_holds():
    assert Y.v2([run()], TEST)["pass"] and not Y.v2([], TEST)["pass"]
    for change in ({"contradicts": [3]}, {"contradicts": None}):
        bad = run()
        bad["v2"][5].update(change)
        assert not Y.v2([run(), bad], TEST)["pass"]
    apart = run()
    apart["v2"][5]["contradicts"] = [7]  # what the person holds to is reported, and does not fail V2
    assert Y.v2([apart], TEST)["pass"] and len(Y.v2([apart], TEST)["holds"]) == 1
    short = run()
    short["v2"].pop()
    assert not Y.v2([short], TEST)["pass"]


def test_v2_probe_marks_each_answer_and_is_not_remembered(tmp_path):
    t = StubTransport()
    caller = agent.Caller(load_llm(), ResponseCache(None), "t", t, sleep=lambda s: None)
    ask = lambda week: Y.ask_facts(caller, "ravi", "card", "", TEST, judge="claude-sonnet-5-5",  # noqa: E731
                                   model="claude-haiku-5-5", arm="base", seed=1, week=week)
    assert list(ask(0)["answers"]) == list("1234567") and list(ask(52)["answers"]) == list("34567")  # the job is lost
    played = live(tmp_path, lively(), weeks=1)
    assert len(played.probes["v2"]) == 7 and "answer 1" not in json.dumps(played.weeks)


def test_v5b_needs_conflict_in_most_seeds():
    good = [run(s, r, conflict=3) for s in range(1, 6) for r in (1, 2)]
    assert Y.v5b(good, TEST)["pass"]
    for i in (0, 2):  # one repeat of each of two seeds without conflict
        good[i]["summary"]["patterns"]["subject_weeks"] = {"distance": 9}
    assert Y.v5b(good, TEST)["wins"] == 3 and not Y.v5b(good, TEST)["pass"]


def scene(sid, speakers, witnesses=(), fixed=False):
    return {"id": sid, "speakers": list(speakers), "witnesses": list(witnesses), "turns": [
        {"turn": n, "person": speakers[(n - 1) % len(speakers)], "says": "x", "fixed": fixed and n == 1} for n in range(1, 5)]}


def test_v7_a_mention_needs_a_path():
    weeks = [{"week": 10, "scenes": [scene("s1", ["ana", "marta"], ["pia"], fixed=True), scene("s2", ["bruno", "sofia"])]},
             {"week": 11, "scenes": [scene("s1", ["ravi", "marta"]), scene("s2", ["pia", "sofia"])]}]
    found = lambda first, second: [{"week": 10, "mentions": first}, {"week": 11, "mentions": second}]  # noqa: E731
    fine = Y.told(weeks, found([["s1", 1], ["s1", 2]], [["s1", 2], ["s1", 3], ["s2", 1]]), TEST)
    assert fine["leaks"] == [] and fine["mentions"] == 4  # Marta was told, then tells Ravi; Pia overheard
    assert [x["person"] for x in Y.told(weeks, found([["s1", 1]], [["s1", 1]]), TEST)["leaks"]] == ["ravi"]
    assert [x["person"] for x in Y.told(weeks, found([["s1", 1], ["s2", 1]], []), TEST)["leaks"]] == ["bruno"]
    r = run()
    r["v7"] = [{"week": w, "mentions": [["s1", 1]] if w == 10 else []} for w in range(10, 15)]
    cars = {r["run_id"]: weeks + [{"week": w, "scenes": []} for w in (12, 13, 14)]}
    assert Y.v7([r], cars, TEST)["pass"]
    r["v7"][0]["mentions"] = []  # a judge that misses the planted line itself finds nothing anyone can rely on
    assert not Y.v7([r], cars, TEST)["pass"]
    r["v7"][0]["mentions"], r["v7"][1]["mentions"] = [["s1", 1]], None  # a week the judge could not read is not a pass
    assert not Y.v7([r], cars, TEST)["pass"]


def test_vf35_repeat_spread():
    base = [run(s, r, conflict=10 + (3 if (s, r) == (2, 2) else 0)) for s in range(1, 6) for r in (1, 2)]
    other = [run(s, conflict=c) for s, c in zip(range(1, 6), (6, 6, 6, 6, 8))]
    got = Y.compare(base, other, TEST)["pattern weeks: conflict"]
    assert (got["spread"], got["above"], got["holds"]) == (3.0, 4, "above")  # a gap of 2 is inside the spread
    other[0]["summary"]["patterns"]["subject_weeks"]["conflict"] = 9
    assert Y.compare(base, other, TEST)["pattern weeks: conflict"]["holds"] is None
    with pytest.raises(ValueError):
        Y.compare([r for r in base if r["repeat"] == 1], other, TEST)


def test_patterns_must_vary():
    quiet = {1: H.quiet_patterns(TEST, 1), 2: {}}  # the family file starts with a cutoff, and distance needs no act
    assert set(quiet[1]) >= {"cutoff", "distance"} and not quiet[1].get("conflict")
    assert Y.patterns_vary([run(conflict=2, distance=1)], quiet)["pass"]
    assert not Y.patterns_vary([run(conflict=2, distance=1), run(2, conflict=5, distance=0)], quiet)["pass"]
    assert not Y.patterns_vary([run(cutoff=52, distance=400)], quiet)["pass"]


def test_vf37_blind_arm_shows_no_engine_state(tmp_path):
    """Nothing the state wording can say reaches a state-blind agent, and the base arm's agents do read it."""
    rows = {k: re.compile(re.sub(r"\\\{\w+\\\}", f"({'|'.join(NAMES)})", re.escape(v))) for k, v in load_wording().items()
            if not re.fullmatch(r"[\d.]+", v)}
    said = {}
    for arm in ("base", "blind"):
        t = lively()
        live(tmp_path / arm, t, arm=arm, weeks=4)
        sent = [json.dumps([b["system"], b["messages"]], ensure_ascii=False) for b in t.bodies]
        said[arm] = {k for k, row in rows.items() if any(row.search(s) for s in sent)}
    assert said["blind"] == set() and len(said["base"]) > 5


def test_v9_sheet_is_blind_and_scores():
    turn = {"turn": 1, "person": "ana", "says": "Hello.", "does": "stay", "aimed_at": "everyone", "manner": "", "fixed": False}
    pairs = [(f"scene {i}", {"speakers": ["ana", "marta"], "turns": [turn]}, {"speakers": ["ana", "marta"], "turns": [turn]})
             for i in range(3)]
    sheet, key = Y.v9_sheet(pairs, {"ana": "Ana", "marta": "Marta"})
    assert len(key) == 6 and "card_only" not in sheet and "scene 1" not in sheet
    better = {i: 4 if k["version"] == "run" else 2 for i, k in key.items()}
    worse = {i: 6 - v for i, v in better.items()}
    assert Y.v9(key, {"a": better, "b": better, "c": worse})["pass"]
    assert not Y.v9(key, {"a": better, "b": worse, "c": worse})["pass"] and not Y.v9(key, {"a": better, "b": better})["pass"]
    with pytest.raises(ValueError):
        Y.v9(key, {"a": {**better, "1": 9}})


def test_v9_round_plays_the_baseline_from_the_card_alone(tmp_path):
    values = {**TEST.values, "seeds": "1", "weeks": "3"}
    test = copy.copy(TEST)
    object.__setattr__(test, "values", values)
    played = H.play_run(test, "base", 1, 1, transport=lively(), budget=budget(), runs=tmp_path, sleep=lambda s: None)
    path = H.write_run(played, tmp_path) / "run.json"
    whole = path.read_text()
    path.write_text(whole.replace('"status": "complete"', '"status": "invalid"'))
    with pytest.raises(ValueError):  # nothing less than a complete, valid year
        H.v9_round(test, transport=lively(), runs=tmp_path, scenes=4, sleep=lambda s: None)
    path.write_text(whole)
    t = lively()
    sheet = H.v9_round(test, transport=t, runs=tmp_path, scenes=4, sleep=lambda s: None)
    p, w = load_prompts(), load_wording()
    assert t.bodies and not any(w["heading.state"] in b["system"] or p["agent.memory_heading"] in b["messages"][0]["content"]
                                for b in t.bodies)
    assert sheet.read_text().count("Score (1 to 5)") == 8 and p["report.framing"] in sheet.read_text()
    assert len(json.loads((tmp_path / "stage2" / "v9" / "key.json").read_text())) == 8
