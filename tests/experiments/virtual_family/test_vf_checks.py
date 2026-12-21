"""Stage 1 checks on built records: each passes on a passing record and fails on a failing one (plan S1.12).

Purpose: V3, V4, V5a and V6 read play records the way `bench.play` writes them; kappa is checked on a known table.
Spec:    docs/plan_vf_stage1.md#3; docs/virtual_family_spec.md#10
Tests:   this file
"""

import pytest

from experiments.virtual_family import checks
from experiments.virtual_family.config import load_bench, load_guide

BENCH = load_bench()
SEEDS = BENCH.seeds_of("v3_low")
SPARE = len(SEEDS) - BENCH.integer("most")  # seeds that may fail while a `most` check still passes


def rec(arm, seed, acts, speakers=("marta", "nadia"), probe="marta", turns=(), ok=True, held=()):
    """A play whose first coding gives the probe person ``acts`` and ``held`` back reactions (kind, intensity, turn)
    toward the first other."""
    target = next(s for s in speakers if s != probe) if speakers[0] == probe else speakers[0]
    coding = {"ok": ok, "pairs": {f"{probe}>{target}": {"acts": [{"kind": k, "intensity": i, "turn": t,
                                                                  "position": False} for k, i, t in acts],
                                                        "held_back": [{"kind": k, "intensity": i, "turn": t,
                                                                       "position": False} for k, i, t in held]}}
              if ok else {}}
    return {"arm": arm, "seed": seed, "probe_person": probe, "speakers": list(speakers), "turns": list(turns),
            "codings": [coding, coding], "judge": {"ok": True, "turns": {}}}


def test_v3_passes_on_more_reactive_acts_at_high_and_fails_otherwise():
    low = [rec("v3_low", s, [("STAY-IN-CONTACT", 0.5, 1)]) for s in SEEDS]
    high = [rec("v3_high", s, [("CONFLICT", 0.8, 1), ("PURSUE", 0.6, 3)]) for s in SEEDS]
    assert checks.v3(low + high, BENCH)["pass"]
    flat = [rec("v3_high", s, [("CONFLICT", 0.8, 1)]) if s <= 3 else rec("v3_high", s, []) for s in SEEDS]
    low2 = [rec("v3_low", s, [("DISTANCE", 0.5, 1)]) for s in SEEDS]
    assert not checks.v3(low2 + flat, BENCH)["pass"]
    failed = [rec("v3_high", s, [], ok=False) for s in SEEDS]
    assert not checks.v3(low + failed, BENCH)["pass"]


def test_r7_3_v3_reads_summed_intensity_not_the_count():
    low = [rec("v3_low", s, [("PURSUE", 0.4, 1), ("PURSUE", 0.4, 3)]) for s in SEEDS]
    high = [rec("v3_high", s, [("PURSUE", 0.7, 1), ("CONFLICT", 0.6, 3)]) for s in SEEDS]
    out = checks.v3(low + high, BENCH)
    assert out["pass"] and out["count_wins"] == 0


@pytest.mark.parametrize("lo_arm, hi_arm", [("v4_low", "v4_high"), ("v4w_low", "v4w_high")])
def test_v4_compares_the_share_of_reactive_impulses_held_back(lo_arm, hi_arm):
    sp, c, s_ = ("ravi", "marta"), ("CONFLICT", 0.7, 2), ("STAY-IN-CONTACT", 0.5, 2)
    # low: 1 of 3 reactive impulses held back; high: 1 of 2. Held-back STAY-IN-CONTACT is not an impulse counted.
    low = [rec(lo_arm, s, [c, c], sp, "ravi", held=[c, s_, s_]) for s in SEEDS]
    high = [rec(hi_arm, s, [c], sp, "ravi", held=[c]) for s in SEEDS]

    def v4(ps):
        return checks.v4(ps, BENCH, lo_arm, hi_arm)
    assert v4(low + high)["pass"] and v4(low + high)["seeds"][1] == ((1, 3), (1, 2))
    assert not v4([dict(p, arm=hi_arm) for p in low] + [dict(p, arm=lo_arm) for p in high])["pass"]
    none = [rec(hi_arm, s, [], sp, "ravi") for s in SEEDS[:SPARE + 1]] + high[SPARE + 1:]
    assert v4(low + none)["pass"]  # none at the higher level, some at the lower: a pass (T-343)
    calm = [rec(lo_arm, s, [], sp, "ravi") for s in SEEDS] + [rec(hi_arm, s, [], sp, "ravi") for s in SEEDS]
    assert not v4(calm)["pass"]  # none at the lower level: nothing to compare, the seed does not pass


def test_v5a_reads_the_opening_act_and_passes_only_in_most_seeds():
    sp = ("ana", "marta")
    # opening turn 2 reactive; a later, more intense reconciliation does not count (owner, T-318)
    good = [rec("v5a", s, [("STAY-IN-CONTACT", 0.3, 2), ("CONFLICT", 0.6, 2), ("STAY-IN-CONTACT", 0.9, 6)], sp)
            for s in SEEDS]
    assert checks.v5a(good, BENCH)["pass"]
    def calm(n):  # the last n seeds open calmly, with a later conflict that does not count
        return good[:-n] + [rec("v5a", s, [("STAY-IN-CONTACT", 0.5, 2), ("CONFLICT", 0.9, 4)], sp) for s in SEEDS[-n:]]
    assert checks.v5a(calm(SPARE), BENCH)["pass"]
    assert not checks.v5a(calm(SPARE + 1), BENCH)["pass"]
    assert not checks.v5a(good[:-(SPARE + 1)], BENCH)["pass"]  # a missing seed is not reactive


def test_v6_reads_calm_seeds_and_the_repertoire_cap():
    sp = ("ana", "marta")
    calm = [rec("v6", s, [("STAY-IN-CONTACT", 0.6, 2), ("DISTANCE", 0.4, 4)], sp) for s in SEEDS]
    assert checks.v6(calm, BENCH)["pass"]
    hot = [rec("v6", s, [("CUTOFF", 0.9, 2), ("DISTANCE", 0.4, 4)], sp) for s in SEEDS[:SPARE + 1]] + calm[SPARE + 1:]
    assert not checks.v6(hot, BENCH)["pass"]
    narrow = [rec("v6", s, [("STAY-IN-CONTACT", 0.6, 2)], sp) for s in SEEDS]
    result = checks.v6(narrow, BENCH)
    assert result["calm"] == len(SEEDS) and result["shares"] == {"marta": 1.0} and not result["pass"]


def test_kappa_on_a_known_table():
    a = ["X"] * 20 + ["X"] * 5 + ["Y"] * 10 + ["Y"] * 15
    b = ["X"] * 20 + ["Y"] * 5 + ["X"] * 10 + ["Y"] * 15
    assert checks.kappa(a, b) == pytest.approx(0.4)
    assert checks.kappa(["A", "B"], ["A", "B"]) == 1.0


def test_failed_turns_and_partial_rounds_are_read_honestly():
    low = [rec("v3_low", s, [("STAY-IN-CONTACT", 0.5, 1)]) for s in SEEDS]
    high = [rec("v3_high", s, [("CONFLICT", 0.8, 1)], turns=[{"person": "marta", "held_back": "",
                                                               "failed": s <= SPARE + 1}]) for s in SEEDS]
    assert checks.v3(low + high, BENCH)["seeds"][1] is None and not checks.v3(low + high, BENCH)["pass"]
    with pytest.raises(ValueError):
        checks.rounds({"round": "r1", "complete": False, "error": "BudgetStop", "plays": low})
    side = [rec("v6", s, [("STAY-IN-CONTACT", 0.9, 2), ("CONFLICT", 0.4, 4)], ("ana", "marta")) for s in SEEDS]
    assert checks.v6(side, BENCH)["calm"] == 0


def test_sheets_round_trip_and_score(tmp_path):
    import csv
    import json

    names = {"marta": "Marta", "nadia": "Nadia", "ana": "Ana"}
    plays = []
    for arm, sp in (("v3_low", ("marta", "nadia")), ("m7", ("ana", "marta", "nadia"))):
        for s in (1, 2):
            turns = [{"turn": i + 1, "person": sp[i % len(sp)], "says": f"{sp[i % len(sp)]} line {i}", "does": "stay",
                      "fixed": False, "failed": False, "held_back": ""} for i in range(6)]
            p = rec(arm, s, [("CONFLICT", 0.8, 1)], sp, sp[0], turns)
            p["judge"] = {"ok": True, "turns": {str(t["turn"]): t["turn"] != 2 for t in turns}}
            plays.append(p)
    out = tmp_path / "bench" / "r1-x"
    got = checks.write_sheets(plays, BENCH, names, out)
    assert got["excerpts"] == 6 and got["short"] == []
    key = json.loads((out / "sheet_key.json").read_text())

    def fill(name, col, answer):
        with open(out / name, newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            r[col] = answer(r)
        with open(out / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    fill("v1_excerpts.csv", "your_match", lambda r: names[key["excerpts"][r["id"]]])
    fill("v1_turns.csv", "your_in_character", lambda r: "yes" if key["turns"][r["id"]] else "no")
    fill("v8_turns.csv", "your_kind", lambda r: key["v8_turns"][r["id"]]["main"])
    scored = checks.score_sheets(out, BENCH)
    assert scored["V1"]["right"] == 6 and scored["V1"]["agree"] == scored["V1"]["rated"] == got["turns"]
    assert scored["V8"]["kappa"] == 1.0 and scored["V8"]["coded"] == got["v8_turns"] == 4
    with open(out / "v1_excerpts.csv", newline="") as f:  # each excerpt is its keyed person's own words only
        assert all(all(x.startswith(key["excerpts"][r["id"]] + " line") for x in r["excerpt"].split(" / "))
                   for r in csv.DictReader(f))


def test_v8_items_are_turns_with_the_turns_own_kinds(tmp_path):
    """Owner, 2026-12-21: V8 codes one turn toward one target; the mediator's kind is that turn's strongest act, not
    the scene's, and the owner's second kind counts toward the reported overlap."""
    import csv
    import json

    names = {"ana": "Ana", "marta": "Marta", "nadia": "Nadia"}
    aimed = ["Marta", "Ana", "everyone", "Marta", "", "Ana"]
    who = ["ana", "marta", "ana", "nadia", "marta", "nadia"]
    turns = [{"turn": i + 1, "person": who[i], "says": f"{who[i]} line {i + 1}" if i < 5 else "", "does": "stay",
              "aimed_at": aimed[i], "fixed": False, "failed": False, "held_back": ""} for i in range(6)]
    act = [{"kind": k, "intensity": x, "turn": t, "position": False} for k, x, t in
           (("CONFLICT", 0.3, 1), ("PURSUE", 0.7, 1), ("CONFLICT", 0.9, 3))]
    coding = {"ok": True, "pairs": {"ana>marta": {"acts": act, "held_back": []},
                                    "marta>ana": {"acts": [{"kind": "STAY-IN-CONTACT", "intensity": 0.4, "turn": 2,
                                                            "position": False}], "held_back": []}}}
    play = {"arm": "m7", "seed": 1, "scene": "S7", "probe_person": "ana", "speakers": ["ana", "marta", "nadia"],
            "turns": turns, "codings": [coding, coding], "judge": {"ok": True, "turns": {}}}
    items, skipped = checks.turn_items([play], names)
    got = {(r["turn"]["turn"], r["target"]): r["codings"][0] for r in items}
    assert skipped == 2  # turn 5 has no act and no one person it was aimed at; turn 6 shows others nothing
    assert got == {(1, "marta"): {"main": "PURSUE", "kinds": ["PURSUE", "CONFLICT"]},
                   (2, "ana"): {"main": "STAY-IN-CONTACT", "kinds": ["STAY-IN-CONTACT"]},
                   (3, "marta"): {"main": "CONFLICT", "kinds": ["CONFLICT"]},
                   (4, "marta"): {"main": "NONE", "kinds": []}}
    out = tmp_path / "bench" / "r1-x"
    checks.write_sheets([play], BENCH, names, out)
    whole = json.loads((out / "sheet_key.json").read_text())
    key = whole["v8_turns"]
    assert {(k["play"], k["turn"], k["target"]) for k in key.values()} == {("m7-1", t, x) for t, x in got}
    moved = dict(whole, v8_turns={i: dict(k, turn=k["turn"] + 1) for i, k in key.items()})
    (out / "sheet_key.json").write_text(json.dumps(moved))  # a key whose turns no longer line up is refused
    with pytest.raises(ValueError, match="differs from the saved key"):
        checks.write_sheets([play], BENCH, names, out)
    (out / "sheet_key.json").write_text(json.dumps(whole))
    with open(out / "v8_turns.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    first = next(r for r in rows if r["turn"] == "1")
    assert first["before"] == "(the scene opens)" and "ana line 1" in first["said"] and first["target"] == "Marta"
    assert "ana line 1" in next(r for r in rows if r["turn"] == "2")["before"]
    for r in rows:  # the owner reads turn 1 the other way round: an edge first, the pursuit second
        r["your_kind"], r["your_also"] = (("CONFLICT", "PURSUE") if r["turn"] == "1"
                                          else (key[r["id"]]["main"], ""))
    with open(out / "v8_turns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    v8 = checks.score_sheets(out, BENCH)["V8"]
    assert v8["kappa"] < 1.0 and v8["theirs_in_yours"] == v8["yours_in_theirs"] == v8["coded"] == 4


def test_review_shows_every_layer_of_a_turn():
    from experiments.virtual_family.review import review_text

    first = {"thought": "FIRST-THOUGHT", "says": "FIRST-SAYS", "does": "stay", "aimed_at": "Ana"}
    t2 = {"turn": 2, "person": "marta", "first": first, "decision": "change", "thought": "THOUGHT", "says": "SAYS",
          "does": "stay", "aimed_at": "Ana", "held_back": "HELD", "failed": False, "fixed": False}
    play = rec("v5a", 1, [("CONFLICT", 0.6, 2), ("PURSUE", 0.4, 4)], ("ana", "marta"), turns=[t2])
    play.update(scene="S3", variant="gate", probe="anxiety.high", end="turns", judge={"ok": True, "turns": {"2": True}})
    text = review_text([play], {"ana": "Ana", "marta": "Marta"})
    for part in ("FIRST-THOUGHT", "FIRST-SAYS", "change", "THOUGHT", "SAYS", "HELD", "in character", "CONFLICT 0.6"):
        assert part in text, part
    assert "PURSUE" not in text  # a later turn's act is not shown under this turn


def test_sheets_give_context_without_naming_the_speaker_and_keep_filled_cells(tmp_path):
    import csv

    names = {"bruno": "Bruno", "ana": "Ana", "marta": "Marta", "nadia": "Nadia"}
    plays = []
    for arm, scene, sp in (("m4", "S4", ("bruno", "ana")), ("m7", "S7", ("ana", "marta", "nadia"))):
        turns = [{"turn": i + 1, "person": sp[i % len(sp)], "says": f"{sp[i % len(sp)]} line {i}",
                  "does": "leave" if i == 3 else "stay", "aimed_at": "everyone", "fixed": False, "failed": False,
                  "held_back": ""} for i in range(6)]
        p = rec(arm, 1, [], sp, sp[0], turns)
        p.update(scene=scene, judge={"ok": True, "turns": {str(t["turn"]): True for t in turns}})
        plays.append(p)
    out = tmp_path / "bench" / "r1-x"
    checks.write_sheets(plays, BENCH, names, out)

    def read(name):
        with open(out / name, newline="") as f:
            return list(csv.DictReader(f))

    for r in read("v1_excerpts.csv"):
        speaker = r["excerpt"].split(" line")[0]
        assert names[speaker] not in r["scene"] + r["to"]
    rows = {(r["play"], int(r["turn"])): r for r in read("v1_turns.csv")}
    six = rows[("m7-1", 6)]  # Ana left at turn 4, so she is not present at turn 6
    assert six["present"] == "Marta, Nadia" and six["before"] == 'Marta: "marta line 4"' and six["to"] == "everyone"
    assert rows[("m7-1", 5)]["before"] == 'Ana: "ana line 3" (leave)'
    assert rows[("m4-1", 1)]["before"] == "(the scene opens)"
    readme = (out / "README_sheets.md").read_text()
    assert all(f"`{g['kind']}`" in readme for g in load_guide())
    filled = read("v1_turns.csv")
    filled[0]["your_in_character"] = "Y"
    with open(out / "v1_turns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filled[0]))
        w.writeheader()
        w.writerows(filled)
    assert checks.write_sheets(plays, BENCH, names, out)["kept"] == 1
    assert read("v1_turns.csv")[0]["your_in_character"] == "Y"
