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


def turn(person, held):
    return {"person": person, "held_back": "about to shout" if held else ""}


def test_v4_passes_on_fewer_held_back_at_low_level_and_fails_otherwise():
    sp = ("ravi", "marta")
    low = [rec("v4_low", s, [], sp, "ravi", [turn("ravi", False)] * 3) for s in SEEDS]
    high = [rec("v4_high", s, [], sp, "ravi", [turn("ravi", True), turn("marta", True)]) for s in SEEDS]
    assert checks.v4(low + high, BENCH)["pass"]
    assert not checks.v4([dict(p, arm="v4_high") for p in low] + [dict(p, arm="v4_low") for p in high], BENCH)["pass"]
    assert checks.v4(low + high, BENCH)["seeds"][1] == (0, 1)  # the other speaker's held-back reactions not counted


def test_v4w_compares_the_share_of_reactive_impulses_held_back():
    sp, c, s_ = ("ravi", "marta"), ("CONFLICT", 0.7, 2), ("STAY-IN-CONTACT", 0.5, 2)
    # low: 1 of 3 reactive impulses held back; high: 1 of 2. Held-back STAY-IN-CONTACT is not an impulse counted.
    low = [rec("v4w_low", s, [c, c], sp, "ravi", held=[c, s_, s_]) for s in SEEDS]
    high = [rec("v4w_high", s, [c], sp, "ravi", held=[c]) for s in SEEDS]
    assert checks.v4w(low + high, BENCH)["pass"]
    assert checks.v4w(low + high, BENCH)["seeds"][1] == ((1, 3), (1, 2))
    swapped = [dict(p, arm="v4w_high") for p in low] + [dict(p, arm="v4w_low") for p in high]
    assert not checks.v4w(swapped, BENCH)["pass"]
    none = [rec("v4w_high", s, [], sp, "ravi") for s in SEEDS[:SPARE + 1]] + high[SPARE + 1:]
    assert not checks.v4w(low + none, BENCH)["pass"]  # no reactive impulse: no share, the seed does not pass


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


def test_failed_turns_partial_rounds_and_thought_only_holds_are_read_honestly():
    low = [rec("v3_low", s, [("STAY-IN-CONTACT", 0.5, 1)]) for s in SEEDS]
    high = [rec("v3_high", s, [("CONFLICT", 0.8, 1)], turns=[{"person": "marta", "held_back": "",
                                                               "failed": s <= SPARE + 1}]) for s in SEEDS]
    assert checks.v3(low + high, BENCH)["seeds"][1] is None and not checks.v3(low + high, BENCH)["pass"]
    with pytest.raises(ValueError):
        checks.rounds({"round": "r1", "complete": False, "error": "BudgetStop", "plays": low})
    hold = {"person": "ravi", "held_back": "", "decision": "hold"}
    assert checks.held_back(rec("v4_high", 1, [], ("ravi", "marta"), "ravi", [hold])) == 1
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
    fill("v8_exchanges.csv", "your_kind", lambda r: key["exchanges"][r["id"]])
    scored = checks.score_sheets(out, BENCH)
    assert scored["V1"]["right"] == 6 and scored["V1"]["agree"] == scored["V1"]["rated"] == got["turns"]
    assert scored["V8"]["kappa"] == 1.0 and scored["V8"]["coded"] == got["exchanges"]
    with open(out / "v1_excerpts.csv", newline="") as f:  # each excerpt is its keyed person's own words only
        assert all(all(x.startswith(key["excerpts"][r["id"]] + " line") for x in r["excerpt"].split(" / "))
                   for r in csv.DictReader(f))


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
    x = {r["play"]: r for r in read("v8_exchanges.csv")}["m4-1"]  # Bruno toward Ana, the scene in the row
    assert x["actor"] == "Bruno" and x["scene"] == BENCH.values["scene.S4.premise"]
    lines = x["transcript"].split("\n")
    assert len(lines) == 7 and lines[0].startswith(">> 1. Bruno") and lines[1].startswith("2. Ana")
    assert lines[0].endswith("[to everyone]") and "Ana leaves." in lines[4]
    filled = read("v1_turns.csv")
    filled[0]["your_in_character"] = "Y"
    with open(out / "v1_turns.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filled[0]))
        w.writeheader()
        w.writerows(filled)
    assert checks.write_sheets(plays, BENCH, names, out)["kept"] == 1
    assert read("v1_turns.csv")[0]["your_in_character"] == "Y"
