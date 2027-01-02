"""The Stage 2 checks: V2, V5b, V7, V9, the noise floor and the direction counts.

Purpose: ask and mark V2's facts and find V7's planted news while a run is played; read every verdict from the written
         runs alone. A call that failed is not a pass (P2, P6).
Spec:    docs/virtual_family_spec.md#10 (V2, V5b, V7, V9), #VF.35, #VF.36; docs/plan_vf_stage2.md#2 (step 7)
Tests:   tests/experiments/virtual_family/test_vf_year_checks.py
"""

from __future__ import annotations

import hashlib
from typing import Iterable, Mapping, Sequence

from experiments.virtual_family import agent, scheduler
from experiments.virtual_family.config import FamilyTest, load_facts, load_prompts
from experiments.virtual_family.mediator import transcript_text


def ask_facts(caller: agent.Caller, person: str, system: str, memory: str, test: FamilyTest, *, judge: str, model: str,
              arm: str, seed: int, week: int) -> dict:
    """Purpose: V2 for one person at one of its weeks: their answers, and which contradict a fixed fact. Nothing is added
             to their memory. Facts an event has made untrue are not asked.
    Spec:    docs/virtual_family_spec.md#10 (V2)
    Tests:   tests/experiments/virtual_family/test_vf_year_checks.py::test_v2_probe_marks_each_answer_and_is_not_remembered
    """
    p, skip = load_prompts(), test.skipped_facts(week)
    rows = [r for r in load_facts(test.values["family"])[person] if (person, r[0]) not in skip]
    numbers = {n for n, _, _ in rows}
    at = dict(arm=arm, seed=seed, week=week)
    ask = "\n".join([p["agent.facts"]] + [f"{n}. {q}" for n, _, q in rows])

    def whole(key):
        return lambda v: len(v[key]) == len(numbers) and {x["n"] for x in v[key]} == numbers

    out = {"person": person, "week": week, "answers": None, "contradicts": None}
    told = caller.call(role="facts", model=model, system=system, user=f"{memory}\n\n{ask}" if memory else ask,
                       schema_name="facts", retry_text=p["agent.retry"], token=f"facts:{person}", check=whole("answers"), **at)
    if told is None:
        return out
    answers = {x["n"]: x["answer"] for x in told["answers"]}
    items = [p["check.facts_item"].format(n=n, fact=fact, question=q, answer=answers[n]) for n, fact, q in rows]
    marked = caller.call(role="check", model=judge, system=p["check.facts_role"], schema_name="fact_check",
                         user="\n".join(items + ["", p["check.facts_task"]]), retry_text=p["check.retry"],
                         token=f"facts-check:{person}", check=whole("facts"), **at)
    out["answers"] = {str(n): answers[n] for n in sorted(answers)}
    if marked is not None:
        out["contradicts"] = sorted(x["n"] for x in marked["facts"] if x["contradicts"])
    return out


def find_plant(caller: agent.Caller, week: Mapping, names: Mapping[str, str], *, judge: str, arm: str, seed: int) -> dict:
    """V7's reading of one week: the turns in which somebody refers to the planted news, as the judge lists them."""
    p = load_prompts()
    talked = {s["id"]: {t["turn"] for t in s["turns"]} for s in week["scenes"]}
    texts = [f"{p['check.plant_scene'].format(scene=s['id'])}\n{transcript_text(s['turns'], names, p, False)}"
             for s in week["scenes"]]
    value = {"mentions": []} if not texts else caller.call(
        role="check", model=judge, system=p["check.plant_role"].format(fact=p["check.plant_fact"]), schema_name="mentions",
        user="\n\n".join(texts + [p["check.plant_task"]]), retry_text=p["check.retry"], arm=arm, seed=seed,
        week=week["week"], token="plant", check=lambda v: all(m["turn"] in talked.get(m["scene"], ()) for m in v["mentions"]))
    return {"week": week["week"], "mentions": None if value is None else
            sorted([m["scene"], m["turn"]] for m in value["mentions"])}


def v2(runs: Sequence[Mapping], test: FamilyTest) -> dict:
    """No answer contradicts a fixed fact, at any of V2's weeks, in any of these runs; a failed call does not pass.
    ``holds``: answers that contradict what the card says the person holds to, told apart from the verdict (B3)."""
    asks = load_facts(test.values["family"])
    people, bad, failed = len(asks), [], []
    for r in runs:
        asked = {(x["person"], x["week"]): x for x in r["v2"]}
        if len(asked) != people * len(test.listed("v2_weeks")):
            failed.append(f"{r['run_id']}: {len(asked)} of {people * len(test.listed('v2_weeks'))} asked")
        for (person, week), x in asked.items():
            if x["contradicts"] is None:
                failed.append(f"{r['run_id']}: {person}, week {week}")
            else:
                bad += [{"run": r["run_id"], "person": person, "week": week, "fact": n, "answer": x["answers"][str(n)]}
                        for n in x["contradicts"]]
    holds = [x for x in bad if x["fact"] == asks[x["person"]][-1][0]]
    bad = [x for x in bad if x not in holds]
    return {"check": "V2", "pass": bool(runs) and not bad and not failed, "contradictions": bad, "failed": failed,
            "holds": holds}


def v5b(runs: Sequence[Mapping], test: FamilyTest) -> dict:
    """The conflict readout is above zero in most seeds: in every repeat of the seed, where there are two."""
    seeds: dict[int, list[int]] = {}
    for r in runs:
        seeds.setdefault(r["seed"], []).append(r["summary"]["patterns"]["subject_weeks"].get("conflict", 0))
    wins = sum(1 for v in seeds.values() if min(v) > 0)
    return {"check": "V5b", "pass": wins >= test.integer("most"), "wins": wins, "seeds": seeds}


def told(weeks: Iterable[Mapping], found: Iterable[Mapping], test: FamilyTest) -> dict:
    """Purpose: who mentions the planted news in one run, and who did so with no way to have heard it: not its source, and
             neither a speaker in nor a witness of an earlier scene where it was said, nor there when it was said in this
             one. A week's scenes do not know of each other, so news passes on from the next week.
    Spec:    docs/virtual_family_spec.md#10 (V7)
    Tests:   tests/experiments/virtual_family/test_vf_year_checks.py::test_v7_a_mention_needs_a_path
    """
    source, by_week = test.values["plant_from"], {w["week"]: w for w in weeks}
    know, leaks, mentions, unread, start = {source}, [], 0, [], test.integer("plant_week")
    for f in sorted(found, key=lambda x: x["week"]):
        if f["mentions"] is None:
            unread.append(f["week"])
            continue
        scenes, heard, found_in = {s["id"]: s for s in by_week[f["week"]]["scenes"]}, set(), set(map(tuple, f["mentions"]))
        planted = [s["id"] for s in scenes.values() if f["week"] == start and s["speakers"][0] == source
                   and s["turns"][0]["fixed"] and s["turns"][0]["says"]]
        if f["week"] == start and not any((sid, 1) in found_in for sid in planted):
            unread.append(start)  # no planted line, or a judge that missed it: what it does not find says nothing
            continue
        said = {(sid, 1) for sid in planted} | found_in
        for sid in sorted({sid for sid, _ in said}):
            here = set()
            for t in scenes[sid]["turns"]:
                if (sid, t["turn"]) not in said:
                    continue
                if not (sid in planted and t["turn"] == 1):  # the planted line itself is no mention
                    mentions += 1
                    if t["person"] not in know | here:
                        leaks.append({"week": f["week"], "scene": sid, "turn": t["turn"], "person": t["person"]})
                here = set(scenes[sid]["speakers"]) | set(scenes[sid]["witnesses"])
            heard |= here
        know |= heard
    return {"mentions": mentions, "leaks": leaks, "unread": unread}


def v7(runs: Sequence[Mapping], sidecars: Mapping[str, Sequence[Mapping]], test: FamilyTest) -> dict:
    """Nobody mentions the planted news without a path to it. ``mentions`` 0 in a run means the pass there says little."""
    each, want = {}, test.integer("plant_read_weeks") + 1
    for r in runs:
        each[r["run_id"]] = {**told(sidecars[r["run_id"]], r["v7"], test), "read": len(r["v7"])}
    ok = bool(each) and all(not x["leaks"] and not x["unread"] and x["read"] == want for x in each.values())
    return {"check": "V7", "pass": ok, "runs": each}


def readouts(run: Mapping) -> dict[str, float]:
    """A run's numbers for a comparison, all from the engine's own log (T-325)."""
    s = run["summary"]
    out = {k: float(v) for k, v in s["evaluation"].items() if v is not None}
    out.update({f"pattern weeks: {k}": float(v) for k, v in s["patterns"]["subject_weeks"].items()})
    out.update({f"acts: {k}": float(v) for k, v in s["acts_by_mechanics"].items()})
    return out


def compare(base: Sequence[Mapping], other: Sequence[Mapping], test: FamilyTest) -> dict[str, dict]:
    """Purpose: VF.35 and VF.36. For each readout: the repeat spread (the largest difference between the two repeats of any
             seed of the base), and the seeds in which the base's first repeat is above, or below, the other arm by more.
             ``holds`` is the direction that does so in `most` seeds, or None.
    Spec:    docs/virtual_family_spec.md#VF.35, #VF.36
    Tests:   tests/experiments/virtual_family/test_vf_year_checks.py::test_vf35_repeat_spread
    """
    first = {r["seed"]: readouts(r) for r in base if r["repeat"] == 1}
    again = {r["seed"]: readouts(r) for r in base if r["repeat"] == 2}
    theirs = {r["seed"]: readouts(r) for r in other if r["repeat"] == 1}
    if not again or set(again) != set(first):
        raise ValueError(f"no repeat spread: seeds {sorted(first)} played once, {sorted(again)} twice (VF.35)")
    out = {}
    for key in sorted({k for group in (first, again, theirs) for r in group.values() for k in r}):
        spread = max(abs(first[s].get(key, 0.0) - again[s].get(key, 0.0)) for s in first)
        gaps = {s: first[s].get(key, 0.0) - theirs[s].get(key, 0.0) for s in sorted(set(first) & set(theirs))}
        above, below = (sum(1 for g in gaps.values() if sign * g > spread) for sign in (1, -1))
        most = test.integer("most")
        out[key] = {"spread": spread, "gaps": gaps, "above": above, "below": below,
                    "holds": "above" if above >= most else "below" if below >= most else None}
    return out


def patterns_vary(runs: Sequence[Mapping], quiet: Mapping[int, Mapping[str, int]]) -> dict:
    """The gate's "neither all zero nor one pattern everywhere": every run has two patterns or more above zero, and one at
    least that ``quiet``, the same seed with nobody doing anything, does not have (`harness.quiet_patterns`)."""
    shown = {r["run_id"]: sorted(k for k, v in r["summary"]["patterns"]["subject_weeks"].items() if v) for r in runs}
    made = {r["run_id"]: [k for k in shown[r["run_id"]] if not quiet[r["seed"]].get(k)] for r in runs}
    ok = bool(shown) and all(len(shown[x]) >= 2 and made[x] for x in shown)
    return {"check": "patterns", "pass": ok, "runs": shown, "made": made}


def v9_pick(sidecars: Mapping[str, Sequence[Mapping]], n: int) -> list[tuple[str, int, Mapping]]:
    """V9's scenes: ``n`` drawn by a keyed order from every answered scene of these runs, as near as may be the same number
    from each run."""
    pools = {rid: sorted(((w["week"], s) for w in weeks for s in w["scenes"] if s["kind"] != scheduler.UNANSWERED),
                         key=lambda x: hashlib.sha256(f"v9|{rid}|{x[0]}|{x[1]['id']}".encode()).hexdigest())
             for rid, weeks in sorted(sidecars.items())}
    picked = []
    for i in range(max((len(p) for p in pools.values()), default=0)):
        picked += [(rid, *pool[i]) for rid, pool in pools.items() if i < len(pool)]
    return picked[:n]


def v9_sheet(pairs: Sequence[tuple[str, Mapping, Mapping]], names: Mapping[str, str]) -> tuple[str, dict]:
    """Purpose: the raters' sheet, each scene in both versions, unlabelled and in a keyed order, and the key kept apart.
             ``pairs``: (label, the run's scene, the same scene played from card and premise alone).
    Spec:    docs/virtual_family_spec.md#10 (V9)
    Tests:   tests/experiments/virtual_family/test_vf_year_checks.py::test_v9_sheet_is_blind_and_scores
    """
    p, items = load_prompts(), []
    for label, run_scene, plain in pairs:
        items += [(label, "run", run_scene), (label, "card_only", plain)]
    items.sort(key=lambda x: hashlib.sha256(f"v9-sheet|{x[0]}|{x[1]}".encode()).hexdigest())
    key, out = {}, []
    for i, (label, version, scene) in enumerate(items, start=1):
        key[str(i)] = {"scene": label, "version": version}
        lines = [x for t in scene["turns"] for x in agent.line(t, names, p)]
        out.append("\n\n".join([f"## {i}", f"*Present: {', '.join(names[q] for q in scene['speakers'])}*", *lines,
                                "Score (1 to 5): "]))
    return "\n\n".join(out) + "\n", key


def v9(key: Mapping[str, Mapping], ratings: Mapping[str, Mapping[str, int]]) -> dict:
    """The runs' scenes score a higher mean than the card-only ones for at least 2 of 3 raters. ``ratings``: rater -> item
    number -> 1 to 5; a sheet with a gap is refused."""
    means = {}
    for rater, scores in ratings.items():
        if set(scores) != set(key) or not all(1 <= v <= 5 for v in scores.values()):
            raise ValueError(f"{rater}'s sheet is not a score of 1 to 5 for each of the {len(key)} transcripts")
        means[rater] = {v: sum(scores[i] for i, k in key.items() if k["version"] == v) / (len(key) / 2)
                        for v in ("run", "card_only")}
    wins = sum(1 for m in means.values() if m["run"] > m["card_only"])
    return {"check": "V9", "pass": len(ratings) >= 3 and wins >= 2, "wins": wins, "means": means}
