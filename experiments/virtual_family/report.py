"""The Stage 2 report, and each run's transcript and family diagram: generated, never hand-written.

Purpose: read the finished runs, replay each (VF.38), and write the gate's verdicts, each readout's direction between arms
         beside the repeat spread, and what each run cost (VF.36, VF.39). Every output opens with VF.5's framing.
         Readouts come from the engine's log; nothing said in a transcript stands in for the engine's state (T-325).
Spec:    docs/virtual_family_spec.md#VF.5, #VF.36, #VF.39; docs/plan_vf_stage2.md#2 (step 7)
Tests:   tests/experiments/virtual_family/test_vf_report.py

    python3 -m experiments.virtual_family.report
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Mapping, Sequence

from experiments.llm_agents import files
from experiments.virtual_family import agent, harness, scheduler, year_checks
from experiments.virtual_family.config import VF_RUNS, FamilyTest, load_cards, load_llm, load_prompts, load_test
from src.bowen.engine.log_records import LogHeader
from tools.famdiag_export import Run as DiagramRun, build_diagram, load_mapping

DONE = (harness.COMPLETE, harness.INVALID)


def table(head: Sequence[str], rows: Sequence[Sequence]) -> str:
    def cell(x):
        return f"{x:.3g}" if isinstance(x, float) else str(x)
    return "\n".join(["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
                     + ["| " + " | ".join(map(cell, r)) + " |" for r in rows])


def transcript(run: Mapping, weeks: Sequence[Mapping], names: Mapping[str, str], p: Mapping[str, str]) -> str:
    """Every scene as it was heard, by week. Thoughts stay in the sidecar."""
    out = [f"# Transcript of {run['run_id']}", f"> {p['report.framing']}"]
    for w in weeks:
        out.append(f"## Week {w['week'] + 1}")
        for s in w["scenes"]:
            seen = f"; {', '.join(names[q] for q in s['witnesses'])} there too" if s["witnesses"] else ""
            first = s["speakers"][0]
            out.append(f"**{', '.join(names[q] for q in s['speakers'])}**{seen}. *{names[first]}: {s['premises'][first]}*")
            out.append("\n".join(f"- {x}" for t in s["turns"] for x in agent.line(t, names, p)))
        if w["dropped"]:
            out.append(f"{len(w['dropped'])} more wanted to talk; there was no room in the week.")
    return "\n\n".join(out) + "\n"


def diagram(played: harness.Played, p: Mapping[str, str]) -> dict:
    """The family diagram of one run, by the engine's own exporter, labelled as this arm's."""
    rid, rec, mapping = played.record["run_id"], played.record, load_mapping()
    header = LogHeader(
        seed=rec["seed"], config_hash=rec["test_hash"], spec_revision="73", instance_id="phase_c", activation_component="",
        activation_version="", visibility_component="", visibility_version="", activation_regime="",
        constants_frozen_at=None, constant_changed_after_freeze=())
    held = played.held[mapping.block_weeks - 1::mapping.block_weeks]
    out = build_diagram(DiagramRun([header, *played.run.records], held, len(held) * mapping.block_weeks), mapping,
                        rec["seed"])
    note = out["pageNotes"][0]
    note["text"] = f"{p['report.framing']} " + note["text"].replace("M11.C.1 baseline", f"virtual family {rid}")
    out["fileMeta"] = {"fileName": f"{rid}.json", "displayName": f"Virtual family — {rid}"}
    return out


def _directions(base, other, test: FamilyTest, label: str) -> list[str]:
    found = year_checks.compare(base, other, test)
    acts = lambda runs: ", ".join(str(r["outcomes"].get("entered", 0)) for r in runs if r["repeat"] == 1)  # noqa: E731
    rows = [(k, v["spread"], ", ".join(f"{g:+.3g}" for g in v["gaps"].values()), v["above"], v["below"],
             f"base {v['holds']}" if v["holds"] else "none") for k, v in found.items()]
    held = sum(1 for v in found.values() if v["holds"])
    return [f"## The base against {label}",
            f"{held} of {len(found)} readouts differ in one direction beyond the repeat spread in at least "
            f"{test.integer('most')} of {len(test.listed('seeds'))} seeds. Acts entered, by seed: base {acts(base)}; "
            f"{label} {acts(other)}. An arm that simply does more will show more of everything."
            + (" The blind arm withholds the brief and the felt change; its reflect gate still reads the engine's level, so "
               "the arms differ only in what the agents are told." if label == "blind" else ""),
            table(("Readout", "Repeat spread", "Base minus other, by seed", "Seeds above", "Seeds below", "Direction"), rows)]


def _ties(runs, cars) -> str:
    """What the base's first runs show on each tie, side by side, with no single score (T-360)."""
    scenes, acts, weeks, ends = Counter(), Counter(), {}, {}
    key = lambda a, b: "~".join(sorted((a, b)))  # noqa: E731
    for r in runs:
        for w in cars[r["run_id"]]:
            for s in w["scenes"]:
                if s["kind"] != scheduler.UNANSWERED:
                    scenes.update({key(a, b) for i, a in enumerate(s["speakers"]) for b in s["speakers"][i + 1:]})
            acts.update(key(e["actor"], e["target"]) for e in w["entries"] if e["outcome"] == "entered")
        for week in r["patterns_by_week"]:
            for pattern, subject in week:
                weeks.setdefault(subject, Counter())[pattern] += 1
        for tie, state in r["summary"]["ties"].items():
            ends.setdefault(tie, Counter())[state] += 1
    said = lambda c: ", ".join(f"{k} {n}" for k, n in sorted(c.items())) or "none"  # noqa: E731
    rows = [(tie, scenes[tie], acts[tie], said(weeks.get(tie, {})), said(ends[tie])) for tie in sorted(ends)]
    rows += [(t, "", "", said(c), "") for t, c in sorted(weeks.items()) if t not in ends]
    rows += [(t, n, "no tie in the engine", "", "") for t, n in sorted(scenes.items()) if t not in ends]
    return table(("Tie", "Scenes together", "Acts entered", "Weeks in each pattern", "State at the end, runs"), rows)


def report(test: FamilyTest, runs: Path = VF_RUNS, ratings: Mapping | None = None) -> str:
    """Purpose: the report's text, from the written runs; each run is replayed first, and one that does not replay fails
             the gate. Runs the gate needs and does not have are named, and the gate is then not passed.
    Spec:    docs/virtual_family_spec.md#VF.36, #VF.39
    Tests:   tests/experiments/virtual_family/test_vf_report.py::test_vf39_report_opens_with_the_framing_and_reads_the_runs
    """
    p, root = load_prompts(), runs / "stage2"
    names = {k: c.name for k, c in load_cards(test.values["family"]).items()}
    found, cars, broken, absent = [], {}, [], []
    wanted = [harness.run_id(*w) for w in harness.gate_set(test)]
    extra = sorted(x.parent.name for x in root.glob("*-s*-r*/run.json") if x.parent.name not in wanted)
    where = dict(runs=runs, report=runs / "report.md")
    for rid in wanted + extra:
        path = root / rid / "run.json"
        r = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
        if r is None or r["status"] not in DONE or r["weeks_planned"] != test.integer("weeks"):
            if rid in wanted:
                absent.append(f"{rid} ({'not run' if r is None else r['status']}, {0 if r is None else r['weeks_completed']} weeks)")
            continue
        why, played = harness.replay(root / rid, test, runs)
        why = why or harness.stale(r, test, load_llm())
        if why:
            broken.append(why)
            continue
        found.append(r)
        cars[rid] = played.weeks
        files.write_text(root / rid / "transcript.md", transcript(r, played.weeks, names, p), **where)
        files.write_text(root / rid / "diagram.json", json.dumps(diagram(played, p), indent=1, ensure_ascii=False) + "\n", **where)
    of = lambda arm: [r for r in found if r["arm"] == arm]  # noqa: E731
    base = of(test.base.name)
    first = [r for r in base if r["repeat"] == 1]
    checks = [year_checks.v2(base, test), year_checks.v5b(base, test), year_checks.v7(base, cars, test),
              year_checks.patterns_vary(base, {s: harness.quiet_patterns(test, s) for s in {r["seed"] for r in base}})]
    if ratings is not None:
        checks.append(year_checks.v9(json.loads((root / "v9" / "key.json").read_text(encoding="utf-8")), ratings))
    invalid = [r["run_id"] for r in found if r["status"] == harness.INVALID]
    whole = not absent and not broken and not invalid
    verdict = {True: "pass", False: "fail"}
    needed = sum(1 for a, _, _ in harness.gate_set(test) if a == test.base.name)
    short = f"not complete ({len(base)} of {needed} runs)" if len(base) < needed else None
    detail = {"V2": lambda c: f"{len(c['contradictions'])} contradictions, {len(c['failed'])} failed or missing; "
                                f"{len(c['holds'])} about what a person holds to, not in the verdict",
              "V5b": lambda c: f"conflict above zero in {c['wins']} seeds",
              "V7": lambda c: f"{sum(x['mentions'] for x in c['runs'].values())} mentions, "
                              f"{sum(len(x['leaks']) for x in c['runs'].values())} with no path, "
                              f"{sum(len(x['unread']) for x in c['runs'].values())} weeks not read",
              "patterns": lambda c: f"fewest patterns in a run: {min((len(v) for v in c['runs'].values()), default=0)}; fewest "
                                    f"that a family doing nothing lacks: {min((len(v) for v in c['made'].values()), default=0)}",
              "V9": lambda c: f"higher for {c['wins']} of {len(c['means'])} raters"}
    rows = [("Every run completes, is valid and replays", verdict[whole],
             f"{len(found)} read; missing {len(absent)}, not replaying {len(broken)}, invalid {len(invalid)}")]
    rows += [(c["check"], short or verdict[c["pass"]], detail[c["check"]](c)) for c in checks]
    if ratings is None:
        rows.append(("V9", "not rated", "waits for three raters"))
    out = ["# Virtual family, Stage 2: one family over a year", f"> {p['report.framing']}",
           "Generated by `experiments/virtual_family/report.py` from the runs; do not edit.", "## The gate",
           table(("Check", "Verdict", "Detail"), rows)]
    for title, items in (("Missing runs", absent), ("Runs that do not replay", broken), ("Invalid runs", invalid)):
        if items:
            out.append(f"{title}: {'; '.join(items)}.")
    against = checks[0]["contradictions"] + checks[0]["holds"]
    if against:
        out += ["Contradictions found by V2:", table(("Run", "Person", "Week", "Fact", "Answer"), [
            (c["run"], c["person"], c["week"], c["fact"], c["answer"]) for c in against])]
    if found:
        out.append(f"Players: {found[0]['model']}; coder: {found[0]['mediator']}.")
    out += ["Five seeds are weak replication. The seeds share the family, its events and its cards; they differ in the "
            "reflect draws, the order of scenes and the model's own sampling."]
    complete = {r["seed"] for r in first} == {r["seed"] for r in base if r["repeat"] == 2} and first
    for arm in test.arms:
        if arm != test.base.name and of(arm) and complete:
            out += _directions(base, of(arm), test, arm)
    if first:
        members = list(first[0]["summary"]["levels"]["start"])
        out += ["## Levels", "Start and end of the year, the base's first runs by seed. The basic level and the working level "
                "are two measures and are not combined.",
                table(("Person", "Basic", "Working"), [(names[m], *[
                    "; ".join(f"{r['summary']['levels']['start'][m][k]:.1f} to {r['summary']['levels']['end'][m][k]:.1f}"
                              for r in first) for k in ("basic", "working")]) for m in members if m in names]),
                "## Ties", "The base's first runs, summed.", _ties(first, cars)]
    bands = {a: Counter(q["band"] for r in of(a) for w in cars[r["run_id"]] for q in w["people"]) for a in test.arms if of(a)}
    out += ["## Anxiety bands", "The share of person-weeks in each band of the state brief.",
            table(("Arm", "low", "mid", "high"), [(a, *[f"{c[b] / c.total():.0%}" for b in ("low", "mid", "high")])
                                                 for a, c in bands.items()]),
            "## Runs", table(("Run", "Status", "Scenes", "Entered", "Other act on the tie", "Illegal", "No tie", "Failed",
                              "Calls", "Calls that failed", "$"), [
                (r["run_id"], r["status"], sum(len(w["scenes"]) for w in cars[r["run_id"]]),
                 *[r["outcomes"].get(k, 0) for k in ("entered", "other", "illegal", "no_tie", "failed")],
                 sum(r["calls"].values()), sum(r["failed_calls"].values()), f"{r['usd']:.2f}") for r in found]),
            f"Total ${sum(r['usd'] for r in found):.2f}."]
    return "\n\n".join(out) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ratings", type=Path, help="V9: a JSON file, rater -> transcript number -> 1 to 5")
    args = ap.parse_args(argv)
    ratings = json.loads(args.ratings.read_text(encoding="utf-8")) if args.ratings else None
    print(files.write_text(VF_RUNS / "stage2" / "report.md", report(load_test(), ratings=ratings), runs=VF_RUNS,
                           report=VF_RUNS / "report.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
