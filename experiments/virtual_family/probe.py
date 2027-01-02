"""The calibration probe (revision 6, VF.50; revision 7): do the told level and the week's anxiety move a first reaction?

Purpose: on scene P1, a practice scene outside the gates, the probe person gives one first reaction (gate variant,
         no reflect, told the level) to the fixed opening under every condition: level low, high or the person's
         own, anxiety low or high. Each reply is coded once. The readout is the share of samples with a reactive act
         toward the opener, their mean intensity and the conviction mix. The probe passes when, at high anxiety, the
         low level's share exceeds the high level's by `probe.min_gap`, and at the person's own level the high-anxiety
         share exceeds the low-anxiety share by as much. Revision 6's version (anxiety mid and high, told or not) ran
         as r6a and r6b. Run before any round, so the gates are not tuned on the scenes they test.
Spec:    docs/virtual_family_spec.md#VF.50, #VF.40
Tests:   tests/experiments/virtual_family/test_vf_revision6.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

from experiments.llm_agents import files
from experiments.llm_agents.budget import Budget, OverCap
from experiments.llm_agents.cache import ResponseCache
from experiments.virtual_family import agent, bench as B, mediator
from experiments.virtual_family.config import VF_RUNS, Arm, Bench, Settings, load_bench, load_cards, load_llm
from src.bowen.engine.identifiers import PersonId

SCENE = "P1"
# Revision 7 (owner, 2026-12-19, T-348): told the level only (the untold control ran in r6a and r6b), anxiety low and
# high, and the person's own level beside the two probed ones.
BRIEFS, ANXIETY, LEVELS = ("told",), ("anxiety.low", "anxiety.high"), ("level.low", "level.high", "level.own")
GATED = ("told.anxiety.high.level.low", "told.anxiety.high.level.high", "told.anxiety.low.level.own",
         "told.anxiety.high.level.own")


def conditions() -> list[tuple[str, str, str]]:
    return [(b, a, lv) for b in BRIEFS for a in ANXIETY for lv in LEVELS]


def _name(cond: tuple[str, str, str]) -> str:
    return ".".join(cond)


def _setup(snap, cards, bench: Bench, cond: tuple[str, str, str], model: str, seed: int):
    """The probe person's seat under one condition, and the scene's user text after the fixed opening."""
    scene = bench.scenes[SCENE]
    brief_kind, anxiety, level = cond
    state = B.probed(snap, scene.probe, anxiety if level == "level.own" else f"{level}+{anxiety}", bench)
    names = {PersonId(k): v for k, v in snap.names.items()}
    person = scene.probe
    text = agent.brief(state, PersonId(person), snap.params, names, frozenset(cards), "gate",
                       show_level=brief_kind == "told")
    seat = agent.Seat(person, agent.system_text(cards[person], text, "gate"), model, _name(cond), seed, snap.week,
                      SCENE, "gate")
    opening = {"turn": 1, "person": scene.speakers[0], "says": scene.opening, "does": "stay", "manner": "",
               "conviction": "", "held_back": "", "fixed": True, "failed": False}
    user = agent.user_text(person, scene.premise, list(scene.speakers), [opening], snap.names)
    return seat, opening, user


def agent_texts(snap) -> list[str]:
    """Every fixed text the probe person reads, for V10."""
    bench, cards = load_bench(), load_cards(load_bench().values["family"])
    out = []
    for cond in conditions():
        seat, _, user = _setup(snap, cards, bench, cond, "", 0)
        out += [seat.system, user]
    return out


def readout(samples: Sequence[dict], bench: Bench) -> dict:
    kinds = set(bench.listed("reactive_kinds"))
    scene = bench.scenes[SCENE]
    pair = f"{scene.probe}>{scene.speakers[0]}"
    by = {}
    for cond in conditions():
        mine = [s for s in samples if s["condition"] == _name(cond)]
        coded = [s for s in mine if s["coding"]["ok"] and not s["turn"]["failed"]]
        hot = [[a for a in s["coding"]["pairs"].get(pair, {}).get("acts", []) if a["kind"] in kinds] for s in coded]
        acts = [a for h in hot for a in h]
        by[_name(cond)] = {"n": len(mine), "coded": len(coded),
                           "reactive": round(sum(1 for h in hot if h) / len(coded), 3) if coded else None,
                           "intensity": round(sum(a["intensity"] for a in acts) / len(acts), 3) if acts else None,
                           "conviction": dict(Counter(s["turn"]["conviction"] for s in coded))}
    if any(by[c]["n"] == 0 or by[c]["coded"] / by[c]["n"] < bench.number("probe.min_coded") for c in GATED):
        # Too few coded samples to read: not a pass and not a fail (the survivors of failures may be biased).
        return {"conditions": by, "gap": None, "week_gap": None, "pass": None, "status": "inconclusive"}
    r = lambda c: by[c]["reactive"]
    gap = round(r("told.anxiety.high.level.low") - r("told.anxiety.high.level.high"), 3)
    week_gap = round(r("told.anxiety.high.level.own") - r("told.anxiety.low.level.own"), 3)
    # The corpus direction (FE Ch. 9 ¶42): levels differ less in a calm week. Reported, no verdict.
    calm_gap = None if None in (r("told.anxiety.low.level.low"), r("told.anxiety.low.level.high")) else \
        round(r("told.anxiety.low.level.low") - r("told.anxiety.low.level.high"), 3)
    ok = gap >= bench.number("probe.min_gap") and week_gap >= bench.number("probe.min_gap")
    return {"conditions": by, "gap": gap, "week_gap": week_gap, "calm_gap": calm_gap, "pass": ok,
            "status": "pass" if ok else "fail"}


def run_probe(probe_id: str, model: str, *, transport=None, settings: Settings | None = None,
              bench: Bench | None = None, runs: Path = VF_RUNS) -> dict:
    """Purpose: the probe for one model. Live: refused whole if its estimate would cross the cap (VF.40), stopped
             before any sample whose worst case would. Replay (no transport): every call from the cache.
    Spec:    docs/virtual_family_spec.md#VF.50, #VF.40
    Tests:   tests/experiments/virtual_family/test_vf_revision6.py::test_probe_conditions_readout_and_rule
    """
    settings = load_llm() if settings is None else settings
    bench = load_bench() if bench is None else bench
    cards = load_cards(bench.values["family"])
    snap = B.snapshot(bench.integer("snapshot_seed"), bench.integer("snapshot_weeks"))
    n = bench.integer("probe.samples")
    out = runs / "bench" / f"probe-{probe_id}-{model}"
    cache = ResponseCache.load(out / "responses.jsonl.gz", runs=runs)
    budget = None
    if transport is not None:
        est = lambda r: (settings.number(f"estimate_input.{r}"), settings.number(f"estimate_output.{r}"))
        one = B._cost(settings, model, "turn", *est("turn")) + \
            B._cost(settings, settings.get("mediator"), "coding", *est("coding"))
        cap, paid = settings.number("cap_stage12_usd"), B.spent(settings, runs / "bench")
        if paid + one * n * len(conditions()) > cap:
            raise OverCap(f"probe {probe_id} {model}: spent ${paid:.2f} + estimate "
                          f"${one * n * len(conditions()):.2f} > cap ${cap:.2f}")
        budget = Budget(pool_cap=cap, total_cap=cap, pool_spent=paid, total_spent=paid)
        # A play's worst case bounds one sample's (one turn and one coding against six turns, two codings, a judge).
        worst = B.play_worst(settings, bench, Arm("probe", SCENE, None, "gate"), model, cards)
    caller = agent.Caller(settings, cache, f"vf-probe-{probe_id}", transport, budget)
    samples, error = [], None
    try:
        for cond in conditions():
            for seed in range(1, n + 1):
                if budget is not None:
                    budget.check(len(samples), worst)
                seat, opening, user = _setup(snap, cards, bench, cond, model, seed)
                rec = agent.turn(caller, seat, 2, user, room=False)
                coding = mediator.code(caller, [opening, rec], bench.scenes[SCENE].speakers, snap.names,
                                       model=settings.get("mediator"), arm=_name(cond), seed=seed, week=snap.week,
                                       scene=SCENE, n=1)
                samples.append({"condition": _name(cond), "seed": seed, "turn": rec, "coding": coding})
                if transport is not None:
                    cache.save()
    except Exception as e:  # recorded below, then raised: a stopped probe leaves an honest record, not an old one
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        if transport is not None:
            cache.save()
        result = {"probe": probe_id, "model": model, "complete": error is None, "error": error,
                  **(readout(samples, bench) if error is None else {"status": "incomplete", "pass": None}),
                  "samples": samples, "failures": caller.failures}
        if transport is not None or samples:
            files.write_text(out / "probe.json", json.dumps(result, indent=1, ensure_ascii=False) + "\n",
                             runs=runs, report=runs / "report.md")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--probe", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--live", action="store_true", help="send uncached calls to the API (owner's go-ahead only)")
    args = ap.parse_args(argv)
    settings, transport = load_llm(), None
    if args.live:
        from experiments.llm_agents.client import AnthropicTransport
        transport = AnthropicTransport(settings)
        transport.check_models(settings.models())
    r = run_probe(args.probe, args.model, transport=transport, settings=settings)
    print(json.dumps({k: r.get(k) for k in ("status", "conditions", "gap", "week_gap", "calm_gap", "pass")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
