"""The Stage 1 scene bench: one engine snapshot, probed and briefed, never ticked; scenes played by agents.

Purpose: build the snapshot (VF.48), set a probe on a copy, play a scene turn by turn under VF.47 with VF.12's keyed
         reflect draw, code it twice and judge it, and run a round of arms under the dollar cap (VF.40). Without
         `--live` a round only replays its response cache (VF.38).
Spec:    docs/virtual_family_spec.md#VF.12, #VF.38, #VF.40, #VF.47, #VF.48; docs/plan_vf_stage1.md#2, #4
Tests:   tests/experiments/virtual_family/test_vf_bench.py

    python3 -m experiments.virtual_family.bench --round r1 --model claude-haiku-5-5            # replay only
    python3 -m experiments.virtual_family.bench --round r1 --model claude-haiku-5-5 --live     # owner's go-ahead only
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from experiments.llm_agents import files
from experiments.llm_agents.budget import Budget, OverCap, call_cost
from experiments.llm_agents.cache import ResponseCache
from experiments.llm_agents.source import build, execute
from experiments.virtual_family import agent, mediator
from experiments.virtual_family.config import (VF_RUNS, Arm, Bench, Card, Settings, load_bench, load_cards, load_guide,
                                               load_llm, load_prompts, load_schema, load_wording)
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.objects import SCALE_MAX, SCALE_MIN
from src.bowen.engine.observe import self_channel_weight
from src.bowen.engine.params import EngineParams
from src.bowen.engine.state import RunState

CODINGS = 2  # one coding for the checks, a second for V8's repeat kappa (plan §2)


@dataclass(frozen=True)
class Snapshot:
    state: RunState
    params: EngineParams
    names: Mapping[str, str]   # person id -> display name
    week: int


@functools.lru_cache(maxsize=2)
def snapshot(seed: int, weeks: int) -> Snapshot:
    """Purpose: the bench's one engine state (VF.48): the ensemble's A0 family on the reference policy, run in memory
             to ``weeks``. Callers copy it; nothing here or after ticks it.
    Spec:    docs/virtual_family_spec.md#VF.48
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf48_snapshot_is_never_ticked
    """
    run = execute(build("A0", seed, weeks), keep=False)
    names = {pid.value: name for pid, name in run.family.display_names.items()}
    return Snapshot(run.state, run.params, names, weeks)


def probed(snap: Snapshot, person: str | None, probe: str | None, bench: Bench) -> RunState:
    """The snapshot with the one declared field set on a copy of the probed person: acute anxiety (chronic plus the
    probe's excess) or functional level. Only that person is copied; the brief reads the rest and changes nothing,
    so the snapshot itself is never changed (VF.48)."""
    if probe is None:
        return snap.state
    me = copy.copy(snap.state.people[PersonId(person)])
    for part in probe.split("+"):  # revision 6: a level probe may also set anxiety
        if part.startswith("anxiety."):
            me.acute_anxiety = me.chronic_anxiety + bench.number(part)
        else:
            me.functional_level = bench.number(part)
    for value in (me.acute_anxiety, me.functional_level):
        if not SCALE_MIN <= value <= SCALE_MAX:
            raise ValueError(f"probe {probe} puts {person} at {value:.1f}, outside the engine's 0-100 scale")
    return dataclasses.replace(snap.state, people={**snap.state.people, me.id: me})


def reflect_open(seed: int, week: int, person: str, scene: str, turn: int, weight: float) -> bool:
    """Purpose: VF.12's draw, keyed by (bench seed, week, person, scene, turn), outside the engine's draw service.
    Spec:    docs/virtual_family_spec.md#VF.12
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf12_reflect_draw_is_keyed
    """
    digest = hashlib.sha256(f"vf-reflect|{seed}|{week}|{person}|{scene}|{turn}".encode()).hexdigest()
    return int(digest[:13], 16) / 16 ** 13 < weight


def seats(state: RunState, snap: Snapshot, cards: Mapping[str, Card], arm: Arm, speakers: Sequence[str], model: str,
          seed: int) -> dict[str, agent.Seat]:
    names = {PersonId(k): v for k, v in snap.names.items()}
    carded = frozenset(cards)
    return {s: agent.Seat(s, agent.system_text(cards[s], agent.brief(state, PersonId(s), snap.params, names, carded,
                                                                     arm.variant), arm.variant),
                          model, arm.name, seed, snap.week, arm.scene, arm.variant) for s in speakers}


def play(caller: agent.Caller, snap: Snapshot, cards: Mapping[str, Card], bench: Bench, arm: Arm, seed: int,
         model: str, mediator_model: str, judge_model: str) -> dict:
    """Purpose: one play (VF.47): turns round the speakers, first speaker first; the scene ends after `max_turns`,
             when all but one speaker have left, or after two consecutive rounds of only "go quiet". Then the codings
             and the judge.
    Spec:    docs/virtual_family_spec.md#VF.47, #VF.48
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf47_scene_end_rules
    """
    scene = bench.scenes[arm.scene]
    state = probed(snap, scene.probe, arm.probe, bench)
    table = seats(state, snap, cards, arm, scene.speakers, model, seed)
    present, turns, quiet_rounds, end = list(scene.speakers), [], 0, ""
    max_turns = bench.integer("max_turns")
    while not end:
        round_quiet = True
        for person in [s for s in scene.speakers if s in present]:
            n = len(turns) + 1
            if n == 1 and scene.opening:
                rec = {"turn": 1, "person": person, "room": False, "first": None, "decision": None, "held_back": "",
                       "failed": False, "fixed": True, "thought": "", "says": scene.opening, "does": "stay",
                       "aimed_at": "", "manner": "", "conviction": ""}
            else:
                me = state.people[PersonId(person)]
                weight = self_channel_weight(me.functional_level, snap.params, me.systems_perspective)
                room = arm.variant == "gate" and reflect_open(seed, snap.week, person, scene.name, n, weight)
                user = agent.user_text(person, scene.premise, present, turns, snap.names, own=arm.own)
                rec = agent.turn(caller, table[person], n, user, room)
            turns.append(rec)
            round_quiet = round_quiet and rec["does"] == agent.QUIET
            if rec["does"] in agent.LEAVING:
                present.remove(person)
            if len(present) <= 1:
                end = "left"
            elif len(turns) >= max_turns:
                end = "turns"
            if end:
                break
        if not end:
            quiet_rounds = quiet_rounds + 1 if round_quiet else 0
            end = "quiet" if quiet_rounds >= 2 else ""
    codings = [mediator.code(caller, turns, scene.speakers, snap.names, model=mediator_model, arm=arm.name, seed=seed,
                             week=snap.week, scene=scene.name, n=i) for i in range(1, CODINGS + 1)]
    rated = mediator.judge(caller, turns, cards, snap.names, model=judge_model, arm=arm.name, seed=seed,
                           week=snap.week, scene=scene.name)
    return {"arm": arm.name, "scene": scene.name, "probe": arm.probe, "probe_person": scene.probe,
            "variant": arm.variant, "seed": seed, "model": model, "speakers": list(scene.speakers), "end": end,
            "turns": turns, "codings": codings, "judge": rated}


def _cost(settings: Settings, model: str, role: str, tokens_in: float, tokens_out: float) -> float:
    return call_cost({"input_tokens": tokens_in, "output_tokens": tokens_out}, settings.prices(model))


def play_estimate(settings: Settings, bench: Bench, arm: Arm, model: str) -> float:
    """The plan's §4 estimate of one play: every turn with a reflect call in the gate variant, two codings, a judge."""
    t, est = bench.integer("max_turns"), lambda r: (settings.number(f"estimate_input.{r}"),
                                                    settings.number(f"estimate_output.{r}"))
    cost = t * _cost(settings, model, "turn", *est("turn"))
    if arm.variant == "gate":
        cost += t * _cost(settings, model, "reflect", *est("reflect"))
    cost += CODINGS * _cost(settings, settings.get("mediator"), "coding", *est("coding"))
    return cost + _cost(settings, settings.get("judge"), "judge", *est("judge"))


def play_worst(settings: Settings, bench: Bench, arm: Arm, model: str, cards: Mapping[str, Card]) -> float:
    """VF.40's worst case of one play: fixed text at `worst_case_chars_per_token`, every turn's words at its own
    `max_tokens`, every output at `max_tokens`, every call asked `schema_attempts` times."""
    scene, cpt = bench.scenes[arm.scene], settings.number("worst_case_chars_per_token")
    t, asks = bench.integer("max_turns"), settings.integer("schema_attempts")
    mt = {r: settings.integer(f"max_tokens.{r}") for r in ("turn", "reflect", "coding", "judge")}
    # Every fixed word a prompt can hold, bounded by all of prompts.md and state_wording.md together.
    fixed = sum(len(v) for v in load_prompts().values()) + sum(len(v) for v in load_wording().values())
    # What the transcript can hold: every turn's output at its ceiling, plus the longest line template each time
    # (an agent line and a coder line, twice for a held-back line; two more for an `own` arm's own lines), and the
    # largest output schema.
    template = max(len(v) for v in load_prompts().values())
    schema = max(len(json.dumps(load_schema(n))) for n in ("turn_held_back", "reflect", "coding", "judge"))
    words = t * (mt["turn"] + mt["reflect"]) + (t * (6 if arm.own else 4) * template + schema) / cpt
    agent_in = (fixed + len(scene.premise) + max(len(cards[s].text) for s in scene.speakers)) / cpt + words
    cost = t * _cost(settings, model, "turn", agent_in, mt["turn"])
    if arm.variant == "gate":
        cost += t * _cost(settings, model, "reflect", agent_in + mt["turn"], mt["reflect"])
    guide = sum(len(v) for r in load_guide() for v in r.values())
    cost += CODINGS * _cost(settings, settings.get("mediator"), "coding", (fixed + guide) / cpt + words, mt["coding"])
    judge_in = (fixed + sum(len(cards[s].text) for s in scene.speakers)) / cpt + words
    cost += _cost(settings, settings.get("judge"), "judge", judge_in, mt["judge"])
    return asks * cost


def spent(settings: Settings, runs: Path = VF_RUNS) -> float:
    """Every live call of the arm so far, from its response caches (D5's cap holds Stages 1 and 2 together)."""
    total = 0.0
    for path in sorted(runs.rglob("responses.jsonl.gz")):
        for entry in ResponseCache.load(path, runs=runs).entries.values():
            total += call_cost(entry["usage"], settings.prices(entry["model"]))
    return total


def run_round(round_id: str, model: str, *, transport=None, settings: Settings | None = None,
              bench: Bench | None = None, arms: Sequence[str] | None = None, runs: Path = VF_RUNS,
              sleep=None) -> list[dict]:
    """Purpose: one bench round for one candidate model. Live (a transport given): refused whole if the round's
             estimate would cross the cap, and stopped before any play whose worst case would. Replay (none): every
             call from the cache, `NotReplayable` on a miss.
    Spec:    docs/virtual_family_spec.md#VF.38, #VF.40
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf40_round_over_cap_refused,
             tests/experiments/virtual_family/test_vf_bench.py::test_vf38_bench_replays
    """
    settings = load_llm() if settings is None else settings
    bench = load_bench() if bench is None else bench
    if model not in settings.listed("candidates"):
        raise ValueError(f"{model} is not a candidate in llm.md")
    cards = load_cards(bench.values["family"])
    snap = snapshot(bench.integer("snapshot_seed"), bench.integer("snapshot_weeks"))
    chosen = [bench.arms[a] for a in (arms or list(bench.arms))]
    out = runs / "bench" / f"{round_id}-{model}"
    cache = ResponseCache.load(out / "responses.jsonl.gz", runs=runs)
    budget = None
    if transport is not None:
        cap, paid = settings.number("cap_stage12_usd"), spent(settings, runs)
        estimate = sum(play_estimate(settings, bench, a, model) * len(bench.seeds_of(a.name)) for a in chosen)
        if paid + estimate > cap:
            raise OverCap(f"round {round_id} {model}: spent ${paid:.2f} + estimate ${estimate:.2f} > cap ${cap:.2f}")
        budget = Budget(pool_cap=cap, total_cap=cap, pool_spent=paid, total_spent=paid)
    caller = agent.Caller(settings, cache, f"vf-bench-{round_id}", transport, budget,
                          **({"sleep": sleep} if sleep else {}))
    plays, error = [], None
    try:
        for a in chosen:
            for seed in bench.seeds_of(a.name):
                if budget is not None:
                    budget.check(len(plays), play_worst(settings, bench, a, model, cards))
                plays.append(play(caller, snap, cards, bench, a, seed, model, settings.get("mediator"),
                                  settings.get("judge")))
                if transport is not None:
                    cache.save()  # every paid call on disk before the next play (resume, and the cap's count)
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
        raise
    finally:
        if transport is not None:
            cache.save()
            record = {"round": round_id, "model": model, "complete": error is None, "error": error,
                      "plays": plays, "failures": caller.failures}
            files.write_text(out / "plays.json", json.dumps(record, indent=1, ensure_ascii=False) + "\n",
                             runs=runs, report=runs / "report.md")
    return plays


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--round", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--arms", help="comma-separated arm names; default every arm in bench.md")
    ap.add_argument("--live", action="store_true", help="send uncached calls to the API (owner's go-ahead only)")
    args = ap.parse_args(argv)
    settings, transport = load_llm(), None
    if args.live:
        from experiments.llm_agents.client import AnthropicTransport
        transport = AnthropicTransport(settings)
        transport.check_models(settings.models())
    plays = run_round(args.round, args.model, transport=transport, settings=settings,
                      arms=args.arms.split(",") if args.arms else None)
    print(f"{len(plays)} plays, {sum(len(p['turns']) for p in plays)} turns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
