"""FamilySource: a week of coded scenes entered into the engine as scripted acts.

Purpose: inside the engine's selection step, have the week played (VF.7), then enter at most one act per tie per
         person (VF.21), each checked against the engine's legal set; whatever does not enter is logged with why (VF.22).
Spec:    docs/virtual_family_spec.md#VF.7, #VF.21, #VF.22; docs/plan_vf_stage2.md#2 (step 3)
Tests:   tests/experiments/virtual_family/test_vf_source.py

Reads the engine's state and never changes it: the engine applies the selections itself, after this returns.
"""

from __future__ import annotations

from collections import Counter
from typing import Callable, Iterable, Mapping, Sequence

from experiments.virtual_family.mediator import pairs_of
from src.bowen.engine.act import WITHHOLD, Selection
from src.bowen.engine.events import EventId
from src.bowen.engine.identifiers import PersonId, TieId
from src.bowen.engine.log_records import DecidedBy
from src.bowen.engine.observe import observe
from src.bowen.engine.params import EngineParams
from src.bowen.engine.state import RunState
from src.bowen.policy.policy import force, legal_outcomes

ENTERED, OTHER, ILLEGAL, NO_TIE, FAILED = "entered", "other", "illegal", "no_tie", "failed"


def _row(actor: str, target: str, scene: str, outcome: str, *, kind=None, held=False, intensity=None, turn=None,
         position=False) -> dict:
    return {"actor": actor, "target": target, "scene": scene, "outcome": outcome, "kind": kind, "held_back": held,
            "intensity": intensity, "turn": turn, "position": position, "slot": None, "event": None}


def _rank(order: int, row: Mapping) -> tuple:
    """VF.21's dominance: an act before a held-back reaction (which has no coded intensity), then the highest
    intensity, then the later scene and turn."""
    return not row["held_back"], row["intensity"] or 0.0, order, row["turn"]


def enter(scenes: Sequence[Mapping], state: RunState, params: EngineParams) -> tuple[tuple[Selection, ...], list[dict]]:
    """Purpose: the week's coded scenes as selections, and a row for every coded item with what became of it:
             entered; other (its tie's dominant act entered instead); illegal; no_tie (the engine holds no tie between
             the two, plan §9 decision 5); failed (its scene's coding failed: one row per pair).
    Spec:    docs/virtual_family_spec.md#VF.21, #VF.22
    Tests:   tests/experiments/virtual_family/test_vf_source.py::test_vf21_one_act_per_tie,
             tests/experiments/virtual_family/test_vf_source.py::test_vf22_illegal_act_logged_not_entered
    """
    rows, by_tie = [], {}
    for order, scene in enumerate(scenes):
        if not scene["coding"]["ok"]:
            rows += [_row(a, b, scene["id"], FAILED) for a, b in pairs_of(scene["speakers"])]
            continue
        for pair, coded in scene["coding"]["pairs"].items():
            actor, target = pair.split(">")
            tied = TieId.of(PersonId(actor), PersonId(target)) in state.ties
            for held, items in ((False, coded["acts"]), (True, coded["held_back"])):
                for a in items:
                    row = _row(actor, target, scene["id"], OTHER if tied else NO_TIE, kind=a["kind"], held=held,
                               intensity=a.get("intensity"), turn=a["turn"], position=a.get("position", False))
                    rows.append(row)
                    if tied:
                        by_tie.setdefault((actor, target), []).append((_rank(order, row), row))
    chosen: dict[str, list] = {}
    for (actor, _), items in by_tie.items():
        chosen.setdefault(actor, []).append(max(items, key=lambda x: x[0]))
    selections = []
    for actor in sorted(chosen):
        pid, slot = PersonId(actor), 0
        obs = observe(state, pid, params)
        legal = legal_outcomes(obs, state.kinds, params)
        by_key = {(o.kind, o.target): o for o in legal}
        for _, row in sorted(chosen[actor], key=lambda x: x[0], reverse=True):  # slot 0 is the person's dominant act
            outcome = by_key.get((row["kind"], PersonId(row["target"])))
            if outcome is None:
                row["outcome"] = ILLEGAL
                continue
            held = row["held_back"]
            selections.append(Selection(
                actor=pid, kind=WITHHOLD if held else outcome.kind, targets=(outcome.target,),
                intensity=params.policy_intensity if held else force(outcome, obs, params), index=slot,
                decided_by=DecidedBy.SCRIPTED, legal_set=tuple(o.label for o in legal),
                withheld=outcome.kind if held else None))
            row.update(outcome=ENTERED, slot=slot, event=None if held else str(EventId(state.tick, actor, slot)))
            slot += 1
    return tuple(selections), rows


def counts(rows: Iterable[Mapping]) -> Counter:
    return Counter(r["outcome"] for r in rows)


def invalid_share(rows: Iterable[Mapping]) -> float:
    """VF.22: the share of exchanges meant for the engine that did not reach it. Acts between people with no tie, and
    acts a stronger one on the same tie stood in for, were never meant to and are left out of both counts."""
    n = counts(rows)
    bad = n[ILLEGAL] + n[FAILED]
    return bad / (bad + n[ENTERED]) if bad else 0.0


class FamilySource:
    """Purpose: the engine Source of the arm. ``play_week(week, agents, state)`` plays and codes the week and returns
             its record (`sidecar.py`), to which the entries are added; the records are in ``weeks``.
    Spec:    docs/virtual_family_spec.md#VF.7, #VF.22
    Tests:   tests/experiments/virtual_family/test_vf_source.py::test_vf7_source_leaves_the_state_unchanged
    """

    def __init__(self, script, params: EngineParams, carded: frozenset[str],
                 play_week: Callable[[int, tuple[str, ...], RunState], dict]):
        self.script, self.params, self.carded, self.play_week = script, params, carded, play_week
        self.weeks: list[dict] = []

    @property
    def ticks(self) -> int:
        return self.script.ticks

    def scheduled(self, tick: int):
        return self.script.scheduled(tick)

    def selections(self, tick: int, active: tuple[PersonId, ...], state: RunState) -> tuple[Selection, ...]:
        agents = tuple(sorted(p.value for p in active if p.value in self.carded and state.people[p].alive))
        record = self.play_week(tick, agents, state)
        selections, record["entries"] = enter(record["scenes"], state, self.params)
        self.weeks.append(record)
        return selections

    def rows(self) -> list[dict]:
        return [r for w in self.weeks for r in w["entries"]]
