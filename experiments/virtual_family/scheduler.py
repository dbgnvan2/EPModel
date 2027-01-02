"""The turn loop of a scene, shared by the bench and the 52-week run.

Purpose: play one scene turn by turn to its end (VF.47), with VF.12's keyed reflect draw.
Spec:    docs/virtual_family_spec.md#VF.12, #VF.47; docs/plan_vf_stage2.md#2 (step 1)
Tests:   tests/experiments/virtual_family/test_vf_scheduler.py, tests/experiments/virtual_family/test_vf_bench.py
"""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

from experiments.virtual_family import agent
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.observe import self_channel_weight
from src.bowen.engine.params import EngineParams
from src.bowen.engine.state import RunState


def reflect_open(seed: int, week: int, person: str, scene: str, turn: int, weight: float) -> bool:
    """Purpose: VF.12's draw, keyed by (bench seed, week, person, scene, turn), outside the engine's draw service.
    Spec:    docs/virtual_family_spec.md#VF.12
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf12_reflect_draw_is_keyed
    """
    digest = hashlib.sha256(f"vf-reflect|{seed}|{week}|{person}|{scene}|{turn}".encode()).hexdigest()
    return int(digest[:13], 16) / 16 ** 13 < weight


def fixed_turn(n: int, person: str, says: str = "", does: str = "stay") -> dict:
    """A turn no model wrote: a scene's fixed opening, or a person who does not answer (VF.46)."""
    return {"turn": n, "person": person, "room": False, "first": None, "decision": None, "held_back": "",
            "failed": False, "fixed": True, "thought": "", "says": says, "does": does, "aimed_at": "", "manner": "",
            "conviction": ""}


def run_turns(caller: agent.Caller, table: Mapping[str, agent.Seat], state: RunState, params: EngineParams,
              names: Mapping[str, str], *, speakers: Sequence[str], premise: str, opening: str | None, max_turns: int,
              own: bool = False) -> tuple[list[dict], str]:
    """Purpose: a scene's turns and how it ended (VF.47): round the speakers, the first first; it ends after
             `max_turns`, when all but one speaker have left, or after two consecutive rounds of only "go quiet".
    Spec:    docs/virtual_family_spec.md#VF.47
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf47_scene_end_rules
    """
    present, turns, quiet_rounds, end = list(speakers), [], 0, ""
    while not end:
        round_quiet = True
        for person in [s for s in speakers if s in present]:
            n, seat = len(turns) + 1, table[person]
            if n == 1 and opening:
                rec = fixed_turn(1, person, opening)
            else:
                me = state.people[PersonId(person)]
                weight = self_channel_weight(me.functional_level, params, me.systems_perspective)
                room = seat.variant == "gate" and reflect_open(seat.seed, seat.week, person, seat.scene, n, weight)
                user = agent.user_text(person, premise, present, turns, names, own=own)
                rec = agent.turn(caller, seat, n, user, room)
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
    return turns, end
