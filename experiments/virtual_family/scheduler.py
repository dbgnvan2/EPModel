"""The turn loop of a scene, shared by the bench and the 52-week run, and a week's scenes made from its intents.

Purpose: play one scene turn by turn to its end (VF.47), with VF.12's keyed reflect draw; build a week's scenes by
         fixed rules (VF.46), with the witnesses the engine's own visibility rule names.
Spec:    docs/virtual_family_spec.md#VF.12, #VF.46, #VF.47; docs/plan_vf_stage2.md#2 (steps 1, 4)
Tests:   tests/experiments/virtual_family/test_vf_scheduler.py, tests/experiments/virtual_family/test_vf_bench.py
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from itertools import combinations
from typing import Mapping, Sequence

from experiments.virtual_family import agent
from experiments.virtual_family.config import load_prompts, load_rules
from src.bowen.engine.events import Channel, Event, EventId, Mechanism, SourcePosition
from src.bowen.engine.identifiers import PersonId, TieId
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
              names: Mapping[str, str], *, speakers: Sequence[str], premise: str | Mapping[str, str],
              opening: str | None, max_turns: int,
              own: bool = False, reflect: bool = True) -> tuple[list[dict], str]:
    """Purpose: a scene's turns and how it ended (VF.47): round the speakers, the first first; it ends after
             `max_turns`, when all but one speaker have left, or after two consecutive rounds of only "go quiet".
             ``premise`` is one text for all, or one for each speaker. ``reflect`` False never opens the gate: V9's
             baseline is played with no engine state, and then ``state`` is not read.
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
                room = False
                if reflect and seat.variant == "gate":
                    me = state.people[PersonId(person)]
                    weight = self_channel_weight(me.functional_level, params, me.systems_perspective)
                    room = reflect_open(seat.seed, seat.week, person, seat.scene, n, weight)
                said = premise if isinstance(premise, str) else premise[person]
                user = agent.user_text(person, said, present, turns, names, own=own)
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


CONTACT, HOME, UNANSWERED = "contact", "home", "unanswered"


@dataclass(frozen=True)
class Planned:
    """One scene of a week, before it is played: the first speaker starts it."""

    id: str
    kind: str
    speakers: tuple[str, ...]
    premises: Mapping[str, str]
    opening: str | None = None


def _draw(seed: int, week: int, *parts: str) -> str:
    """A keyed order, so who goes first and what is dropped do not follow the alphabet."""
    return hashlib.sha256("|".join(["vf-scene", str(seed), str(week), *parts]).encode()).hexdigest()


def _home_groups(members: Sequence[str], needed: set[frozenset], apart: set[frozenset], most: int) -> list[list[str]]:
    """Groups that cover every pair in ``needed``, never putting two people who both keep away from each other in one."""
    groups, left = [], set(needed)
    while left:
        group = list(next(x for x in combinations(members, 2) if frozenset(x) in left))
        for m in members:
            if len(group) < most and m not in group and any(frozenset((m, g)) in left for g in group) \
                    and not any(frozenset((m, g)) in apart for g in group):
                group.append(m)
        groups.append(group)
        left -= {frozenset(pair) for pair in combinations(group, 2)}
    return groups


def _contact(a: str, b: str, about: str, answered: bool, together: bool, names: Mapping[str, str]) -> dict[str, str]:
    p = load_prompts()
    row = ("premise_go_to" if together else "premise_phone") if answered else \
        ("premise_no_answer_home" if together else "premise_no_answer")
    back = ("premise_come_to" if together else "premise_phoned") if answered else "premise_kept_away"
    about = about.strip()
    about = about if about.endswith((".", "?", "!")) else f"{about}."
    return {a: p[f"agent.{row}"].format(other=names[b], about=about), b: p[f"agent.{back}"].format(other=names[a])}


def plan_week(intents: Sequence[Mapping], home: Mapping[str, str], names: Mapping[str, str], *, seed: int, week: int,
              plant: tuple[str, str] | None = None) -> tuple[list[Planned], list[dict]]:
    """Purpose: the week's scenes (VF.46) and the contacts dropped for want of room. ``intents`` has one entry for each
             agent; ``home`` is person -> household. People of one household who share no contact scene share a home
             scene, unless both keep away. ``plant`` (V7) is a contact made whatever the two intended, with a fixed
             first line.
    Spec:    docs/virtual_family_spec.md#VF.46
    Tests:   tests/experiments/virtual_family/test_vf_scheduler.py (test_vf46_*)
    """
    rules, p = load_rules(), load_prompts()
    avoid = {i["person"]: set(i["avoid"]) for i in intents}
    wishes = sorted(((i["person"], c["person"], c["about"]) for i in intents for c in i["contact"]
                     if c["person"] in avoid), key=lambda w: _draw(seed, week, w[0], w[1]))
    wanted = {(a, b) for a, b, _ in wishes}
    if plant:
        wishes.insert(0, (*plant, p["agent.plant_about"]))
    contacts, met = {}, set()
    for a, b, about in wishes:
        pair = frozenset((a, b))
        if pair in contacts:
            continue
        answered = (b, a) in wanted or a not in avoid[b]
        contacts[pair] = (a, b, about, answered)
        if answered:
            met.add(pair)
    homes = []
    for house in sorted(set(home[i["person"]] for i in intents)):
        members = sorted((q for q in avoid if home[q] == house), key=lambda q: _draw(seed, week, "home", q))
        pairs = {frozenset(x) for x in combinations(members, 2)}
        apart = {x for x in pairs for a, b in [tuple(x)] if b in avoid[a] and a in avoid[b]}
        homes += _home_groups(members, pairs - met - apart, apart, rules["max_speakers"])
    scenes, dropped = [], []
    for group in homes:
        n = 1 + int(_draw(seed, week, "premise", *group)[:8], 16) % rules["home_premises"]
        scenes.append((HOME, tuple(group), {q: p[f"agent.premise_home_{n}"] for q in group}, None))
    for a, b, about, answered in contacts.values():
        scenes.append((CONTACT if answered else UNANSWERED, (a, b),
                       _contact(a, b, about, answered, home[a] == home[b], names),
                       p["agent.plant_line"] if plant == (a, b) else None))
    for kind, speakers, _, _ in scenes[rules["max_scenes"]:]:
        dropped.append({"kind": kind, "speakers": list(speakers)})
    return [Planned(f"s{i}", *s) for i, s in enumerate(scenes[:rules["max_scenes"]], start=1)], dropped


def witnesses(state: RunState, visibility, speakers: Sequence[str]) -> list[str]:
    """Purpose: who is there to see a scene: those the engine's own rule makes witnesses of an act between any two of its
             speakers (`visibility.resolve`), less the speakers.
    Spec:    docs/virtual_family_spec.md#VF.16, #VF.46
    Tests:   tests/experiments/virtual_family/test_vf_scheduler.py::test_vf46_witnesses_are_the_engines
    """
    seen = set()
    for a, b in combinations(sorted(speakers), 2):
        tie = state.ties.get(TieId.of(PersonId(a), PersonId(b)))
        if tie is None or not tie.interactive:
            continue
        act = Event(id=EventId(state.tick, "scene", 0), kind="STAY-IN-CONTACT", mechanism=Mechanism.MOVE,
                    sender=PersonId(a), targets=(PersonId(b),), intensity=0.0, timestamp=state.tick, duration=1,
                    exogenous=False, source_position=SourcePosition.NONE, channel=Channel.SCRIPTED)
        seen |= {w.value for w in visibility.resolve(act, state.people, state.ties).event.witnesses}
    return sorted(seen - set(speakers))


def play_scene(caller: agent.Caller, scene: Planned, table: Mapping[str, agent.Seat], state: RunState,
               params: EngineParams, names: Mapping[str, str]) -> tuple[list[dict], str]:
    """A planned scene's turns and its end. An unanswered one is its first speaker's one turn, and no answer."""
    alone = scene.kind == UNANSWERED
    turns, end = run_turns(caller, table, state, params, names, speakers=scene.speakers, premise=scene.premises,
                           opening=scene.opening, max_turns=1 if alone else load_rules()["max_turns"])
    if alone:
        turns.append(fixed_turn(2, scene.speakers[1], does=agent.NO_ANSWER))
        end = UNANSWERED
    return turns, end
