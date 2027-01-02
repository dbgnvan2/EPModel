"""What each person remembers: scenes in their own words, how they felt after, and a short note on each relationship.

Purpose: keep one person's episodes and tie notes outside the model (VF.14), filled only from scenes they were in or
         saw (VF.16), with the felt change taken from the engine (VF.15), and give back what fits a fixed budget.
Spec:    docs/virtual_family_spec.md#VF.14, #VF.15, #VF.16, #VF.23; docs/plan_vf_stage2.md#2 (step 5)
Tests:   tests/experiments/virtual_family/test_vf_memory.py

The yearly note for entries older than 52 weeks (VF.14) is not built; `config.load_test` refuses a longer run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from experiments.virtual_family import agent
from experiments.virtual_family.config import load_prompts, load_wording
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.state import RunState


@dataclass(frozen=True)
class Episode:
    week: int
    others: tuple[str, ...]   # everyone else who was there, speaking or not
    gist: str                 # empty when the gist call failed: the meeting is remembered, not its content


@dataclass
class Memory:
    """One person's memory. ``felt`` is week -> calmer, same or tenser; ``acute`` is the engine's value week by week."""

    episodes: list[Episode] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)
    felt: dict[int, str] = field(default_factory=dict)
    acute: dict[int, float] = field(default_factory=dict)

    def feel(self, week: int, acute: float) -> None:
        """Purpose: take this week's acute anxiety from the engine, and with it how last week left the person.
        Spec:    docs/virtual_family_spec.md#VF.14, #VF.15
        Tests:   tests/experiments/virtual_family/test_vf_memory.py::test_vf15_felt_change_comes_from_the_engine
        """
        self.acute[week] = acute
        if week - 1 in self.acute:
            change, least = acute - self.acute[week - 1], float(load_wording()["felt.from"])
            self.felt[week - 1] = "calmer" if change <= -least else "tenser" if change >= least else "same"


def _render(mem: Memory, episodes: Sequence[Episode], notes: Sequence[str], names: Mapping[str, str], week: int,
            felt: bool) -> str:
    p, w = load_prompts(), load_wording()
    lines = [p["agent.memory_heading"]] + [p["agent.memory_note"].format(other=names[q], note=mem.notes[q]) for q in notes]
    for then in sorted({e.week for e in episodes}):
        lines += ["", p["agent.memory_last_week"] if week - then == 1 else p["agent.memory_weeks_ago"].format(n=week - then)]
        for e in episodes:
            if e.week == then:
                row = "agent.memory_scene" if e.gist else "agent.memory_scene_bare"
                lines.append(p[row].format(names=", ".join(names[q] for q in e.others), gist=e.gist))
        if felt and then in mem.felt:
            lines.append(w[f"felt.{mem.felt[then]}"])
    return "\n".join(lines)


def recall(mem: Memory, present: Sequence[str], names: Mapping[str, str], *, week: int, recent: int, chars: int,
           felt: bool) -> str:
    """Purpose: what the person brings to mind with these people before them: their notes on them, then the last
             ``recent`` scenes and every scene with any of them, newest first, as far as ``chars`` reaches; read back
             oldest first. ``felt`` False leaves out how they felt (the state-blind arm, VF.37). Empty if nothing fits.
    Spec:    docs/virtual_family_spec.md#VF.14, #VF.37
    Tests:   tests/experiments/virtual_family/test_vf_memory.py::test_vf14_retrieval_stays_in_budget
    """
    there, text, notes, kept = set(present), "", [], []
    for q in present:
        if q in mem.notes and len(t := _render(mem, kept, notes + [q], names, week, felt)) <= chars:
            notes, text = notes + [q], t
    wanted = [e for i, e in enumerate(reversed(mem.episodes)) if i < recent or there & set(e.others)]
    for e in wanted:
        t = _render(mem, [e] + kept, notes, names, week, felt)
        if len(t) > chars:
            break
        kept, text = [e] + kept, t
    return text


def scene_text(person: str, scene: Mapping, names: Mapping[str, str]) -> str:
    """A scene as this person had it: the premise they knew, what was said and done, and their own thoughts only."""
    p = load_prompts()
    premise = scene["premises"].get(person) or p["agent.premise_overheard"].format(
        names=", ".join(names[q] for q in scene["speakers"]))
    lines = [p["agent.gist_scene"].format(scene=scene["id"], premise=premise)]
    for rec in scene["turns"]:
        lines += (agent.own_lines(rec, p) if rec["person"] == person else []) + agent.line(rec, names, p)
    return "\n".join(lines)


def remember(caller: agent.Caller, mem: Memory, person: str, system: str, scenes: Sequence[Mapping],
             names: Mapping[str, str], *, model: str, arm: str, seed: int, week: int) -> list[dict]:
    """Purpose: one call in which the person says what they will remember of the week's scenes they were in or saw
             (VF.14; one call a week, plan §9). A call that fails leaves each meeting remembered without content.
    Spec:    docs/virtual_family_spec.md#VF.14, #VF.16
    Tests:   tests/experiments/virtual_family/test_vf_memory.py::test_vf16_no_memory_of_an_unwitnessed_scene
    """
    mine = [s for s in scenes if person in s["speakers"] or person in s["witnesses"]]
    if not mine:
        return []
    p, ids = load_prompts(), {s["id"] for s in mine}

    def check(value: dict) -> bool:
        got = [x["scene"] for x in value["scenes"]]
        return len(got) == len(ids) and set(got) == ids

    value = caller.call(role="gist", model=model, system=system, schema_name="gist", retry_text=p["agent.retry"],
                        user="\n\n".join([p["agent.gist"]] + [scene_text(person, s, names) for s in mine]),
                        arm=arm, seed=seed, week=week, token=f"gist:{person}", check=check)
    gists = {x["scene"]: x["gist"].strip() for x in value["scenes"]} if value else {}
    for s in mine:
        others = tuple(q for q in [*s["speakers"], *s["witnesses"]] if q != person)
        mem.episodes.append(Episode(week, others, gists.get(s["id"], "")))
    return [{"person": person, "scene": s["id"], "gist": gists.get(s["id"], "")} for s in mine]


def take_stock(caller: agent.Caller, mem: Memory, person: str, system: str, names: Mapping[str, str], *, since: int,
               recent: int, chars: int, felt: bool, model: str, arm: str, seed: int, week: int) -> list[dict]:
    """Purpose: the person's notes on everyone they have met since week ``since``, rewritten in one call (VF.14); a call
             that fails leaves the old notes.
    Spec:    docs/virtual_family_spec.md#VF.14
    Tests:   tests/experiments/virtual_family/test_vf_memory.py::test_vf14_notes_are_rewritten_from_memory
    """
    met = sorted({q for e in mem.episodes if e.week >= since for q in e.others})
    if not met:
        return []
    p, by_name = load_prompts(), {names[q]: q for q in met}

    def check(value: dict) -> bool:
        got = [x["person"] for x in value["notes"]]
        return len(got) == len(by_name) and set(got) == set(by_name)

    ask = p["agent.tie_note"].format(people=", ".join(by_name))
    memory = recall(mem, met, names, week=week + 1, recent=recent, chars=chars, felt=felt)
    value = caller.call(role="tie_note", model=model, system=system, user=f"{memory}\n\n{ask}", schema_name="tie_note",
                        retry_text=p["agent.retry"], arm=arm, seed=seed, week=week, token=f"notes:{person}", check=check)
    if value is None:
        return []
    mem.notes.update({by_name[x["person"]]: x["note"].strip() for x in value["notes"]})
    return [{"person": person, "about": by_name[x["person"]], "note": x["note"].strip()} for x in value["notes"]]


def feel_all(memories: Mapping[str, Memory], state: RunState) -> None:
    """Each living person's week-to-week change, from the engine's own acute anxiety at the selection step."""
    for person, mem in memories.items():
        if state.people[PersonId(person)].alive:
            mem.feel(state.tick, state.people[PersonId(person)].acute_anxiety)
