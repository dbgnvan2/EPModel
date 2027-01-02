"""One family member as a language-model agent: the state brief, the context, and a turn with its reflect call.

Purpose: build the agent's whole context from its own card, its state brief and the scene so far (VF.16, VF.18),
         and play one turn: a first reaction, then, when the keyed draw gives room (VF.12), the reflect call.
Spec:    docs/virtual_family_spec.md#VF.11, #VF.12, #VF.13, #VF.16, #VF.18, #VF.47 (revision 6: manner, conviction)
Tests:   tests/experiments/virtual_family/test_vf_bench.py

Words come only from `config/state_wording.md` and `config/prompts.md`; no number reaches an agent. `Caller` is the
one path to a model for the arm (agents, mediator and judge): the response cache first, the live transport only
when one is given, the experiment's retry loop, a schema check with `schema_attempts` asks.
"""

from __future__ import annotations

import json
import logging
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Mapping

from experiments.llm_agents.budget import Budget, call_cost
from experiments.llm_agents.cache import ResponseCache, cache_key
from experiments.llm_agents.client import NotReplayable, Transport, send_with_retries
from experiments.virtual_family.config import Card, Settings, load_prompts, load_schema, load_wording, valid
from src.bowen.engine import contact
from src.bowen.engine.events import Role as DeliveryRole
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.objects import TieState
from src.bowen.engine.reactive import investment_share
from src.bowen.engine.observe import observe
from src.bowen.engine.params import EngineParams
from src.bowen.engine.state import RunState

log = logging.getLogger("experiments.virtual_family")

QUIET, LEAVING, NO_ANSWER = "go_quiet", ("leave", "contact_other"), "no_answer"  # the last: no model wrote it


@dataclass
class Caller:
    """Every model call of a round. With no transport it replays from the cache and raises `NotReplayable` on a miss
    (VF.38); with one, a miss is sent live, cached, and its cost added to the budget (VF.40)."""

    settings: Settings
    cache: ResponseCache
    run_id: str
    transport: Transport | None = None
    budget: Budget | None = None
    sleep: Callable[[float], None] = time.sleep
    jitter: random.Random = field(default_factory=lambda: random.Random(0))
    failures: list = field(default_factory=list)
    asked: Counter = field(default_factory=Counter)  # role -> calls made, each once however often it is asked again

    def body(self, role: str, model: str, system: str, user: str, schema: dict) -> dict:
        return {
            "model": model,
            "max_tokens": self.settings.integer(f"max_tokens.{role}"),
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "thinking": {"type": self.settings.thinking(model)},
            "output_config": {"effort": self.settings.effort(model),
                              "format": {"type": "json_schema", "schema": schema}},
        }

    def call(self, *, role: str, model: str, system: str, user: str, schema_name: str, retry_text: str,
             arm: str, seed: int, week: int, token: str, check: Callable[[dict], bool] = lambda v: True) -> dict | None:
        """The parsed output, or None once `schema_attempts` asks have all failed the schema or `check` (logged)."""
        schema = load_schema(schema_name)
        attempts = self.settings.integer("schema_attempts")
        self.asked[role] += 1
        for attempt in range(attempts):
            body = self.body(role, model, system, user if attempt == 0 else f"{user}\n\n{retry_text}", schema)
            key = cache_key(self.run_id, model, arm, seed, token, week, attempt, body)
            entry = self.cache.get(key)
            if entry is None:
                if self.transport is None:
                    raise NotReplayable(f"{self.run_id} {arm} seed {seed} {token} attempt {attempt}: not cached")
                r = send_with_retries(self.transport, body, self.settings, self.sleep, self.jitter, what=token)
                entry = {"key": key, "model": model, "role": role, "token": token, "attempt": attempt,
                         "text": r.text, "usage": r.usage, "stop_reason": r.stop_reason,
                         "request_id": r.request_id}
                self.cache.put(entry)
                if self.budget is not None:
                    self.budget.add(call_cost(r.usage, self.settings.prices(model)))
            try:
                value = json.loads(entry["text"])
            except (json.JSONDecodeError, TypeError):
                value = None
            if value is not None and valid(value, schema) and check(value):
                return value
        self.failures.append({"arm": arm, "seed": seed, "token": token, "role": role})
        log.warning("%s seed %d %s: output failed its schema after %d asks", arm, seed, token, attempts)
        return None


def _anxiety(excess: float, params: EngineParams, w: Mapping[str, str]) -> str:
    band = contact.band_of(excess, params)
    if band == "high" and excess >= float(w["anxiety.very_high_from"]):
        band = "very_high"
    return w[f"anxiety.{band}"]


def _band(level: float, w: Mapping[str, str]) -> str:
    if level < float(w["level.mid_from"]):
        return "low"
    return "mid" if level < float(w["level.high_from"]) else "high"


def _levels(level: float, w: Mapping[str, str], variant: str) -> list[str]:
    """Revision 6: feeling and belief in both variants; the pause in the words-only one, since in the gate variant
    the reflect draw is the pause (VF.12)."""
    parts = ("feel", "belief") + (("pause",) if variant == "words" else ())
    return [w[f"{part}.{_band(level, w)}"] for part in parts]


def _name(names: Mapping[PersonId, str], pid: PersonId | None, w: Mapping[str, str]) -> str:
    return names.get(pid, w["name.someone"]) if pid is not None else w["name.someone"]


def _own(state, pid: PersonId, names: Mapping[PersonId, str], carded: frozenset[str], w: Mapping[str, str]) -> list[str]:
    """B2's lines about the person alone: whom they blame, the urge to find fault, whose troubles are on their mind."""
    me, lines = state.people[pid], []
    near = {p: v for p, v in me.attribution.items() if p != pid and p.value in carded and state.people[p].alive}
    top = max(sorted(near), key=near.get, default=None)
    if top is not None and near[top] >= float(w["blame.from"]):
        lines.append(w["blame.other"].format(other=names[top]))
    felt = me.reactive_state or {}
    if felt.get("critical_urge", 0.0) >= float(w["urge.from"]):
        lines.append(w["urge.critical"])
    if felt.get("inside_other_problem", 0.0) >= float(w["mind.from"]):
        pull = {next(m for m in t.id.members() if m != pid): investment_share(state, pid, t.id) for t in state.ties_of(pid)}
        pull = {p: share * contact.excess(state.people[p]) for p, share in pull.items() if state.people[p].alive}
        top = max(sorted(pull), key=pull.get, default=None)
        if top is not None and pull[top] > 0 and top.value in carded:
            lines.append(w["mind.other"].format(other=names[top]))
    return lines


def brief(state: RunState, pid: PersonId, params: EngineParams, names: Mapping[PersonId, str],
          carded: frozenset[str], variant: str, w: Mapping[str, str] | None = None, show_level: bool = True,
          week: int | None = None, own: bool = False) -> str:
    """Purpose: the person's state this week in words (VF.11): anxiety band, level as feeling, belief and (words-only
             variant) pause (revision 6; `show_level` False gives the gate brief before it, the probe's control),
             perspective, symptoms, each carded tie's side, and what reached them in ``week``: by default the week
             just run (the bench's snapshot); inside the engine's selection step, the week now running (VF.7).
             ``own`` adds B2's lines, which Stage 2 shows and the bench does not.
    Spec:    docs/virtual_family_spec.md#VF.11
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf11_brief_shows_no_number
    """
    w = load_wording() if w is None else w
    me, obs = state.people[pid], observe(state, pid, params)
    lines = [w["heading.state"], _anxiety(obs.acute_excess, params, w)]
    if show_level:
        lines += _levels(obs.functional_level, w, variant)
    if obs.systems_perspective >= float(w["perspective.from"]):
        lines.append(w["perspective.some"])
    lines += [w[f"symptom.{ch.name.lower()}"] for ch, on in sorted(me.symptom_active.items(), key=lambda x: x[0].name)
              if on]
    if own:
        lines += _own(state, pid, names, carded, w)
    ties = []
    for tie in sorted(state.ties_of(pid), key=lambda t: t.id):
        other = next(m for m in tie.id.members() if m != pid)
        if other.value not in carded or not state.people[other].alive:
            continue
        name = names[other]
        if tie.tie_state is TieState.CUT_OFF:
            ties.append(w["tie.shut_out" if own and tie.rejection.get(pid, 0.0) > 0 else "tie.apart"].format(other=name))
            continue
        little, much = contact.too_little(me, tie, params), contact.too_much(me, tie, params)
        if max(little, much) >= float(w["tie.from"]):
            ties.append(w["tie.too_little" if little >= much else "tie.too_much"].format(other=name))
        if own and tie.felt_danger.get(pid, 0.0) >= float(w["dread.from"]):
            ties.append(w["tie.dread"].format(other=name))
    if ties:
        lines += ["", w["heading.people"]] + ties
    read, week = state.tick - 1 if week is None else week, []
    for d in state.store.delivered_at(pid, read) if read >= 0 else ():
        ev = state.store.event(d.event_id)
        target = next((t for t in ev.targets if t != pid), None)
        key = f"{'got' if d.role is DeliveryRole.TARGET else 'saw'}.{ev.kind}"
        week.append(w[key].format(sender=_name(names, ev.sender, w), target=_name(names, target, w)))
    lines += ["", w["heading.week"]]
    if not week:
        lines.append(w["heading.nothing"])
    for line, n in Counter(week).items():
        lines.append(line if n == 1 else f"{line} {w['again.twice'] if n == 2 else w['again.more']}")
    return "\n".join(lines)


def system_text(card: Card, state_brief: str, variant: str | None, p: Mapping[str, str] | None = None) -> str:
    """The card and the brief in full, on every call (VF.18). No ``state_brief`` in the state-blind arm (VF.37); no
    ``variant`` in a call that is not a turn, whose own text says what to answer with."""
    p = load_prompts() if p is None else p
    parts = [p["agent.role"].format(name=card.name), f"## {p['agent.card_heading']}\n\n{card.text}"]
    if state_brief:
        parts.append(state_brief)
    if variant is not None:
        parts.append(p["agent.output"] + ("\n" + p["agent.output_held_back"] if variant == "words" else ""))
    return "\n\n".join(parts)


def line(rec: Mapping, names: Mapping[str, str], p: Mapping[str, str]) -> list[str]:
    """What others saw of a turn: the words with their manner (revision 6) and the action, never the thought, the
    conviction or a held-back reaction (VF.16)."""
    who, out = names[rec["person"]], []
    if rec["says"]:
        manner = rec.get("manner", "")  # records before revision 6 have none
        out.append(p["agent.line_says_manner"].format(speaker=who, manner=manner, says=rec["says"]) if manner
                   else p["agent.line_says"].format(speaker=who, says=rec["says"]))
    if rec["does"] == QUIET:
        out.append(p["agent.line_quiet"].format(speaker=who))
    elif rec["does"] == NO_ANSWER:
        out.append(p["agent.line_no_answer"].format(speaker=who))
    elif rec["does"] in LEAVING:
        out.append(p[f"agent.line_{rec['does']}"].format(speaker=who))
    return out


def own_lines(rec: Mapping, p: Mapping[str, str]) -> list[str]:
    """B1 (T-346): what a person reads back of their own earlier turn, and no one else does (VF.16): the thought, and
    what they held back. In the gate variant that is the first reaction, worded as the reflect step showed it."""
    out = [p["agent.own_thought"].format(thought=rec["thought"])] if rec["thought"] else []
    if rec["held_back"]:
        out.append(rec["held_back"] if rec["decision"] else p["agent.own_held_back"].format(held_back=rec["held_back"]))
    return out


def user_text(person: str, premise: str, present: list[str], transcript: list[Mapping], names: Mapping[str, str],
              p: Mapping[str, str] | None = None, own: bool = False) -> str:
    """The scene so far as one speaker reads it; with ``own``, their own earlier turns carry `own_lines` first."""
    p = load_prompts() if p is None else p
    parts = [p["agent.scene"].format(premise=premise), p["agent.present"].format(names=", ".join(names[x] for x in present))]
    if transcript:
        parts.append(p["agent.so_far"] + "\n" + "\n".join(
            x for rec in transcript
            for x in (own_lines(rec, p) if own and rec["person"] == person else []) + line(rec, names, p)))
    else:
        parts.append(p["agent.nothing_yet"])
    parts.append(p["agent.your_turn"].format(name=names[person]))
    return "\n\n".join(parts)


def reaction_text(first: Mapping, p: Mapping[str, str]) -> str:
    out = []
    if first["says"]:
        manner = first.get("manner", "")
        out.append(p["agent.reaction_says_manner"].format(manner=manner, says=first["says"]) if manner
                   else p["agent.reaction_says"].format(says=first["says"]))
    if first["does"] != "stay":
        out.append(p["agent.reaction_does"].format(does=first["does"].replace("_", " ")))
    return "\n".join(out)


def reflect_user(user: str, first: Mapping, p: Mapping[str, str] | None = None) -> str:
    p = load_prompts() if p is None else p
    return f"{user}\n\n{p['agent.reflect'].format(reaction=reaction_text(first, p))}"


@dataclass(frozen=True)
class Seat:
    """One speaker's fixed context for a play: who, the system text, and the call's cache coordinates."""

    person: str
    system: str
    model: str
    arm: str
    seed: int
    week: int
    scene: str
    variant: str


def turn(caller: Caller, seat: Seat, n: int, user: str, room: bool) -> dict:
    """Purpose: one turn (VF.12, VF.13): the first reaction; with room, the reflect call, whose answer is what is done,
             and a first reaction changed or held is kept as held back for the coder (owner, 2026-12-12, T-314);
             a failure after the schema asks is "go quiet" (VF.47), logged, with the first reaction kept.
    Spec:    docs/virtual_family_spec.md#VF.12, #VF.13, #VF.47
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf47_failed_turn_is_go_quiet
    """
    p = load_prompts()
    rec = {"turn": n, "person": seat.person, "room": room, "first": None, "decision": None, "held_back": "",
           "failed": False, "fixed": False, "thought": "", "says": "", "does": QUIET, "aimed_at": "",
           "manner": "", "conviction": ""}
    token = f"{seat.scene}:{n}:{seat.person}"
    common = dict(model=seat.model, system=seat.system, arm=seat.arm, seed=seat.seed, week=seat.week)
    if seat.variant != "words":  # the gate's first call asks for the immediate reaction the reflect call weighs
        user = f"{user}\n\n{p['agent.first_reaction']}"
    first = caller.call(role="turn", user=user, retry_text=p["agent.retry"], token=f"{token}:turn",
                        schema_name="turn_held_back" if seat.variant == "words" else "turn", **common)
    if first is None:
        rec["failed"] = True
        return rec
    rec["first"] = first
    final = first
    if seat.variant == "words":
        rec["held_back"] = first["held_back"]
    elif room:
        second = caller.call(role="reflect", user=reflect_user(user, first, p), retry_text=p["agent.retry"],
                             token=f"{token}:reflect", schema_name="reflect", **common)
        if second is None:
            rec["failed"] = True
            return rec
        rec["decision"] = second["decision"]
        if second["decision"] in ("hold", "change"):  # the first reaction was not acted on as it came (T-314)
            rec["held_back"] = reaction_text(first, p)
        final = second
    rec.update({k: final[k] for k in ("thought", "says", "does", "aimed_at", "manner", "conviction")})
    return rec


def intent(caller: Caller, card: Card, system: str, memory: str, others: Mapping[str, str], most: int, *, model: str,
           arm: str, seed: int, week: int) -> dict:
    """Purpose: whom the person wants to contact (and about what) or keep away from this week (VF.7, step 2). ``others``
             is id -> name of everyone they may name. An answer that fails after its asks is no wish at all, and is
             marked failed.
    Spec:    docs/virtual_family_spec.md#VF.7, #VF.46
    Tests:   tests/experiments/virtual_family/test_vf_scheduler.py::test_vf7_intent_names_only_known_people
    """
    p, by_name = load_prompts(), {name: pid for pid, name in others.items()}
    people = ", ".join(p["agent.person_to_me"].format(name=n, relation=card.relatives[pid]) for pid, n in others.items())
    ask = p["agent.intent"].format(most=most, people=people)

    def check(value: dict) -> bool:
        named = [c["person"] for c in value["contact"]]
        return len(named) <= most and len(set(named)) == len(named) and set(named) | set(value["avoid"]) <= set(by_name)

    value = caller.call(role="intent", model=model, system=system, user=f"{memory}\n\n{ask}" if memory else ask,
                        schema_name="intent", retry_text=p["agent.retry"], arm=arm, seed=seed, week=week,
                        token=f"intent:{card.id}", check=check)
    if value is None:
        return {"person": card.id, "failed": True, "contact": [], "avoid": []}
    return {"person": card.id, "failed": False, "contact": [{"person": by_name[c["person"]], "about": c["about"]}
                                                            for c in value["contact"]],
            "avoid": sorted({by_name[a] for a in value["avoid"]})}
