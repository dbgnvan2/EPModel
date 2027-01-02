"""A 52-week run of the family, and a set of them: played week by week, capped, resumable, replayable.

Purpose: inside the engine's selection step play one week (VF.7: briefs, intents, scenes, codings, memory); run an
         arm and seed to an honest status; write what VF.39 lists; replay a run from its cache alone (VF.38).
Spec:    docs/virtual_family_spec.md#VF.7, #VF.35, #VF.37, #VF.38, #VF.39, #VF.40, #VF.49; docs/plan_vf_stage2.md#2 (6)
Tests:   tests/experiments/virtual_family/test_vf_harness.py

Resuming is replaying: a rerun of an unfinished run takes every answer it has from its cache and sends the rest.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import gzip
import json
import logging
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator, Mapping, Sequence

from experiments.llm_agents import files, summary as run_summary
from experiments.llm_agents.budget import Budget, BudgetStop, OverCap
from experiments.llm_agents.cache import ResponseCache, canonical_json, text_hash
from experiments.llm_agents.client import NotReplayable, PermanentError, TransientExhausted
from experiments.llm_agents.config import load_llm as load_first_arm
from experiments.llm_agents.source import Run, step
from experiments.virtual_family import agent, mediator, memory as mem, scheduler, sidecar, year_checks
from experiments.virtual_family.bench import spent
from experiments.virtual_family.config import (
    VF_RUNS, FamilyTest, RunArm, Settings, load_cards, load_guide, load_llm, load_prompts, load_rules, load_test,
    load_wording,
)
from experiments.virtual_family.family import build_family
from experiments.virtual_family.source import FamilySource, counts, invalid_share
from src.bowen.engine import contact
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.log_records import serialize
from src.bowen.engine.objects import Role
from src.bowen.engine.state import RunState

log = logging.getLogger("experiments.virtual_family.harness")
COMPLETE, INVALID, AT_BUDGET, INTERRUPTED, TRANSIENT, PERMANENT, NOT_REPLAYABLE = (
    "complete", "invalid", "stopped_at_budget", "interrupted", "incomplete_transient", "stopped_permanent", "not_replayable")
PLAYED_ROLES = ("turn", "reflect", "intent", "gist", "tie_note")  # a lost coding is counted by `invalid_share`


def run_id(arm: str, seed: int, repeat: int) -> str:
    """Each repeat has its own id, so its own cache keys: a repeat is asked afresh (VF.35)."""
    return f"{arm}-s{seed}-r{repeat}"


class WeekPlayer:
    """Purpose: one week of the family, as `FamilySource` asks for it. Reads the engine's state, never changes it; holds
             each person's memory from week to week.
    Spec:    docs/virtual_family_spec.md#VF.7
    Tests:   tests/experiments/virtual_family/test_vf_harness.py::test_vf38_52_week_stub_run_replays
    """

    def __init__(self, test: FamilyTest, arm: RunArm, seed: int, caller: agent.Caller, run: Run, model: str,
                 settings: Settings):
        self.test, self.arm, self.seed, self.caller, self.run = test, arm, seed, caller, run
        self.model, self.coder, self.judge = model, settings.get("mediator"), settings.get("judge")
        self.cards = load_cards(test.values["family"], holds=True)
        self.names = {p: c.name for p, c in self.cards.items()}
        self.home = {p: c.header["household"] for p, c in self.cards.items()}
        self.memories = {p: mem.Memory() for p in self.cards}
        self.at = dict(model=model, arm=arm.name, seed=seed)
        self.keep = dict(recent=test.integer("recent_scenes"), chars=test.integer("memory_chars"), felt=arm.brief)

    def _brief(self, person: str, state: RunState, week: int) -> dict:
        me, params = state.people[PersonId(person)], self.run.params
        excess = me.acute_anxiety - me.chronic_anxiety
        text = agent.brief(state, PersonId(person), params, {PersonId(k): v for k, v in self.names.items()},
                           frozenset(self.cards), self.test.values["variant"], week=week, own=True) if self.arm.brief else ""
        return {"person": person, "brief": text, "band": contact.band_of(excess, params), "excess": round(excess, 6)}

    def recall(self, person: str, present: Sequence[str], week: int) -> str:
        if not self.arm.memory:
            return ""
        return mem.recall(self.memories[person], present, self.names, week=week, **self.keep)

    def _scene(self, plan: scheduler.Planned, state: RunState, briefs: Mapping[str, str], week: int) -> dict:
        variant = self.test.values["variant"]
        table = {q: agent.Seat(q, agent.system_text(self.cards[q], briefs[q], variant), self.model, self.arm.name,
                               self.seed, week, plan.id, variant) for q in plan.speakers}
        seen = {q: "\n\n".join(x for x in (self.recall(q, [o for o in plan.speakers if o != q], week), plan.premises[q])
                               if x) for q in plan.speakers}
        turns, end = scheduler.play_scene(self.caller, dataclasses.replace(plan, premises=seen), table, state,
                                          self.run.params, self.names)
        coding = mediator.code(self.caller, turns, plan.speakers, self.names, model=self.coder, arm=self.arm.name,
                               seed=self.seed, week=week, scene=plan.id, n=1)
        prompt = "\n".join(mediator.coding_prompt(turns, plan.speakers, self.names))
        return {"id": plan.id, "kind": plan.kind, "speakers": list(plan.speakers),
                "witnesses": [w for w in scheduler.witnesses(state, self.run.parts.visibility, plan.speakers)
                              if w in self.cards],
                "premises": dict(plan.premises), "turns": turns, "end": end, "coding": coding,
                "coding_prompt_hash": text_hash(prompt)}

    def __call__(self, week: int, agents: tuple[str, ...], state: RunState) -> dict:
        if self.arm.memory:
            mem.feel_all({q: self.memories[q] for q in agents}, state)
        people = [self._brief(q, state, week) for q in agents]
        briefs = {r["person"]: r["brief"] for r in people}
        plain = {q: agent.system_text(self.cards[q], briefs[q], None) for q in agents}
        others = {q: {o: self.names[o] for o in agents if o != q} for q in agents}
        most = load_rules()["max_contacts"]
        # Nothing in a week waits on another scene of it, so each round of calls runs together; results keep their order.
        with ThreadPoolExecutor(self.test.integer("max_concurrency")) as pool:
            intents = list(pool.map(lambda q: agent.intent(
                self.caller, self.cards[q], plain[q], self.recall(q, list(others[q]), week), others[q], most, week=week,
                **self.at), agents))
            a, b = self.test.values["plant_from"], self.test.values["plant_to"]
            plant = (a, b) if week == self.test.integer("plant_week") and {a, b} <= set(agents) else None
            plans, dropped = scheduler.plan_week(intents, self.home, self.names, seed=self.seed, week=week, plant=plant)
            scenes = list(pool.map(lambda s: self._scene(s, state, briefs, week), plans))
            remembered, notes = [], []
            if self.arm.memory:
                remembered = sum(pool.map(lambda q: mem.remember(
                    self.caller, self.memories[q], q, plain[q], scenes, self.names, week=week, **self.at), agents), [])
                every = self.test.integer("tie_note_weeks")
                if (week + 1) % every == 0:
                    notes = sum(pool.map(lambda q: mem.take_stock(
                        self.caller, self.memories[q], q, plain[q], self.names, since=week + 1 - every, week=week,
                        **self.keep, **self.at), agents), [])
        return {"week": week, "people": people, "intents": intents, "scenes": scenes, "dropped": dropped,
                "remembered": remembered, "tie_notes": notes}

    def ask_facts(self, week: int, state: RunState) -> list[dict]:
        """V2 at the start of ``week``, before anything of that week is played (`year_checks.ask_facts`)."""
        def one(q):
            system = agent.system_text(self.cards[q], self._brief(q, state, week)["brief"], None)
            return year_checks.ask_facts(
                self.caller, q, system, self.recall(q, [o for o in self.cards if o != q], week), self.test,
                judge=self.judge, week=week, **self.at)

        there = [q for q in self.cards if state.people[PersonId(q)].alive]
        with ThreadPoolExecutor(self.test.integer("max_concurrency")) as pool:
            return list(pool.map(one, there))


def _usd(settings: Settings, model: str, tokens_in: float, tokens_out: float) -> float:
    pin, pout = settings.prices(model)
    return (tokens_in * pin + tokens_out * pout) / 1_000_000


def week_worst(settings: Settings, test: FamilyTest, model: str) -> float:
    """VF.40's worst case of one week: the most scenes and turns the rules allow, a reflect call at every turn, every
    text at `worst_case_chars_per_token`, every output at its ceiling, every call asked `schema_attempts` times."""
    rules, cpt, cards = load_rules(), settings.number("worst_case_chars_per_token"), load_cards(test.values["family"], holds=True)
    turns, n = rules["max_turns"], len(cards)
    out = {r: settings.integer(f"max_tokens.{r}") for r in
           ("turn", "reflect", "coding", "intent", "gist", "tie_note", "facts", "check")}
    texts = [v for t in (load_prompts(), load_wording()) for v in t.values()]
    guide = sum(len(v) for r in load_guide() for v in r.values())
    # One prompt at most: every fixed word of the arm, each tie line once for each person, a card, a full memory.
    fixed = (sum(map(len, texts)) + n * max(map(len, texts)) + max(len(c.text) for c in cards.values())
             + test.integer("memory_chars") + guide) / cpt
    scene = turns * (out["turn"] + out["reflect"] + 4 * max(map(len, texts)) / cpt)
    cost = lambda who, role, size: _usd(settings, who, size, out[role])  # noqa: E731
    week = rules["max_scenes"] * (turns * (cost(model, "turn", fixed + scene) + cost(model, "reflect", fixed + scene))
                                  + cost(settings.get("mediator"), "coding", fixed + scene))
    week += n * (cost(model, "intent", fixed) + cost(model, "tie_note", fixed)
                 + cost(model, "gist", fixed + rules["max_scenes"] * scene))
    judge = settings.get("judge")  # V2's questions and V7's reading fall in some weeks; every week leaves room for them
    week += n * (cost(model, "facts", fixed) + cost(judge, "check", fixed + out["facts"]))
    week += cost(judge, "check", fixed + rules["max_scenes"] * scene)
    return settings.integer("schema_attempts") * week


def run_estimate(settings: Settings, model: str, weeks: int) -> float:
    """The plan's §5 estimate of a run: 6 scenes a week of 6 turns, 14.8% of turns reflected, memory included. V2 and V7
    add about $0.15 a run, which the cap's own check covers."""
    each = lambda who, role: _usd(settings, who, settings.number(f"estimate_input.{role}"),  # noqa: E731
                                  settings.number(f"estimate_output.{role}"))
    week = {"turn": 36, "reflect": 5.3, "intent": 7, "gist": 7, "tie_note": 1.75}
    return weeks * (sum(n * each(model, r) for r, n in week.items()) + 6 * each(settings.get("mediator"), "coding"))


class Interrupted(RuntimeError):
    """The person running the set stopped it: nothing more is sent, and what was paid for is kept."""


def stale(record: Mapping, test: FamilyTest, settings: Settings, model: str | None = None) -> str | None:
    """Why a written run is not a run of this test, or None: runs by another model or of another test are never pooled
    (VF.44)."""
    now = {"model": model or test.values["model"], "mediator": settings.get("mediator"), "test_hash": test_hash(test)}
    other = [k for k, v in now.items() if record[k] != v]
    return f"{record['run_id']} is a run of another series: its {', '.join(other)} differ (VF.44)" if other else None


def test_hash(test: FamilyTest) -> str:
    return text_hash(canonical_json(dict(test.values)))


@contextlib.contextmanager
def alone(runs: Path) -> Iterator[None]:
    """One live Stage 2 process at a time: two would each count the cap from their own start, and buy the same calls."""
    (runs / "stage2").mkdir(parents=True, exist_ok=True)
    fd = os.open(runs / "stage2", os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another live Stage 2 process is running; let it finish or stop it first") from None
        yield
    finally:
        os.close(fd)


class WeekGate:
    """Purpose: the live transport of one run, which checks the cap before the first call it sends in a week, and so stops
             before a week it may not be able to pay for; a week answered from the cache is never stopped.
             ``together`` runs share the budget, so each leaves room for a worst week of all of them.
    Spec:    docs/virtual_family_spec.md#VF.40
    Tests:   tests/experiments/virtual_family/test_vf_harness.py::test_vf40_stops_before_the_cap
    """

    def __init__(self, transport, budget: Budget, worst: float, together: int = 1, stop: threading.Event | None = None):
        self.transport, self.budget, self.worst, self.stop = transport, budget, worst * together, stop or threading.Event()
        self.week, self.checked, self.lock = 0, False, threading.Lock()

    def start(self, week: int) -> None:
        self.week, self.checked = week, False

    def send(self, body: dict):
        with self.lock:
            if not self.checked:
                self.budget.check(self.week, self.worst)
                self.checked = True
        if self.stop.is_set():
            raise Interrupted("stopped by the person running it; the same command goes on from here")
        return self.transport.send(body)


@dataclasses.dataclass
class Played:
    """One run as it stands in memory: its record, and what the checks and the report read."""

    record: dict
    weeks: list
    summary: dict | None
    run: Run
    patterns: list   # one entry a week: the patterns standing then, as [pattern, subject] pairs
    held: list       # the same, as the engine's own readings, for the family diagram
    probes: dict     # v2: each person's answers and marks; v7: each week's mentions of the planted news


def _levels(run: Run) -> dict:
    """Each member's basic and working level, kept apart (T-353)."""
    return {p.value: {"basic": round(x.basic_level, 3), "working": round(x.functional_level, 3)}
            for p, x in sorted(run.state.people.items(), key=lambda kv: kv[0].value) if x.role is Role.MEMBER}


def play_run(test: FamilyTest, arm: str, seed: int, repeat: int, *, settings: Settings | None = None, transport=None,
             budget: Budget | None = None, together: int = 1, weeks: int | None = None, runs: Path = VF_RUNS,
             model: str | None = None, sleep=None, stop: threading.Event | None = None) -> Played:
    """Purpose: one run to an honest status, from its cache and, with a transport, live. ``weeks`` under the test's own
             plays the first weeks only; a later call without it goes on from there. The cache is saved after every week.
    Spec:    docs/virtual_family_spec.md#VF.38, #VF.40, #VF.49
    Tests:   tests/experiments/virtual_family/test_vf_harness.py::test_vf49_resume_equals_unbroken_run,
             tests/experiments/virtual_family/test_vf_harness.py::test_vf40_stops_before_the_cap
    """
    settings, rid = settings or load_llm(), run_id(arm, seed, repeat)
    model, planned = model or test.values["model"], weeks or test.integer("weeks")
    cache = ResponseCache.load(runs / "stage2" / rid / "responses.jsonl.gz", runs=runs)
    gate = None
    if transport is not None:
        if budget is None:
            raise ValueError("a live run needs a budget (VF.40)")
        transport = gate = WeekGate(transport, budget, week_worst(settings, test, model), together, stop)
    caller = agent.Caller(settings, cache, f"vf-stage2-{rid}", transport, budget, **({"sleep": sleep} if sleep else {}))
    run = build_family(test, arm, seed)
    player = WeekPlayer(test, test.arms[arm], seed, caller, run, model, settings)
    run.source = source = FamilySource(run.source, run.params, frozenset(player.cards), player)
    held, watch, patterns, status, detail, done = [], run_summary.PatternWatch(run), [], COMPLETE, None, 0
    probes, ask, start = {"v2": [], "v7": []}, set(map(int, test.listed("v2_weeks"))), test.integer("plant_week")
    levels = {"start": _levels(run)}

    def play(week: int) -> None:
        if week in ask:
            probes["v2"] += player.ask_facts(week, run.state)
        if week == planned:  # the year is over; only the questions after it were left
            return
        step(run)
        if start <= week <= start + test.integer("plant_read_weeks"):
            probes["v7"].append(year_checks.find_plant(caller, source.weeks[-1], player.names, judge=player.judge, arm=arm,
                                                       seed=seed))

    try:
        for week in range(planned + 1):
            if gate is not None:
                gate.start(week)
            try:
                play(week)
            finally:
                if cache.new:
                    cache.save()  # every paid answer is on disk before the next week, or before the stop
                    cache.new = 0
            if week < planned:
                watch.after_week(run)
                held.append(dict(watch.held))
                patterns.append(sorted([r.pattern, str(subject)] for subject, r in watch.held.items()))
                done += 1
    except BudgetStop as e:
        status, detail = AT_BUDGET, str(e)
    except Interrupted as e:
        status, detail = INTERRUPTED, str(e)
    except TransientExhausted as e:
        status, detail = TRANSIENT, str(e)
    except NotReplayable as e:
        status, detail = NOT_REPLAYABLE, str(e)
    except PermanentError as e:
        status, detail = PERMANENT, str(e)
    share = invalid_share(source.rows())
    if status == COMPLETE and share > test.number("invalid_share"):
        status, detail = INVALID, f"{share:.1%} of exchanges were illegal or uncoded (VF.22)"
    lost = Counter(f["role"] for f in caller.failures)  # a failed turn is a silence: without this it would pass as one
    worst = max(((lost[r] / caller.asked[r], r) for r in PLAYED_ROLES if caller.asked[r]), default=(0.0, ""))
    if status == COMPLETE and worst[0] > test.number("failed_share"):
        status, detail = INVALID, f"{worst[0]:.1%} of {worst[1]} calls gave no usable answer"
    summary = run_summary.summarize(run, watch, load_first_arm()) if status in (COMPLETE, INVALID) else None
    if summary is not None:
        levels["end"] = _levels(run)
        summary.update(levels=levels, ties={str(t): tie.tie_state.value for t, tie in sorted(run.state.ties.items())},
                       probes_hash=text_hash(canonical_json(probes)), patterns_by_week_hash=text_hash(canonical_json(patterns)),
                       engine_log_hash=text_hash("\n".join(serialize(r) for r in run.records)))
    used = Counter(f"{e['role']}|{e['model']}" for e in cache.entries.values())
    record = {
        "run_id": rid, "arm": arm, "seed": seed, "repeat": repeat, "model": model, "mediator": player.coder,
        "settings": {"brief": test.arms[arm].brief, "memory": test.arms[arm].memory, "variant": test.values["variant"]},
        "test_hash": test_hash(test), "weeks_planned": planned, "weeks_completed": done,
        "status": status, "status_detail": detail, "outcomes": dict(sorted(counts(source.rows()).items())),
        "invalid_share": round(share, 6), "failed_calls": dict(sorted(lost.items())),
        "calls": dict(sorted(used.items())),
        "usd": round(sum(_usd(settings, e["model"], e["usage"].get("input_tokens", 0), e["usage"].get("output_tokens", 0))
                         for e in cache.entries.values()), 6)}
    return Played(record, source.weeks[:done], summary, run, patterns, held, probes)


def write_run(played: Played, runs: Path = VF_RUNS) -> Path:
    """Purpose: a run's outputs (VF.39) but the words' own cache: its record, sidecar, engine log, and each week's patterns.
    Spec:    docs/virtual_family_spec.md#VF.39
    Tests:   tests/experiments/virtual_family/test_vf_harness.py::test_vf38_52_week_stub_run_replays
    """
    out, where = runs / "stage2" / played.record["run_id"], dict(runs=runs, report=runs / "report.md")
    sidecar.write(out / "sidecar.jsonl.gz", played.weeks, runs=runs)
    text = "".join(serialize(r) + "\n" for r in played.run.records)
    files.write_bytes(out / "engine.jsonl.gz", gzip.compress(text.encode("utf-8"), mtime=0), **where)
    body = {**played.record, "summary": played.summary, "patterns_by_week": played.patterns, **played.probes}
    files.write_text(out / "run.json", json.dumps(body, indent=1, ensure_ascii=False) + "\n", **where)
    return out


def replay(directory: Path, test: FamilyTest, runs: Path = VF_RUNS) -> tuple[str | None, Played | None]:
    """Purpose: why a written run does not replay from its cache with no call, or None when its words, acts, engine log
             and readouts all come back the same (VF.38); and the run as replayed.
    Spec:    docs/virtual_family_spec.md#VF.38
    Tests:   tests/experiments/virtual_family/test_vf_harness.py::test_vf38_52_week_stub_run_replays
    """
    was = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    if was["status"] not in (COMPLETE, INVALID):
        return f"{was['run_id']} did not finish ({was['status']})", None
    now = play_run(test, was["arm"], was["seed"], was["repeat"], weeks=was["weeks_planned"], runs=runs, model=was["model"])
    if now.record["status"] != was["status"]:
        return f"{was['run_id']}: {now.record['status']}: {now.record['status_detail']}", now
    if now.weeks != sidecar.read(directory / "sidecar.jsonl.gz"):
        return f"{was['run_id']}: the words or codings differ", now
    a, b = (run_summary.behavior(json.loads(canonical_json(s))) for s in (was["summary"], now.summary))
    return (None if a == b else f"{was['run_id']}: the engine's log or readouts differ"), now


def budget_for(settings: Settings, runs: Path, estimate: float) -> Budget:
    """Stage 2's own money (owner, 2027-01-01), refused before anything is sent if the estimate does not fit (VF.40)."""
    cap, paid = settings.number("cap_stage2_usd"), spent(settings, runs / "stage2")
    if paid + estimate > cap:
        raise OverCap(f"Stage 2: spent ${paid:.2f} + estimate ${estimate:.2f} > cap ${cap:.2f}")
    return Budget(pool_cap=cap, total_cap=cap, pool_spent=paid, total_spent=paid)


def run_set(test: FamilyTest, wanted: Sequence[tuple[str, int, int]], *, transport, settings: Settings | None = None,
            weeks: int | None = None, together: int = 1, runs: Path = VF_RUNS, model: str | None = None,
            sleep=None) -> list[dict]:
    """Purpose: several live runs, ``together`` at a time under one budget, each written as it ends. Runs already complete at
             this length are left alone.
    Spec:    docs/virtual_family_spec.md#VF.35, #VF.40
    Tests:   tests/experiments/virtual_family/test_vf_harness.py::test_vf40_a_set_over_the_cap_is_refused
    """
    settings, length = settings or load_llm(), weeks or test.integer("weeks")
    left = []
    for w in wanted:
        path = runs / "stage2" / run_id(*w) / "run.json"
        was = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if was and (why := stale(was, test, settings, model)):
            raise ValueError(f"{why}; move it out of {path.parent.parent} to start again")
        if was.get("status") in (COMPLETE, INVALID) and was["weeks_planned"] >= length:
            log.info("%s is done; left as it is", run_id(*w))
        else:
            left.append(w)
    budget = budget_for(settings, runs, len(left) * run_estimate(settings, model or test.values["model"], length))

    def one(w):
        played = play_run(test, *w, settings=settings, transport=transport, budget=budget, together=together,
                          weeks=weeks, runs=runs, model=model, sleep=sleep, stop=stop)
        write_run(played, runs)
        log.info("%s: %s, %d weeks, $%.2f", played.record["run_id"], played.record["status"],
                 played.record["weeks_completed"], played.record["usd"])
        return played.record

    stop = threading.Event()
    with ThreadPoolExecutor(together) as pool:
        try:
            return list(pool.map(one, left))
        except BaseException:  # Ctrl-C, or a run that broke: the others send nothing more, and are written as they stand
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def quiet_patterns(test: FamilyTest, seed: int) -> dict[str, int]:
    """Weeks in each pattern when nobody does anything for the whole year: what the starting state and lack of contact
    alone show, and so no finding about the family."""
    run = build_family(test, test.base.name, seed)
    run.source = FamilySource(run.source, run.params, frozenset(load_cards(test.values["family"])),
                              lambda week, agents, state: {"week": week, "scenes": []})
    watch = run_summary.PatternWatch(run)
    for _ in range(test.integer("weeks")):
        step(run)
        watch.after_week(run)
    return dict(run_summary.summarize(run, watch, load_first_arm())["patterns"]["subject_weeks"])


def v9_round(test: FamilyTest, *, transport=None, budget: Budget | None = None, settings: Settings | None = None,
             runs: Path = VF_RUNS, scenes: int = 12, sleep=None) -> Path:
    """Purpose: V9's sheet: ``scenes`` drawn from the base's first runs, each played again from the card and the premise
             alone (no brief, memory or reflect gate), both versions written unlabelled, the key in its own file.
    Spec:    docs/virtual_family_spec.md#10 (V9)
    Tests:   tests/experiments/virtual_family/test_vf_year_checks.py::test_v9_round_plays_the_baseline_from_the_card_alone
    """
    settings, arm, out = settings or load_llm(), test.base.name, runs / "stage2" / "v9"
    ids = [run_id(arm, int(s), 1) for s in test.listed("seeds")]
    for rid in ids:
        was = json.loads((runs / "stage2" / rid / "run.json").read_text(encoding="utf-8"))
        why = stale(was, test, settings)
        if why or was["status"] != COMPLETE or was["weeks_planned"] != test.integer("weeks"):
            raise ValueError(why or f"{rid} is not a complete, valid run of the whole year; V9 draws from nothing less")
    cars = {rid: sidecar.read(runs / "stage2" / rid / "sidecar.jsonl.gz") for rid in ids}
    cards, variant = load_cards(test.values["family"], holds=True), test.values["variant"]
    names, cache = {p: c.name for p, c in cards.items()}, ResponseCache.load(out / "responses.jsonl.gz", runs=runs)
    caller = agent.Caller(settings, cache, "vf-stage2-v9", transport, budget, **({"sleep": sleep} if sleep else {}))
    pairs = []
    try:
        for n, (rid, week, scene) in enumerate(year_checks.v9_pick(cars, scenes), start=1):
            if budget is not None:
                budget.check(n, week_worst(settings, test, test.values["model"]))
            table = {q: agent.Seat(q, agent.system_text(cards[q], "", variant), test.values["model"], "card_only", n, week,
                                   scene["id"], variant) for q in scene["speakers"]}
            first = scene["turns"][0]
            turns, _ = scheduler.run_turns(
                caller, table, None, None, names, speakers=scene["speakers"], premise=scene["premises"],
                opening=first["says"] if first["fixed"] else None, max_turns=load_rules()["max_turns"], reflect=False)
            pairs.append((f"{rid}|{week}|{scene['id']}", scene, {**scene, "turns": turns}))
    finally:
        if cache.new:
            cache.save()
    sheet, key = year_checks.v9_sheet(pairs, names)
    where = dict(runs=runs, report=runs / "report.md")
    files.write_text(out / "sheet.md", f"# V9: rate each transcript from 1 to 5\n\n> {load_prompts()['report.framing']}\n\n"
                     f"{load_prompts()['report.v9_task']}\n\n{sheet}", **where)
    files.write_text(out / "key.json", json.dumps(key, indent=1) + "\n", **where)
    return out / "sheet.md"


def gate_set(test: FamilyTest) -> list[tuple[str, int, int]]:
    """Every run the Stage 2 gate needs: each gate arm at each seed, as many times as the test says."""
    return [(a, int(s), r) for a in test.listed("gate_arms") for r in range(1, test.integer(f"repeats.{a}") + 1)
            for s in test.listed("seeds")]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", help="comma-separated run ids such as base-s1-r1; default the gate's whole set")
    ap.add_argument("--weeks", type=int, help="play only the first weeks; a later call goes on from there")
    ap.add_argument("--together", type=int, default=1, help="runs at the same time")
    ap.add_argument("--v9", action="store_true", help="make V9's blind sheet from the finished base runs")
    ap.add_argument("--live", action="store_true", help="send uncached calls to the API, under cap_stage2_usd")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    test, settings, known = load_test(), load_llm(), gate_set(load_test())
    wanted = known if args.runs is None else [w for w in known if run_id(*w) in args.runs.split(",")]
    if args.runs is not None and len(wanted) != len(args.runs.split(",")):
        raise SystemExit(f"--runs names a run outside the gate's set: {[run_id(*w) for w in known]}")
    if not args.live:
        if args.v9:
            print(v9_round(test))
            return 0
        bad = [why for w in wanted if (why := replay(VF_RUNS / "stage2" / run_id(*w), test)[0])]
        print("\n".join(bad) or f"{len(wanted)} runs replay")
        return 1 if bad else 0
    from experiments.llm_agents.client import AnthropicTransport
    transport = AnthropicTransport(settings)
    transport.check_models({test.values["model"], settings.get("mediator"), settings.get("judge")})
    with alone(VF_RUNS):
        if args.v9:
            print(v9_round(test, transport=transport, budget=budget_for(settings, VF_RUNS, 1.0), settings=settings))
            return 0
        records = run_set(test, wanted, transport=transport, settings=settings, weeks=args.weeks, together=args.together)
    for r in records:
        print(r["run_id"], r["status"], r["weeks_completed"], f"${r['usd']:.2f}", r["status_detail"] or "")
    return 0 if all(r["status"] == COMPLETE for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
