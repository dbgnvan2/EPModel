"""The arm's config, cards and schemas, read strictly.

Purpose: load `config/llm.md`, `state_wording.md`, `prompts.md`, `coding_guide.md`, `tests/bench.md`, the output
         schemas and the persona cards, refusing a missing or unknown entry, so no setting or word lives in code.
Spec:    docs/virtual_family_spec.md#VF.10, #VF.11, #VF.13, #VF.20, #VF.40, #VF.42, #VF.48; docs/plan_vf_stage1.md#1
Tests:   tests/experiments/virtual_family/test_vf_bench.py

Pure: reads files, writes nothing. Each config file holds one table, read by the engine's own parser.
"""

from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from src.bowen.scenario.config_parse import ConfigError, parse_table_document

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config"
PERSONAS = HERE / "personas"
VF_RUNS = HERE / "runs"
ROLES = ("turn", "reflect", "coding", "judge", "intent", "gist", "tie_note", "facts", "check")


def _plain(cell: str) -> str:
    return cell.strip().strip("`").strip()


def _table(path: Path, columns: tuple[str, ...]) -> tuple[dict[str, str], ...]:
    doc = parse_table_document(path.read_text(encoding="utf-8"), columns=columns, metadata_keys=frozenset(),
                               source=str(path))
    return tuple({k: _plain(v) for k, v in row.items()} for row in doc.rows)


def _pairs(path: Path, columns: tuple[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for row in _table(path, columns):
        key, value = row[columns[0]], row[columns[1]]
        if key in out:
            raise ConfigError(f"{path}: {key!r} given twice")
        out[key] = value
    return out


def _listed(value: str) -> tuple[str, ...]:
    return tuple(v.strip() for v in value.split(",") if v.strip())


@dataclass(frozen=True)
class Settings:
    """`llm.md`. Its `number` and `integer` serve the experiment's retry loop and transport as well (duck-typed)."""

    values: Mapping[str, str]

    def get(self, key: str) -> str:
        if key not in self.values:
            raise ConfigError(f"llm.md has no setting {key!r}")
        return self.values[key]

    def number(self, key: str) -> float:
        return float(self.get(key))

    def integer(self, key: str) -> int:
        return int(self.get(key))

    def listed(self, key: str) -> tuple[str, ...]:
        return _listed(self.get(key))

    def thinking(self, model: str) -> str:
        return self.get(f"thinking.{model}")

    def effort(self, model: str) -> str:
        return self.get(f"effort.{model}")

    def prices(self, model: str) -> tuple[float, float]:
        return self.number(f"price_input.{model}"), self.number(f"price_output.{model}")

    def models(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.listed("candidates") + (self.get("mediator"), self.get("judge"))))


def _llm_keys(values: Mapping[str, str]) -> set[str]:
    models = set(_listed(values.get("candidates", ""))) | {values.get("mediator", ""), values.get("judge", "")}
    keys = {"candidates", "mediator", "judge", "prices_read", "worst_case_chars_per_token", "cap_stage12_usd", "cap_stage2_usd",
            "schema_attempts", "timeout_seconds", "max_attempts", "backoff_base_seconds", "backoff_cap_seconds",
            "retry_after_max_seconds"}
    keys |= {f"{p}.{m}" for m in models for p in ("thinking", "effort", "price_input", "price_output")}
    keys |= {f"{p}.{r}" for r in ROLES for p in ("max_tokens", "estimate_input", "estimate_output")}
    return keys


def load_llm(path: Path = CONFIG / "llm.md") -> Settings:
    values = _pairs(path, ("setting", "value"))
    wanted = _llm_keys(values)
    missing, unknown = wanted - set(values), set(values) - wanted
    if missing or unknown:
        raise ConfigError(f"{path}: missing {sorted(missing)}, unknown {sorted(unknown)}")
    return Settings(MappingProxyType(values))


@functools.lru_cache(maxsize=4)
def load_wording(path: Path = CONFIG / "state_wording.md") -> Mapping[str, str]:
    return MappingProxyType(_pairs(path, ("key", "value")))


@functools.lru_cache(maxsize=4)
def load_prompts(path: Path = CONFIG / "prompts.md") -> Mapping[str, str]:
    return MappingProxyType({k: v.replace("\\n", "\n") for k, v in _pairs(path, ("key", "text")).items()})


@functools.lru_cache(maxsize=4)
def load_guide(path: Path = CONFIG / "coding_guide.md") -> tuple[dict[str, str], ...]:
    return _table(path, ("kind", "definition", "example_1", "example_2"))


RULES = ("max_contacts", "max_speakers", "max_scenes", "max_turns", "home_premises")


@functools.lru_cache(maxsize=4)
def load_rules(path: Path = CONFIG / "scheduler.md") -> Mapping[str, int]:
    values = _pairs(path, ("key", "value"))
    if set(values) != set(RULES):
        raise ConfigError(f"{path}: holds {sorted(values)}, wants {sorted(RULES)}")
    return MappingProxyType({k: int(v) for k, v in values.items()})


@functools.lru_cache(maxsize=16)
def load_schema(name: str) -> dict:
    return json.loads((CONFIG / "schemas" / f"{name}.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Scene:
    name: str
    speakers: tuple[str, ...]
    premise: str
    probe: str | None
    opening: str | None


@dataclass(frozen=True)
class Arm:
    name: str
    scene: str
    probe: str | None      # bench keys from PROBES, joined by + to set several (revision 6); None for no probe
    variant: str           # gate (VF.12) or words (D3)
    own: bool = False      # B1 (T-346): each agent reads its own earlier thoughts and held-back reactions


@dataclass(frozen=True)
class Bench:
    values: Mapping[str, str]
    scenes: Mapping[str, Scene]
    arms: Mapping[str, Arm]

    def number(self, key: str) -> float:
        return float(self.values[key])

    def integer(self, key: str) -> int:
        return int(self.values[key])

    def listed(self, key: str) -> tuple[str, ...]:
        return _listed(self.values[key])

    def seeds_of(self, arm: str) -> tuple[int, ...]:
        key = "material_seeds" if arm in self.listed("material_arms") else "seeds"
        return tuple(int(s) for s in self.listed(key))

    def own_pairs(self) -> list[tuple[str, str]]:
        """B1 (T-346): each `own` arm with the arm that differs from it in that setting alone (VF.32), as
        (base, own) names."""
        return [(b.name, a.name) for a in self.arms.values() if a.own for b in self.arms.values()
                if replace(a, name=b.name, own=False) == b]


PROBES = ("anxiety.low", "anxiety.mid", "anxiety.high", "level.low", "level.high")
VARIANTS = ("gate", "words")


def load_bench(path: Path = CONFIG / "tests" / "bench.md") -> Bench:
    values = _pairs(path, ("key", "value"))
    scenes, arms = {}, {}
    for key in values:
        m = re.fullmatch(r"scene\.(\w+)\.speakers", key)
        if m:
            name = m.group(1)
            scenes[name] = Scene(name, _listed(values[key]), values[f"scene.{name}.premise"],
                                 values.get(f"scene.{name}.probe"), values.get(f"scene.{name}.opening"))
        m = re.fullmatch(r"arm\.(\w+)", key)
        if m:
            scene, probe, variant, *more = _listed(values[key])
            probe = None if probe == "none" else probe
            if scene not in {k.split(".")[1] for k in values if k.startswith("scene.")} or \
                    (probe is not None and not set(probe.split("+")) <= set(PROBES)) or variant not in VARIANTS \
                    or more not in ([], ["own"]):
                raise ConfigError(f"{path}: arm {m.group(1)!r} is malformed: {values[key]!r}")
            arms[m.group(1)] = Arm(m.group(1), scene, probe, variant, bool(more))
    for arm in arms.values():
        if arm.probe is not None and scenes[arm.scene].probe is None:
            raise ConfigError(f"{path}: arm {arm.name!r} probes scene {arm.scene}, which names no probe person")
    bench = Bench(MappingProxyType(values), MappingProxyType(scenes), MappingProxyType(arms))
    lone = {a.name for a in arms.values() if a.own} - {own for _, own in bench.own_pairs()}
    if lone:
        raise ConfigError(f"{path}: no arm differs from {sorted(lone)} in `own` alone (VF.32)")
    return bench


@dataclass(frozen=True)
class RunArm:
    name: str
    brief: bool
    memory: bool


@dataclass(frozen=True)
class FamilyTest:
    """`tests/stage2.md`: one test of 52-week runs (VF.32)."""

    values: Mapping[str, str]
    arms: Mapping[str, RunArm]
    events: Mapping[str, tuple[str, str, int]]   # event.N -> (kind, person, week)

    def number(self, key: str) -> float:
        return float(self.values[key])

    def integer(self, key: str) -> int:
        return int(self.values[key])

    def listed(self, key: str) -> tuple[str, ...]:
        return _listed(self.values[key])

    @property
    def base(self) -> RunArm:
        return next(iter(self.arms.values()))

    def skipped_facts(self, week: int) -> set[tuple[str, int]]:
        """V2's facts an event has made untrue by ``week``: (person, fact number)."""
        if week <= self.events[self.values["v2_skip_event"]][2]:
            return set()
        return {(p, int(n)) for p, n in (x.split(":") for x in self.listed("v2_skip"))}


TEST_KEYS = frozenset({"family", "weeks", "seeds", "model", "variant", "coach_ties", "gate_arms", "most", "invalid_share", "failed_share",
                       "tie_note_weeks", "recent_scenes", "memory_chars", "v2_weeks", "v2_skip", "v2_skip_event",
                       "plant_week", "plant_from", "plant_to", "plant_read_weeks", "max_concurrency"})
MAX_WEEKS = 52  # VF.14's yearly note, for runs longer than this, is not built


def load_test(path: Path = CONFIG / "tests" / "stage2.md") -> FamilyTest:
    """Purpose: the test's file, read strictly; refused unless every arm differs from the first in exactly one setting.
    Spec:    docs/virtual_family_spec.md#VF.32
    Tests:   tests/experiments/virtual_family/test_vf_stage2_config.py::test_vf32_arms_differ_in_one_setting
    """
    values = _pairs(path, ("key", "value"))
    on, arms, events = {"on": True, "off": False}, {}, {}
    for key, value in values.items():
        if key.startswith("arm."):
            cells = _listed(value)
            if len(cells) != 2 or not set(cells) <= set(on):
                raise ConfigError(f"{path}: {key} is brief, memory, each on or off; got {value!r}")
            arms[key[4:]] = RunArm(key[4:], *(on[c] for c in cells))
        elif key.startswith("event."):
            kind, person, week = _listed(value)
            events[key] = (kind, person, int(week))
    wanted = TEST_KEYS | {f"arm.{a}" for a in arms} | {f"repeats.{a}" for a in arms} | set(events)
    if set(values) != wanted:
        raise ConfigError(f"{path}: missing {sorted(wanted - set(values))}, unknown {sorted(set(values) - wanted)}")
    test = FamilyTest(MappingProxyType(values), MappingProxyType(arms), MappingProxyType(events))
    for arm in list(arms.values())[1:]:
        differ = [f for f in ("brief", "memory") if getattr(arm, f) != getattr(test.base, f)]
        if len(differ) != 1:
            raise ConfigError(f"{path}: arm {arm.name!r} differs from {test.base.name!r} in {differ or 'nothing'}; "
                              "arms differ in exactly one setting (VF.32)")
    if values["coach_ties"] not in on or values["variant"] not in VARIANTS or not 0 < int(values["weeks"]) <= MAX_WEEKS:
        raise ConfigError(f"{path}: coach_ties is on or off, variant one of {VARIANTS}, weeks 1 to {MAX_WEEKS}")
    if not set(_listed(values["gate_arms"])) <= set(arms) or values["v2_skip_event"] not in events:
        raise ConfigError(f"{path}: gate_arms or v2_skip_event names nothing in this file")
    return test


@dataclass(frozen=True)
class Card:
    """One persona card (VF.10): the header, the relatives table, and the text the agent reads."""

    header: Mapping[str, str]
    relatives: Mapping[str, str]
    text: str

    @property
    def id(self) -> str:
        return self.header["id"]

    @property
    def name(self) -> str:
        return self.header["name"]

    def section(self, title: str) -> str:
        m = re.search(rf"^## {re.escape(title)}\n(.*?)(?=^## |\Z)", self.text, re.S | re.M)
        return m.group(1).strip() if m else ""


def _md_tables(text: str) -> list[list[list[str]]]:
    tables, current = [], []
    for line in text.splitlines():
        if line.strip().startswith("|"):
            cells = [_plain(c) for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= {"-", ":", " "} for c in cells):
                current.append(cells)
        elif current:
            tables.append(current)
            current = []
    if current:
        tables.append(current)
    return tables


HOLDS = "What they hold to"  # VF.10, Stage 2 (docs/vf_revision6.md, B3): `[I]`; the bench's agents never read it


def load_card(path: Path, holds: bool = False) -> Card:
    raw = path.read_text(encoding="utf-8")
    tables = _md_tables(raw.split("\n## ", 1)[0])
    if len(tables) != 2 or tables[0][0] != ["field", "value"] or tables[1][0] != ["person", "to me"]:
        raise ConfigError(f"{path}: a card opens with a field table and a relatives table")
    start = raw.find("## Facts")
    if start < 0:
        raise ConfigError(f"{path}: no Facts section")
    return Card(MappingProxyType(dict(r for r in tables[0][1:])), MappingProxyType(dict(r for r in tables[1][1:])),
                (raw if holds else raw.split(f"\n## {HOLDS}\n", 1)[0])[start:].strip())


@functools.lru_cache(maxsize=4)
def load_cards(family: str, holds: bool = False) -> Mapping[str, Card]:
    """The family's cards; ``holds`` adds what each person holds to, which only Stage 2 shows."""
    cards = {}
    for path in sorted((PERSONAS / family).glob("*.md")):
        card = load_card(path, holds)
        if card.id != path.stem:
            raise ConfigError(f"{path}: id {card.id!r} is not the file's name")
        cards[card.id] = card
    return MappingProxyType(cards)


@functools.lru_cache(maxsize=2)
def load_facts(family: str, path: Path = CONFIG / "tests" / "facts.md") -> Mapping[str, tuple[tuple[int, str, str], ...]]:
    """V2's questions: person -> (number, fact as the card states it, question). Refused unless every fixed fact on every
    card has exactly one. Each person's last row is what they hold to (B3), asked with the question for ``holds``."""
    asked = {(r["person"], r["fact"]): r["question"] for r in _table(path, ("person", "fact", "question"))}
    holds = asked.pop(("all", "holds"), None)
    out = {}
    for person, card in load_cards(family, holds=True).items():
        facts = [x[2:].strip() for x in card.section("Fixed facts").splitlines() if x.startswith("- ")]
        missing = [n for n in range(1, len(facts) + 1) if (person, str(n)) not in asked]
        if missing:
            raise ConfigError(f"{path}: no question for {person}'s facts {missing}")
        if holds is None or not card.section(HOLDS):
            raise ConfigError(f"{path}: no question for what people hold to, or nothing on {person}'s card")
        out[person] = tuple((n, fact, asked.pop((person, str(n)))) for n, fact in enumerate(facts, start=1))
        out[person] += ((len(facts) + 1, " ".join(x[2:] for x in card.section(HOLDS).splitlines()), holds),)
    if asked:
        raise ConfigError(f"{path}: questions for facts no card has: {sorted(asked)}")
    return MappingProxyType(out)


def valid(value, schema: dict) -> bool:
    """The subset of JSON Schema the arm's schemas use: object, array, string, enum, integer, number, boolean."""
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            return False
        props = schema.get("properties", {})
        if set(schema.get("required", ())) - set(value):
            return False
        if schema.get("additionalProperties") is False and set(value) - set(props):
            return False
        return all(valid(v, props[k]) for k, v in value.items() if k in props)
    if kind == "array":
        return isinstance(value, list) and all(valid(v, schema.get("items", {})) for v in value)
    if kind == "string":
        return isinstance(value, str) and ("enum" not in schema or value in schema["enum"])
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "boolean":
        return isinstance(value, bool)
    return kind is None
