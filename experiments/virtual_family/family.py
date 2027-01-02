"""The family a 52-week run starts from: assembled by the engine, with the test's events and coach ties.

Purpose: build the run's engine state from the test's file (VF.32): the event schedule at the engine's own sizes, and
         the coach's ties switched off (VF.8). Nothing here is under, or changes, the engine.
Spec:    docs/virtual_family_spec.md#VF.8, #VF.32; docs/plan_vf_stage2.md#6
Tests:   tests/experiments/virtual_family/test_vf_stage2_config.py
"""

from __future__ import annotations

from experiments.llm_agents.source import Run
from experiments.virtual_family.config import FamilyTest
from src.bowen.engine.event_sizes import sized_intensity
from src.bowen.engine.events import Channel, Event, EventId, Mechanism, SourcePosition
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.objects import Role
from src.bowen.ensemble.criteria import FAMILIES
from src.bowen.io.load import load_constants, load_event_kinds, load_family
from src.bowen.scenario.assemble import assemble
from src.bowen.scenario.params import engine_params
from src.bowen.scenario.scripted_source import ScriptedSource


def schedule(test: FamilyTest, constants, kinds) -> tuple[Event, ...]:
    """The test's life events, each at the intensity and for the weeks the engine's own table gives it."""
    params, out = engine_params(constants), []
    for i, (kind, person, week) in enumerate(test.events.values()):
        intensity, weeks = sized_intensity(kinds, params, kind, "self")
        out.append(Event(id=EventId(week, "stage2", i), kind=kind, mechanism=Mechanism.EXOGENOUS_STRESSOR, sender=None,
                         targets=(PersonId(person),), intensity=intensity, timestamp=week, duration=weeks,
                         exogenous=True, source_position=SourcePosition.NONE, channel=Channel.EXOGENOUS))
    return tuple(out)


def build_family(test: FamilyTest, arm: str, seed: int) -> Run:
    """Purpose: a fresh run of the test's family; its source is the event script alone until the arm's is set.
    Spec:    docs/virtual_family_spec.md#VF.8, #VF.32
    Tests:   tests/experiments/virtual_family/test_vf_stage2_config.py::test_vf8_coach_ties_carry_no_acts
    """
    constants, kinds, name = load_constants(), load_event_kinds(), test.values["family"]
    family, weeks = load_family(FAMILIES[name]), test.integer("weeks")
    script = ScriptedSource(f"{name}-stage2", weeks, schedule(test, constants, kinds), ())
    parts = assemble(constants, kinds, family, script, seed=seed)
    if test.values["coach_ties"] == "off":
        for pid, person in parts.state.people.items():
            if person.role is Role.EXTERNAL:
                for tie in parts.state.ties_of(pid):
                    tie.interactive = False
    return Run(arm, seed, weeks, parts.state, parts.params, script, None, family, parts)
