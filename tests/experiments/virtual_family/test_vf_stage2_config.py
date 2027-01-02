"""Stage 2 step 2: the test's file, its arms, its events and the coach ties (docs/plan_vf_stage2.md §2).

Purpose: a second difference between arms is refused (VF.32); the coach carries nothing (VF.8); events arrive once.
Spec:    docs/virtual_family_spec.md#VF.8, #VF.32
Tests:   this file
"""

import pytest

from experiments.llm_agents.source import execute
from experiments.virtual_family.config import CONFIG, load_cards, load_test
from experiments.virtual_family.family import build_family
from src.bowen.engine.events import Role
from src.bowen.engine.identifiers import PersonId
from src.bowen.engine.observe import observe
from src.bowen.policy.policy import legal_outcomes
from src.bowen.scenario.config_parse import ConfigError

TEST = load_test()


def test_vf32_arms_differ_in_one_setting(tmp_path):
    text = (CONFIG / "tests" / "stage2.md").read_text(encoding="utf-8")
    for planted in ("off, off", "on, on"):  # a second difference, and none
        path = tmp_path / "t.md"
        path.write_text(text.replace("| `arm.blind` | off, on |", f"| `arm.blind` | {planted} |"), encoding="utf-8")
        with pytest.raises(ConfigError, match="blind"):
            load_test(path)


def test_vf8_coach_ties_carry_no_acts():
    run = build_family(TEST, "base", 1)
    halim = PersonId("halim")
    for pid in run.state.people:
        targets = {o.target for o in legal_outcomes(observe(run.state, pid, run.params), run.state.kinds, run.params)}
        assert not (targets - {None} if pid == halim else targets & {halim})


def test_vf32_each_event_reaches_its_person_in_its_week():
    cards = load_cards(TEST.values["family"])
    run = build_family(TEST, "base", 1)
    execute(run)
    got = [(run.state.store.event(d.event_id).kind, p, w) for p in cards for w in range(run.weeks)
           for d in run.state.store.delivered_at(PersonId(p), w) if d.role is Role.TARGET]  # the household witnesses it
    assert sorted(got) == sorted(TEST.events.values())
    assert TEST.skipped_facts(0) == set() != TEST.skipped_facts(52)
