"""The external agent, landed contact and the delayed view (Phase C step 9).

Purpose: test M1.E's agent, its repertoire and thin tie, when its contact lands, and
         M16.D's delayed view, including that the event store is load-bearing.
Spec:    docs/bowen_agent_model_spec_v2.md#M1.E.1, #M1.E.6, #M1.E.7, #M1.E.7c, #M1.E.7e, #M1.E.8, #M5.B.4, #M5.B.5, #M16.D.1, #M16.D.2, #M16.T.4, #M16.T.6
Tests:   this file

Unit tests of set mechanisms with invented constants; none is a finding (`M11.5`).
"""

from __future__ import annotations

from unittest import mock

import pytest

from src.bowen.engine.event_store import EventStore
from src.bowen.engine.events import Channel, Delivery, Event, EventId, Mechanism, Role, SourcePosition
from src.bowen.engine.external import landing_probability
from src.bowen.engine.identifiers import PersonId, TieId
from src.bowen.engine.visibility import HouseholdConductanceVisibility
from src.bowen.engine.initialise import initialise_run
from src.bowen.engine.log_records import EffectRecord
from src.bowen.engine.objects import Role as PersonRole
from src.bowen.engine.objects import SymptomChannel
from src.bowen.engine.observe import observe
from src.bowen.engine.state import canonical_state, new_run_state
from src.bowen.engine.tick import run
from src.bowen.io.load import CONFIG_DIR, load_constants, load_event_kinds, load_family, load_policy_rules, load_script
from src.bowen.policy.policy import legal_outcomes
from src.bowen.scenario.assemble import assemble
from src.bowen.scenario.params import engine_params
from src.bowen.scenario.policy_source import PolicySource
from src.bowen.scenario.scripted_source import ScriptedSource

P = PersonId
RAVI, MARTA, NADIA, HALIM = P("ravi"), P("marta"), P("nadia"), P("halim")
PARAMS = engine_params(load_constants())
KINDS = load_event_kinds()
PHASE_C = CONFIG_DIR / "family_phase_c.md"


ABOVE_USUAL = 5.0  # a load above the usual level of 0 that fresh() gives everyone (revision 22)


def fresh():
    """The Phase C family, each person with a usual level of 0, so a load is a load above usual (revision 22)."""
    family = load_family(PHASE_C)
    state = new_run_state(dict(family.people), dict(family.ties), family.family, KINDS)
    state = initialise_run(state, PARAMS)
    for person in state.people.values():
        person.usual_excess = 0.0
    return state


def failing(state, pid=RAVI):
    state.people[pid].symptom_active[SymptomChannel.PHYSICAL] = True


def sent(state, sender, target, tick, index=0, route=()):
    event = Event(
        id=EventId(tick, str(sender.value), index), kind="STAY-IN-CONTACT", mechanism=Mechanism.MOVE, sender=sender,
        targets=(target,), intensity=50.0, timestamp=tick, duration=1, exogenous=False,
        source_position=SourcePosition.NONE, channel=Channel.SCRIPTED, route=route,
    )
    state.store.record_event(event)
    state.store.record_delivery(Delivery(tick + 1, event.id, target, Role.TARGET, emitted_tick=tick, latency=1))
    return event


class Collect:
    def __init__(self):
        self.records = []

    def emit(self, record):
        self.records.append(record)


def phase_c_run(weeks=80, seed=1, family_path=PHASE_C):
    constants, family = load_constants(), load_family(family_path)
    script = load_script(kinds=KINDS, family=load_family())
    events = ScriptedSource("events", weeks, script.events, ())
    parts = assemble(constants, KINDS, family, events, seed=seed)
    out = Collect()
    run(parts.state, PolicySource(events, parts.params, load_policy_rules()), parts.params, parts.visibility,
        parts.activation, out, ticks=weeks)
    return parts.state, out.records


# --- the agent and its repertoire --------------------------------------------------------


def test_m1e1_external_agent_is_a_person_with_a_restricted_repertoire_and_real_ties():
    state = fresh()
    assert state.people[HALIM].role is PersonRole.EXTERNAL and state.ties_of(HALIM)
    halim = legal_outcomes(observe(state, HALIM, PARAMS), KINDS, PARAMS)
    assert halim and {o.kind for o in halim} - {"WITHHOLD"} <= KINDS.external_repertoire


def test_m5b4_family_to_external_moves_exist_and_go_only_to_an_external_agent():
    ravi = legal_outcomes(observe(fresh(), RAVI, PARAMS), KINDS, PARAMS)
    toward_halim = {o.kind for o in ravi if o.target == HALIM}
    assert KINDS.family_to_external <= toward_halim
    assert not any(o.kind in KINDS.family_to_external for o in ravi if o.target != HALIM)


def test_m1e7e_the_coach_tie_accumulates_no_investment():
    state, _ = phase_c_run(weeks=40)
    for tie_id in (TieId.of(HALIM, RAVI), TieId.of(HALIM, MARTA)):
        assert all(v == 0.0 for v in state.ties[tie_id].investment.values())
    assert any(v > 0 for v in state.ties[TieId.of(RAVI, MARTA)].investment.values())


def test_m1e6_the_agents_presence_changes_the_configuration():
    with_agent, _ = phase_c_run(weeks=40)
    without, _ = phase_c_run(weeks=40, family_path=CONFIG_DIR / "family_reduced.md")
    assert with_agent.people[RAVI].acute_anxiety != without.people[RAVI].acute_anxiety


# --- landing ------------------------------------------------------------------------------


def test_m1e7_contact_lands_only_when_binders_fail():
    state = fresh()
    coach, ravi = state.people[HALIM], state.people[RAVI]
    assert landing_probability(state, coach, ravi, PARAMS) == 0.0  # pain is necessary
    failing(state)
    assert landing_probability(state, coach, ravi, PARAMS) > 0.0


def test_m1e7_the_landing_rate_is_low():
    state = fresh()
    failing(state)
    assert landing_probability(state, state.people[HALIM], state.people[RAVI], PARAMS) <= 2 * PARAMS.landing_rate


def test_m1e7_coach_caught_in_the_anxiety_transmits_less():
    """M1.E.7c's third form: the agent's non-participation is what lands."""
    clear, caught = fresh(), fresh()
    for state in (clear, caught):
        failing(state)
    caught.people[HALIM].outside_ness_outward = 0.9
    assert landing_probability(caught, caught.people[HALIM], caught.people[RAVI], PARAMS) < landing_probability(
        clear, clear.people[HALIM], clear.people[RAVI], PARAMS)


def test_m1e8_more_contact_past_a_low_rate_lands_less():
    def p_after(contacts):
        state = fresh()
        failing(state)
        state.tick = PARAMS.contact_window
        for i in range(contacts):
            sent(state, HALIM, RAVI, state.tick - i, index=i)
        return landing_probability(state, state.people[HALIM], state.people[RAVI], PARAMS)
    low, high = PARAMS.contact_optimum, 4 * PARAMS.contact_optimum
    assert p_after(high) < p_after(low)
    assert high * p_after(high) < low * p_after(low)  # more coaching is worse in total, not just per contact


def test_m1e7c_delayed_self_observation_makes_landing_likelier():
    plain, with_log = fresh(), fresh()
    for state in (plain, with_log):
        failing(state)
        state.tick = PARAMS.delayed_view_weeks + 5
    sent(with_log, RAVI, MARTA, tick=1)  # Ravi's own move, older than the delay
    assert landing_probability(with_log, with_log.people[HALIM], with_log.people[RAVI], PARAMS) > landing_probability(
        plain, plain.people[HALIM], plain.people[RAVI], PARAMS)


def test_m1e7_perspective_rises_only_on_a_landed_contact_or_own_practice():
    """Every rise in perspective is logged as a landed contact or as the person's own practice (revision 18); none
    is spontaneous."""
    def sources(records):
        totals = {}
        for r in records:
            if isinstance(r, EffectRecord) and r.mechanism in ("landed_contact", "self_practice"):
                for pid, field, v in r.people:
                    if field != "systems_perspective":
                        continue
                    totals.setdefault(r.mechanism, {}).setdefault(pid, 0.0)
                    totals[r.mechanism][pid] += v
        return totals

    with mock.patch("src.bowen.engine.external.binders_failing", lambda person, params: True):
        state, records = phase_c_run(weeks=120, seed=2)
    found = sources(records)
    for pid, person in state.people.items():
        if person.role is PersonRole.EXTERNAL:
            continue
        logged = found.get("landed_contact", {}).get(pid, 0.0) + found.get("self_practice", {}).get(pid, 0.0)
        assert abs((person.systems_perspective or 0.0) - logged) < 1e-9, pid
    assert found.get("landed_contact"), "no contact landed in 120 weeks with every binder failing"
    without_agent, records = phase_c_run(weeks=120, seed=2, family_path=CONFIG_DIR / "family_reduced.md")
    practice = sources(records).get("self_practice", {})
    assert all(abs((p.systems_perspective or 0.0) - practice.get(pid, 0.0)) < 1e-9
               for pid, p in without_agent.people.items())  # without a coach, only practice moves it


# --- the delayed view (M16.D) --------------------------------------------------------------


def test_m16t4_delayed_view_is_scoped_and_lagged():
    state = fresh()
    old_own = sent(state, RAVI, MARTA, tick=1, index=0)
    old_received = sent(state, MARTA, RAVI, tick=2, index=0)
    new_own = sent(state, RAVI, MARTA, tick=40, index=0)
    others = sent(state, MARTA, NADIA, tick=3, index=0)
    private_hop = sent(state, MARTA, NADIA, tick=4, index=1, route=(RAVI,))
    # Ravi overhears the routed hop: still another agent's private hop, so never in his view.
    state.store.record_delivery(Delivery(5, private_hop.id, RAVI, Role.WITNESS, emitted_tick=4, latency=1))
    new_received = sent(state, MARTA, RAVI, tick=39, index=1)
    view = state.store.delayed_view(RAVI, now=40, delay=PARAMS.delayed_view_weeks)
    assert old_own in view and old_received in view
    assert new_own not in view and new_received not in view
    assert others not in view and private_hop not in view


def test_m16d2_default_delay_is_six_months_and_zero_is_only_an_arm():
    assert PARAMS.delayed_view_weeks == 26
    state = fresh()
    newest = sent(state, RAVI, MARTA, tick=10)
    assert newest in state.store.delayed_view(RAVI, now=10, delay=0)  # an experimental arm may set it


def test_m16t6_event_store_is_load_bearing():
    """With the store emptied by an override declared here — never by config — runs diverge.

    Both arms hold every family member's binders failing (a second declared override), so
    that contacts can land at all and the only difference between the arms is the store.
    """
    def arms(seeds):
        return [canonical_state(phase_c_run(weeks=100, seed=s)[0]) for s in seeds]

    with mock.patch("src.bowen.engine.external.binders_failing", lambda person, params: True):
        live = arms(range(8))
        with mock.patch.object(EventStore, "delayed_view", lambda self, person, now, delay: ()):
            emptied = arms(range(8))
    assert any(a != b for a, b in zip(live, emptied))


def test_m1e7_a_self_directed_act_that_worked_builds_perspective():
    """Revision 19: perspective is self-discovered. A self-directed act under load counts only when it worked — the
    person held their position (no soothing toward that person) and their reactivity on the tie came down over
    practice_window weeks. Feeling better at once does not count; an automatic act never counts."""
    from src.bowen.engine.act import Selection
    from src.bowen.engine.external import self_practice

    ravi, marta = P("ravi"), P("marta")
    tie_id = TieId.of(ravi, marta)
    window = PARAMS.practice_window

    def judged(after):
        state = fresh()
        state.ties[tie_id].felt_impingement[ravi] = 0.6           # reactive on the tie when he acts
        self_practice(state, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), {ravi: ABOVE_USUAL}, PARAMS)
        assert (state.people[ravi].systems_perspective or 0) == 0  # nothing at once
        after(state)
        state.tick = window
        self_practice(state, (), {}, PARAMS)
        return state.people[ravi].systems_perspective or 0

    def calmed(state):
        state.ties[tie_id].felt_impingement[ravi] = 0.0

    def calmed_but_soothed(state):
        calmed(state)
        state.tick = 1
        from src.bowen.engine.act import act
        act(state, Selection(ravi, "DISTANCE", (marta,), 100.0), HouseholdConductanceVisibility(PARAMS.per_hop_fidelity))

    assert judged(calmed) == PARAMS.self_practice_gain
    assert judged(lambda state: None) == 0                         # the tie did not calm
    assert judged(calmed_but_soothed) == 0                         # he did not hold his position
    automatic = fresh()
    self_practice(automatic, (Selection(ravi, "PURSUE", (marta,), 100.0),), {ravi: ABOVE_USUAL}, PARAMS)
    assert automatic.practice == []
    assert PARAMS.self_practice_gain < PARAMS.perspective_gain


def test_m1e7_when_a_held_stance_works_the_other_functions_up():
    """Revision 19 (the owner: "if the person doesn't change back, the system adjusts — the other agents realize that
    they aren't going to win and improve their functioning"): only when the stance worked."""
    from src.bowen.engine.act import Selection
    from src.bowen.engine.external import self_practice

    ravi, marta = P("ravi"), P("marta")
    tie_id = TieId.of(ravi, marta)

    def marta_after(calmed):
        state = fresh()
        state.ties[tie_id].felt_impingement[ravi] = 0.6
        self_practice(state, (Selection(ravi, "WITHHOLD", (marta,), 100.0),), {ravi: ABOVE_USUAL}, PARAMS)
        before = state.people[marta].functional_level
        if calmed:
            state.ties[tie_id].felt_impingement[ravi] = 0.0
        state.tick = PARAMS.practice_window
        self_practice(state, (), {}, PARAMS)
        return state.people[marta].functional_level - before

    assert marta_after(True) == PARAMS.system_adjust_gain > 0 == marta_after(False)


def test_m1e7_the_system_adjusts_once_per_stance_and_only_under_load():
    """Review 2026-10-11: weekly acts toward one person open overlapping windows; the other adjusts once per stance,
    not once per act. And an act at or below the person's usual level is not practice under load (revision 22)."""
    from src.bowen.engine.act import Selection
    from src.bowen.engine.external import self_practice

    ravi, marta = P("ravi"), P("marta")
    tie_id = TieId.of(ravi, marta)
    state = fresh()
    state.ties[tie_id].felt_impingement[ravi] = 0.6
    loaded = {ravi: ABOVE_USUAL}
    for week in range(3):                                          # three acts in a row
        state.tick = week
        self_practice(state, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), loaded, PARAMS)
    state.ties[tie_id].felt_impingement[ravi] = 0.0
    before = state.people[marta].functional_level
    for week in range(3, 3 + PARAMS.practice_window):
        state.tick = week
        self_practice(state, (), {}, PARAMS)
    assert state.people[marta].functional_level - before == PARAMS.system_adjust_gain
    assert state.people[marta].adjust_swing == PARAMS.system_adjust_gain  # revision 20: tracked, so it settles back
    near_top = fresh()                                             # only what actually moved is tracked
    near_top.ties[tie_id].felt_impingement[ravi] = 0.6
    near_top.people[marta].functional_level = 100.0 - PARAMS.system_adjust_gain / 2
    self_practice(near_top, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), loaded, PARAMS)
    near_top.ties[tie_id].felt_impingement[ravi] = 0.0
    near_top.tick = PARAMS.practice_window
    self_practice(near_top, (), {}, PARAMS)
    assert near_top.people[marta].adjust_swing == pytest.approx(PARAMS.system_adjust_gain / 2)
    again = fresh()                                                # a level, not a stack (revision 20, 2026-10-12)
    for start in (0, 2 * PARAMS.practice_window):
        again.ties[tie_id].felt_impingement[ravi] = 0.6
        again.tick = start
        self_practice(again, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), loaded, PARAMS)
        again.ties[tie_id].felt_impingement[ravi] = 0.0
        again.tick = start + PARAMS.practice_window
        self_practice(again, (), {}, PARAMS)
    assert again.people[marta].adjust_swing == PARAMS.system_adjust_gain
    calm = fresh()                                                 # revision 22: at or below their usual level is calm
    calm.people[ravi].usual_excess = 30.0
    self_practice(calm, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), {ravi: 30.0}, PARAMS)
    assert calm.practice == []
    self_practice(calm, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), {ravi: 31.0}, PARAMS)
    assert len(calm.practice) == 1                                 # above it is under load, however high usual is


# --- M8.2, M8.3 and M11.C.7: the coach's position (version 1, 2026-10-17) -------------------------------------


def _recruit(state, sender, tick, kind="SPLIT", target=HALIM, index=0):
    """``sender`` turns to ``target`` with ``kind`` at ``tick``, recorded in the store as the engine records a move."""
    event = Event(
        id=EventId(tick, f"{sender.value}-{kind}", index), kind=kind, mechanism=Mechanism.MOVE, sender=sender,
        targets=(target,), intensity=50.0, timestamp=tick, duration=1, exogenous=False,
        source_position=SourcePosition.NONE, channel=Channel.SCRIPTED,
    )
    state.store.record_event(event)
    return event


def test_m1e7_a_partial_swing_is_topped_up_by_the_shortfall_only():
    """T-047: with 0 < adjust_swing < system_adjust_gain, a renewed stance adds only the shortfall."""
    from src.bowen.engine.act import Selection
    from src.bowen.engine.external import self_practice

    ravi, marta = P("ravi"), P("marta")
    state = fresh()
    state.ties[TieId.of(ravi, marta)].felt_impingement[ravi] = 0.6
    state.people[marta].adjust_swing = PARAMS.system_adjust_gain / 2
    before = state.people[marta].functional_level
    self_practice(state, (Selection(ravi, "STAY-IN-CONTACT", (marta,), 100.0),), {ravi: ABOVE_USUAL}, PARAMS)
    state.ties[TieId.of(ravi, marta)].felt_impingement[ravi] = 0.0
    state.tick = PARAMS.practice_window
    self_practice(state, (), {}, PARAMS)
    assert state.people[marta].functional_level - before == pytest.approx(PARAMS.system_adjust_gain / 2)
    assert state.people[marta].adjust_swing == pytest.approx(PARAMS.system_adjust_gain)


def test_m8_2_an_unrecruited_coach_is_live():
    """A control for the M8.3 tests below: with no side taken, the coach is live for both spouses. It passes with the
    gate removed too; the gate's tests are the ones that follow."""
    from src.bowen.engine.external import coach_live, coach_side

    state = fresh()
    state.tick = 10
    assert any({HALIM, RAVI, MARTA} <= set(t.members) for t in state.triangles), "the fixture's coach triangle"
    assert coach_live(state, HALIM, RAVI, PARAMS) and coach_live(state, HALIM, MARTA, PARAMS)
    assert all(coach_side(state, HALIM, t.members, PARAMS) is None for t in state.triangles if HALIM in t.members)


def test_m8_3_a_coach_recruited_by_a_spouse_holds_no_live_position():
    """M8.3: drawn onto Marta's side by her SPLIT toward him, the coach is fused into her and counts in neither
    spouse's triangle. Adversarial: her other moves toward him (FRAME_AMBIGUITY, DISPLACE) and a SPLIT toward
    someone else take no side."""
    from src.bowen.engine.external import coach_live, coach_side

    state = fresh()
    state.tick = 10
    _recruit(state, MARTA, 9)
    triad = next(t.members for t in state.triangles if {HALIM, RAVI, MARTA} <= set(t.members))
    assert coach_side(state, HALIM, triad, PARAMS) == MARTA
    assert not coach_live(state, HALIM, RAVI, PARAMS) and not coach_live(state, HALIM, MARTA, PARAMS)
    for kind, target in (("FRAME_AMBIGUITY", HALIM), ("DISPLACE", HALIM), ("SPLIT", RAVI)):
        other = fresh()
        other.tick = 10
        _recruit(other, MARTA, 9, kind=kind, target=target)
        assert coach_live(other, HALIM, RAVI, PARAMS), kind


def test_m8_3_the_side_lapses_with_the_coach_side_window():
    """`M8.3`: the side lasts ``coach_side_window`` weeks, its own constant (T-021): a different
    ``triangle_activity_window`` (`M1.C.3`) leaves it where it was."""
    import dataclasses

    from src.bowen.engine.external import coach_live

    for params in (PARAMS, dataclasses.replace(PARAMS, coach_side_window=PARAMS.coach_side_window + 3),
                   dataclasses.replace(PARAMS, triangle_activity_window=PARAMS.triangle_activity_window + 5)):
        state = fresh()
        _recruit(state, MARTA, 9)
        state.tick = 9 + params.coach_side_window - 1
        assert not coach_live(state, HALIM, RAVI, params)
        state.tick = 9 + params.coach_side_window
        assert coach_live(state, HALIM, RAVI, params)


def test_m1e7e_t019_a_sided_coach_lends_pseudo_self_that_returns_when_the_side_lapses():
    """Revision 70, T-019 (`M1.E.7e`): the coach on Marta's side lends her pseudo-self, conserved, with no landing and
    no change of basic level; Ravi, on the other side, gets nothing. Once the side lapses the loan goes back.
    Adversarial: an unrecruited coach lends nothing."""
    from src.bowen.engine.external import apply_landed_contacts, return_coach_loans

    sided, live = fresh(), fresh()
    for state in (sided, live):
        state.tick = 10
    _recruit(sided, MARTA, 9)
    batches = {}
    for state in (sided, live):
        events = (sent(state, HALIM, MARTA, 10, index=0), sent(state, HALIM, RAVI, 10, index=1))
        batches[id(state)] = tuple(Delivery(11, e.id, e.targets[0], Role.TARGET, emitted_tick=10, latency=1)
                                   for e in events)
    def total(state):
        return sum(p.pseudo_self or 0.0 for p in state.people.values())
    before, records = {}, {}
    for state in (sided, live):
        before[id(state)] = {pid: (p.functional_level, p.basic_level) for pid, p in state.people.items()}
        start = total(state)
        records[id(state)] = apply_landed_contacts(state, batches[id(state)], PARAMS)
        assert total(state) == pytest.approx(start)
    lending = [r for r in records[id(sided)] if r.mechanism == "coach_lending"]
    assert [r.people[0][0] for r in lending] == [MARTA]
    marta = sided.people[MARTA]
    assert marta.functional_level > before[id(sided)][MARTA][0] and marta.basic_level == before[id(sided)][MARTA][1]
    assert sided.people[RAVI].functional_level == before[id(sided)][RAVI][0]
    assert not any(r.mechanism == "coach_lending" for r in records[id(live)])
    raised = marta.functional_level
    assert return_coach_loans(sided, PARAMS) == []  # still on her side: nothing goes back
    from src.bowen.engine.moves import DEFAULT_AREA, apply_move_effects, relax_pseudo_self
    sided.tie_between(HALIM, MARTA).functioning_balance[DEFAULT_AREA] = 0.3
    relax_pseudo_self(sided, PARAMS)  # the weekly settling back leaves a coach's loan to return_coach_loans
    assert marta.functional_level == raised
    for state in (sided, live):  # the sided coach's OVERFUNCTION shifts nothing; the unsided one's does
        over = sent(state, HALIM, MARTA, 10, index=2)
        object.__setattr__(over, "kind", "OVERFUNCTION")
        shifted = apply_move_effects(state, (Delivery(11, over.id, MARTA, Role.TARGET, emitted_tick=10, latency=1),),
                                     PARAMS)
        assert bool(shifted) is (state is live)
    assert marta.functional_level == raised
    sided.tick = 9 + PARAMS.coach_side_window
    assert return_coach_loans(sided, PARAMS) and marta.functional_level < raised


def test_m11c7_a_sided_coachs_contact_never_lands():
    """The gate: with binders failing, a live coach's contact can land and a sided coach's cannot. Adversarial: the
    position-blind predicate (fusion ignored, the mutant the spec names) lands for the sided coach."""
    from src.bowen.engine import external

    live, sided = fresh(), fresh()
    for state in (live, sided):
        failing(state)
        state.tick = 10
    _recruit(sided, MARTA, 9)
    assert external.landing_probability(live, live.people[HALIM], live.people[RAVI], PARAMS) > 0.0
    assert external.landing_probability(sided, sided.people[HALIM], sided.people[RAVI], PARAMS) == 0.0
    with mock.patch.object(external, "coach_side", return_value=None):
        assert external.landing_probability(sided, sided.people[HALIM], sided.people[RAVI], PARAMS) > 0.0


def test_m1e7e_t297_a_sided_coach_lends_on_contact_moves_and_a_retired_one_acts_on_no_one():
    """Revision 71, T-297 (1): the coach on Marta's side lends on a contact move (STAY-IN-CONTACT, TRIANGLE) and not on
    its CUTOFF. T-297 (2): once the coach has retired (``inactive``) a move still in flight lends nothing and lands
    nothing, though Ravi's binders are failing and an unsided coach's contact to him could land. Adversarial: the
    active coach's same moves lend and land."""
    from src.bowen.engine.external import apply_landed_contacts

    def delivered(state, kind, target, index):
        event = sent(state, HALIM, target, 10, index=index)
        object.__setattr__(event, "kind", kind)
        return (Delivery(11, event.id, target, Role.TARGET, emitted_tick=10, latency=1),)

    state = fresh()
    state.tick = 10
    _recruit(state, MARTA, 9)
    for index, kind in enumerate(("STAY-IN-CONTACT", "TRIANGLE", "CUTOFF")):
        lent = [r for r in apply_landed_contacts(state, delivered(state, kind, MARTA, index), PARAMS)
                if r.mechanism == "coach_lending"]
        assert bool(lent) is (kind != "CUTOFF"), kind
    for retired in (False, True):
        for target, recruited, expected in ((MARTA, True, "coach_lending"), (RAVI, False, "landed_contact")):
            state = fresh()
            state.tick = 10
            failing(state)
            if recruited:
                _recruit(state, MARTA, 9)
            state.people[HALIM].inactive = retired
            with mock.patch.object(state.draws, "uniform", return_value=0.0):  # any landing chance above 0 lands
                found = {r.mechanism for r in apply_landed_contacts(state, delivered(state, "STAY-IN-CONTACT", target, 0),
                                                                     PARAMS)}
            assert found == (set() if retired else {expected}), (retired, expected)


def test_m2a0k_t301_a_retired_coachs_move_in_flight_shifts_nothing():
    """Revision 72, T-301 (1): a coach not on Marta's side sends her an OVERFUNCTION and retires (``inactive``) before
    it lands; the move shifts nothing. Adversarial: the active coach's same move shifts functioning."""
    from src.bowen.engine.moves import apply_move_effects

    for retired in (False, True):
        state = fresh()
        state.tick = 10
        over = sent(state, HALIM, MARTA, 10, index=0)
        object.__setattr__(over, "kind", "OVERFUNCTION")
        state.people[HALIM].inactive = retired
        shifted = apply_move_effects(state, (Delivery(11, over.id, MARTA, Role.TARGET, emitted_tick=10, latency=1),),
                                     PARAMS)
        assert bool(shifted) is not retired, retired
