"""Move physics — what each act does beyond its contact and impingement components.

Purpose: apply, on delivery, each move's specific effect on state — binding by
         `DISTANCE`, the triangle's transfer to its outsider, the functioning
         balance and pseudo-self exchange of over- and underfunctioning, and the
         lowering of rejection by `REDUCE_CUTOFF` — and settle the
         functioning balance once a tick.
Spec:    docs/bowen_agent_model_spec_v2.md#M1.D.2a, #M1.C.1, #M1.C.3a, #M1.B.5, #M1.B.6, #M1.B.7, #M6.I.4, #M5.B.3, #M5.B.3a, #M5.B.6, #M6.4
Tests:   tests/bowen/test_moves.py

Every form below is the project's, graded [I]; the constants are in
``config/bowen/constants.md``. Each effect is applied at step 4 when the move is
delivered to its target, after the batch's appraisal, in canonical delivery order.
Every change to an anxiety stock here is a **transfer** named in `M6.4`'s table,
except the outsider's own positional anxiety, which is a **source** the table names
(`KS03.1`). ``s`` below is a delivery's ``intensity / intensity_scale``.

**`DISTANCE` binds** (`M1.D.2a`, `KS04.1`). The distancer moves
``distance_binding_rate × s`` of their excess acute anxiety (never more than the
excess) out of themself and into the tie's ``distance_bound_anxiety``. It persists
(nothing here decays it), it is readable on the tie, and it returns to the tie's
members, split equally, on `RECONCILIATION` (``event_effects``). Total anxiety is
unchanged by the act: distance is not a way of destroying it.

**`TRIANGLE`** (`M1.C.1`, `KS03.1`). The sender turns to the target, a third party
it recruits into a tense twosome (`M1.F.1b`: the act is addressed to the third party).
The tense twosome is the sender and
the partner it is most strained with: among the closed triads holding the sender and the
target, the third member who stands furthest from the sender's optimum on the sender's
tie to them (ties broken by identifier). The sender and that partner are the inside pair;
the target is outside, as step 6's readout has it. Only the seeker (the sender)
moves anxiety, ``triangle_transfer_rate × capacity × s × third_help`` of its excess, to the
outsider; the partner is not relieved. ``third_help`` is the outsider's calm times their bond
with the seeker over their bonds with seeker and partner. The outsider generates
``outsider_positional_gain`` times what it absorbs on top: "outsiders both generate their own
anxiety and absorb anxiety from insiders". ``capacity`` is
``1 − mean functional_level / 100`` of the three, so the same topology routes less
among better-differentiated members (`M1.C.3a`). With no closed triad there is no
transfer; the move's components still land.

**`OVERFUNCTION` and `UNDERFUNCTION`** (`M1.B.5`–`M1.B.7`, `M6.I.4`).
``functioning_balance[area]`` ∈ [−1, 1] is positive when the tie's first member (by
identifier) is over-functioning. Taking charge pushes it toward the sender's pole by
``balance_push_gain × s``; giving way pushes it toward the target's. A push past zero
flips the pole at once — the flip is the comparison of the under-functioner's
assertion with the other's current domination, not a threshold (`M1.B.6`). A push
toward the middle by the under-functioner asserting itself is scaled by
``1 − reversal_asymmetry × |habit|``; the over-functioner stepping back is not, so
reducing a marked over-functioner costs less than raising a marked under-functioner
(`M1.B.7`). The same act moves ``pseudo_self_transfer_gain × s`` points of
pseudo-self, and the same of ``functional_level``, from the one giving way to the one
taking charge, conserved (`M6.I.4`), never carrying either outside [0, 100].
*One area, ``DEFAULT_AREA``, until the family declares areas of joint activity
(`M1.B.9`).*

**Lent functioning returns with lost capacity, step 9** (`M6.I.4a`). A
person holding borrowed pseudo-self whose room above the stress floor fell over the
week, by any cause but the exchange itself, gives back the same share of what they
borrowed, with the same of ``functional_level``, to the partners who lent it, in
proportion to what each holds lent. Conserved; it reads capacity, not the cause.

**Settling, step 9.** Each area's balance moves ``balance_settle_rate`` of the way to
a pole — the pole of its ``functioning_habit`` when the habit is set, else its own —
and the habit moves ``balance_harden_rate`` of the way to the balance. So the balance
has no stable midpoint (`M1.B.5`); the configuration hardens with time (`L05.3`); and a
flip against a hardened habit reverts unless the mover sustains it long enough for the
habit to cross (`M1.B.6`).

**`REDUCE_CUTOFF`** (`M5.B.3`, `M5.B.3a`, `L22.6`). On delivery it lowers both members'
rejection (`M1.B.3c`, Phase D B4) and moves no stock (D7). The tie
leaves `CUT_OFF` only on a positive contact with no rejection held (`M1.B.3c`,
`M1.D.2b`). More contact is never penalised as contact; its impingement component can
still carry the receiver past its optimum (`M4.C.1`). The cost to the third party whose
distancing is stripped (`M5.B.3`) is not yet shown: its two-arm test is a strict
expected failure.

**`PROVOKE`** (`M5.B.6`) has no effect beyond its components: its content is its kind's
two components and its intensity a separate dial.
"""

from __future__ import annotations

import math

from src.bowen.engine.contact import deviation, excess
from src.bowen.engine.cutoff_stock import raise_reference
from src.bowen.engine.events import Delivery, Event, Mechanism, Role
from src.bowen.engine.identifiers import PersonId, TieId, TriangleId
from src.bowen.engine.log_records import EffectRecord
from src.bowen.engine.objects import SCALE_MAX, Person, Relationship, TieState, Role as PersonRole
from src.bowen.engine.params import EngineParams
from src.bowen.engine.rejection import lower_rejection
from src.bowen.engine.state import RunState

# M5.A.1 and M5.B fix the repertoire; these names are the spec's.
CONFLICT = "CONFLICT"
DISTANCE, TRIANGLE, OVERFUNCTION, UNDERFUNCTION, REDUCE_CUTOFF, I_POSITION = (
    "DISTANCE", "TRIANGLE", "OVERFUNCTION", "UNDERFUNCTION", "REDUCE_CUTOFF", "I-POSITION",
)
# The single area every tie holds until the family declares its areas of joint activity (M1.B.9).
DEFAULT_AREA = "joint"


def _strength(event: Event, params: EngineParams) -> float:
    return event.intensity / params.intensity_scale


# --- DISTANCE ------------------------------------------------------------------------------


def bind_into_tie(state: RunState, event: Event, tie: Relationship, params: EngineParams, rate: float,
                  mechanism: str) -> EffectRecord | None:
    """Purpose: move a share of the actor's excess anxiety into the tie, where it persists; on a cut-off tie only up to
    the cap, and on a distant or conflicted tie raising the reference level it is repaired against.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.D.2a, #M1.D.2b, #M1.D.2c, #M6.4
    Tests:   tests/bowen/test_moves.py::test_m1d2a_distance_binds_anxiety_into_the_tie_without_destroying_it,
             tests/bowen/test_cutoff_stock.py::test_m1d2b_stock_capped_and_distancer_keeps_the_rest,
             tests/bowen/test_tie_repair.py::test_m1d2c_conflict_binds_a_smaller_share_than_distance
    """
    sender = state.people[event.sender]
    bound = min(excess(sender), rate * _strength(event, params) * excess(sender))
    if tie.tie_state is TieState.CUT_OFF and tie.cutoff_peak is not None:  # M1.D.2b: the cap, once the cut is entered
        bound = min(bound, max(0.0, params.cutoff_stock_cap - tie.distance_bound_anxiety))
    if bound <= 0:
        return None
    sender.acute_anxiety -= bound
    tie.distance_bound_anxiety += bound
    if tie.tie_state is TieState.CUT_OFF and tie.cutoff_peak is not None:
        tie.cutoff_peak = max(tie.cutoff_peak, tie.distance_bound_anxiety)
    raise_reference(tie)
    return EffectRecord(
        state.tick, mechanism, event.id,
        acute_anxiety=((sender.id, -bound),), ties=((tie.id, "distance_bound_anxiety", bound),),
    )


def bind_distance(state: RunState, event: Event, tie: Relationship, params: EngineParams) -> EffectRecord | None:
    """Purpose: move the distancer's excess anxiety into the tie, where it persists.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.D.2a, #M6.4
    Tests:   tests/bowen/test_moves.py::test_m1d2a_distance_binds_anxiety_into_the_tie_without_destroying_it
    """
    return bind_into_tie(state, event, tie, params, params.distance_binding_rate, "distance_binding")


def bind_conflict(state: RunState, event: Event, tie: Relationship, params: EngineParams) -> EffectRecord | None:
    """Purpose: a conflict binds into the tie as distance does, at a smaller share.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.D.2c, #M6.4
    Tests:   tests/bowen/test_tie_repair.py::test_m1d2c_conflict_binds_a_smaller_share_than_distance
    """
    return bind_into_tie(state, event, tie, params, params.conflict_binding_rate, "conflict_binding")


def release_bound_distance(state: RunState, tie: Relationship, to: tuple[PersonId, ...]) -> tuple:
    """Give a tie's bound anxiety to ``to``, split equally; returns the (person, amount) moved."""
    held = tie.distance_bound_anxiety
    if held <= 0 or not to:
        return ()
    tie.distance_bound_anxiety = 0.0
    share = held / len(to)
    for pid in to:
        state.people[pid].acute_anxiety += share
    return tuple((pid, share) for pid in to)


# --- TRIANGLE ------------------------------------------------------------------------------


def _triads_holding(state: RunState, a: PersonId, b: PersonId) -> list[tuple[TriangleId, PersonId]]:
    return [
        (tri_id, next(m for m in tri_id.members if m not in (a, b)))
        for tri_id in sorted(state.triangles)
        if a in tri_id.members and b in tri_id.members
    ]


def triangle_partner(state: RunState, sender: PersonId, target: PersonId, params: EngineParams):
    """The triad and the sender's inside partner a TRIANGLE act from ``sender`` to ``target`` forms, or None.

    The partner is the third member furthest from the sender's optimum on the sender's
    tie to them — the tense twosome the target is recruited into. The target is outside.
    """
    candidates = [
        (tri_id, third) for tri_id, third in _triads_holding(state, sender, target)
        if state.people[third].alive
    ]
    if not candidates:
        return None
    person = state.people[sender]
    return max(candidates, key=lambda c: (deviation(person, state.tie_between(sender, c[1]), params), _desc(c[1])))


def _desc(pid: PersonId) -> tuple:
    # max() with ties broken toward the smallest identifier; the end mark makes a prefix the smaller (T-219 (3)).
    return tuple(-ord(ch) for ch in pid.value) + (1,)


def routing_capacity(members: tuple[Person, ...]) -> float:
    """Purpose: how much a triangle can route — a function of its members' functional level.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.C.3a
    Tests:   tests/bowen/test_moves.py::test_m1c3a_better_differentiated_triangle_routes_less
    """
    return max(0.0, 1.0 - math.fsum(p.functional_level for p in members) / (len(members) * SCALE_MAX))


def third_help(state: RunState, seeker: PersonId, partner: PersonId, third: PersonId) -> float:
    """Purpose: how far the recruited third can take the seeker's anxiety, in [0, 1].
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.C.1
    Tests:   tests/bowen/test_moves.py::test_m1c1_anxious_third_helps_less,
             tests/bowen/test_moves.py::test_m1c1_third_aligned_with_partner_helps_less

    The seeker is helped as far as the third is a positive experience. A third who is very anxious, or on the
    partner's side, helps less. [I]:

        help = (1 − third's excess / SCALE_MAX) × bond(seeker, third) / (bond(seeker, third) + bond(partner, third))

    Every input is state the model already holds; there is no new constant.
    """
    calm = max(0.0, 1.0 - excess(state.people[third]) / SCALE_MAX)
    with_seeker, with_partner = (state.tie_between(third, p) for p in (seeker, partner))
    a = with_seeker.bond_energy if with_seeker else 0.0
    b = with_partner.bond_energy if with_partner else 0.0
    return calm * (a / (a + b) if a + b > 0 else 0.0)


def triangle_transfer(state: RunState, event: Event, target: PersonId, params: EngineParams) -> EffectRecord | None:
    """Purpose: the seeker passes anxiety to the third it recruits, as far as the third helps; the third generates
    more of their own.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.C.1, #M1.C.3a, #M6.4
    Tests:   tests/bowen/test_moves.py::test_m1c1_triangle_relieves_the_seeker_and_loads_the_third,
             tests/bowen/test_moves.py::test_m1c1_partner_not_relieved_by_seekers_triangle

    Only the seeker is relieved. The partner, the one the seeker is most strained with,
    still defines the triad, and their anxiety eases only through their own act (for instance a third of their own).
    """
    found = triangle_partner(state, event.sender, target, params)
    if found is None:
        return None
    tri_id, partner = found
    outsider = target
    seeker = state.people[event.sender]
    # M1.C.5: a completed exchange's permanent decrement never reverts.
    capacity = routing_capacity((seeker, state.people[partner], state.people[outsider])) * (
        1.0 - state.triangles[tri_id].intensity_floor)
    help_ = third_help(state, seeker.id, partner, outsider)
    rate = params.triangle_transfer_rate * capacity * _strength(event, params) * help_
    moved = min(excess(seeker), rate * excess(seeker))
    if moved <= 0:
        return None
    seeker.acute_anxiety -= moved
    generated = params.outsider_positional_gain * moved
    state.people[outsider].acute_anxiety += moved + generated
    return EffectRecord(
        state.tick, "triangle_transfer", event.id,
        acute_anxiety=tuple(sorted([(seeker.id, -moved), (outsider, moved + generated)])),
        triangles=((tri_id, "outsider", outsider.value),),
        # M6.4: of the outsider's rise, ``moved`` is a transfer and this is a source, logged by name.
        people=((outsider, "positional_anxiety", generated),) if generated else (),
    )


# --- OVERFUNCTION / UNDERFUNCTION --------------------------------------------------------


def _pole_of(tie: Relationship, person: PersonId) -> float:
    """+1 if ``person`` over-functioning is a positive balance on this tie, else −1."""
    return 1.0 if person == tie.id.a else -1.0


def initialise_functioning(people: dict[PersonId, Person], ties: dict[TieId, Relationship]) -> None:
    """Purpose: pseudo-self starts as each person's swing; every tie starts balanced in its one area.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.A.5a, #M1.B.5, #M6.I.4
    Tests:   tests/bowen/test_moves.py::test_m6i4_pseudo_self_moves_with_functional_level_and_is_conserved
    """
    for pid in sorted(people):
        people[pid].pseudo_self = people[pid].swing
    for tid in sorted(ties):
        ties[tid].functioning_balance = {DEFAULT_AREA: 0.0}
        ties[tid].functioning_habit = {DEFAULT_AREA: 0.0}


def holds_position(state: RunState, holder: PersonId, other: PersonId, params: EngineParams) -> bool:
    """Purpose: whether a person is holding a position toward another, read from behaviour.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.B.5, #M1.E.7
    Tests:   tests/bowen/test_moves.py::test_m1b5_a_stance_lapses_with_time_or_a_reactive_act

    Held when, within the last ``practice_window`` weeks, the person made a self-directed act or held back toward
    the other, at any load, and has made no reactive act toward them since (``external.record_stances`` ends the
    stance on one). Every avoiding or soothing act is automatic, so this includes `M1.E.7`'s test for "held their
    position"; unlike `M1.E.7` it does not require the act to be under load.
    """
    since = state.stances.get((holder, other))
    return since is not None and 0 < state.tick - since <= params.practice_window


def stress_floor(person: Person, params: EngineParams) -> float:
    """Purpose: the stress floor, ``basic_level − stress_floor_below_basic`` and never below 0: the level stress, giving
    way and displaced coping do not take a person below (`M1.A.5e`).
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.A.5e, #M1.A.5f, #M6.I.4
    Tests:   tests/bowen/test_stress_response.py, tests/bowen/test_moves.py
    """
    return max(0.0, person.basic_level - params.stress_floor_below_basic)


def capacity(person: Person, level: float, params: EngineParams) -> float:
    """Purpose: a person's room above the stress floor at ``level``, as a share of basic level's room: 1 at or above
    basic, 0 at the floor (`M6.I.4`'s capacity). With no span (basic level 0, or no floor below basic) the
    floor is basic itself, and a level at it has full capacity.
    Spec:    docs/bowen_agent_model_spec_v2.md#M6.I.4, #M6.I.4a
    Tests:   tests/bowen/test_moves.py::test_m6i4_collapsed_taker_takes_in_proportion_to_room,
             tests/bowen/test_moves.py::test_m6i4a_s3_4_lent_functioning_returns_with_lost_capacity
    """
    floor_level = stress_floor(person, params)
    span = person.basic_level - floor_level
    room = level - floor_level
    return min(1.0, max(0.0, room / span)) if span > 0 else float(room >= 0)


def functioning_shift(state: RunState, event: Event, tie: Relationship, target: PersonId, params: EngineParams) -> EffectRecord:
    """Purpose: push the tie's balance toward a pole and move pseudo-self with it, conserved.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.B.5, #M1.B.6, #M1.B.7, #M6.I.4
    Tests:   tests/bowen/test_moves.py::test_m1b6_flip_is_relative_and_immediate,
             tests/bowen/test_moves.py::test_m1b5_holding_a_position_stops_the_exchange_both_ways,
             tests/bowen/test_moves.py::test_m6i4_collapsed_taker_takes_in_proportion_to_room,
             tests/bowen/test_moves.py::test_m6i4_a_taker_at_basic_zero_takes_in_full,
             tests/bowen/test_moves.py::test_m6i4_with_no_floor_below_basic_a_taker_below_basic_takes_nothing
    """
    # The exchange takes two. A person holding a position toward the sender
    # neither gives way to being taken over nor takes over for someone who under-functions toward them.
    if holds_position(state, target, event.sender, params):
        return EffectRecord(state.tick, "position_held", event.id, people=((target, "position_held", 1.0),))
    taking_charge = event.kind == OVERFUNCTION
    over, under = (event.sender, target) if taking_charge else (target, event.sender)
    direction = _pole_of(tie, over)
    balance = tie.functioning_balance[DEFAULT_AREA]
    habit = tie.functioning_habit[DEFAULT_AREA]
    push = params.balance_push_gain * _strength(event, params)
    # M1.B.7: the under-functioner asserting itself against the current pole is the costly direction.
    asserting_from_below = taking_charge and balance * direction < 0
    if asserting_from_below:
        push *= max(0.0, 1.0 - params.reversal_asymmetry * abs(habit))
    new_balance = max(-1.0, min(1.0, balance + direction * push))
    tie.functioning_balance[DEFAULT_AREA] = new_balance

    giver, taker = state.people[under], state.people[over]
    # Giving way cannot take the giver below basic_level −
    # stress_floor_below_basic, the same floor stress has (M1.A.5e); without it 2 of 20 runs still ran away.
    # What the over-functioner takes is scaled by their own room
    # above the stress floor, full at or above basic, none at the floor; the mirror of the giver's floor, made gradual.
    # The floor is clamped at 0, as the giver's and stress's are (learning-qa 2026-10-16). With no span (basic level 0,
    # or no floor below basic) the floor is basic itself, and a taker at it takes in full (fix-loop re-sweep 2026-10-16).
    amount = min(
        capacity(taker, taker.functional_level, params) * params.pseudo_self_transfer_gain * _strength(event, params),
        max(0.0, giver.functional_level - stress_floor(giver, params)),
        SCALE_MAX - taker.functional_level,
    )
    amount = max(0.0, amount)
    for person, sign in ((taker, 1.0), (giver, -1.0)):
        person.functional_level += sign * amount
        person.pseudo_self = (person.pseudo_self or 0.0) + sign * amount
    ties = _lend(tie, giver.id, taker.id, amount)
    flipped = balance != 0 and new_balance != 0 and math.copysign(1, balance) != math.copysign(1, new_balance)
    ties.append((tie.id, f"functioning_balance:{DEFAULT_AREA}", new_balance - balance))
    if flipped:
        ties.append((tie.id, f"functioning_flip:{DEFAULT_AREA}", new_balance))
    return EffectRecord(
        state.tick, "functioning_shift", event.id, ties=tuple(ties),
        people=((taker.id, "pseudo_self", amount), (giver.id, "pseudo_self", -amount)) if amount else (),
    )


def _lend(tie: Relationship, giver: PersonId, taker: PersonId, amount: float) -> list[tuple]:
    """M6.I.4 (T-251): ``amount`` given by ``giver`` to ``taker`` on ``tie`` first repays what the giver had borrowed
    from the taker there, and the rest is lent; returns the tie rows (``lent:<member>``, change)."""
    rows = []
    repaid = min(amount, tie.lent.get(taker, 0.0))
    if repaid > 0:
        tie.lent[taker] -= repaid
        rows.append((tie.id, f"lent:{taker.value}", -repaid))
    if amount - repaid > 0:
        tie.lent[giver] = tie.lent.get(giver, 0.0) + amount - repaid
        rows.append((tie.id, f"lent:{giver.value}", amount - repaid))
    return rows


def repay(tie: Relationship, lender: PersonId, amount: float) -> list[tuple]:
    """M6.I.4a, M1.A.5c (T-251): lower what ``lender`` has lent on ``tie`` by ``amount``, never below 0; the tie row."""
    taken = min(amount, tie.lent.get(lender, 0.0))
    if taken <= 0:
        return []
    tie.lent[lender] -= taken
    return [(tie.id, f"lent:{lender.value}", -taken)]


def settle_functioning(state: RunState, params: EngineParams) -> list[EffectRecord]:
    """Purpose: step 9 — each balance runs toward a pole, and the habit hardens toward the balance.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.B.5, #M1.B.6
    Tests:   tests/bowen/test_moves.py::test_m1b5_balance_has_no_stable_midpoint
    """
    changes = []
    for tid in sorted(state.ties):
        tie = state.ties[tid]
        for area in sorted(tie.functioning_balance):
            balance, habit = tie.functioning_balance[area], tie.functioning_habit[area]
            anchor = habit if habit != 0 else balance
            pole = 0.0 if anchor == 0 else math.copysign(1.0, anchor)
            d_balance = params.balance_settle_rate * (pole - balance)
            tie.functioning_balance[area] = balance + d_balance
            d_habit = params.balance_harden_rate * (tie.functioning_balance[area] - habit)
            tie.functioning_habit[area] = habit + d_habit
            if d_balance:
                changes.append((tid, f"functioning_balance:{area}", d_balance))
            if d_habit:
                changes.append((tid, f"functioning_habit:{area}", d_habit))
    return [EffectRecord(state.tick, "functioning_settle", None, ties=tuple(changes))] if changes else []


def _sided_coach(state: RunState, sender: PersonId, recipient: PersonId, params: EngineParams) -> bool:
    """M1.E.7e (T-019): ``sender`` is an external agent on ``recipient``'s side (``external.sided_with``)."""
    if state.people[sender].role is not PersonRole.EXTERNAL:
        return False
    from src.bowen.engine.external import sided_with  # external imports this module
    return sided_with(state, sender, recipient, params)


def relax_pseudo_self(state: RunState, params: EngineParams) -> list[EffectRecord]:
    """Purpose: step 9 — on a tie with no over/under-functioning exchange for ``exchange_window`` weeks, the pair's
    borrowed and lent pseudo-self settle back toward their own levels, as a conserved transfer.
    Spec:    docs/bowen_agent_model_spec_v2.md#M6.I.4, #M1.A.5c, #M11.C.24
    Tests:   tests/bowen/test_moves.py::test_m6i4_pseudo_self_settles_back_when_the_exchange_stops

    Each week, for each tie on which the pair has exchanged (its functioning balance is not zero) and between whom no
    ``OVERFUNCTION`` or ``UNDERFUNCTION`` was sent in the last ``exchange_window`` weeks,
    ``pseudo_self_relaxation_rate`` × what a member is owed on the tie's loan ledger (T-251) moves back to them from the
    other, with the same amount of ``functional_level``, and the ledger is repaid by the same. Total pseudo-self is conserved (`M6.I.4`), and nothing rewrites
    either person's basic level (`M1.A.5c`, `M11.C.24`).
    """
    exchanged = {TieId.of(e.sender, t) for e in state.store.moves_in(state.tick - params.exchange_window, state.tick)
                 if e.kind in (OVERFUNCTION, UNDERFUNCTION) and e.sender is not None for t in e.targets if t != e.sender}
    changes, tie_rows = [], []
    for tid in sorted(state.ties):
        if tid in exchanged:
            continue
        tie = state.ties[tid]
        balance = tie.functioning_balance.get(DEFAULT_AREA, 0.0)
        a, b = (state.people[m] for m in tid.members())
        # M6.3e: a balance with someone who has died settles back too, nothing returned to or taken from
        # the dead beyond the conserved transfer itself.
        if balance == 0 or not (a.alive or b.alive):
            continue
        # T-251: what settles back is what the ledger says is owed on this tie, so a starting swing is no loan.
        for lender, borrower in ((a, b), (b, a)):
            if lender.role is PersonRole.EXTERNAL:  # M1.E.7e (T-019): a coach's loan returns by return_coach_loans alone
                continue
            owed = tie.lent.get(lender.id, 0.0)
            amount = params.pseudo_self_relaxation_rate * owed
            amount = max(0.0, min(amount, borrower.functional_level, SCALE_MAX - lender.functional_level))
            if amount <= 0:
                continue
            borrower.pseudo_self = (borrower.pseudo_self or 0.0) - amount
            borrower.functional_level -= amount
            lender.pseudo_self = (lender.pseudo_self or 0.0) + amount
            lender.functional_level += amount
            changes += [(borrower.id, "pseudo_self", -amount), (lender.id, "pseudo_self", amount)]
            tie_rows += repay(tie, lender.id, amount)
    return ([EffectRecord(state.tick, "pseudo_self_relaxation", None, ties=tuple(tie_rows), people=tuple(changes))]
            if changes else [])


def exchanged(records) -> dict[PersonId, float]:
    """Each person's net pseudo-self moved by `M6.I.4`'s transfers among ``records`` (the week's ``functioning_shift``
    and ``coach_lending`` effects), which `M6.I.4a` leaves out of the capacity it reads."""
    moved: dict[PersonId, float] = {}
    for record in records:
        # Revision 70, T-019: a sided coach's lending (``coach_lending``) is the same transfer.
        if isinstance(record, EffectRecord) and record.mechanism in ("functioning_shift", "coach_lending"):
            for pid, name, change in record.people:
                if name == "pseudo_self":
                    moved[pid] = moved.get(pid, 0.0) + change
    return moved


def lenders_of(state: RunState, pid: PersonId) -> list[tuple[Person, Relationship, float]]:
    """The people who lent ``pid`` pseudo-self through `M6.I.4`'s exchange and have not had it back, alive or dead
    (`M6.3e`), each with the tie and what they lent there (``Relationship.lent``), in tie order. `M6.I.4a`'s return and
    `M1.A.5c`'s conversion (T-247) split over them in proportion to what each lent. A starting swing is no loan
    (T-251, revision 65), so a person whose negative pseudo-self is a swing lends nothing."""
    lenders = []
    for tie in sorted(state.ties_of(pid), key=lambda t: t.id):
        other = next(m for m in tie.id.members() if m != pid)
        if tie.lent.get(other, 0.0) > 0:
            lenders.append((state.people[other], tie, tie.lent[other]))
    return lenders


def return_lent_functioning(state: RunState, params: EngineParams, week_start: dict,
                            exchange: dict | None = None) -> list[EffectRecord]:
    """Purpose: step 9, before the settling back — a taker whose capacity fell by a cause other than the exchange gives
    back the same share of their borrowed pseudo-self, with the same of functional level, to the people who lent it.
    Spec:    docs/bowen_agent_model_spec_v2.md#M6.I.4a, #M6.3e
    Tests:   tests/bowen/test_moves.py::test_m6i4a_s3_4_lent_functioning_returns_with_lost_capacity,
             tests/bowen/test_moves.py::test_t134_a_return_with_no_lender_is_logged_as_unreturned

    ``week_start`` is each person's ``functional_level`` at the week's start; ``exchange`` what `M6.I.4`'s transfers
    moved this week (``exchanged``), left out of the level read now. For each living person holding borrowed
    (positive) pseudo-self, in id order, with ``s`` their ``capacity``: if ``s`` fell from ``s_before`` > 0 to
    ``s_after``, ``borrowed × (s_before − s_after) / s_before`` goes back to the people who lent it through the
    exchange (``lenders_of``, the tie's ``lent``), alive or dead (`M6.3e`), in proportion to what each lent; none is
    given back more than they lent nor taken above 100, and the taker
    is not taken below 0. What a cap stops, or what has no lender to go to, stays with the taker and is logged as
    ``pseudo_self_unreturned`` (T-134), a value on the record, not a change of state. Total pseudo-self is conserved. A fall in level no
    larger than ``invariant_tolerance`` is rounding and returns nothing.
    """
    exchange = exchange or {}
    changes, tie_rows = [], []
    for pid in sorted(state.people):
        taker = state.people[pid]
        borrowed = taker.pseudo_self or 0.0
        if not taker.alive or borrowed <= 0 or pid not in week_start:
            continue
        level = taker.functional_level - exchange.get(pid, 0.0)
        # A fall within invariant_tolerance is the rounding of adding and removing the exchange, not a fall
        # (review 2026-10-26).
        if week_start[pid] - level <= params.invariant_tolerance:
            continue
        s_before = capacity(taker, week_start[pid], params)
        s_after = capacity(taker, level, params)
        if s_before <= 0 or s_after >= s_before:
            continue
        due = borrowed * (s_before - s_after) / s_before
        lenders = lenders_of(state, pid)
        lent = math.fsum(owed for _, _, owed in lenders)
        given = []
        for lender, tie, owed in lenders:
            amount = min(due * owed / lent, owed, SCALE_MAX - lender.functional_level, taker.functional_level)
            if amount <= 0:
                continue
            taker.pseudo_self -= amount
            taker.functional_level -= amount
            lender.pseudo_self = (lender.pseudo_self or 0.0) + amount
            lender.functional_level += amount
            given.append(amount)
            changes += [(taker.id, "pseudo_self", -amount), (lender.id, "pseudo_self", amount)]
            tie_rows += repay(tie, lender.id, amount)
        unreturned = due - math.fsum(given)
        if unreturned > params.invariant_tolerance:
            changes.append((taker.id, "pseudo_self_unreturned", unreturned))
    return ([EffectRecord(state.tick, "pseudo_self_return", None, ties=tuple(tie_rows), people=tuple(changes))]
            if changes else [])


# --- REDUCE_CUTOFF -------------------------------------------------------------------------


def reduce_cutoff(state: RunState, event: Event, tie: Relationship, params: EngineParams) -> EffectRecord | None:
    """Purpose: lower both members' rejection. The tie's stock stays in the tie: the positive contact that this act is
    lets most of it go there (`M1.D.2b`, ``cutoff_stock.bridge_ties``), and no stock moves to a third party (spec
    revision 36, D7). A third party's cost on the reopening is the outlet they lose, which `M11.C`'s readouts measure.
    Spec:    docs/bowen_agent_model_spec_v2.md#M5.B.3, #M5.B.3a, #M1.B.3c, #M1.D.2b
    Tests:   tests/bowen/test_moves.py::test_m5b3_reduce_cutoff_moves_no_stock_to_the_third_party,
             tests/bowen/test_rejection.py::test_m5b3_accepted_contact_lowers_both_rejections_and_reopens_the_tie_at_zero

    M1.B.3c: the act lowers the actor's own rejection, and it is the contact the cutter accepts, so
    it lowers the target's too. The tie leaves ``CUT_OFF`` on a positive contact once neither holds any. Since a cutoff
    does not make a tie non-interactive, the act does not touch ``interactive``: a worry edge (M4.A.4) stays one.
    """
    relief = params.rejection_relief * event.intensity / params.intensity_scale
    lowered = [(tie.id, f"rejection:{m}", change) for m in tie.id.members()
               if (change := lower_rejection(tie, m, relief))]
    if not lowered:
        return None
    return EffectRecord(state.tick, "reduce_cutoff", event.id, ties=tuple(lowered))


# --- I-POSITION ----------------------------------------------------------------------------


def iposition_effect(state: RunState, event: Event, tie: Relationship, target: PersonId, params: EngineParams) -> EffectRecord:
    """Purpose: an I-POSITION's self-statement withdraws contact the other was receiving, and its demand counts against
             its sender (the two in proportion to the event's demand share).
    Spec:    docs/bowen_agent_model_spec_v2.md#M5.E.7, #M5.F.2a, #M5.F.4
    Tests:   tests/bowen/test_iposition.py::test_m5f4_s3_6_demand_share_falls_with_level,
             tests/bowen/test_iposition.py::test_m5d4a_an_angry_mover_executes_the_assertion_form

    The debit is scaled by ``1 − demand_share`` (`M5.E.7`, `M5.F.4`) and the sender's outward axis rises by
    ``demand_share × assertion_evidence_gain`` (`M5.F.2a`). The assertion form is the share-1 end: no debit.
    """
    share = event.demand_share
    sender = state.people[event.sender]
    claimed = ()
    if share > 0.0:
        before = sender.outside_ness_outward
        sender.outside_ness_outward = min(1.0, before + share * params.assertion_evidence_gain)
        claimed = ((sender.id, "outside_ness_outward", sender.outside_ness_outward - before),)
    if share >= 1.0:  # the assertion form (M5.D.4a): all demand, nothing said of self
        return EffectRecord(state.tick, "assertion", event.id, people=claimed)
    before = tie.felt_contact[target]
    tie.felt_contact[target] = max(0.0, before - (1.0 - share) * params.debit_gain * _strength(event, params))
    return EffectRecord(state.tick, "debit", event.id, people=claimed,
                        ties=((tie.id, f"felt_contact:{target}", tie.felt_contact[target] - before),))


# --- the step-4 pass -----------------------------------------------------------------------


def apply_move_effects(state: RunState, batch: tuple[Delivery, ...], params: EngineParams) -> list[EffectRecord]:
    """Purpose: apply each delivered move's own effect, in canonical delivery order.
    Spec:    docs/bowen_agent_model_spec_v2.md#M1.D.2a, #M1.C.1, #M1.B.5, #M5.B.3, #M1.F.8
    Tests:   tests/bowen/test_moves.py,
             tests/bowen/test_external.py::test_m2a0k_t301_a_retired_coachs_move_in_flight_shifts_nothing

    A move from a sender who is ``inactive`` (a coach retired while it was in flight, `M2.A.0k`) has no effect, as
    lending and landing already skip it (revision 72, T-301 (1)).
    """
    records: list[EffectRecord] = []
    for delivery in sorted(batch):
        if delivery.role is not Role.TARGET:
            continue
        event = state.store.event(delivery.event_id)
        if event.mechanism is not Mechanism.MOVE or event.sender is None:
            continue
        if not (state.people[event.sender].alive and state.people[delivery.recipient].alive):
            continue
        if state.people[event.sender].inactive:  # T-301 (1): a retired coach's move in flight acts on no one (M2.A.0k)
            continue
        tie = state.tie_between(event.sender, delivery.recipient)
        if tie is None:
            continue
        if event.kind == DISTANCE:
            record = bind_distance(state, event, tie, params)
        elif event.kind == CONFLICT:
            record = bind_conflict(state, event, tie, params)  # M1.D.2c
        elif event.kind == TRIANGLE:
            record = triangle_transfer(state, event, delivery.recipient, params)
        elif event.kind in (OVERFUNCTION, UNDERFUNCTION):
            # M1.E.7e (T-019): a coach on the recipient's side lends at step 4 instead, so its move shifts nothing here,
            # or the shift's loan from the member would cancel the coach's loan to them.
            record = None if _sided_coach(state, event.sender, delivery.recipient, params) else (
                functioning_shift(state, event, tie, delivery.recipient, params))
        elif event.kind == REDUCE_CUTOFF:
            record = reduce_cutoff(state, event, tie, params)
        elif event.kind == I_POSITION:
            record = iposition_effect(state, event, tie, delivery.recipient, params)
        else:
            record = None
        if record is not None:
            records.append(record)
    return records
