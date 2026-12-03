# Spec revision log

**Status: the record of every revision of `bowen_agent_model_spec_v2.md`, newest first; the current revision is in `docs/STATUS.md` (generated).**

The spec holds the current rules; this file holds how they got there. Until revision 34 the revision sections stood at the end of the spec, under `M17`, and the front matter's `status:` line listed every revision since 10. `docs/plan_model_ergonomics.md` Part E moved both here (the owner's answer to its §8 Q2, 2026-10-22, "as revision 35"), so a session reading the spec reads 480 fewer lines of history. The sections below are the spec's own text as it stood, tags and all, with the newest first; revisions 13 to 33 were written inline in the requirement bodies and have no section of their own, which Part E's second step records under revision 35.

The sections `### Revision 34` to `### Revision 5` and the undated section are the spec's text as it stood, moved whole; a statement inside one of them (revision 34's, that revisions 13 to 33 are "not here") was true when written, before the bodies' narratives were moved under their own revisions. Those narratives are the bullets `- \`ID\`: sentence`, each the sentence as it stood in the body, under the revision it names, in sections titled "inline narratives moved from the bodies at revision 35" where no section existed.

### Revision 74 — the reference arm, 2026-12-03 ⟦rev74 · owner 2026-12-03⟧

The engine hash does not move: the change is text only, and the engine stays frozen at the tag `non-llm-freeze-r73`
(`7ffd083`, engine `265af31de9ec`). The owner's answer to D1 of `docs/virtual_family_spec.md`, "scope them".

- **`M3.D.6`.** Binds the reference arm, the engine and policy under `src/bowen/` and `config/bowen/` at the freeze
  tag. The language-model arm (`docs/virtual_family_spec.md`) puts language-model agents in the decision path under its own contract (VF.4).
- **`M11.F.10`.** Binds the reference arm. The language-model arm takes the name under its own framing (VF.5).

### Revision 73 — the sweep's seed cap, 2026-12-01 ⟦rev73 · owner 2026-12-01⟧

The engine hash does not move: the change is in `tools/version_2_sweep.py`, which is not hashed.

- **`M17.E.1`.** A sweep sample runs at most `detection_limit_seeds` (200) seeds. `M11.C.10` fixes 600, so each of
  its 16 samples ran 600 seeds, three times the count the sweep gives any other sample; its samples now run at 200
  by an edit of its `seeds` row in the sample's copy. Its gating verdict keeps 600 (the owner's decision of
  2026-11-29). `M11.C.48`'s 200 is not changed, so its cached samples stay.

### Revision 72 — T-301, revision 71's minor items, 2026-11-28 ⟦rev72 · T-301⟧

The engine hash moves from `ef5d457c3acc` (see `docs/STATUS.md` for the new one). Item (1) changes what a run computes
only where a retired coach's move is still in flight to a member it is not sided with; (2) changes the run mix's
short runs only; (3) and (4) change no run (item 4's row text is in the engine hash).

- **`M1.E.7e`, T-301 (1).** A move delivered after its sender became `inactive` (a retired coach, `M2.A.0k`) makes no
  move effect either (`moves.apply_move_effects`: no `M6.I.4` shift or transfer), as lending and landing already did.
- **`M17.A.1`, T-301 (2).** Under a seed fraction, `M11.C.10` and `M11.C.48` keep their own seed counts (600 and 200),
  in the central Phase D part II record and in the mutant rows: neither is rerun at the detection limit, so a scaled
  count stood as the verdict's.
- **`M17.A.1`, T-301 (3).** The constant sweep builds its rerun with `detection_limit.rerun_mutant`, the records' one.
- **`M1.E.7e`, T-301 (4).** `act_classes.md`'s `coach_lending` row records the owner's decision of 2026-11-27, "all
  but cutoff", in place of "pending owner review".

### Revision 71 — T-297, revision 70's minor items, 2026-11-26 ⟦rev71 · T-297, item 1 the owner's decision 2026-11-27 ("all but cutoff", Claude's recommendation)⟧

The engine hash moves from `9a7c6f9d7e0d` to `ef5d457c3acc`. Items (1) and (2) change what a run computes only where a
sided coach sends a `CUTOFF` or a retired coach's move is still in flight; (3) to (5) change no run.

- **`M1.E.7e`, T-297 (1).** A sided coach lends only on a contact move: the new act class `coach_lending`
  (`STAY-IN-CONTACT`, `I-POSITION`, `OVERFUNCTION`, `TRIANGLE`, `[I]`), which must lie within the external repertoire.
  Its `CUTOFF` withdraws contact and lends nothing. Source: pseudo-self is "negotiable in the relationship system"
  and moves in exchanges between people (*FTCP* Ch. 16 ¶64 `[B]`); the person gains "pseudo-self from that perception"
  of the coach as on their side (KS18.5 `[K]`), which a `TRIANGLE` toward the ally enacts and a cutoff ends.
  Claude's decision, pending owner review.
- **`M1.E.7e`, T-297 (2).** A move delivered after its coach retired (`inactive`, `M2.A.0k`) neither lends nor lands.
- **`M16.A.11`, T-297 (3).** `run_phase_b` takes `divorces` and wraps its source in a `DivorceSource` on the run's own
  emitter, so a dropped divorce reaches the log; the header's config hash covers the divorces.
- **`M17.A.1`, T-297 (4), (5).** The two mutation records rerun a near-limit mutant row at the declared count (the
  mutant plus the block and cap set to 200, at any seed fraction) and print both counts; a rerun's cache key carries
  the code of `detection_limit.rerun_rules`, so a change to it reruns the cached reruns and nothing else.
- **`M11.1c`, `M17.E.2`, T-077 (b), (c)** ⟦rev71 · T-077, owner decisions 2026-11-27⟧. The rescaled-state-range
  re-encoding is the mutant `felt-danger-rescaled`, over felt danger, the closed quantity with the fewest dependent
  constants (one); the integer-tick re-encoding is dropped. `tools/dominant_constant.py` proposes each composite
  criterion's dominant constant from the sensitivity records into `docs/dominant_constant_proposals.md`, for the
  owner to confirm. Neither changes a run.

### Revision 70 — T-295 and engine batch E2, 2026-11-25 ⟦rev70 · T-295, T-019, T-209, T-018, T-077, Claude's recommendation 2026-11-25, pending owner review⟧

The engine hash moves to `9a7c6f9d7e0d`. T-019 changes what a run computes wherever a coach is on a member's side
(`M11.C.7`'s sided arm); the other items leave every run at its defaults unchanged.

- **`M1.E.7e`, T-019.** A coach on a member's side (`coach_side`) lends that member pseudo-self instead of landing its
  contact: `M6.I.4`'s conserved transfer with the coach as lender, sized by `pseudo_self_transfer_gain` and recorded
  on the tie's loan ledger. Once the coach is off that side, the loan returns at `pseudo_self_relaxation_rate` a week.
  Source: Kerr, *Bowen Theory's Secrets*, ledger KS18.5 `[K]`; Bowen's third person who stays in contact without
  taking sides (*FTCP* Ch. 10 ¶91 `[B]`) is the unsided case, unchanged.
- **`M16.A.11`, T-295 (1), (3).** A scheduled divorce dropped because a spouse died reaches the run log as a
  `scheduled_drop` record; `DivorceSource` builds each week once, so a second read of a week records nothing twice.
  T-295 (2): the source passes its inner source's `rules` and `ticks` through.
- **`M4.C.6`, T-209.** A switch `nonverbal_reattribution_enabled` (default 1) removes only the by-channel discount;
  the new row `M11.C.52[by channel]` gives both arms the perspective and switches the discount off in the baseline.
- **`M17.A.1`, T-018.** The gating ensemble records adopt the detection-limit rerun (`tools/detection_limit.py`,
  shared with the sweep); the seed cell shows both counts and the first verdict.
- **`M11.1b`, T-077.** Two severing mutants: `acute-excess-severed` (against `M11.C.16`) and `tie-deviation-severed`
  (against `M11.C.27` and `M11.C.44`). The integer-tick re-encoding, a rescaled state range and plan D9's dominant
  constants stay open (T-077's record says why).

### Revision 69 — a divorce is built in its week, 2026-11-24 ⟦rev69 · T-269, Claude's recommendation 2026-11-24, approved by the owner 2026-11-24⟧

The engine hash moves (every `src/bowen/` file is hashed); no run schedules a divorce, so the regenerated records are
expected to match revision 68's.

- **`M7.C.1m`, T-269.** `divorce_events` builds only in its own week (`week == state.tick`). The new `DivorceSource`
  wraps a scenario's source and builds each scripted divorce at its week from the run's live state; a divorce whose
  spouse has died by then is dropped and recorded (`dropped`, `summary`), and the run header's config hash includes
  the scheduled divorces (`resolved_config`'s `divorces`, present only when there are some). Chosen over an engine-side drop, which would
  need the engine to know a scenario's event kinds, and over a rule that scenarios build at the week, which
  `ScriptedSource` cannot do (its `scheduled` has no state). Widowhood ends the marriage; no corpus reading bears on
  it.

### Revision 68 — revision 66's minor review items, 2026-11-23 ⟦rev68 · T-261, approved by the owner: item 4 on 2026-11-24, the other items on 2026-11-25⟧

The engine hash moves; no run's state changes, so the regenerated records are expected to match revision 67's.

- **`M4.D.3d`, T-261 (1), (4).** The consuming acts are `act_classes.md`'s `capacity_consuming` class (`CONFLICT`),
  not a literal in code. The cost stays charged at choice, landed or not: the corpus places the energy in the sender's
  self focused on the other, spent even apart (*FTCP* Ch. 10 ¶46, Ch. 16 ¶90, Ch. 9 ¶68; Kerr 1981 ¶204).
- **`M4.D.3c`, T-261 (2).** The week's own selection record carries `reactive_unmade`, the extra acts drawn and not
  made for want of anyone left to act toward; omitted when none.
- **`M7.C.1m`, T-261 (3), (5).** Building a divorce raises when a spouse is dead or a parent–child tie does not join
  one spouse to a child. The separation's household suffix is a named constant.
- T-261 (6): a test runs a divorce through `run_tick` and the trace renderer.

### Revision 67 — conviction, and the coach acting only in sessions, 2026-11-21 ⟦rev67 · owner 2026-11-21⟧

The engine hash moves (`4aaa9029f63a` → `9321b8523500`). Built from `docs/proposal_conviction_and_coach_sessions.md`,
approved by the owner 2026-11-21 ("Approve with §3.5"), with O1, O2 and O4; O3 settled at the plan step (§7). Every
engine-keyed record is stale until regenerated.

- **`M5.D.3b` (new), `M5.D.3` (amended), T-259.** Capacity to hold is `hold_gain × conviction × efficacy`. Conviction is
  set at `DEFINE`: basic level (solid) plus the position's importance (`line_importance` for a line, otherwise a draw
  from `[0, importance_max]`), times `1 − tie_discount × bond_energy ÷ 100`; a borrowed part, positive pseudo-self, is
  added at each check in the bond-weighted share of the mover's ties that hold still that week (§3.5, O4). Intensity
  is `bond_energy`, since `functional_togetherness` is not built (O3). Stress enters through excess anxiety only (O2).
  New constants `importance_max` 20, `line_importance` 60, `line_tendency_max` 0.2, `tie_discount` 0.5, all `[I]`;
  `hold_gain` keeps 0.3 in the new unit.
- **`M3.D.4b` (amended).** A new draw class, `conviction` (tick, person, purpose; per person).
- **`M5.D.9` (amended), O1.** An extra reactive act toward the sequence's other (`M4.D.3c`) stays automatic and is no
  longer made as `STAY-IN-CONTACT`; the week's own act toward them still is.
- **`M5.D.9b` (new), T-262.** An external agent's sequence step waits for its next session week, and its windows
  count session ticks.
- **T-265 (tests only).** The LLM experiment is frozen as a revision-64 result: its report and runs are checked against
  their recorded engine (`d9e26aca1b99`), not the current one.

### Revision 66 — reactive amount, conflict as consumption, divorce, 2026-11-19 ⟦rev66 · owner 2026-11-19⟧

The engine hash moves. The owner's corrections of 2026-11-19, made while the model was used to reinterpret van Dijk et
al. (2020) on divorce, written up in `docs/proposal_reactivity_conflict_divorce.md` and approved the same day ("write it
up - I approve. get it built"). Every ensemble, mutation and sweep record is stale on the new engine until regenerated.

- **`M4.D.3` (amended), `M4.D.3c` (new).** Anxiety raises the number of reactive acts a week, not only which act:
  extra automatic acts, `reactive_extra_max × a ÷ (a + reactive_half_anxiety)` on average, each toward a person not
  yet acted toward that week, chosen by the learned values. New constants `reactive_extra_max` (3) and
  `reactive_half_anxiety` (100), `[I]`; at 0 the run is revision 65's.
- **`M4.D.3a` (amended), `M4.D.3d` (new).** `CONFLICT` moves from capacity layer 2 to 0; each `CONFLICT` takes
  `conflict_capacity_cost` (1.0, `[I]`) of functioning from its sender, on the stress ledger.
- **`M7.C.1m` (new).** Divorce as a scripted pair: `SEPARATION` (structural; the leaver's household changes, every
  tie kept) and `DIVORCE` (73 LCU, Holmes and Rahe, to each spouse and to each child by tie). New kinds in
  `event_kinds.md`, `event_sizes.md` and `nodal_events.md`; new mechanism `separation`.
- **Numbering.** Built as revision 65 in a Cowork session beside the final engine batch, also 65; renumbered 66 and
  rebased onto it (the owner, 2026-11-19).
- **Review fixes (2026-11-19).** A criterion's redrawn actor keeps their extra acts under the arm's exclusions; the
  fallback rate and `M11.C.41`'s reactive-over-chance count slot 0 only; the evaluation's nuclear household is the
  declared one, so a separation does not move it with which spouse left (`M11.G`).
- **Numeric fix (2026-11-19).** `M4.D.1d`'s entropy drops a weight whose share underflows to 0 against the total
  (an acute excess of about 9400 under the extra acts raised a math domain error); no rule changes, the golden
  fingerprints hold, and the engine hash moves before any record was built on it.

### Revision 65 — the final engine batch, 2026-11-19 ⟦rev65 · Claude's recommendation 2026-11-19, pending owner review⟧

The engine hash moves once. Each change is Claude's recommendation from the 2026-11-17 triage and is pending owner
review.

- **`M7.D.2e` (T-057), new.** Below the turn, lock-in slows the leak of the active channels by `1 − min(1, s)`; it
  lengthens a symptom and does not feed it.
- **`M7.B.1a` (T-044).** The childhood load term is signed: the child's yearly mean load minus the living parents'.
- **`M9.8` (T-082).** The receiver's own anxiety biases its reading of a tie's tension upward
  (`belief_anxiety_scale`, 10, `[I]`).
- **`M4.C.16` (T-203), new.** A sender's cue parts are scaled by the variance of the cues it sent over a window
  (`cue_uncertainty_gain` 1.0, `cue_uncertainty_window` 12, `[I]`).
- **`M7.E.1g` (T-204), new.** A parent's pull toward a child falls with the child's age, more slowly for an anxious
  parent, and scales the parent's contact optimum on the tie (`parent_pull_rate` 0.02, `[I]`).
- **`M6.I.4`, `M6.I.4a`, `M1.A.5c` (T-251).** Transfers are kept on a per-tie loan ledger, and settling back, return
  and conversion read it; a starting swing is no loan. Settling back moved the smaller of the over-functioner's
  borrowed and the other's lent pseudo-self until now; it moves a share of what the ledger says is owed.
- **`M5.D.3` (T-257).** `test_m5d3_abort_is_the_usual_first_outcome` passes at 59 aborts and 54 holds over 192 seeds
  (55 and 64, and 122 ending in anger, at revision 59), so its strict xfail is removed; the margin is within seed
  noise and the ordering is not read as met until fresh seed blocks show it.
- **The register** gains `Relationship.lent` and `Relationship.parent_pull`.
- **`M11.C.55` (T-212).** The prior supply is counted to the week the relief is read, so both predictors are read to
  the same week.
- **`M5.D.5` (T-169).** The propagation MUST is restated as not built.
- **`M17.D.1`, new `M17.D.1a` (T-083, T-088).** A null-coach control arm and the knowledge-event arm.
- **Text only:** `M10.A.2`, `M11.C.36` (T-010); `M5.B.3` (T-095); `M1.A.4d` (T-096); `M1.A.19`, `M1.A.14c`, `M1.A.5d`,
  `M11.F.3a` (T-098); `M1.A.18d`, `M8.6a`, `M1.D.7b` (T-099); `M5.B.3a`, `M1.B.10`, `M15.D.4` (T-101); `M4.D.3a`
  (T-102); `M1.A.5a` (T-103); `M2.A.0e` (T-104); `M5.C.1a` (T-105); `M11.C.16` (T-071).

### Revision 64 — engine batch E1, 2026-11-17 ⟦rev64 · E1, Claude's recommendation 2026-11-17, pending owner review⟧

The engine hash moves once. Each change is Claude's recommendation from the 2026-11-17 backlog triage, which classed
every E1 item as hygiene; all are pending owner review.

- **`M4.C.1d` (T-141).** The sender's appraisal of returned contact no longer reads the delivered event's sign or
  attention; both are the receiver's.
- **`M6.I.4a` (T-134).** What stays with the taker on a return, stopped by a cap or with no lender, is logged as
  `pseudo_self_unreturned`. Logging only.
- **`M6.3a` (T-246).** A move in flight to someone who has died is not logged as delivered. The store keeps it.
- **`M8.3` (T-021).** The coach's side lapses on its own constant, `coach_side_window` (4, `[I]`, the value
  `triangle_activity_window` had), and `M11.C.7`'s sided arm refuses a coach tie too slow for its scripted split.
- **`M16.A.5` (T-251).** The founders' starting tie beliefs are logged at week 0; a tie belief whose tie is absent
  raises `InvariantViolation`.
- **`M3.D.4b` (T-007).** The per-hop fidelity row says the key is declared and not drawn.
- **Text only:** `M7.C.1c` names the quoted reading as Sylvia Nasar's, reported by Kerr (T-100); `M1.A.4d` says the
  source's own sentence is the gate it forbids (T-106); `M11.D.12` drops its "not built" sentence, since the test
  exists; `§n` references that address other documents name the document (T-112).
- **Not rules:** the criteria settings gain `mover_perspective` for `M11.C.29`, `M11.C.32` and `M11.C.49` (T-139);
  `M11.C.47` stops on a household member with no tie (T-024); the engine hash reads only the config lines a parser
  reads (T-031).

### Revision 63 — T-254, 2026-11-16 ⟦rev63 · T-254, owner 2026-11-16⟧

The engine hash moves (`config/bowen/criteria.md`); no rule changes. The owner, 2026-11-16: "Go with the T-254
recommendations: C.10 to 600 seeds".

- **`M11.C.10` (T-254).** Its fixed seed count rises from 200 to 600, for both variants (one setting; the owner confirmed
  `M11.C.10[family of origin]` on 2026-11-16: "apply 600 to the family-of-origin variant too"). At 200 seeds its verdict depended on
  the seed block (T-253, `docs/review/2026-11-15_t253_seed_blocks.md`).
- **`M11.C.7[joint over one spouse]` (T-254).** Unchanged rule and verdict; `M11.5`'s `M11.C.7` row says that its
  effect is below what its seeds resolve, so a later flip is read as noise. `M17.A.1` (and CLAUDE.md) ask for fresh seed blocks before a verdict move with p between about
  0.01 and 0.2 is read as a change.

### Revision 62 — T-247 and T-248, 2026-11-15 ⟦rev62 · T-247 and T-248, owner 2026-11-14 and 2026-11-15⟧

The engine hash moves. One batch, so the records are regenerated once. The owner decided T-247 on 2026-11-14 and, on
2026-11-15, that a lender's functional level is unchanged by it and that `M16.A.5a` states the truth's timing.

- **`M1.A.5c`, `M6.I.4` (T-247).** A conversion lowers the lenders' lent pseudo-self by the amount converted, split as
  `M6.I.4a`'s return splits it, in the borrower's `pseudo_self_conversion` record (one per borrower); a lender's functional level is unchanged.
- **`M6.I.4` (T-248).** The check admits a conversion record's rises only as far as its falls.
- **`M16.A.5`, `M16.A.5a` (T-248).** An entry's resting tie beliefs are logged as `BeliefWriteRecord`s; the truth is
  read at step 3, before step 4's appraisal; a tie belief naming no tie raises. The trace's dead `"belief"` and
  `"attribution"` entries are removed.

### Revision 61 — T-243 and the rest of T-004, 2026-11-14 ⟦rev61 · T-243 and T-004, owner 2026-11-14⟧

The engine hash moves. One batch, so the records are regenerated once. The owner's answers of 2026-11-14 decided the
form of `M1.A.5c`, the unwritten fields, the belief log and the two missing named tests.

- **`M1.A.5c`, `M6.I.4` (T-243 (1)).** A self-directed rise lowers borrowed pseudo-self by the rise, at most what is
  borrowed, logged as `pseudo_self_conversion`; `M6.I.4`'s check admits only that logged fall.
- **`M1.A.18d`, `M5.F.4` (T-243 (2)).** The `M4.D.3b` gate and `M5.F.4`'s `w` read perspective on the target's tie.
- **`M16.A.5`, `M16.A.5a`.** Belief writes are `BeliefWriteRecord`s; a tie belief's carries its true counterpart.
- **`M1.A.7`, `M1.A.16`, the register.** `Person.programmed_reactivity` and `Person.beliefs` removed; the rows for
  `taboo_set` and the two togetherness fields name no writer; six built mechanisms get rows (`M14.A.2`, `M14.A.3`).
- **`M11.D.12`.** Marked not built (T-244). `M1.F.2`'s named test is written.

### Revision 60 — T-004's spec–code disagreements, 2026-11-14 ⟦rev60 · T-004, owner 2026-11-14⟧

Wording only; the engine hash does not move. Each disagreement T-004 recorded on 2026-10-20 was checked against the
code and the owner chose which side stands. Two kept clauses are code, recorded as T-243.

- **`M1.A.7`.** The childhood disposition is `chronic_anxiety` fixed at the fixation age under `M7.B.1a`; the parents'
  mean there is `M1.A.7a`'s field term. `Person.programmed_reactivity` is declared and not written.
- **`M1.A.4`.** "rather than by a rate constant" is struck; the supported rise and `estimator_rate` (`[I]`) are stated.
- **`M1.C.4`.** Reuse reads `M4.D.6`'s learned value, keyed by triad; `activation_memory` is a readout only.
- **`M7.E.1e`.** The parental term in `M7.E.1f`'s `d` is the parents' yearly functional reading; the marital tie reaches
  the child through the child's own term.

### Revision 59 — the engine batch, 2026-11-12 ⟦rev59 · the engine batch of 2026-11-12, T-001 step 3; plan `docs/plan_engine_batch_2026-11-12.md`, approved by the owner 2026-11-12⟧

Step 3 of the owner's order of 2026-11-11: the fixes from the whole-repo review of 2026-11-11 that move the engine
hash, built as one batch so the records are regenerated once (step 4). Records are not regenerated here.

- **`M5.D.3`, `M5.D.6` (T-215).** A mover who dies in `RESOLVE` reverts the target's pull-up, logged; an abort ended by
  a second deferral restores the prior balance. `M5.D.3`'s measured numbers are updated to 55 aborts, 64 holds and
  122 said in anger over 192 seeds (62, 66 and 118 before); T-158's strict expected failure still fails.
- **`M5.D.9` (T-234).** While a sequence runs, `I-POSITION` toward anyone but its target is not legal (the person's
  own state, `Observation.sequence_target`), and any `I-POSITION` that reaches the act while a sequence runs raises
  (one toward its target is made `STAY-IN-CONTACT` by the tick before it).
- **`M5.D.7` (T-219 (4)).** A completion logs the gain it made after the clamp.
- **`M4.B.2` (T-237).** The learner's reads of others' true anxiety and level are stated as an `[I]` exemption, and two
  mutants are defined for step 4: the felt relief net of the expected decay (`M11.C.16`, `M11.C.39`, `M11.C.34`) and
  the learner reading its own state only (`M11.C.10[family of origin]`).
- **`M5.C.1` (T-219 (2)).** Every couple gates its own children by its own marital tie.
- **`M6.4`, `M6.I.2`, `M6.I.8` (T-219 (1), (9)).** A lift to the chronic floor is logged as `acute_floor`, not as
  decay; `M6.I.8` compares the ties that loaded on a living member with the ties that had one at the tick's start;
  `M6.I.2` is recorded as structural.
- **`M3.A.1`, `M10.B.2` (T-219 (6)–(8), (10)).** `fast_tick_weeks` is retired; a non-finite or negative constant, and a
  non-finite number in a family or script file, fails at load; a script's binder target and a family's `partners:` file are checked at load.
- **`M11.1f` (T-216, T-217, T-239 (c)).** The required-move gate reads each arm's own moves; every count an arm records
  and every readout's share of differing pairs reach the verdict and the records.
- **`M11.5` (T-239 (a), (b), T-213 (b)).** `settle_functioning` is listed among the set mechanisms; `M11.C.55`'s row
  says part of its reversal with learning off holds by definition; `M11.C.48`'s row records the two level carriers
  the emergence audit found.
- **`M11.D.8`, `M11.D.9` (T-242).** The exact reference count is replaced by a check that the scan reads every file.
- **`M16.A.1`, `M16.A.4` (T-218, T-239 (d)).** The config hash covers every loaded config input; a failing tick's
  records are emitted, with a failure record, before the raise.
- Also in the batch, with no requirement text changed: each belief made at an entry is its own object (T-214, `M9.8`);
  `_desc`'s tie-break prefers the shorter identifier (T-219 (3)); `act` requires an `I-POSITION`'s parameters (T-219
  (5)); the act sets of `criteria.py` and `iposition.py` moved to `config/bowen/act_classes.md` (T-219 (11), (12)).
  Outside the hash: 49 finished documents and the 17 Phase C QA-gate logs moved to `docs/archive/` (T-226).

Engine hash `d3779684dd53` → `95368d6ddf18`. No record is regenerated here: the record-current tests that read the
engine hash are strict expected failures until step 4 regenerates every record, as at revisions 55 and 57; the
committed Phase C trace, chart and famdiag export were re-rendered and differ in their config hash and revision stamp
alone.

### Revision 58 — the owner's decisions on revisions 51–55, 2026-11-10 ⟦rev58 · the owner 2026-11-10, `docs/review/2026-11-10_revisions_51_55_review_prep.md` §10⟧

The owner decided, 2026-11-10, each part of revisions 51–55 that was Claude's recommendation pending review, from the
review prep written that day (21 items and four findings). Wording only.

- **Approved as they stand:** R51-1, R52-1, R52-2, R53-3, R54-1, R55-1 to R55-3, R55-5 to R55-10 and R55-13. R55-4,
  R55-11 and R55-12 needed no decision. The status tags of revisions 51–55, here, in the spec and in the documents
  that restate them, now say approved by the owner 2026-11-10.
- **Approved with a change (R53-1, R53-2):** `M11.C.2`'s row and its version 2 note (`docs/version_2_dispositions.md`)
  no longer say the twelve-person pass needs the witness path. They give the two mutants' numbers from
  `docs/phase_d_mutation_record.md` and say the record does not show which path carries the pass, since each
  mutant's interval contains the other's mean and the two are not compared with each other. The five version 2
  `note` rows of 2026-11-06 are decided `owner 2026-11-10`.
- **Moved here from `M11.C.2`'s row** (revision 35's rule for dated narratives), as it stood: Mutations (`docs/phase_d_mutation_record.md`): focus on a child's weakness with focus steering removed (`M1.B.8a`, `M4.D.1g`) turns it **red** (+0.73 ± 1.8); the witness path removed does not (+1.72 ± 1.5), so the pass is carried by the parents' focus, not by witnessing ⟦rev31 · measured 2026-10-16⟧
- **Approved as built, to be decided again with T-209 (R55-14):** with the cues on, the words part of a received move
  is not reattributed (`M4.C.6`). It is settled before any decision to turn `social_cues_enabled` on.
- **F-1, fixed:** revision 55's commit left `M4.C.1e`'s cue table and closing paragraph under `M4.C.1f`, and
  `M4.C.14`'s two bullets and closing paragraph under `M4.C.15`. They are back in the approved draft's order; no
  word changed. `docs/spec_index.jsonl` and `docs/spec_rules/` are regenerated.
- **Not acted on:** F-2 (`KS23.1` graded `[K]` in a `[K-ext]` chapter), F-3 (the two probes' per-seed rows), F-4
  (whether `M11.C.53`'s too-little limb is a premise limb).

No rule a run reads changed, no class or verdict changed, and the engine hash did not move (`d3779684dd53`).

### Revision 57 — `M11.C.55`'s predictor and `M11.C.48`'s matched baseline, 2026-11-10 ⟦rev57 · the owner 2026-11-09 (revision 56's "Hold for next batch"; the version 2 definition plan's Q3 (a)), T-185, T-206⟧

The two changes the owner decided at revision 56 and held for the next batch that moves the engine hash, built
together as the version 2 definition plan's step 2 (`docs/implementation_plan_version_2_definition.md` §4.1).

**`M11.C.55` (T-206).** The criterion compared the relief predictor's hits with birth order's and read the relief at
the window's own start, so the policy's own input stood in both arms and the comparison did not say the relief
predicts more than what is already known. It now reads two directional readouts: the relief predictor against the
main supplier over the weeks before the window (`predicted_main_supplier`), and the relief predictor against the
run's own chance of naming the child who is supplied (`predicted_over_chance`); a pass needs both. Birth order and
the supplied count stay, report-only, as `birth_order_hits` and `parents_supplied`. The relief is read
`relief_lead_weeks` (52, `[I]`, `config/bowen/criteria.md`) before the window rather than at its start; the lead is a
criterion setting, not a model constant, so the sweep does not reach it and no constant moved.

**`M11.C.48[phase_d]` (T-185, the owner's Q3 (a)).** The baseline read every uncut tie in contact, and T-185's probe
(`tools/c48_carrier_probe.py`) measured that the cut ties are two-sided in 51–53% of runs against 32–33% of the
baseline ties and that a two-sided tie holds about 0.8 weeks longer, so part of the direction came from what the arms
were made of rather than from the cutoff. The baseline now reads only the uncut ties acted on by as many of their two
members as the cut tie (`src/bowen/readouts/negative_runs.py`: `acted_across`, `sides`). A first cutoff with uncut
ties in contact but none of its own sides is left out of both arms and counted in a fourth exit, `unsided_cutoffs`
(report-only), beside `unmatched_cutoffs` (T-123) and `no_contact_cutoffs` (T-179); the four exits are exclusive and a
`FirstCutoff` whose flags disagree now raises (learnings P2). This changes `M11.C.48` on the Phase B family too, whose
fail is the owner's accepted finding of 2026-11-03; that acceptance stops applying if the verdict moves at the
regeneration.

**The engine hash moved from `927550dfcb8a` to `d3779684dd53`.** Nothing else about a run changed: the committed
Phase C trace is byte-identical but for its revision stamp. The records are regenerated once on the new hash at the
plan's step 4, not here, and until then the record-current tests that read the engine hash are strict expected
failures, each with that reason (the pattern revision 55 set for the same situation). No verdict is claimed for either
criterion until that regeneration, and the owner's dispositions on any moved verdict are the plan's step 6.

### Revision 56 — the social-cue passes probed, 2026-11-09 ⟦rev56 · the owner 2026-11-09 ("go with your recommendations"; item 2 "Hold for next batch"; relayed by another Claude session), T-205, T-206, T-208⟧

Wording in `M11` only. T-206's and T-208's probes (`docs/review/2026-11-09_sc_pass_probes.md`) are written into `M11.5`'s rows for `M11.C.52` and `M11.C.55`
as the record proposed, and `M11.C.52`'s criterion row says its named mutant survives at 500 seeds (T-209 opened for
an arm or mutant that isolates the by-channel discount). Neither pass is a finding about what its criterion names.
`M11.C.55`'s two criterion changes (the relief predictor compared with chance and with prior supply, not with birth
order; the relief read at a week before the window that is not the window's own start) are decided by the owner and
held for the next batch that moves the engine hash, because the criterion's code and settings are in it and every
record would rerun (T-206 stays open until then). `social_cues_enabled` stays off by default (T-205 closed). No rule,
class or verdict changed, and the engine hash did not move (`927550dfcb8a`).

### Revision 55 — the social cues, 2026-11-08 ⟦rev55 · owner 2026-11-08, T-202; the draft `docs/spec_revision_55_draft.md` approved with R55-Q1 and R55-Q2 as recommended⟧

Built from `docs/proposal_social_cues.md` under the plan `docs/plan_t202_social_cues.md` (D1 to D6 approved by the
owner, each as recommended). A move carries four signal channels, words, tone, face and posture (`M1.F.1c`); the
receiver reads them as attention, approval, expectations and distress cues (`M4.C.1e`), with a nonverbal share that
rises with the receiver's anxiety (`M4.C.11`), a reading that adds threat bias and spread the lower the receiver's
level (`M4.C.12`, `M4.C.14`), a leak from an anxious sender (`M4.C.13`), an attention cue lowered by the sender's
stressor load (`M4.C.15`), and cue beliefs that move toward the cues perceived and leak back out as distress
(`M9.9`); `M4.C.1f` is the reduction, the switch off or the channels equal. The supply readout `M11.G.5` reports who
supplies whom, read from the acts, never from a label (`M1.A.14b`). Six composite criteria, `M11.C.50` to
`M11.C.55`, each with a named mutant. Every rule is behind `social_cues_enabled` (`[I]`, 0): no existing run changed
and the golden fingerprints hold. 31 constants, all `[I]`, in `config/bowen/constants.md`, each logged in
`config/bowen/constants_changes.md`. The engine hash moved from `0b363cb3186c` to `927550dfcb8a`; every record but the
emergence audit and the version 2 sweep was regenerated once on it (D4; `docs/version_3_revision_55_changes.md`).

**Departures from the approved draft**, each taken as recommended under the owner's overnight instruction of
2026-11-08, approved by the owner 2026-11-10:

- The supply readout is `M11.G.5`, not `M11.G.4`, which already names another readout.
- The constants are rows of `config/bowen/constants.md`, not a new `config/bowen/social_cues.md` (one register, one
  parser).
- `M11.C.55`'s window is stated in run years (`window_from_year` 20 of 30), as the Phase D part II runs count them.
- `M11.C.52`'s mutant is `cue-attribution-discount-removed` (the owner's pick, 2026-11-08).
- The criteria's rows name their tests in full.
- The cue-reading draw is a register row of `M3.D.4b` ("Cue perception").
- The work landed as one commit, not through the open-batch machinery (`tests/open_batch.py` stays closed).

**Other choices taken as recommended under the owner's overnight instruction of 2026-11-08, pending the owner's
review:**

- `M11.C.55`'s relief predictor names the child with the highest summed relief toward the parent and no child on a
  tie; the first build also required that value to be above 0, which left most parents unnamed (a defect, fixed).
- `cues.py`'s 2.0 (a half-width doubled to a width) is on the structural-literal list of
  `tests/bowen/test_engineering_gates.py`.
- `RunState.cue_readings` is outside the canonical state (`NOT_CANONICAL`): it holds one week's readings, emptied at
  the next week's appraisal and never read across weeks.
- The emergence audit record and the version 2 sweep record are not rerun (D4); their is-current tests are strict
  expected failures until the stage end or the owner's decision on the switch's default. So is the audit's scope test
  (`test_m111g_ea1_the_real_scope_is_the_plans`): `M11.C.52` and `M11.C.55` pass, so the scope on the committed records
  is 13 rows, not plan §3's 11.
- The LLM experiment's committed runs record `0b363cb3186c`; three of its tests are strict expected failures until the
  owner decides how its runs follow an engine move (T-207). No live call and no run rewritten.
- The new unit tests are named for their requirement first (`test_m4c12_sc6_…`), as `tools/spec_coverage.py` reads a
  test's ID from the start of its name; the plan and the unit mutation record were renamed to match.

**Found in the build:** the first regeneration failed in its pool workers: `criteria.py` imported `criteria_sc` at its end and `criteria_sc` imported from `criteria`, so a worker that unpickled one of `criteria_sc`'s arms met a circular import. `criteria_sc` now adds its criteria to `CRITERIA` itself; `tests/bowen/test_criteria_sc.py::test_m11c50_criteria_table_is_whole_whichever_module_is_imported_first` fails on the old code. The engine hash moved again, to `927550dfcb8a`, and the records were regenerated on it.

**Results, recorded as found (the owner, 2026-11-08):** no existing row of any regenerated record changed, the switch off. `M11.C.50`, `M11.C.51`, `M11.C.53` and `M11.C.54` fail (`M11.C.53`'s too-little limb holds, its pursuit limb does not); `M11.C.52` passes at p 0.046 and its named mutant turns it red with the effect near the same size (T-208); `M11.C.55` passes and its named mutant reverses it, which T-206's probe has to separate from the policy's own input. Each is a composite: a pass or a fail is a finding, never a premise confirmed.

**Found and left open:** T-205 (`M11.G.5`'s perceived-cue half has no report), T-206 (whether `M11.C.55`'s relief
predictor is more than the policy's own input). With the cues on, the words part of a received move is no longer
reattributed under `M4.C.6` (as the approved draft says): an agent with systems perspective whose nonverbal channels
are neutral loses that reattribution. For the owner's review.

### Revision 54 — `M11.5`'s note for `M11.C.42` corrected, 2026-11-06 ⟦rev54 · Claude's recommendation 2026-11-06 under the owner's instruction to proceed, approved by the owner 2026-11-10 (T-199)⟧

Wording in `M11` only. `M11.5`'s note for `M11.C.42` said reuse is read with `M4.C.1d`'s contact "returned to a
relieved seeker". `M4.C.1d` returns part of a delivered contact to its sender when the delivery relieves its receiver,
so the relieved party is the receiver. The note now says the contact is returned to its sender by a relieved receiver,
as T-171's version 2 note on `M11.C.42` in `docs/version_2_dispositions.md` does. No rule, class, verdict or status
changed, and the engine hash did not move (`0b363cb3186c`). Claude's recommendation under the owner's instruction to
proceed, approved by the owner 2026-11-10.

### Revision 53 — `M11.C.2`'s twelve-person carrier restated, 2026-11-06 ⟦rev53 · Claude's recommendation 2026-11-06 under the owner's instruction of 2026-11-05 to proceed, approved by the owner 2026-11-10 (T-171)⟧

Wording in `M11` only. `M11.C.2`'s mutation cell said that on the twelve-person family removing the witness path
survives and that the pass is proved by removing `M1.B.8a` with `M4.D.1g`, and its revision 31 sentence said the pass
is carried by the parents' focus, not by witnessing. The current Phase D mutation record has the reverse:
`witness-path-removed` turns `M11.C.2[twelve-person family]` red and `weakness-focus-and-steering-removed` survives.
The mutation cell now states the current record; the revision 31 sentence stays as a dated measurement, and a sentence
after it states the current record and that the pass needs the witness path. Neither contradicts `M11.5`'s note for
`M11.C.2` (revisions 51 and 52): the pass is still not separated from which child is picked. The same staleness in
version 1's disposition text, which `docs/version_2_status.md` shows, is answered by a version 2 `note` on `M11.C.2`
in `docs/version_2_dispositions.md`, with four more for `M11.C.29`, `M11.C.42`, `M11.C.44` and `M11.C.45` (T-171).
Claude's recommendation under the owner's instruction of 2026-11-05 to proceed without stopping, pending the owner's
review. No class and no verdict changed. No rule changed and nothing a run computes changed: the spec is not in the
engine hash, which stays `0b363cb3186c`.

### Revision 52 — the matched probes of the within-run rows, 2026-11-06 ⟦rev52 · Claude's recommendation 2026-11-06 under the owner's instruction of 2026-11-05 to proceed, approved by the owner 2026-11-10 (T-196, T-197, T-198)⟧

Wording in `M11` only. Revision 51 wrote that `M11.C.48` on the Phase B family and both rows of `M11.C.2` compare arms
that differ in a condition besides the one compared, and left two probes open. T-196
(`tools/c48_carrier_probe.py --family phase_c`, 200 seeds, the engine and L0) found that matched on the cut tie's
class no difference is detected, that the cut and baseline ties are acted on by both members about equally often (0.77 against 0.78) on that
family (unlike the twelve-person family), and that at every matched cutoff all the uncut baseline ties are cut later
in the run, so no never-cut baseline can be formed. T-197 (`tools/c2_matched_probe.py`, the record's 150 seeds and
450 more) found that on the twelve-person family the most-projected child is more often Leo, the eldest, 8 at week 0;
with which child is picked held, no direction is detected over the three children (+0.17 ± 0.47 against +0.73 ± 0.47
unmatched; the two intervals overlap and their difference is not tested); between Nadia and Pia a direction remains
with their early state held, at the edge of detection (+0.80 ± 0.63). `M11.5`'s two notes now say so, citing the
probes, whose numbers are not the record's; revision 51's "among them" before the tie classes is removed, since the
baseline holds only the 1.0 and 0.6 ties (the readout reads contacts between members only, and Dr Halim is external).
The criterion rows are unchanged. Folding the probes in was Claude's recommendation (T-198), taken under the owner's
instruction of 2026-11-05 to proceed without stopping, approved by the owner 2026-11-10. No class changed. No rule changed
and nothing a run computes changed: the spec is not in the engine hash, which stays `0b363cb3186c` (Phase D
`020160abb6db`).

### Revision 51 — the within-run rows whose arms differ, 2026-11-05 ⟦rev51 · owner 2026-11-05, T-194, T-195⟧

Wording in `M11` only. T-194's read-only check (`docs/todo/2026-11-03_version_3_emergence_audit.md`) listed every
criterion whose two arms come from one run and found, besides `M11.C.48[phase_d]` (revision 50), three rows whose arms
differ in a condition besides the one compared. The owner decided each through `AskUserQuestion` (2026-11-05), as
recommended. `M11.5`'s row for `M11.C.48` now says that on the Phase B family, where it fails, the arms are unmatched in
the same way as `[phase_d]`'s, and the baseline also mixes tie types the cut tie is not matched to (among them the
spouse and parent ties at conductance 1.0 with the grandparent ties at 0.6) and counts ties cut later in the run, so the fail is
not a finding about the run before a cutoff; the criterion's mutation clause says the same in one clause. `M11.5`'s
row for `M11.C.2` now says that on the Phase C family, where it fails, the arms are the family's only two children,
Nadia and Pia, who differ at the start in age, chronic anxiety, symptom channel and sibling rank, and are picked by act
count, which focus on weakness steers by the child's own state, so the fail is not separated from that difference;
and that on the twelve-person family, where it passes, the arms are read at the same ages but differ in birth order and
starting state (learnings P7), so the pass is not separated from that difference either; the fail is not reported as a
finding about projection alone. The criterion's row
says the same in one sentence. `M11.C.11`'s return limb, whose windows differ by design, was recorded as reviewed with no
change. The two follow-up checks are open: T-196 (`M11.C.48`'s carrier probe on the Phase B family) and T-197 (whether
`M11.C.2[twelve-person family]`'s pass holds with the arms matched); what they find is folded in at a later revision.
The order (this wording before those checks) was Claude's recommendation, taken under the owner's instruction of
2026-11-05 to proceed without stopping, approved by the owner 2026-11-10. No class changed. No rule changed and nothing a
run computes changed: the spec is not in the engine hash, which stays `0b363cb3186c` (Phase D `020160abb6db`).
Adjacent, not fixed: `M11.C.2`'s criterion row (its mutation cell and its revision 31 sentence) still states revision 31's carrier on
the twelve-person family (the witness path removed survives; the pass is proved by removing focus on weakness), while
`docs/phase_d_mutation_record.md` now has `witness-path-removed` red and `weakness-focus-and-steering-removed`
surviving; T-171 records the same staleness in version 1's disposition text.

### Revision 50 — what carries `M11.C.48[phase_d]`, 2026-11-05 ⟦rev50 · owner 2026-11-05, T-180, T-185⟧

Wording in `M11` only. `M11.C.48[phase_d]` passes, its named mutant `cutoff-blind-to-learned-value` survives (T-180),
and it survives with all learning removed and under each of its seven joint mutants (T-185,
`docs/emergence_audit_record.md`). T-185's trace and probe (`tools/c48_carrier_probe.py`, 2026-11-05) found that with
learning removed the policy weighs `CUTOFF` the same on every live tie of a person before a first cutoff, and that the
direction comes in part from what the two arms are made of: a cut tie is more often one both members act on (51% against 33%),
and such ties hold longer runs; the cutter's other ties run longer than the family's (+0.09). Matching on how many
members act on the tie lowers the difference from +0.193 to +0.104 ± 0.070 with learning removed and from +0.242 to
+0.098 ± 0.082 with it. The owner decided wording only (2026-11-05, through `AskUserQuestion`): `M11.5`'s row for
`M11.C.48` names that composition and says a pass is not a finding about learning; the criterion's row says the same,
and its mutation clause says the mutant did not turn the `[phase_d]` row red, with W3 unmet there for that reason; the
`M11.4` exception row gains one clause. About +0.10 of the direction, left after matching on how many members act on
the tie, is not explained, and each new sentence says so. The rev36-tagged sentences of the criterion's row and of its
`M11.5` note were restated; the rev36 tag stays on the part of each that stands (no rule writes the run, so the
criterion is informative), and the rest carries rev50's tag. No class changed. No rule changed and nothing a run computes changed: the spec
is not in the engine hash, which stays `0b363cb3186c` (Phase D `020160abb6db`). The audit record was re-rendered from
its cache (it quotes `M11.5`'s cells; nothing ran).

### Revision 49 — the emergence audit's survivors in `M11.5`, and `M11.1g`'s scope, 2026-11-05 ⟦rev49 · owner 2026-11-05, T-186 to T-192⟧

Wording in `M11` only. The emergence audit's carriers stage (`docs/emergence_audit_record.md`) left survivors that the
owner decided on 2026-11-05 (`docs/todo/2026-11-03_version_3_emergence_audit.md`), each as recommended and none with a
class change; this revision writes them into `M11.5`'s rows. `M11.C.15` (T-186): the "rests on" cell names `M6.3c`'s
release at a death (under `M6.I.1`), the carrier found, and the note says why it stays composite. `M11.C.7` (T-187):
the `[joint over one spouse]` cell's four carriers (C2, C4, C6, `landed-contact-changes-nothing`). `M11.C.22` (T-188):
lock-in alone carries the mild limb's direction and the other mechanisms only reduce it. `M11.C.16` (T-189): the row,
generated by `tools/c16_report.py`, gains a sentence read from the audit record (inverting availability reverses it
with all learning removed; removing availability as well is red there, not reversed), and says the reversal already in
the row is the mutation record's run with `M4.D.6` disabled; the owner chose to keep both and name each run rather than
call the audit's result a correction (2026-11-05). `M11.C.27` (T-190): C2 added. `M11.C.11` (T-191): the return limb's
two holds named. `M11.1g` (T-192): a mixed criterion each of whose gating readouts is a declared premise limb has no
composite limb and is not rerun, as `tools/emergence_audit.py` has done since T-192 was built. No rule changed and
nothing a run computes changed: the spec is not in the engine hash, which stays `0b363cb3186c` (Phase D
`020160abb6db`). The audit record was re-rendered from its cache (it quotes `M11.5`'s cells; nothing ran).

### Revision 48 — `M11.1g`, the emergence audit, 2026-11-03 ⟦rev48 · owner 2026-11-03, T-182 Q1 · `docs/plan_v3_emergence_audit.md`⟧

Version 3's first revision, wording in `M11` only. `M11.1g` is added after `M11.1f`: every passing composite or mixed
criterion is rerun with learning removed (all four learning paths, then each alone), a survivor is traced to the
non-learning terms and own mutants that carry it, and two controls must hold before the record is rendered. The
plan named the requirement `M11.1f`; that ID already held the missing-move rule (revision 10), so the new one is
`M11.1g`, and its tests are named `test_m111g_ea<n>_…`. No rule changed and nothing a run computes changed: the spec
is not in the engine hash, which stays `0b363cb3186c` (Phase D `020160abb6db`). The tool is
`tools/emergence_audit.py`, its exclusions and controls `config/audit/emergence_audit.md`, its record
`docs/emergence_audit_record.md`, which at this revision holds the pilot (plan §7 step 3) only.

### Revision 47 — `M11.C.48` reads both arms under one contact condition, 2026-11-02–03 ⟦rev47 · owner 2026-11-02, option (a), the plan approved as written the same day; the disposition rows owner 2026-11-03 · `docs/plan_t179_negative_run_contact_condition.md` (T-179)⟧

After the tag `version-2`. T-176's trace (`docs/review/t176_negative_run_trace.md`) found that `first_cutoff_runs`
counted an uncut tie only if it had a contact by the cutoff's week but counted a cut tie with none at a run of 0, and
that this reversed `M11.C.48`'s direction on both families. The owner chose to leave such cut ties out (option (a)).

- **The readout** (`src/bowen/readouts/negative_runs.py`): one test, `in_contact` (a contact in the cutoff's week or
  before), on both sides. A first cutoff on a tie not in contact is left out of both arms and counted
  (`no_contact_cutoffs`, report only); each first cutoff is matched, unmatched or no-contact, and only one of them.
  Uncut ties with no contact stay out of the baseline and are not counted (option (b), not chosen). A seed's
  `matched_seed` (report only) is 1 when it has a matched cutoff, so its mean is the share of seeds the verdict rests
  on (learning-qa, before the regeneration).
- **T-177**: the sentence that since revision 41 aborts are not the usual outcome follows the `hold_gain` note in
  `config/bowen/constants.md`.
- **The engine hash** moved from `09ca2b46c7e0` to `0b363cb3186c` (Phase D `3e03e66ade9f` to `020160abb6db`); every
  record but the sweep record was regenerated once on it, split across both Macs
  (`docs/version_2_revision_47_changes.md`).
- **Results.** `M11.C.48` fails with no difference (its interval contains zero), not the reversal; `M11.C.48[phase_d]`
  passes, in the direction the criterion states. Both equal the trace's same-condition row at revision 46, as the plan
  expected (T179.6). The named mutant `cutoff-blind-to-learned-value` survives on `M11.C.48[phase_d]` (T179.7), so the
  pass is not shown to come from the learned value (T-180). No other verdict moved.
- **The owner's decisions** (2026-11-03, through `AskUserQuestion`): `M11.C.48` stays an accepted finding, its reason
  restated; `M11.C.48[phase_d]`'s PASS is recorded as reviewed, with W3 unmet on it. Only `M11.C.48`'s two keys were
  swept on the new engine, into the cache; the sweep record waits for the full sweep (T-181).

### Revision 46 — `M11.C.34` restated from T-173's two mutants, wording only, 2026-11-01 ⟦rev46 · Claude's recommendation 2026-11-01, approved by the owner 2026-11-02 (T-178) · `docs/todo/2026-11-01_pre_tag_milestone_review.md` (T-173)⟧

After the tag `version-2`. Two mutants were added to the Phase D mutation record for `M11.C.34` (the review's MR-3 and Unverified 1–2); each runs in a temporary copy, so nothing a run computes changed and the engine hash did not move (`09ca2b46c7e0`). Only the two new mutants ran (150 seeds each, this Mac).

- `mixing-weight-blind-to-level-in-policy-only`: `M4.D.1a`'s weight fixed at the scale's middle at the policy's call site, `M5.F.4`'s demand share untouched. Red, −0.027 ± 0.13, p 0.35.
- `learner-off-share-kept`: `learning_rate` and `witnessed_cutoff_gain` 0, `M4.D.1a`'s share kept. Red, +0.027 ± 0.055, p 0.88.
- **Restated** (`M11.C.34`'s row and its `M11.5` row, Claude's recommendation, approved by the owner 2026-11-02): the pass does not hold without learning and is not the premise share's alone; the two mutants that fix the share turn it red too, but their intervals contain the unmutated −0.113, so the premise limb is not shown; revision 45's reading, that the pass is the premise share's and its learned limb untested, is superseded. The class stays mixed.

### Revision 45 — the pre-tag milestone review's triage, wording only, 2026-11-01 ⟦rev45 · owner 2026-11-01, Q1–Q8 · `docs/todo/2026-11-01_pre_tag_milestone_review.md`⟧

**Decided by the owner 2026-11-01**, in the triage of `docs/cycles/2026-11-01_milestone-review_v2-pre-tag.md`, through `AskUserQuestion`, each as recommended. Nothing a run computes changed; the engine hash did not move (`09ca2b46c7e0`) and no record was rerun.

- **Approved** (Q1, MR-2): revision 40's restatement of `M13`'s Phase C exit (MR-22); the status line says so.
- **Finding note** (Q6, MR-1): `M5.D.3` says the model does not meet its ordering since revision 41 (over 192 seeds, 62 sequences abort at the first opposition and 66 hold, on the triad), kept as a finding (T-158 (b), 2026-10-31).
- **Graded** (MR-5): `M5.D.5`'s coach rule is a modelling choice (`[I]`, the owner's D5); `FE06.10` and `FE11.6` are cited as context, not as its ground.
- **Restated** (Q4, MR-3, MR-7): `M11.C.34`'s row marks revision 27's measurement superseded and adds revision 44's (a pass, −0.113 ± 0.129, p 0.039; 1 of 8 sweep samples), its mutant's result and the owner's reading: the pass runs through `M4.D.1a`'s premise share, and the learned limb is untested (T-173). Its `M11.5` row carries the dated correction; its class stays mixed.

### Revision 44 — the batch from the owner's D4 and D5, 2026-10-31 ⟦rev44 · owner 2026-10-31, D4 and D5 · `docs/version_2_definition_plan.md` §8⟧

**Decided by the owner 2026-10-31** (`docs/version_2_definition_plan.md` §8): D4 takes T-161 (b), and D5 takes T-165. Both move the engine hash, so they were built as one batch and the records regenerated once.

- **`M11.C.21`** (T-161 (b), D4): both parents' scripted `OVERFUNCTION` toward C1 runs from week 0 to week `t0 − 1` in both arms and ends at `t0`; after it the parents act on their own policy, so the arms differ by the drop alone. From revision 31 to revision 43 the scripted acts went on for the whole run, after the parents' collapse as well, and the revision 41 pass rested on that. The mutation clause adds that either mutant now acts on the balance C1 lent before the drop. `config/bowen/criteria.md`'s note on the arm is restated.
- **`M5.D.5`** (T-165, D5): the pull-up of a resolved `I-POSITION` does not apply when the mover is the external agent (FE06.10 `[K]`, FE11.6 `[B]`): a coach's position raises no one's level. `src/bowen/engine/iposition.py` reads the mover's role before it computes the gap.
- **`M11.C.17`** (D5): the clause revision 43 added (`coach-pull-up-removed`, D1) is replaced: the pull-up no longer applies to the coach, so it no longer contributes to the coached arm's rise, and the mutant is retired from `tools/phase_d_mutation_record.py`. What else the coach's completed exchange does to the member is T-169, not traced.
- **The one regeneration** (Mac Mini1, 10 workers, 2026-10-31 12:57 to 16:35, the diagnostic record included): the engine hash moved from `da5981f6ec0b` to `09ca2b46c7e0`. `M11.C.21` fails, −0.72 ± 1.09, p 0.94 (100 seeds), the value measured ad hoc before the batch. `M11.C.17` fails, `coached_rise` −0.00003 ± 0.00017, p 0.43 (150 seeds); in 136 of the 150 seeds the two arms' coached rise is the same, so revision 43's pass was carried by the pull-up. No other ensemble verdict changed. The Phase C family has Dr Halim as its external agent, so Phase C rows whose runs reach his resolved `I-POSITION` moved by small amounts without a changed verdict. Two mutant verdicts crossed their thresholds: `steepness-level-independent` now turns `M11.C.41[heavy: lower level]` red, and `weakness-focus-and-steering-removed` no longer turns `M11.C.2[twelve-person family]` red (p 0.074 → 0.045). The records' changes are `docs/version_2_revision_44_changes.md`.
- **The stage-end sweep and the owner's decisions** (2026-10-31 to 2026-11-01): the sweep reran on `09ca2b46c7e0`, split across both Macs after a cross-check (T-170, `docs/two_mac_sweep.md`). `M11.C.17` holds 3 of 8 samples (8 of 8 before) and `M11.C.21` 0 of 8 (4 of 8 before); four more keys moved by one sample. The owner decided `M11.C.21` and `M11.C.17` on their FAIL, each an accepted finding, through `AskUserQuestion` (owner 2026-10-31, `docs/version_2_dispositions.md`); no rule writes either result. `docs/version_2_status.md`'s W1 to W4 are met.

### Revision 43 — the version 2 definition batch, 2026-10-29 ⟦rev43 · Claude's recommendation 2026-10-29 under the owner's instruction to proceed, approved by the owner 2026-10-31 · `docs/version_2_definition_plan.md` §2⟧

**Claude's recommendations, approved by the owner 2026-10-31** (`docs/version_2_definition_plan.md` §8, D1; T-165's pull-up is decided as D5 and goes in revision 44). The brief of 2026-10-29 asked for a plan of what version 2's definition still lacks and a stop for the owner's approval; the owner then asked for the work to go ahead on Claude's recommendations. Every item below moves the engine hash or names a mutant, and all of it was built as one batch so the records regenerate once. Two items were built and then withdrawn before the regeneration, on the batch's review. T-161 (`M11.C.21`'s arm) made the arms differ by the scripted lending as well as the collapse, and the lending alone carried the pass; it is back with the owner. A first mutant for T-120 also turned grief off, a no-op on `M11.C.15`'s arm, which already runs with grief off; the mutant below replaced it.

- **`M11.C.48`** (T-123): a first cutoff with no uncut tie in its week is left out of both arms and counted (`unmatched_cutoffs`, reported); the pass recorded on 2026-10-23 counted it as 0. Its seeds 100 → 200 (T-163), so `M17.A.1`'s rerun count never exceeds its own and the sweep can no longer refuse it.
- **`M11.C.11`** (T-121): the direction limb names `removed-member-holds-not-released-on-return`: the named survivor left the reunion's return of the ties' distance-bound stock (`M1.D.2a` (c)); removing both holds turns it red (ad hoc, 150 seeds).
- **`M11.C.15`** (T-120): the row names `death-all-bound-anxiety-discarded`: the arm runs with grief off, and the survivor left her distance-bound and triangle stock; discarding all of what she held turns it red (ad hoc, 50 and 150 seeds).
- **`M11.C.17`**: the row names `coach-pull-up-removed`: the coached rise runs through `M5.D.5`'s pull-up when the coach's `I-POSITION` resolves, which the estimator credits to the member's own functioning; removing it turns the criterion red (ad hoc, 150 seeds). Whether that pull-up is "earned in behaviour" is left to the owner (T-165).
- **`M11.C.34`** (T-162): the row's declared mutant is built: `M4.D.1a`'s mixing weight made independent of the responder's functional level.
- **The one regeneration** (Mac Mini1, 8 workers, 2026-10-29 23:05 to 2026-10-30 03:02, and the diagnostic record after it): the engine hash moved from `6ce8be104767` to `da5981f6ec0b`. `M11.C.48` fails on both families (−0.291 ± 0.12 and −0.11 ± 0.063, `docs/phase_d2_ensemble_record.md`), so its mutant is not run and T-119 closes with T-123. The four new mutants each turn their criterion red (`docs/phase_d_mutation_record.md`): `removed-member-holds-not-released-on-return` (`M11.C.11`, +0.426 ± 1.1, p 0.17), `death-all-bound-anxiety-discarded` (`M11.C.15`, −1.32 ± 0.79), `coach-pull-up-removed` (`M11.C.17`, −0.00003 ± 0.00017) and `mixing-weight-blind-to-level` (`M11.C.34`, −0.04 ± 0.12, p 0.26). The first named mutants of `M11.C.11`, `M11.C.15` and `M11.C.17` still survive and are reported. What moved in every record is `docs/version_2_revision_43_changes.md`.

### Revision 42 — how the sweep record shows a refused criterion, 2026-10-29 ⟦rev42 · owner 2026-10-29, T-159's stage-end sweep · `docs/todo/2026-10-28_stage_3_milestone_review.md`⟧

**Decided by the owner 2026-10-29** through `AskUserQuestion`, in T-159's session. When the stage-end sweep on `6ce8be104767` reached `M11.C.48`, its sample 2 needed the detection-limit rerun at 200 seeds, and the criterion fixes its own count at 100 (`config/bowen/criteria.md`), so the sweep refused it there, as `M17.A.1` requires (MR-12). The tool stopped the run at the refusal and could write no record. The owner chose to show the criterion refused in the record, with its samples, rather than raise its seed count (which moves the engine hash) or leave it out. The sentence is Claude's, approved by the owner 2026-10-31 (D1). Wording only: nothing a run computes changed; `tools/version_2_sweep.py` and `tools/version_2_status.py` are outside the engine hash, which did not move (`6ce8be104767`).

- **Added** to `M17.A.1`: the sweep record shows a refused criterion as *refused at the rerun*, with the sample that needed the rerun, both seed counts and the samples run before it; no fraction is formed, no later sample is run, and the criterion has no sweep result, so `docs/version_2_status.md` keeps `W4` unmet on it.

### Revision 41 — the stage 3 milestone review's triage batch, 2026-10-28 ⟦rev41 · owner 2026-10-28, stage 3 milestone review triage · `docs/todo/2026-10-28_stage_3_milestone_review.md`, `docs/todo/2026-10-25_stage_3_revision_39.md`⟧

**Decided by the owner 2026-10-28**: T-131 (b) and T-133 (b) in the review's triage, T-145 (a) in the batch's brief, and T-146 in the batch's session through `AskUserQuestion` (a target who would refuse the act is not a receiver). The forms below, and `M11.C.21`'s readout start, are Claude's recommendations under the owner's instruction of 2026-10-28 to follow them, approved by the owner 2026-10-31 (D1). Each change alters what a run computes, so they were built as one batch, each test written first and shown red; the engine hash moved once, from `2a3b84e2d89a` to `6ce8be104767`, the golden fingerprints moved (`tests/bowen/test_engine_golden.py`, both runs), and every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_41_changes.md`). The sweep reruns in the next session, split across both Macs (T-159); until it does, its currency test is a strict expected failure.

- `M1.A.5f` (T-131 (b), T-146): what displaced coping moved is also kept on its own ledger, `displaced_swing` (the register's new row), positive in the sender and negative in a receiver, settling back as `stress_swing` does; a target who would refuse the act (`M1.B.3c`, by the predicate delivery applies, read when the act is selected) is not a receiver, gives nothing and is left out of the split.
- `M7.E.1f` (T-131 (b)): the parents' term reads the parents' functioning net of `displaced_swing`; the child's own term keeps what displaced coping took (`FE06.3`). Leaving it out of the parents' term only is the model's (`[I]`). Probe before the build (`M11.C.6`'s arms, seeds 0–99, treatment less baseline paired, ±1.96·SD/√n, each term's contribution summed over childhood): at revision 40, development +0.0705 ± 0.1295, the parents' term +0.1535 ± 0.1963; with the batch, development +0.0499 ± 0.1156, the parents' term +0.1180 ± 0.1664 net (+0.1245 ± 0.1667 gross in the same runs). No interval excludes zero.
- `M5.D.4a`, `M5.F.4`, `M5.F.2c` (T-133 (b)): the anger gate is read when the act is selected and again when a sequence's `DEFINE` is said; a mover angry then says the position as the assertion form, all demand, and the sequence ends there. A consequence for `M5.D.3`, which was not changed: over `tests/bowen/test_iposition.py`'s 192 seeds, 62 sequences abort at the first opposition and 66 hold (125 and 106 at revision 40), 118 end said in anger and 21 complete, so "abort is the usual first outcome" no longer holds; its test is a strict expected failure naming T-158, for the owner.
- `M6.I.4a` (T-145 (a)): the week's start is the person's level at the end of the previous week, kept on the run state, so a change made between two weeks falls inside the next one. `M11.C.21`'s readout starts at the end of week `t0 − 1`, so what `M6.I.4a` returns in week `t0` counts in the rise. Regenerated: `M11.C.21` passes, `target_rise` +0.271 ± 0.32, p 0.0139 (at revision 40 it failed, −0.0409 ± 0.44, p 0.889). Its parents still over-function toward the child after they collapse, which is the arm's design and not a rule (T-161, filed for the next batch that moves the hash). `pseudo-self-return-removed` turns it red (−0.101 ± 0.21, p 0.68); at revision 40 the mutant had no row, since the criterion failed unmutated.
- Reviews: one `learning-qa` pass and one correctness pass, run on the code while the records regenerated (the correctness pass on `sonnet`). Between them they found eight defects, all in the tools and tests and none in the engine, so the hash did not move again: `tools/c16_report.py` wrote its representation mutants' row without checking it, could write three sentences the mutant results contradict (another inversion reversing C.16; availability alone turning it red; an "also"), looked for the status row by text that also starts a row of §10's table, and did not check for a missing sweep row or a duplicated mutant; one T-146 test read source text; the T-147 gate missed `importlib` and `__import__`. Each was fixed with a test. A target's refusal is read when the act is selected (`M1.A.5f` says so), and delivery reads the same predicate on the rejection of its own week.
- No rule changed: T-147 (`self_channel_weight` moved from the policy to `src/bowen/engine/observe.py`, so the engine imports nothing from the policy; a gate test reads every engine module's imports), T-149 (`config/bowen/event_sizes.md`'s `FIND_WORK_LOAD` note), T-148 (`phase_c_completion_report.md` §11's sentences on `M11.C.16`, its two `M11.C.16` rows and this spec's `M11.5` row generated from the mutant table by `tools/c16_report.py`).
- **The one regeneration:** every record but the stage-end sweep regenerated once on `6ce8be104767`, on Mac Mini1 at 8 workers, 20:59–00:55 (3 h 57 min). The revision 41 changes page (`docs/version_2_revision_41_changes.md`) lists what moved against revision 40's records: in Phase D part I, `M11.C.21`, `M11.C.34` and `M11.C.7[joint over one spouse]` FAIL → PASS and `M11.C.7[one spouse over sided]` PASS → FAIL; in the Phase C sweep record, `M11.C.44` at `learning_rate` 0.1 PASS → FAIL; in the Phase C mutation record, `steepness-inverted` no longer turns `M11.C.16` red and now turns `M11.C.38[-10 vs -15]` red; in the Phase D mutation record, `stress-response-removed` on `M11.C.18` red → reversed, with two rows new (`pseudo-self-return-removed` on `M11.C.21`, `landed-contact-changes-nothing` on `M11.C.7[joint over one spouse]`, both red) and one gone (`coach-position-blind` on `M11.C.7[one spouse over sided]`, which no longer passes). No verdict in Phase C's ensemble or Phase D part II changed. `M11.C.34` passes with no mutant that turns it red (T-162).

### Revision 40 — the stage 3 milestone review's wording fixes, 2026-10-28 ⟦rev40 · owner 2026-10-28, stage 3 milestone review · `docs/cycles/2026-10-27_milestone-review_v2-stage-3.md`, `docs/todo/2026-10-28_stage_3_milestone_review.md`⟧

**Decided by the owner 2026-10-28**, in the review's triage, through `AskUserQuestion` (Q1–Q5 one at a time, each as recommended; Q6 as recommended under the owner's instruction of the same day): wording only. Nothing a run computes changed; no file under `src/bowen/` or `config/bowen/` was edited, so `engine_hash()` did not move (`2a3b84e2d89a`) and no record was rerun. The two rule changes the owner chose (T-131 option (b), T-133 option (b)) move the hash and are not in this revision; they wait for the triage batch.

- **Paraphrased** (the owner's Q4, MR-2: not an exception to the ruling of 2026-10-24 that a transcript phrase of two words or more is quotation): `M5.F.4` and `M5.F.2a`, which followed the KB12 transcript; and, from a sweep of the spec against the quoted spans of the KB extractions and `_LECTURES_1979.md` (runs of three words or more, theory vocabulary and common phrases kept), `M1.A.0`'s KB02 sentence, `M1.A.13a`'s tier inputs and relief tier, `M1.A.18b`'s KB07 sentence, `M1.B.10a`, `M1.C.3b`'s two levers (KB04), `M1.D.4a`, `M1.E.2a`'s research families (KB04), `M1.F.4a`'s plain words for death (Tape 6), `M5.B.3a`, `M5.C.1a`'s two families and its KB08 outcomes, and `M11.F.2`'s required form and its KB13 statement. No meaning changed.
- **Stated in full** (the owner's Q3, T-132): `M5.F.4` gives `FE04.13`'s two kinds of so-called I-position; the demand share models the first, and the second is recorded as not modelled. `M11.C.29`'s row says its distance-in-disguise arm is plain scripted `DISTANCE`.
- **Restated** (MR-22, as the review recommended, under the owner's instruction of 2026-10-28 to proceed on the recommendations; pending the owner's review): `M13`'s Phase C exit no longer requires `M11.C.49` to pass and be mutation-proved; it is run and its verdict reported, a finding, not an exit condition, as `M11.C.48`'s is in Phase D. `M11.C.49` is mixed and fails at its central setting (T-137). This changes what the exit requires, not what a run computes. ⟦approved by the owner 2026-11-01, the pre-tag review's Q1; revision 45⟧
- **Corrected:** the register's `bound_anxiety` row names no writer (`M1.C.1`, D22; MR-6); `M16.B.2` speaks of the retired grid engine in the past tense and drops the stray copies (MR-8); the closing line names the explainer's version 2.0 (MR-8); the pointer to this log no longer restates a range (MR-7).

### Revision 39 — version 2 stage 3, applied in full, in parts, 2026-10-25–26 ⟦rev39 · owner 2026-10-24 (D18–D31) and 2026-10-25 (Q1–Q14, the draft approved as a whole) · `docs/implementation_plan_version_2_stage_3.md`, `docs/spec_revision_39_draft.md`⟧

**Approved by the owner 2026-10-25** as `docs/spec_revision_39_draft.md`, through `AskUserQuestion`. Each group's text
lands in the spec in the commit that builds its code (the owner's Q6). This section lists what has landed.

- **Step 6 (2026-10-25), the batch's first commit and the first to move the engine hash** (`66dcbb1e8ba5` → the hash
  in `CHANGELOG.md`'s entry of that day). What a run computes did not change: the golden fingerprints are unchanged.
  - **T-130:** `M1.F.6a` says the thirteen event sizes were checked against Holmes and Rahe's Table 3 (p. 216) and
    agree; `config/bowen/event_sizes.md` quotes the paper's item wording (draft §6).
  - **T-014 (draft §21):** `M8`'s preamble says the rule is written for three places, the avoidance gate for `M5.C`
    not built and a version 3 candidate (D27), and `avoidance_available` is removed from
    `src/bowen/engine/live_positions.py` with its unit test; `M8.1` says the fused-occupant branch is not reached in a
    run and is *partial* (D28), and the code block and the mechanism table lose `avoidance_available` and fusion;
    `M8.5` and `M13.1` follow (D27, D28); `M11.C.7` and its `M11.5` row declare the coach's going along with a `SPLIT`
    a premise of the sided arm (D29); `M7.D.1a` says every onset takes its sizes on whichever channel, the channels
    being substitutable (`L08.3`; D30).
  - **Not a rule change, the same commit:** T-129 (docstrings in `moves.py`, `rejection.py`, `objects.py` and
    `invariants.py` restated to the code; ruff's `F` rules clean over `src/`, `tools/` and `tests/`) and T-127 (two
    status lines in `config/bowen/`).
- **Step 7 (2026-10-26), group C, the batch's second commit** (the engine hash moved again, to the hash in
  `CHANGELOG.md`'s entry of that day; what a run computes changed, so the golden fingerprints were taken again).
  - **P2, displaced coping (draft §4):** new `M1.A.5f`. A loaded sender's act of a *displacing* kind moves the coping
    amount from its living family receivers' functional level and stress swing to the sender's, split evenly, each
    share bounded by the receiver's room above the stress floor and the sender's room below 100; a receiver who holds
    a position toward the sender gives nothing. The kinds are a second table in `config/bowen/stress_response.md`
    (`OVERFUNCTION` alone). The draft's parenthesis gave the floor where it meant the room above it; the spec says
    `functional_level − max(0, basic_level − stress_floor_below_basic)` (the step 5 reading).
  - **F1, the floor-held ledger (draft §5):** `M1.A.5e`'s exception for displaced coping and its second paragraph;
    `M1.A.4k`'s sentence (the estimator leaves `floor_held` out); `M7.E.1f`'s sentence; the register's
    `floor_held` row and the `functional_level`, `pseudo_self` and `stress_swing` rows.
  - **`M6.I.4a` (draft §7, D19):** borrowed pseudo-self returns to its lenders in proportion to the capacity the taker
    lost to a cause other than the exchange, conserved. The row adds what the draft left implicit: the taker is not
    taken below 0, and what a cap stops stays with the taker.
  - **`M11.C.6` and `M11.C.21`:** their mutation columns and `M11.5` rows name the new mutants
    (`displaced-coping-removed`, `floor-held-credited`, `pseudo-self-return-removed`).
- **Step 8 (2026-10-26), group F, the batch's third commit** (the engine hash moved again, to the hash in
  `CHANGELOG.md`'s entry of that day; what a run computes changed, so the golden fingerprints were taken again).
  - **A, the I-position as a mixture (draft §13.1, D20):** `M5.F.4` rewritten. A genuine `I-POSITION`'s `DEFINE`
    event is a self-statement, share `w` (the mover's own self-channel weight, `M4.D.1a`), and a demand, share
    `1 − w`: the demand adds `(1 − w) × assertion_gain` to the impingement delivered, the debit of the target's felt
    contact is scaled by `w`, and the mover's outward axis rises by `(1 − w) × assertion_evidence_gain`. The
    assertion form is the mixture at `w = 0`, an angry mover's form (`M5.D.4a`). The perspective threshold is
    retired (the owner's Q8): `assertion_perspective_threshold` leaves `config/bowen/constants.md`. The event
    carries its `demand_share`; `M11.C.32` counts the assertion form as share 1.
  - **`M5.F.2c`'s sentence (draft §13.2):** the demand share scales continuously, as the flip does.
  - **`M11.C.29`'s arm (draft §13.3, D21):** F at `mover_level` in both arms, F's spell suspended over the act's
    window, M's kept, and the mover's completions reported; a row with no completion fails.
  - **`M11.C.49` new (draft §13.4, §13.9):** the lower the mover's level, the more an I-position raises the family's
    anxiety; four runs per seed, the act said at `DEFINE`, unprepared (the owner's Q9), the mover's perspective 1.0
    (Q13); its `M11.5` row (Mixed). The Phase C exit condition names it.
  - **§0.3's counts** restated (1067 MUSTs, 93 named tests).
- **Step 9 (2026-10-26), group A, the batch's fourth commit** (the engine hash moved again, to the hash in
  `CHANGELOG.md`'s entry of that day; what a run computes changed, so the golden fingerprints were taken again).
  - **P1, reciprocal contact (draft §13.5, D22):** `M4.C.1d` new. When a move whose contact component is positive
    lowers its target's two-sided deviation on the tie, `reciprocal_contact_share` (0.5, `[I]`, the owner's Q10) of
    the Δ contact the target took in is added to the sender's felt contact on the same tie, through the sender's own
    `M4.C.2` gain, and the sender appraises it by their own deviation. It names no kind; it is felt contact, not
    `M1.B.8`'s investment. **One clause differs from the draft:** the draft said a sender past their optimum feels
    the returned contact "a cost". Under `M4.C.1`'s deviation the "too much" side is impingement, and the returned
    contact carries none, and the band around the optimum is not felt, so a sender within the band or past their
    optimum feels nothing from it; the applied text says so (found by the step's unit test, 2026-10-26; pending the
    owner's review). `model_explainer.md` §19.2's bullet carries the same sentence.
  - **P3 (draft §13.6, D22):** `M4.D.3a`'s sentence: `TRIANGLE` sits in the oldest layer, with `DISTANCE` and
    `CUTOFF`; `config/bowen/event_kinds.md`'s row moves from layer 2 to 0 and its preamble says why.
  - **`M10.C.1a`'s item (draft §13.7)**, **`M11.C.42`'s mutation column (§13.8)** (`reciprocal-contact-removed`),
    **`M11.C.42`'s and `M11.C.45`'s `M11.5` notes** (§13.9; each without the draft's opening "Revision 39:", which the
    history-in-body rule does not allow in a requirement; the rule is the draft's) and **`M1.C.1`'s sentence (§13.10)**: `bound_anxiety`
    is not written, and `M1.C.1` is *partial* in the coverage record (an override in
    `tools/spec_coverage_overrides.json`).
  - **The state and mechanism tables** name `M4.C.1d` among the writers of `acute_anxiety` and `felt_contact` and in
    the base-appraisal row.
  - **§0.3's counts** restated (1071 MUSTs, 93 named tests).
- **Step 10 (2026-10-26), the batch's last commit; the engine hash did not move** (`2a3b84e2d89a`: the sweep tool and
  `config/sweep/` are outside it).
  - **T-128 (draft §20.1, D24–D26, Q14):** `M17.E.1`'s sentence names the ratio `tie_wear_to_transfer_ratio`
    (`tie_wear_rate` ÷ (`slow_tick_fast_ticks` × `calm_transfer_rate`)), which the sweep draws in place of
    `tie_wear_rate` for a criterion whose run is longer than one slow tick, and splits each such criterion's samples
    at the ratio's central value. `M10.C.1a` is unchanged (draft §20.2). `config/sweep/sweep.md` gains the ratio's
    row under a new `## Named ratios` table and a preamble paragraph (draft §20.3), which says a run length is
    measured (seed 0 of each arm at the central constants, the longest arm's fast ticks) where the draft's
    parenthesis named the criteria left out; the measured list is in the stage-end sweep record.
  - **MR-23 (T-012):** the Phase C ensemble record is rendered from a cache (`docs/records_cache/phase_c_ensemble.json`),
    as the Phase D records are; nothing in the spec changed.
  - **The one regeneration (D31):** every record regenerated once on the final hash; the open batch is closed. The
    revision 39 changes page (`docs/version_2_revision_39_changes.md`) lists what moved against revision 38's records: 6 of the status page's 63 rows differ from revision 38's: `M11.C.2[twelve-person family]`, `M11.C.7[one spouse over sided]`, `M11.C.10[family of origin]` and `M11.C.17` FAIL → PASS, `M11.C.44` PASS → FAIL, and `M11.C.49` new and failing; five Phase C mutation verdicts and one Phase D mutation verdict changed (T-143).

### Revision 38 — the stage 2 milestone review's wording fixes, 2026-10-24 ⟦rev38 · owner 2026-10-24, stage 2 milestone review · `docs/cycles/2026-10-24_milestone-review_v2-stage-2.md`, `docs/todo/2026-10-24_stage_2_milestone_review.md`⟧

**Decided by the owner 2026-10-24**, in the review's triage, through `AskUserQuestion`: wording only. Nothing a run computes changed; no file under `src/bowen/` or `config/bowen/` was edited, so `engine_hash()` did not move and no record was rerun.

- **Restated to the code** (the owner's Q1: in both cases the code stands): `M1.D.2b`'s decay runs every week the tie is cut off, a contact week included, where the requirement said only weeks with no contact (MR-7); `M1.D.2c`'s reference level `R` is set when a tie enters `DISTANT` or `OPEN_CONFLICT` — a run hardening it, a cut tie reopening into it, or a declared tie at the start — so it can fall on a reopening, where the requirement named only the run (MR-8). The `reference_level` register row says the same.
- **Added:** `M11.C.48` to `M11.4`'s exceptions table, as a within-run matched comparison (the owner's Q6).
- **Placed:** `M17.A.1`'s refusal of a criterion that fixes fewer seeds than the sweep's rerun count comes when a sample needs the rerun, before it runs; such a criterion is swept while no sample needs one (the owner, 2026-10-24, MR-12). `tools/version_2_sweep.py` ran the rerun and refused after it; it now refuses first. Refusing before any run, as the requirement could be read, would have dropped `M11.C.48` and `M11.C.48[phase_d]`, which fix 100 seeds and needed no rerun, from the sweep. No sweep result changed.
- **Corrected:** the "Move physics" register row names `CONFLICT` and `M1.D.2c`, which revision 36 made bind stock, and lists `Relationship.reference_level` among its writes (MR-11; the correctness pass of 2026-10-24); `M1.F.6a` says its table was read from the scale as Wikipedia reproduces it, not yet checked against the paper (MR-14, T-130); `M10.A.1` lists the rate at which `systems_perspective` changes, not the ceiling `M1.A.18b` withdrew on 2026-08-28; `M10.A.2` loses a trailing clause that repeated its sentence; `M10.C.2`'s list regains its lead-in (MR-27); the `M11.C.48` row names its two real tests (MR-9); the pointer to this log says 4 to 38 (MR-16).
- **This log:** the tags of revisions 36 and 37 say approved by the owner 2026-10-24 (T-125), as the spec's do (MR-16).

### Revision 37 — stage 2's detection-limit rule and sample rule, 2026-10-23 ⟦rev37 · decided as recommended under the owner's instruction of 2026-10-22, approved by the owner 2026-10-24 (T-125) · `docs/implementation_plan_version_2.md` §2.2 D8, D10, D11⟧

**Decided 2026-10-23** as recommended, under the owner's instruction of 2026-10-22, on the branch `stage-2-plan-pilot`: wording in `M17` only. Nothing a run computes changed; `engine_hash()` is unchanged (`66dcbb1e8ba5`) and no record was rerun. The rules are built by `tools/version_2_sweep.py` and read from `config/sweep/sweep.md`; the gating ensemble records adopt the detection-limit rule at their next regeneration (T-018), which stage 2 does not make.

- **Restated:** `M17.A.1` (the detection limit in a sweep: a sample whose first run leaves a gating directional effect within a declared multiple of its half-width of zero is run again at a declared fixed seed count, the verdict is the second run's, UNDETERMINED if unconverged, both counts recorded; a first run at or above that count is not rerun; an equivalence limb is not read; a criterion whose own fixed seed count is below the declared count is refused; multiple and count `[I]`); `M17.E.1`'s first sentence now says *directional* `M11.C` criterion; `M17.E.1` (the sample rule: a joint draw over declared ranges, seeded by a declared seed and the criterion's key so a longer draw extends a shorter one; each sample an edit of `constants.md` in a copy; the result *n of S* with undetermined and errored samples counted apart, the errored left out of the denominator; a fraction is never written as a pass or a fail; premises and checks are not swept).
- **Constants:** none in `config/bowen/`. The sweep's own rules and ranges are in `config/sweep/sweep.md` (`sweep_samples`, `sweep_seed`, `detection_limit_multiple`, `detection_limit_seeds`, and seventeen range rows for `M11.C.16` and `M11.C.42`), each `[I]`.

### Revision 36 — version 2's group G and the Holmes–Rahe event sizes, 2026-10-22 ⟦rev36 · decided as recommended under the owner's instruction of 2026-10-22, approved by the owner 2026-10-24 (T-125) · `docs/proposal_cutoff_anxiety_bridging_and_repair.md`, `docs/proposal_release_by_tie_g2.md`, `docs/proposal_event_sizes_from_the_holmes_rahe_scale.md`⟧

**Decided** by the owner on 2026-10-18 and 2026-10-19 (G1's Q1–Q11 and the event sizes' Q1–Q8, recorded in the two proposals) and, for G2 and every choice the build had to make, as recommended under the owner's instruction of 2026-10-22 ("you can run all night - proceed based on your recommendations - do not wait for my input"), each pending the owner's review and listed in the revision 36 report. Built 2026-10-22 on the branch `claude/recursing-bohr-2393a1` in one batch: the engine hash moved once and every record was regenerated once.

- **New:** `M1.D.2b` (a cut-off tie's held anxiety weighs on both members through `cutoff_threat`, is capped at `cutoff_stock_cap` on entering the cut, decays to `cutoff_floor_share` of its peak over `cutoff_decay_weeks`, is renewed to the peak by a negative contact and loses `positive_bridge_dissipation` of itself on a positive one, which alone returns the tie to its state before the cut; contact classed by `config/bowen/contact_classes.md`); `M1.D.2c` (a `DISTANT` or `OPEN_CONFLICT` tie is repaired by thirds of its reference level, recorded as the stock when the state is entered, a reopening included; `CONFLICT` binds at `conflict_binding_rate`); `M1.F.6a` (every stressor the engine raises is sized from the Holmes–Rahe ratios, `config/bowen/event_sizes.md`, at `lcu_scale` 6.9 units per LCU and the tie's reach); `M7.C.1l` (the loads `PARTNERING`, `BIRTH`, launch, the coach's retirement and `FIND_WORK` carry, 12 weeks); `M7.D.1a` (a symptom's own load, `OWN_ILLNESS` to the bearer and `FAMILY_ILLNESS` to the living family members on interactive ties, arriving the week after the onset through `RunState.arising`, on the `ENDOGENOUS` channel); `M11.C.48` (composite: the run of negative contacts standing at a tie's first cutoff against the mean run standing in that week on the seed's uncut ties, two variants, 100 seeds, mutant `cutoff-blind-to-learned-value`).
- **Restated:** `M1.B.3` (the five tie states by name, how each is entered and left); `M1.B.3c` (rejection held ⇒ `CUT_OFF`; rejection fading does not end a cutoff); `M1.D.2a` (the held anxiety also weighs and is shed by contact, by the decided rules only); `M4.C.1c` (the nodal spike reads the `CUT_OFF` state); `M4.G.1` (a run of three `CONFLICT`s hardens to `OPEN_CONFLICT`; the reference level); `M5.B.3` (`REDUCE_CUTOFF` moves none of the tie's held anxiety, D7; the third party's cost is the lost outlet, not shown at this revision: `test_m5b3_third_party_cost_is_the_lost_outlet` is a strict expected failure); `M6.3g` (grief sized by `M1.F.6a`, `grief_weight` 1.0 in place of `grief_scale` 20); `M6.4` (the tie's new sources and sinks by name; `conflict_binding`; the symptom hold's split); `M7.D.2a` (the release and the spill split by bond energy among the bearer's interactive ties to living members, G2); `M11.G.2` (onset loads left out of the stress term); `M14.A` (`cutoff_peak`, `reference_level`; the `distance_bound_anxiety`, `rejection` and `uncut_state` rows); the mechanism register (cutoff threat, bridging and repair, cutoff decay, onset loads); the phase D exit row (`M11.C.48` run and reported); §0.3's counts.
- **Removed:** `REDUCE_CUTOFF`'s transfer of the tie's stock to the third members of the triads holding it (`M5.B.3`, `M6.4`, from revision 12), and the restoration of `uncut_state` when rejection fades to nothing (`M1.B.3c`, Phase D B4): the tie now waits for a positive contact.
- **Constants** (`config/bowen/constants.md`, each `[I]`, with a `constants_changes.md` row): `conflict_binding_rate` 0.15, `cutoff_stock_cap` 1583, `cutoff_threat_weight` 0.00312, `cutoff_decay_weeks` 260, `cutoff_floor_share` 0.1, `positive_bridge_dissipation` 0.8, `tie_repair_steps` 3, `lcu_scale` 6.9, `grief_weight` 1.0; `grief_scale` retired.
- **From the build's two reviews (2026-10-22, before the hash moved):** `LAUNCH_LOAD` reaches the parents the child leaves (the first build compared against the child's new household); a tie reopening `DISTANT` or `OPEN_CONFLICT` records its stock as the reference level; `FAMILY_ILLNESS` reaches family members only; `M11.C.48`'s baseline became the run standing on the uncut ties in the cutoff's week (the span's longest run is a maximum against one point, biased against the criterion; it is reported beside the arms); a family file declaring a cut-off stock above the cap is refused; `M1.F.6a`'s anchor is the job loss (47 LCU = 324 units), not a spouse's death.
- **From the regeneration's re-sweep (2026-10-23, after the hash moved):** `M11.C.48`'s readout gave a first cutoff with no matched uncut tie a baseline of 0 and kept its run in the treatment arm; measured on the regenerated runs, 139 of 700 first cutoffs on the Phase B family (100 seeds) and 284 of 749 on the twelve-person family (20 seeds); with those left out of both arms the difference is −0.28 ± 0.15 and −0.21 ± 0.18 (2 se) against +0.43 ± 0.16 and +0.44 ± 0.10 as built. The pass recorded that day is not evidence, A11 of the G1 proposal is not met, and the row now says what such a first cutoff contributes is undecided (T-123). The fix is a readout change that moves the engine hash, left for the next move.
- **Not shown:** A6 of the G1 proposal, the third party's cost through the lost outlet (`M5.B.3`). The two-arm test found no rise in the children's anxiety after a scripted bridging over 8 seeds; no cost was written, and the test stands as a strict expected failure for the owner.

### Revision 35 — the revision history moved out of the spec, 2026-10-22 ⟦rev35 · owner decision 2026-10-22, plan_model_ergonomics.md §8 Q2⟧

**Decided 2026-10-22** by the owner: the front matter's status text and the revision sections `### Revision 34` to `### Revision 5` leave the spec for this file, and the spec takes revision 35 for it, wording only. No rule changed; `engine_hash()` is unchanged and no record was rerun. The front matter's `status:` line now reads `APPROVED` with a pointer here; its text as it stood is the last section of this file.

**Extended the same day, on the owner's instruction** (`docs/TODO_archive.md`, "narrative the history phrases miss"): eight phrases were added to `tools/spec_index_rules.json` (`earlier form`, `The text it replaces`, `is replaced`, `The form approved at`, `It replaces`, `As first built`, `revision N removed`, `rev-N form`), and the 44 sentences they match — with the `*Revision N*` prefixes outside requirement bodies, which the tool does not scan, `M11.C.14`'s withdrawn two-sided bound and `M4.C.3a`'s pre-revision-24 floor — were disposed as rows 219–262 of the record, under the sections below. Wording only; one bolded MUST NOT left the spec for the log with `M11.C.14`'s withdrawn bound (§0.3's count 1043 → 1042).

### Revision 34 — the ASR quotations paraphrased, and the stage 1 review's wording fixes, 2026-10-22 ⟦rev34 · owner decisions 2026-10-21 and 2026-10-22⟧

**Approved 2026-10-22** by the owner: the §4 texts of `docs/proposal_asr_quotations_sp_1.md`, as written, and its eight questions, each as recommended; the stage 1 milestone review's wording fixes were decided at its triage on 2026-10-21 (D2–D6, `CHANGELOG.md`). Nothing a run computes changed, so no record was rerun. Revisions 13 to 33 are recorded in the front matter's status line and in `CHANGELOG.md`, not here.

| Item | Spec change |
|---|---|
| SP-1 | The 1979 tapes and the Kerr–Bowen interviews are ASR transcripts, cited and not quoted. The spec's quotations of them, in the proposal's 47 spec entries (SP1-S01 to SP1-S47), are replaced by the approved paraphrases, each with its citation. The KB01 interview is credited to Bowen by name; the Hijack-set interviews (KB02–KB15), including KB03 and KB04, are cited as the interview (Q5). Written-source quotations stay |
| Q3 | `M11.F.3` restated from *Family Evaluation*'s Epilogue (FE11.2, Bowen's own writing) in place of the KB13 interview; it now records three statements, the third being that Bowen declined the debate (alternative B). A requirement change, approved |
| Q8 | `M4.D`'s *Family Evaluation* quotation is kept and traced to a new finding, `family_evaluation/fe03.md` · FE03.21; the revision 9 entry below cites it |
| MR-10 | `M11.4` drops its count ("Three criteria"); the table is the list (`M11.4b`) |
| MR-12 (D4) | `M8`'s preamble, `M8.5` and `M13.1`: three mechanisms call the predicate; `M5.C`'s `avoidance_available` is defined and tested but not called. `M13.1` stays met |
| MR-13 (D6) | `M2.A.0i` records Dr Halim's declaration (revision 28); Teodor's row drops "awaiting owner review" |
| MR-15 | The front matter's closing clause, "no code until the implementation plan is also approved", is deleted: it was written before the first phase was planned, and Phases B, C and D and version 2's stage 1 have been built since |
| D3 | `M11.1`'s scope is the `M11.C` criteria |

**Inline narratives moved from the bodies at revision 35:**

- `M4.D.1a`: *Revision 34: the KB10 passage is paraphrased and the* Family Evaluation *quotation cites its finding (SP-1).*
- `M11.1`: *Revision 34:* the scope is the `M11.C` criteria.
- `M11.4`: *Revision 34:* the count this sentence gave ("Three criteria") is dropped; the table is the list, as `M11.4b` already said (MR-10)
- `M11.F.3`: *Revision 34:* restated from the written Epilogue (FE11.2) in place of the KB13 interview, which is ASR text; the third statement, declining the debate, is new (SP-1 Q3, alternative B)
- `M13.1`: *Revision 34:* three call it; `M5.C`'s site is not built (`M8`'s preamble).

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M8 (preamble)`: *Revision 34:* three mechanisms call it — the witness test (`M8.6`, `visibility.py`), the coach's position (`M11.C.7`, `external.py`) and triangle activity (`M1.C.3`, `recompute.py`).

### Revision 33 — inline narratives moved from the bodies at revision 35

- `M8.5`: *Revision 33:* whether a triangle is active is decided by presence, not by this predicate's reading of a side: `recompute_triangles` counts each present occupant, and a coach who has taken a side is present, so a triangle that holds a sided coach and a recent `TRIANGLE` act is active while `coach_live` is false for it.
- `M13.2`: *Revision 33:* the frozen grid engine (`src/engine.py`, its entry point `src/main.py` and `monte_carlo.py`) and its 37 tests were retired at version 2 stage 1.

### Revision 32 — inline narratives moved from the bodies at revision 35

- `M4.C.1c`: *Revision 32, the nodal-event spike built* (the owner, 2026-10-17: "cut ties, as TRIGGER"): when a nodal event reaches a person (`M1.A.4k`'s reading of reach), each of their cut-off ties (rejection held either way, `M1.B.3c`) between two living people takes a spike of `nodal_spike_intensity` (1.0, `[I]`, the Phase B script's `TRIGGER` size) on its standing term for the event's week, the next tick, felt by both members as a `TRIGGER`'s is (`event_effects.nodal_spike`).
- `M4.C.1c`: Found missing while diagnosing `M11.C.4`: before it, a nodal event reached a cut tie's term only through `M4.C.1b`'s optimum shift
- `M8.3`: *Revision 32, built:* an external agent has taken a member's side for `triangle_activity_window` weeks after that member's `SPLIT` toward it (`external.coach_side`).
- `M8.5`: *Revision 32:* the coach's position is now decided by it: a contact lands only while the coach holds a live position, by `positions_live`, in every triangle it shares with the recipient (`external.coach_live`, read by `landing_probability`).
- `M11.C.4`: against a matched no-cutoff arm *Revision 32:* the baseline holds the tie open for the whole run, so it is the matched no-cutoff arm.
- `M11.C.6`: *Revision 32, the arm restated* (post hoc, after the trace of 2026-10-17 found the first arm picked children by birth order and run year, comparing raw act counts over spans of different length; Claude's recommendation, pending owner review): one child, in two arms of the same seed, until 20; the treatment with the parents' projection-type acts toward the child as the policy chooses, the baseline with them withheld.
- `M11.C.7`: *Revision 32, built* (plan §4.12): three ordered pairs, joint over one spouse, one spouse over sided, joint over sided, on the Phase C family under `M11.C.17`'s nodal load for 520 weeks.
- `M11.C.9`: *Revision 32, not built, out of version 1* (the owner, 2026-10-17: "Out, version 2"): no rule reads sibling position, so building this is a new mechanism, not a gate (`docs/version_1_dispositions.md`).
- `M11.C.22`: *Revision 32, mixed:* the severe limb stays premise; the mild limb is composite, the net of `M7.D.2a`'s lock-in (+7.3) and other mechanisms (about −6.8).
- `M11.C.29`: *Revision 32, mixed:* the budget limb (`M6.I.1`) is proved by `tests/bowen/test_sinks.py::test_m6i1_only_a_completed_exchange_reduces_the_budget` and reported in the ensemble; the third person's time course is written by no rule, so composite.
- `M11.C.32`: *Revision 32, post hoc:* the mover's level is declared 60 in both arms (`mover_level`), so the calm arm can reach the peak; at the fixture's 40, since revision 16, it reached it in 0 of 200 seeds and both arms read 0 (ad hoc, plan §4.12).
- `M11.C.46`: *Revision 32, built* with the unhelpful third closer to the partner (bond energies 30 with the seeker and 70 with the partner, swapped in the helpful arm).
- `M11.C.46`: *Revision 32, with the nodal-event spike:* the mutation clause is **not met, at the edge**.
- `M11.5`: *Revision 32:* its readout, the others' automatic acts toward the bearer after an onset less a no-onset run, is the learned part, so composite
- `M11.5`: *Revision 32:* the reactive-share limb is premise in the two level cells only; in the two heavier-stress cells it is composite, since the mixing weight reads functional level, not anxiety, and stress reaches it only through the stress response's bounded fall in functioning (`M1.A.5e`)

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M11.E (M11.C.9 row)`: *Revision 32:* superseded in part, since the criterion was restated to a mid-scale peak that needs no effect size; it is not built, and is proposed out of version 1 because no rule reads sibling position

### Revision 31 — inline narratives moved from the bodies at revision 35

- `M6.I.4`: *Revision 31:* what an over-functioner takes in one exchange **MUST** be scaled by their own room above the stress floor, `s = clip((f − m) / (b − m), 0, 1)` with the floor `m = max(0, b − stress_floor_below_basic)` (`f` their functional level, `b` their basic level), clamped at 0 as the giver's floor and stress's are: full at or above basic, a third at 10 below for a basic level of 15 or more, none at the floor.
- `M7.E.1c`: The other four situations are not applied at `t0`, because no history before `t0` is declared to evaluate them against (accepted by the owner, plan §4.8; recorded here at revision 31)
- `M7.E.1f`: *Decided at revision 31* (the owner, 2026-10-16, after the review): the band is no longer a flat ±2%.
- `M7.E.1f`: *Built at revision 31 part B:* from 5 to 20 the acts either living parent sends the child are counted, each one, by whether it is projection-type (`OVERFUNCTION`, `PURSUE`, `TRIANGLE`, the `projection` set of `config/bowen/pattern_acts.md`) or supportive (a self-directed move, `config/bowen/event_kinds.md`).
- `M11.4`: *Revision 31:* a **one-sided** bound in place of the null: each technique, against a no-technique arm, **MUST NOT** lower the child's load by more than the equivalence bound
- `M11.C.2`: the witness path, M1.F.5 (*revision 31:* on the twelve-person family the witness path removed survives; the pass is proved by removing `M1.B.8a` with `M4.D.1g`)
- `M11.C.6`: *Restated at revision 31* (the owner, 2026-10-16, review option A): its second half, that the decline be achievable within roughly ten generations ("**It could take eight to ten generations or as few as three or four**", KS11.1; `FE08.2`), is withdrawn.
- `M11.C.6`: Under `M7.E.1f`'s band as decided at revision 31, a child falls at most 10% below the parents, and only under projection, so ten generations can fall at most from 100 to about 35.
- `M11.C.14`: *Restated at revision 31* (the owner, 2026-10-16, review option B; Bowen: "any and all 'management approaches' were equally unsuccessful", `ch04.md`): under high marital distance, **no technique lowers the child's symptom load against a no-technique arm**.
- `M11.C.14`: *Built at revision 31 part B, with the owner's baseline (2026-10-16, option a):* a scripted act is the parent's whole week's act, so a technique also removes the parents' own acts that week, toward the child and toward each other (measured: against parents under their own policy, firmness −6.4 ± 3.6 and talking it out −17.3 ± 2.9, through less witnessed marital conflict, not through the gate).
- `M11.C.21`: *Revision 31* (the owner's decisions of 2026-10-16, plan §4.11): the collapse did not reach the exchange, so `M6.I.4` gained the capacity rule (a collapsed over-functioner takes in proportion to their room above the stress floor).
- `M11.C.23`: *Revision 31: reclassified as a composite, its failure accepted as a finding* (the owner, 2026-10-16; `M11.5`).
- `M11.C.40`: *Revision 31* (the owner, 2026-10-16, option a): clause 1 gates; clause 2 is reported only and proved by `tests/bowen/test_learner.py::test_m4d6d_self_directed_channel_is_never_reinforced`.

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M11.C.14`: Under high marital distance a firmness arm and a talking-it-out arm **MUST NOT** differ in the child's symptom load by more than the declared equivalence margin (`M11.4`) ⟦rev15 · owner decision 2026-10-11 · `docs/proposal_phase_d_definitions.md`⟧
- `M11.C.14`: The two-sided comparison above is withdrawn ⟦rev31 · owner decision 2026-10-16, review⟧
- `M11.C.14`: (*revision 31:* the gate removed **MUST** turn at least one technique variant red)

### Revision 30 — inline narratives moved from the bodies at revision 35

- `M4.D.6f`: A person's own cutoff is principled when declared (`M1.B.3d`) or, since revision 30, in proportion to the danger they feel from the person cut off (`M1.B.3e`).
- `M11.5`: | M11.C.47 | Premise | `M1.B.3e`'s felt danger, read from received intrusion | new at revision 30: the rule reads danger from intrusion, and level and stress produce intrusion by the existing mechanisms, so a pass confirms the code and is never reported as a finding

### Revision 29 — inline narratives moved from the bodies at revision 35

- `M1.B.3c`: *Revision 29:* the reconnection pull's "too little" side does not act on a person who holds a principled cutoff on the tie (`M1.B.3d`).
- `M4.C.1c`: *Revision 29:* a person holding a principled cutoff (`M1.B.3d`) **MUST NOT** feel this term on that tie.
- `M7.B.1a`: *Amended at revision 29.*
- `M7.E.1c`: *Revision 29:* a declared `weakness` is the reality defect (`M1.B.8a`), and it **MUST** act from `t0` for a child present then as well as from birth, through `M1.B.8a`'s weekly shortfall rather than as a situation here.
- `M11.C.2`: *Amended at revision 29 for the twelve-person family* (the owner, 2026-10-13: "Child load is by age"). Projection-type acts **MUST** be counted per year while the child is under `projection_until_age`, and symptom load read as the child's mean over ages `load_from_age` to `load_to_age`.
- `M11.5`: From revision 29 both paths read outcomes: `M4.D.6f` learns from what followed a witnessed cutoff, and `M1.B.3d` raises the cutter's anxiety.

### Revision 28 — inline narratives moved from the bodies at revision 35

- `M2.A.0a`: Before revision 28 every agent in M2.A was past it, so all twelve carried a supplied value; the *derived* path applies only to agents born during the run.
- `M2.A.0a`: *Revision 28:* with the starting ages of `M2.A.0j`, Leo (9), Nadia (4) and Pia (1) are below the fixation age at `t0`.
- `M2.B.2`: *Revision 28:* the owner confirmed it: "Coach is tied to Coachee."
- `M3.D.1`: *Revision 28:* step 2 also delivers the life events the last slow tick queued (deaths, births, partnering, grief, lost income); step 7 is taken only by people of acting age who are not inactive (`M7.C.1f`); step 8 ends with the search for work after a lost income (`M7.C.1k`); the life course itself runs on the slow tick, after the slow tick's invariants (`M7.C.1`).
- `M6.I.4`: *Revision 28:* a living person's balance on a tie to the dead settles back as `M6.3e` states, by the same conserved transfer against the dead person's ledger
- `M6.3`: *Revision 28: the disposition.*
- `M7.E.1`: *Revision 28:* for a child, `M7.E.1f` replaces the estimator from 5 to 20; the estimator governs from 20, as for any adult.
- `M11.C.6`: *Revision 28:* limit (a) could not be met under `M7.E.1f`'s ±2% band; the owner decided at revision 31 (above)
- `M11.G.4`: *Revision 28:* children are now born in the run, but component 4's projection line is still not read; it is reported as not built

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M2.A (table notes)`: **Revision 28 — the life course.**

### Revision 27 — inline narratives moved from the bodies at revision 35

- `M6.I.4`: *Revision 27:* borrowed pseudo-self settles back when the exchange stops — on a tie the pair has exchanged on (its functioning balance is not zero), whose over-functioning member carries borrowed pseudo-self and the other lent, and between whom no `OVERFUNCTION` or `UNDERFUNCTION` was sent for `exchange_window` weeks (8, `[I]`), `pseudo_self_relaxation_rate` (0.05, `[I]`) of the smaller of the two moves back from the one who borrowed to the one who lent, with the same of `functional_level`; total pseudo-self is conserved.
- `M11.C.17`: *Measured at revision 27 (ad hoc, 150 seeds):* the coached rise nearly vanished, +0.0009 ± 0.0008 (p 0.011; +0.021 ± 0.009 at revision 23); without revision 27's settling back +0.005 ± 0.002, with the symptom integrand read above the chronic floor +0.0018 ± 0.0010

### Revision 26 — inline narratives moved from the bodies at revision 35

- `M4.D.6e`: *Revision 26, built:* the cross-person term is the others' relief weighted by the actor's bond energy on its tie to each, so a child's tie to a parent outweighs a thin tie to a witness; a person with no tie to the actor carries no weight.
- `M11.C.2`: *Measured at revision 26 (ad hoc, 100 seeds):* **passes** — the child who received the most projection-type acts carries +1.73 ± 1.22 more symptom load than the one who received the fewest (p 0.003).
- `M11.C.2`: *Measured at revision 26 (ad hoc, 100 seeds):* **fails** — with projection-type acts counted in the first five years and symptom load read in the last five, the most-projected child carries no more (+0.29 ± 2.20, p 0.39). Read over the same weeks it had passed (+1.31, p 0.045), which cannot separate cause from attraction

### Revision 25 — inline narratives moved from the bodies at revision 35

- `M1.A.11c`: *Revision 25, built:* the family-focus term is written from behaviour.
- `M4.B.2a`: *Revision 25:* built as an engine-side gate on the effect of moves, not a policy read, so it reads the tie itself
- `M5.C.1`: *Revision 25, built:* while both spouses' felt contact on the family's marital tie is below `marital_distance_fraction` (0.25, `[I]`) of their optimum, a move addressed to one of the couple's children with an active symptom cannot lower their acute anxiety, and no calm transfer (`M4.C.10`) reaches them (a symptomatic spouse is not gated); engine-side, so it reads the tie's true state
- `M9.6`: *Revision 25, built:* each person holds `attribution`, a weight per family member summing to at most 1, empty at the start.
- `M9.7`: *Revision 25, built for the witness:* a witness's appraisal of a load passed between two people it is not party to is scaled by `1 + belief_appraisal_gain × believed tension` of that tie (the most tense, for several targets; a relief is not scaled) (`M9.8`; `belief_appraisal_gain` 1.0, `[I]`).
- `M11.C.14`: *Measured at revision 25 (ad hoc, 100 seeds):* **fails** — talking it out leaves the child 8.0 ± 1.9 points less symptom load than firmness, outside the equivalence bound (5.6); with the gate removed the arms differ less (−6.7 ± 1.9)

### Revision 24 — inline narratives moved from the bodies at revision 35

- `M1.A.6`: *Revision 24:* the threshold reads `functional_level` floored at `functional_level_floor`, as steepness does (`M4.C.1a`), so a person at functional level 0 has a small threshold, not none (symptom severity and channel protection divide by it).
- `M1.A.11c`: *Revision 24, built:* the expressed channel is the one with the largest `constitution_strength × [c = prior] + (1 − constitution_strength) × channel_focus[c]`, ties to the prior; `constitution_strength` is the person's own value or the constant (0.5, `[I]`), and 1 overrides any focus.
- `M1.F.9`: *Revision 24:* a symptom channel's release ends the symptom, and what it held of the family's anxiety is its hold (`symptom_bound`, `M7.D.2a`), which returns to the partners on interactive ties; its load, an integral of weeks above the usual level and not an anxiety stock, is not credited to the budget (review 2026-10-12: crediting it put 77 points into the budget on one release while the hold was 27).
- `M4.C.3a`: *Revision 24:* the floor is the person's usual level (`M1.A.5e`, revision 22): the integrator accumulates the excess above the person's usual excess, where positive.
- `M7.D.1`: *Revision 24:* every channel is checked for onset each week, not only the one being fed: load left in a channel can cross when functional level falls, and each crossing is its own onset event.
- `M7.D.2`: *Revision 24, built:* the load goes to the expressed channel (`M1.A.11c`); every channel leaks.
- `M7.D.2a`: *Revision 24, built:* each person holds `symptom_bound`, the anxiety the family's focus on their active symptom holds (a stock in `M6.4`).
- `M7.D.2c`: *Revision 24, built:* what enters a channel each week is divided by `1 + channel_protection × Σ (load in the other channels) / threshold` (`channel_protection` 1.0, `[I]`).
- `M7.D.2d`: *Revision 24, built:* past the turn (`s < 0`), `min(1, |s|)` of the hold goes back to the partners each week, and the same share of the bearer's own excess above usual spills to them, split equally: the symptom no longer holds what it held, nor the bearer's own anxiety.
- `M7.D.4`: *Revision 24, built:* each week, if a living member has an active symptom, and another member on an interactive tie to the member carrying the most active symptom load has excess above usual greater than their `tolerance` (`M1.D.5`, declared per person; none listed, never), that member sends an endogenous `INSTITUTIONALIZE` of the bearer.
- `M11.C.22`: *Restated at revision 24:* removing a member relieves the family a little whether or not they carry a symptom (measured ad hoc, 2026-10-12: −0.83 ± 0.76 points of the others' mean excess over 26 weeks, with no symptom), so each limb is read against removing the same member with no symptom.

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M4.C.3a`: The integrator **MUST** accumulate `acute_anxiety − chronic_anxiety` where positive, so that **many resolved excursions and one unresolved excursion are distinguishable**.
- `M4.C.3a`: Measured before it (2026-10-12, ad hoc): above the chronic floor, the family's own traffic held everyone 15–35 points up, so in ten-year runs of the nuclear-four fixture every person crossed the threshold in the first weeks and stayed there, at 4 to 31 times it, and no symptom criterion could tell its arms apart.
- `M4.C.3a`: The integrand is still time above a floor, not peak, so resolved and unresolved excursions stay distinguishable; what changes is that a family's steady state is no longer a symptom in itself.

### Revision 23 — inline narratives moved from the bodies at revision 35

- `M1.A.4k`: *Revision 23:* the history **MUST** read pseudo-self with its sign — `functional_level` less pseudo-self, what was given way added back as well as what was borrowed left out.
- `M11.C.20`: *Restated at revision 23:* before it this was the same mutant as reading `functional_level` whole; it no longer is.

### Revision 22 — inline narratives moved from the bodies at revision 35

- `M1.A.5e`: *Revision 22, calm is relative to the person:* in the stress response and in `M1.E.7`, "loaded" and "calm" **MUST** be read against the person's own usual level — the plain mean of their excess anxiety over the weeks so far for the first `1 / usual_level_rate` weeks (`[I]`), then a running average over about a year — not a fixed band.
- `M1.E.7`: *Revision 22:* "under load" here, and the calm in which the adjustment settles, are read against the person's own usual level (`M1.A.5e`).

### Revision 21 — inline narratives moved from the bodies at revision 35

- `M1.B.5`: *Revision 21, the exchange takes two:* an `OVERFUNCTION` or `UNDERFUNCTION` delivered to a person **holding a position** toward its sender **MUST NOT** move functioning, pseudo-self or the balance: the person neither gives way to being taken over nor takes over for someone who under-functions toward them.
- `M11.C.20`: *Revision 21:* a person holding a position does not take over (`M1.B.5`), so part of the borrowed arm's scripted support can move nothing; the arm keeps the rule and reports that share (`support_blocked`, report only)

### Revision 20 — inline narratives moved from the bodies at revision 35

- `M1.A.4k`: *Revision 20:* the history **MUST** also leave out any positive `adjust_swing` — the gain taken when someone else's held stance worked (`M1.E.7`).
- `M1.E.7`: *Revision 20, it settles back:* the other's gain **MUST** be tracked apart (`adjust_swing`) and **MUST** settle back when that person is calm, by `response_relaxation_rate` a week, as the stress-moved swing does (`M1.A.5e`); while they are loaded it holds.
- `M11.C.18`: *Restated at revision 20:* it named `M1.A.4b`'s load weighting, and flattening that to an unweighted count leaves this passing (measured ad hoc, 2026-10-11); the stress response is what carries it.
- `M11.C.20`: *Restated at revision 20:* it named `M1.A.4b`'s load weighting, and flattening that to an unweighted count leaves this passing (measured ad hoc, 2026-10-11); the borrowed exclusion is what carries it

### Revision 19 — inline narratives moved from the bodies at revision 35

- `M1.A.5e`: *Revision 19:* stress **MUST NOT** push `functional_level` below `basic_level − stress_floor_below_basic` (15, `[I]`).
- `M1.E.7`: *Revision 19, amended:* the practice **MUST** be self-discovered — it counts only when the self-directed act worked.
- `M1.E.7`: *Revision 19, the system adjusts:* when a held stance works, the other **MUST** function up (`system_adjust_gain`, `[I]`).
- `M4.D.1a`: *Revision 19:* perspective **MUST** also steer within the channels: the weight of each act listed in config is scaled by `1 ± perspective_steer_gain × perspective` — away from `TRIANGLE` and `CONFLICT` ("don't triangle … not to blame", the owner), toward `DETRIANGLE` and `PREVENT_ALIGNMENT` ("know to detriangle").
- `M4.D.6`: *Revision 19, the soothing review:* now and then a person **MUST** be able to ask whether soothing helped — every `soothing_review_every` weeks, with a probability rising with `basic_level` and perspective — and, where their load weeks after soothing was no lower than when they soothed, the learned value of their avoiding and soothing acts **MUST** fall.
- `M11.C.17`: *Revision 19:* the readout is the mean rise of the people the coach is in contact with, over ten years (coaching lands slowly and reaches only them); the whole family's mean is reported
- `M11.C.20`: *Revision 19, the arms* (owner decision 2026-10-11): the basic arm's person has systems perspective, which makes the sequences differentiating; the borrowed arm's does not, and simply leans on the partner

### Revision 18 — inline narratives moved from the bodies at revision 35

- `M1.E.7`: *Revision 18, amended:* it **MUST** also rise, more slowly, by the person's own practice — each self-directed act or `WITHHOLD` made under load adds `self_practice_gain` of its distance from 1 (0.001, `[I]`, against a landed contact's 0.1).
- `M1.F.6`: *Revision 18:* an exogenous stressor **MUST** weigh on its targets for its declared duration — after its arrival, each later week adds a declared share (`stressor_persistence`, `[I]`) of the arrival's load — so a short stressor and a long one differ by the weeks they weigh (the owner: "partner mad for 2 turns vs. no job for 15 turns").
- `M4.D.1a`: *Revision 18, amended:* the mixing weight **MUST** read `systems_perspective` as well as `functional_level`: `w = f + perspective_channel_gain × perspective × (1 − f)`, with `f` as before, so a person with perspective chooses the self-directed channel more often at the same level, and one with none behaves exactly as before.

### Revision 17 — inline narratives moved from the bodies at revision 35

- `M1.A.4k`: *Revision 17, what a nodal event is:* any major event on a person — the owner: "Death, births, marriages, serious illnesses, big moves, big job changes, child moving out or back in, divorces … Any major event on a person (a node) is a nodal event."
- `M1.A.18c`: *Revision 17:* the coach-free arm may also rise, where its members' own self-directed behaviour under load shows it (`M11.C.17` rewritten)
- `M5.A.1a`: *Revision 17, cutoff read from behaviour* (the owner: "The designation of cutoff emerges from behaviour. An agent saying 'I'm not going to contact you again' is not cutoff, it's just words that need behaviour to back it up"): member A's cutoff of B **MUST** be read from what A does — B's approaches refused (by the engine's refusal, `M1.B.3c`, or answered with `CUTOFF` or `DISTANCE`) at least `pattern_min_acts` times in the window, with no act with contact from A to B — and a `CUTOFF` act alone **MUST NOT** read as cutoff.
- `M11.C.7`: *Revision 17, the direction* (owner decision P9, 2026-10-11): three arms with the coach's parameters and schedule fixed — **joint** (sessions with both spouses, siding with neither), **one spouse** (sessions with one, siding with neither) and **sided** (drawn onto one spouse's side).
- `M11.C.17`: *Rewritten at revision 17* (the owner: "A person CAN improve functioning and level of differentiation without a coach. A coach can help, but isn't required. The evidence is in the behaviour").
- `M11.5`: | M11.C.17 | Composite | … | rewritten at revision 17: no rule writes "coached rises more"; it follows from the coach raising `systems_perspective`, which opens the self-directed path the estimator reads |

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M11.C.17`: *It replaces* the earlier "differentiation is not self-generating … the coach-free arm MUST NOT show upward drift".

### Revision 16 — inline narratives moved from the bodies at revision 35

- `M1.B.3c`: *Revision 16, graded rejection:* a move **MUST** be refused only while the cutter's rejection is above a declared threshold, and below it is received as usual; rejection **MUST** fade by a declared amount each week, so a cutoff that is not renewed by refusals or further cutoffs wears off.

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M1.B.3c`: As first built, refusal at any rejection above zero, with only `REDUCE_CUTOFF` lowering it, left 80–88% of the Phase C family's tie-weeks cut off and nearly removed `REDUCE_CUTOFF` (`docs/implementation_plan_phase_d.md` B4, measured 2026-10-11)

### Revision 15 — inline narratives moved from the bodies at revision 35

- `M11.C.14`: *Revision 15, defined:* a **technique** is a parent's way of handling the symptomatic child, scripted as the same act toward the child each week: firmness `OVERFUNCTION`, permissiveness `UNDERFUNCTION`, punishment `CONFLICT`, talking it out `STAY-IN-CONTACT` (Bowen: when the parents are close "they could do no wrong"; when emotionally divorced "any and all 'management approaches' were equally unsuccessful", `ch04.md`).
- `M11.C.23`: *Revision 15, defined:* the **EE term** is the existing appraisal path for what reaches the patient — the impingement of `CONFLICT` received (hostility), blame-valenced acts toward the patient (critical comments), and the mother's investment in her tie to the patient weighting the impingement she delivers (over-involvement); nothing new is written.
- `M11.C.28`: *Revision 15, defined:* the **allocation-mobility term** is the decay rate of the activation memory that holds the family's focus where it last was — on a triangle (`M1.C.4`) and on the sink allocation's target (`M1.D.1`).
- `M11.5`: | M11.C.46 | Premise | `third_help` (`M1.C.1`) | new at revision 15; the rule writes the relief, so a pass confirms the code and is never reported as a finding |

### Revision 14 — inline narratives moved from the bodies at revision 35

- `M1.A.7a`: *Superseded in part at revision 14 by `M7.B.1`: after childhood it moves only with a rise in `basic_level`.*
- `M2.A.0b`: *Revision 14:* `t0` is the starting point, week 0, and is not a slow tick; the first slow tick falls at the end of week 51.
- `M4.C.1c`: *Revision 14, the reconnection pull:* while a tie is cut (`M1.B.3c`), its "too little" side **MUST** keep growing for both members, since contact is refused, and an accepted approach **MUST** relieve it.
- `M7.B.1`: *Revision 14:* after that it **MUST** change only when `basic_level` rises, falling with the rise; it **MUST NOT** drift otherwise, and **MUST NOT** rise when `basic_level` falls (the owner: "chronic anxiety stays fixed unless level of differentiation goes up, thus it's fixed for some time").
- `M7.E.4`: *Revision 14:* the decay **MUST** be driven by the two members' chronic anxiety (the owner: chronic anxiety "wears on ties, which is why the other emotional patterns act up from time to time, often triggered by other stressors"), and the bond-energy accrual is withdrawn, since `M1.B.4` holds bond energy at or near zero decay.
- `M11.C.13`: *Revision 14: moved out of Phase D; it needs a community to locate incidents in, which the model does not have, and returns when one is modelled*

### Revision 13 — inline narratives moved from the bodies at revision 35

- `M2.A.1`: *Revision 13: Dario replaces Bruno, who left the table; Phase C's `M11.C.4` ran on its own dyad fixture and is unaffected.*
- `M2.B.2`: **M2.B.2** *Amended at revision 13* (the defining line's title).
- `M5.A.1a`: *Revision 13:* the owner gave the readouts' definitions on 2026-10-10 (`docs/readouts_phase_c.md`).

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M2.A (table notes)`: **Revision 13 — the owner's reference family.**

### Revision 12 — the Phase C prerequisites, 2026-10-07 ⟦rev12 · owner decision 2026-10-07⟧

**Approved 2026-10-07** by the owner: every recommendation of `docs/implementation_plan_phase_c.md` §1 and §2, as written. This section records the spec changes from §1's P1–P10 and P12. P11 (closing Phase B with the owner's read of the rendered traces) is an action, not text. §2's build decisions D1–D10 live in the plan, not here; they choose forms the spec leaves open.

| Item | Spec change |
|---|---|
| P1 | `M6.I.6` restated: transfers balance, every change is logged against a named source, sink or transfer. New `M6.4`, the stock-and-flow table. `M6.I.1` amended: the budget is reduced only by a completed differentiating exchange. `M4.G.2a`'s hold-back ends with Phase C |
| P2 | New `M4.B.2a`, `M4.B.2` row by row. `M5.F.1` amended: `outside_ness` acts through the event. `M5.C`'s system-calm row annotated |
| P2a | `M9.8`'s belief store built in Phase C |
| P3 | `M11.C.17`, `M11.C.18` and `M11.C.20` moved to Phase D. `M7.D.1` built in Phase C, channels fixed at their constitutional prior until Phase D. `M11.C.4`'s nodal event scripted in Phase C |
| P4 | `M5.D.6`'s next day is the next fast tick. New `M5.D.9`: a multi-tick sequence and one outcome per tick. Sub-week explainer durations are not calibration targets |
| P5 | Explainer §17.3 and `_STATUS.md` corrected to §17.1's form: cancellation holds only for error that does not interact with the intervention |
| P6 | Six explainer passages brought into line (capacity floor, the transition at 50, the `systems_perspective` ceiling, symptom exclusivity, §11 test 9, "unbounded") |
| P7 | `M11.D.16`'s symmetric-family test holds in distribution, not byte for byte |
| P8 | `M1.F.2`: the sign comes from the event's components relative to the receiver's optimum; no hard-coded flip |
| P9 | `M5.C`'s `outside_ness` gate has one threshold per axis. `M5.D.5`'s mutual rise is solid self. `M5.B.3` reconciled with `M5.B.3a`, and `REDUCE_CUTOFF`'s cost lands on the third party (`L22.6`). `M11.C.27` listed at `M11.4`. `M11.C.38` sweeps `chronic_anxiety`'s initial condition and is built although a SHOULD |
| P10 | New `M5.B.6`, `PROVOKE`. Bowen's two falsifiers (`L09.2`, `L16.2`), `L15.1`'s delayed channel, `L03.4`'s two-rung ladder and `L03.5`'s illness in the mover are recorded for the Phase D plan, not entered here |
| P12 | The paper material held in `TODO.md` under the stale "revision 11" label is relabelled "held for a later revision" |

**Phase C now gates 19 acceptance criteria.** Of them, by `M11.5`: 6 composite, 10 premise, 2 check, 1 mixed. Phase D gains `M11.C.17`, `M11.C.18` and `M11.C.20`.

**Inline narratives moved from the bodies at revision 35:**

- `M1.F.2`: *Revision 12:* the sign comes from the event's contact and impingement components relative to the receiver's optimum (`M4.C.1`), so no event kind carries a hard-coded flip.
- `M4.D.1a`: *Revision 12, Phase C step 7:* the self-directed channel also carries the four family moves of `M5.B` — `DETRIANGLE`, `PREVENT_ALIGNMENT`, `REDUCE_CUTOFF` and `PROVOKE` — scored by the same position gap as `I-POSITION` (`M5.F.5`); plan D3 had placed them in neither channel.
- `M4.G.2a`: *Revision 12:* `M6.I.6` is restated and `M6.4` holds the table, so from Phase C `M4.G.2` asserts every `M6` invariant, `M6.I.6` included.
- `M5.B.3`: *Revision 12, reconciling with `M5.B.3a`:* more contact on a severed tie is never penalised **as contact**, but it can carry the receiver past its optimum on the impingement side (`M4.C.1`), which is `M5.B.3a`'s bound.
- `M5.C.1`: *Revision 12:* two thresholds, one per axis of `M1.A.9a`, both `[I]`; the gate fails on either
- `M5.C.1`: *Revision 12:* the triangle clause is superseded by amended `M1.C.3` and is not a gate; the projection clause is Phase D (`M4.B.2a`)
- `M5.D.5`: *Revision 12:* both parties rise, so the gain is **solid self**, which `M6.I.5` exempts from `M6.I.4`'s zero-sum exchange.
- `M5.D.6`: *Amended at revision 12:* "the next day" is **the fast tick after `RESOLVE`** — the tick is a week (`M3.A.1`) and latency is whole ticks (`M3.C.2`).
- `M5.F.1`: *Amended at revision 12:* receivers "read" it only through the event — the actor's `outside_ness` scales the impingement component the event delivers (`M4.C.1`) — and **MUST NOT** read the field itself (`M4.B.2a`).
- `M6.I.6`: | **M6.I.6** | **Restated at revision 12.**
- `M7.D.1`: *Revision 12:* built in Phase C, because `M4.C.3`'s integrator is and six Phase C criteria read time to threshold.
- `M9.8`: *Revision 12:* this store is built in **Phase C**, written only from witnessed events by an `[I]` smoothing rule, because `M4.B.2` binds from Phase C and `M4.D.2` reads triangle position through it.
- `M11.C.38`: *Revision 12:* for `chronic_anxiety` the swept quantity is its **initial condition** (`M2.A.0a`), not a parameter, because `M1.A.7a` derives it each slow tick; and although this is a SHOULD, it is listed in Phase C's Done-when cell and is therefore built
- `M11.D.16`: so a permutation reassigns draws (external review E; amended at revision 12)
- `M14.A.4`: | `symptom_load` | Person | DV | symptom accumulation, the chronicity integrator (`M4.C.3a`, `M7.D.1`) — Phase C by revision 12's P3 | C |

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M6.I.6`: *The earlier form — "anxiety is conserved and redirected, never destroyed" — failed every tick, because appraisal creates acute anxiety and decay removes it (external review A3)*

---

### Revision 11 — what is set, what is random, what emerges, 2026-10-06 ⟦rev11 · owner decision 2026-10-06⟧

**Approved 2026-10-06** by the owner: A1 (decided first), A2 with A2.1, A3 option (a), A4, A5 and A6 of `docs/proposal_rev11_emergence.md`. Every requirement this revision adds or amends carries a ⟦rev11 · …⟧ marker naming the item. The rationale is in `model_explainer.md` §19; the proposal is the working record.

**Why.** The owner's concern: a model told how families behave will behave that way and can tell us nothing. Read against `M11.1d`, 2 of the 41 criteria at revision 10 could produce a result no single rule states. The principle adopted has three layers. **Set:** two given drives — toward connection, and away from being smothered, controlled or losing autonomy — and what each act does to the state of the system. **Random:** exogenous events, selection noise, initial conditions, visibility. **Emergent:** the patterns Bowen recorded — conflict, over- and underfunctioning, distance, cutoff, projection, fixed triangles — produced by learning from felt relief, by agents that do not know the consequences of what they do.

| Item | What changed |
|---|---|
| A1 | `M4.D.6a` reversed: the automatic channel learns from felt relief over a short horizon. `M4.D.6b` (horizon swept with learning rate and temperature; the long-horizon requirement withdrawn), `M4.D.6c`, `M4.D.1a`'s note, `M4.G.3` (its condition is now met, so it binds) and `M11.C.16` (restated) follow from it |
| A2, A2.1 | `M4.C.1` re-derived as two-sided deviation from a felt contact optimum, with `M4.C.1a`–`M4.C.1c`; the standing load (`M4.A.1`) becomes the "too little" side of the same function; `M3.D.2` annotated; `M11.C.27`'s mutation target moved off the prior-state term |
| A3 | `M5.A.1a`: each core move is one act; the pattern of the same name is a readout |
| A4 | `M1.C.2`, `M1.C.3`, `M1.C.4`, `M4.D.3`, `M4.G.1`, `M7.E.1`, `M7.E.1c` amended to make their result emergent; `M5.E.0` makes the change-back ladder a learned response; `M7.D.3` and `M7.E.3` **withdrawn as mechanisms**, kept as assertions. Consequential: `M7.E.1a` becomes a shape check on the output and `M7.E.1e` is met through the mechanism, because a child's level now comes from the estimator. Criteria `M11.C.6`, `M11.C.10`, `M11.C.12` and `M11.C.15` have new mutation targets; `M11.C.42`, `M11.C.44` and `M11.C.45` are new |
| A5 | `M4.C.10`: contact with a calmer person lowers anxiety, on every tie; seeking it is learned, not a move. `M1.E.5` annotated. New `M11.C.43`. The term *social buffering* is outside the corpus and is not cited until sourced |
| A6 | `M4.B.3`: the policy holds no representation of consequences beyond the learning horizon |
| Classification | `M11.5` classifies every criterion as premise, composite, mixed or check, by reading; `M10.C.5` fills the register's premise column from it. `M13` gates the four new criteria |

**Corrections to the proposal made while applying it.** `M11.C.41`'s reactive-share limb stays a premise, not a composite as the proposal said, because amended `M4.D.3` keeps anxiety's effect on the reactive share through `M4.D.1a`'s mixing weight. `M7.E.1a` and `M7.E.1e` were not named in the proposal and had to change with `M7.E.1`. The proposal quoted `K10.7` in support of A1; the spec already flags that quotation as societal in scope, so `M4.D.6a` cites `KS04.13` instead.

**Phase B code that no longer conforms.** Phase B was built against revision 10, and these parts of it now differ from the spec. None was changed at this revision. Each is a Phase C plan item:

| Code | Revision-10 rule it implements | Revision-11 rule |
|---|---|---|
| `src/bowen/engine/appraise_base.py` | `M4.C.1`'s base product | `M4.C.1`–`M4.C.1b` |
| `src/bowen/engine/standing_load.py` | `M4.A.1` as bond energy over functional level | `M4.C.1c` |
| `src/bowen/engine/recompute.py`, the `tension_activation_threshold` test of triangle activity, and `tests/bowen/test_mechanisms.py::test_m1c3_triangles_are_inoperative_when_calm` | `M1.C.3`'s calm-system rule | `M1.C.3` amended: activity is a readout of recent `TRIANGLE` acts |
| `config/bowen/constants.md` and `config/bowen/constants_frozen.md`, the `tension_activation_threshold` row | cites `M1.C.3` as its source | the constant goes with the threshold |
| the run-log header (`src/bowen/io/load.py::load_spec_revision`, `M16.A.1`) | stamps the spec's version line at run time | a run made from this code now records revision 11 although the three rows above implement revision 10. **Until the Phase C rework, a trace or log produced from this code MUST be read as revision-10 behaviour for `M4.C.1`, `M4.A.1` and `M1.C.3`.** The committed review traces under `docs/review/` say revision 10 and are correct. ⟦rev11 · learning-qa finding 5, 2026-10-06⟧ |

**The ledger's case against the old signal, and why it does not stand against the new one** ⟦rev11 · learning-qa finding 9, 2026-10-06⟧. Several ledger entries argue against a short-horizon relief signal: `FE05.4` ("actions are taken to relieve the anxiety of the moment rather than being determined by a long-term view" — regression **defined** as that signal), `FE03.19`, `KS21.1` and `K03.2`. Each argues that **differentiated** action, and a helper's objective, are not driven by relief. Revision 11 agrees and keeps all of it: relief drives only the automatic channel, which `FE05.4` identifies as the regressed mode; the self-directed channel is never scored by relief (`M5.F.5`) and never reinforced (`M4.D.6d`); and the coach's objective stays understanding, not relief (`M1.E.2a`). `FE05.4`'s note that such a signal models "a permanently regressed family" holds only for a family running wholly on the automatic channel. `M4.D.1a`'s mixing weight by level prevents that, and `M11.C.16` measures how far each family goes toward it.

**Not decided at this revision.** The proposal marked five rule groups for review without proposing a change: `M1.A.14c`/`M1.A.14d`, `M1.B.10`, `M4.D.5a`, `M7.D.2a`/`M7.D.2d` and `M9.6`. They stand as written. **Adjacent issue, recorded for revision 12:** `M1.D.1`'s three-sink budget writes where anxiety goes; under this revision's principle it would be accounting over learned patterns.

**The material held in `TODO.md` under "Spec revision 11"** is not part of this revision. Its label predates it and is now stale; it waits for the owner to assign it to a later revision.

**Inline narratives moved from the bodies at revision 35:**

- `M1.C.2`: **Amended at revision 11: the inversion is a result, not a rule.**
- `M1.C.3`: **Amended at revision 11: as a result, not a rule.** (the second sentence of `M1.C.3`'s body, after "Triangles **MUST** be inoperative when the system is calm.")
- `M1.C.4`: **Amended at revision 11: as a result, not a rule.** (the second sentence of `M1.C.4`'s body, after "tension **MUST** preferentially reroute onto previously-used circuits.")
- `M1.E.5`: *Revision 11:* a special case of `M4.C.10`, which applies the same term on every tie.
- `M3.D.1`: *From revision 11, the "too little" side of `M4.C.1`'s function (`M4.C.1c`).*
- `M3.D.2`: *Revision 11:* `M4.C.1c` now makes the same point through the appraisal function's shape — a severed tie's "too little" deviation builds over time and does not read as relief.
- `M4.A.1`: **Amended at revision 11:** the load **MUST** be computed as the "too little" side of `M4.C.1`'s deviation function (`M4.C.1c`), with bond energy and `functional_level` entering through it; a separate standing-load formula is withdrawn.
- `M4.C.1`: **M4.C.1** — *re-derived at revision 11: anxiety on a tie rises with deviation from the person's felt contact optimum, in either direction.*
- `M4.C.1c`: *Revision 11, finding 6:* the "too little" deviation of a severed or distanced tie **MUST** build over time since contact, at an `[I]` rate, and **MUST** be spiked by a `TRIGGER` or nodal event (`M4.A.2`), rather than arriving in full at the act.
- `M4.D.1a`: *Revision 11:* the automatic channel now learns from felt relief over a short horizon (`M4.D.6a`), so the horizon argument above no longer carries weight.
- `M4.D.3`: **Amended at revision 11: through two routes, neither of them a written weight.**
- `M4.D.3a`: *Revision 11:* the slide **MUST** come through capacity, not through an anxiety weight, so that it is consistent with amended `M4.D.3`: as anxiety lowers `functional_level`, the newer, more complex acts **MUST** lose capacity — they become less available or less effective — exposing the older layer intact (`ks23.md` · KS23.2).
- `M4.D.5c`: *Revision 11:* `M4.D.6a` no longer forbids this signal; the automatic channel learns on it, and this rule is the same claim in one parent.
- `M4.D.6a`: **M4.D.6a** — *reversed at revision 11: the automatic channel's reinforcement signal **MUST** be the actor's felt change in acute anxiety over a short declared horizon.*
- `M4.D.6b`: *Amended at revision 11: the requirement that the horizon exceed `M5.D`'s reaction window is withdrawn with `M4.D.6a`'s old form.*
- `M4.D.6b`: Reinforcement operates on the swing term, short relative to it — *revision 11:* the horizon **MUST** cover the weeks over which an act's felt effect arrives, not the months over which a deferred cost arrives, because the automatic channel does not know deferred costs (`M4.B.3`) ⟦rev11 · learning-qa finding 7, 2026-10-06⟧; *as written before revision 11:* over months; the estimator operates on `basic_level`, over years.
- `M4.D.6b`: *as written before revision 11:* over months (the clause between the rev11 tag and "the estimator operates on `basic_level`, over years")
- `M4.D.6c`: **M4.D.6c** — *amended at revision 11.*
- `M4.G.1`: *Amended at revision 11:* the hardening is physics — each withdrawal lowers contact on the tie.
- `M4.G.3`: *Revision 11:* the condition is met — `M4.D.6a` now credits short-horizon relief — so this requirement binds.
- `M5.F.5`: *Revision 11:* that signal is no longer forbidden in the automatic channel, but it remains forbidden here: the self-directed channel **MUST NOT** be scored by relief.
- `M7.E.1`: **Amended at revision 11: the ordering is a result, not a rule.**
- `M7.E.1a`: **M7.E.1a** — *the transmission rule, stated; a shape check on the output from revision 11.*
- `M7.E.1a`: *As stated before revision 11:* Parents are at the **same** level (M2.A.0c), and "**they can produce children with basic levels a little higher, a little lower, or the same as their levels**" — a **three-outcome distribution centred on the parental level**, with the child's own parental triangle (M7.E.1b) deciding which offset.
- `M7.E.1c`: **M7.E.1c** — *amended at revision 11: five situations raise parental anxiety focused on a child; they do not select the target.*
- `M7.E.1e`: *Revision 11:* met through the mechanism — a child's functional history is driven by its parental triangle, which reads the marital tie — and checked on the output.
- `M10.C.5`: *Revision 11:* `M11.5` holds the classification by reading; the register's premise column **MUST** be filled from it and corrected when `M11.1d`'s mutants are run.
- `M11.C.1`: making it independent of `functional_level` **MUST** turn this red (retargeted at revision 11 from the divisor of rev-10 `M4.C.1`)
- `M11.C.16`: *Restated at revision 11; the former criterion guarded against collapse under a signal `M4.D.6a` then forbade.*
- `M11.5`: The table below is a classification **by reading**, made at revision 11 before any mutant was run.
- `M11.5`: At revision 11: 20 premise, 14 composite, 3 mixed, 7 check, 1 deferred, over 45 criteria.
- `M11.5`: Before revision 11, by the same reading, 2 of 41 were composite.
- `M11.5`: | M11.C.16 | Composite | — | restated at revision 11.
- `M11.5`: | M11.C.42 | Composite | — | new at revision 11.
- `M11.5`: | M11.C.43 | Composite | — | new at revision 11 |
- `M11.5`: | M11.C.44 | Composite | — | new at revision 11 |
- `M11.5`: | M11.C.45 | Composite | — | new at revision 11.
- `M14.A.4`: | Standing load (`M4.A.1`, `M4.A.5`, `M4.C.1c`) | … — the "too little" side from revision 11 |
- `M14.A.4`: | Base appraisal (`M4.C.1`) | … — the change in two-sided deviation from revision 11 |
- `M14.A.4`: | Triangle recompute (`M1.C.3`) | … live positions — no tension threshold from revision 11 |

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M4.C.1`: *The rev-10 form, `intensity × conductance / functional_level`, is replaced; KS06.3's extraction recommended this re-derivation and it had not been applied.*
- `M4.C.1a`: Division by `functional_level`, the rev-10 form, is one admissible steepness.
- `M4.D.6a`: *The form approved at G3 forbade this signal, on the ground that it rewards the seven reactive moves and punishes the two differentiating ones by construction.
- `M4.D.6a`: The second half does not hold: `I-POSITION` and `STAY-IN-CONTACT` are in the self-directed channel, which `M4.D.6d` keeps out of reinforcement.*
- `M4.D.6b`: → user, G3 approval 2026-08-24; *revision 11 removed the clause tying this to `M11.C.16`'s second direction, which was withdrawn*
- `M4.G.3`: *The text it replaces said the condition was unsettled because `M4.D.6a` then forbade short-horizon relief.*
- `M13 (phase table, row B)`: **Revision 11:** Phase B was built and gated against revision 10's `M4.C.1`, `M4.A.1` and `M1.C.3`.

---

### Revision 10 — the method literature, 2026-09-22 ⟦rev10 · owner decision 2026-09-22⟧

**Approved 2026-10-06.** See *Approval* at the end of this section. The paragraph below is kept as written at revision 10, except that the markers no longer say *proposed*.

**Everything this revision adds was a proposal until approval.** Each requirement, table row, register entry and amendment
ends with a marker of the form ⟦rev10 · C8 · Holland 2026⟧, naming the candidate or design-lessons
item and the first author of the paper it rests on. A requirement without a marker is approved text and was
not touched, except where an approved statement had to be extended — those edits are listed below and are
marked too. At approval the owner kept the markers as provenance and removed only the word *proposed*. The rationale for every marked item lives in
`model_explainer.md` §18, on the owner's decision of 2026-09-22; the candidates and design-lessons files are
the evidence behind it (§0.2).

**What was read.** Four bodies of material, all under `papers/`:

| | File | Contributed |
|---|---|---|
| 29 model-design papers | `DESIGN_LESSONS_model_design_papers_2026-09-17.md` §1–§6 | §2 lessons, entered only where the text states a testable form |
| The SEAA addendum (Liu 2026, 2609.17331) | the same file, §7 | the four drafts `E-DR`, `E-SH`, `E-RM`, `E-RE` and the six test designs of §7.10 |
| Fourteen sweep preprints, read in full | `SWEEP_READING_REPORTS_2026-09-20.md`, from the brief in `sweep_readers_brief_2026-09-19/` | the evidence behind the candidates, cited by part and candidate, not restated |
| Their 42 candidates | `SPEC_CANDIDATES_from_preprints_2026-09-20.md` | the primary source of requirement text; each coverage status was re-checked against revision 9 before placing it |

Where a §7.8 draft and a C-number overlap, `DESIGN_LESSONS` §8.9's mapping table was followed and the item
was entered once, with both references in its marker: `E-DR` with C16, C24 and C31 (`M17.E.2`); `E-SH` with
C29 (`M17.F.1`); `E-RM` as arm (d) of C34's list (`M17.D.1`, `M17.D.2`); `E-RE` as a column on C39's readout
(`M17.B.5`). No wording was taken from the PDFs; the paraphrases are the candidates file's.

**Two placements differ from the handoff that drove this revision, both on the owner's decision of
2026-09-22.** `E-RE` is at `M16.A.9` and `M11.C.40`, gated in Phase D, not in `M17.C` — `DESIGN_LESSONS` §7.9
says it is a Phase B–D readout and the only observable `M4.D.6d` has. And the three §7.10 tests with no
C-number are entered: (c) at `M17.D.4`, (d) at `M11.D.20`, (f) at `M17.B.4`.

**Parts of three Phase E candidates were placed outside `M17`**, because they must exist during B–D: C29's
non-absorbing-bound test (`M11.D.21`), C31's margin log (`M16.A.10`) and C41's discrepancy log (`M16.A.5a`).

| | Count |
|---|---|
| New IDs | **91** — M1 4, M2 1, M3 5, M4 6, M6 1, M7 1, M9 1, M10 4, M11 25, M13 1, M14 3, M15 1, M16 9, M17 29 |
| Amendments of approved requirements, by suffixed ID | **3** — `M3.D.4a` (C1, replaces `M3.D.4`'s second sentence), `M11.4b` (the exceptions count) and `M13.4` (adaptive ensembles in Phases C and D) |
| New acceptance criteria | **7** in `M11.C` (`M11.C.35`–`M11.C.41`) and **8** in `M11.D` (`M11.D.15`–`M11.D.22`) |
| New `[I]` register entries | **18** in `M10.C.1a`, naming **25** constants; none is given a value |
| Candidates entered | **all 42** (C1–C42), the four §7.8 drafts, and all six §7.10 tests; C19 enters as a criterion form with no instance; `M11.C.41` is the owner's answer to it |
| New part headings | `M3.E`, `M14.A`, and the module `M17` with parts A–G |

**Every marked item with an ID.** Form is *new*, *amendment*, *criterion*, *register* or *Phase E*.

| Spec ID | Candidate or E-ID | Source paper | Form |
|---|---|---|---|
| `M1.A.20` | C2 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M1.B.13` | C2 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M1.C.7` | C2 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M1.F.1b` | C7 | Li & Tao 2026 (2603.00113) | new |
| `M2.A.0h` | C2 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M3.D.4a` | C1 | Buffalo, Pearson & Klein 2026 (2603.11084) | amendment |
| `M3.D.4b` | C3 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M3.D.4c` | C4 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M3.E.1` | C6 | Li & Tao 2026 (2603.00113) | new |
| `M3.E.2` | C6, DL §2.1 | Li & Tao 2026 (2603.00113); Axtell & Farmer 2022 | new |
| `M4.B.2` | C9 | He 2026, VISA (2607.28027) | new |
| `M4.C.9` | C8 | Holland et al. 2026 (2607.29546) | new |
| `M4.D.1e` | C11 | Buitrago López et al. 2026 (2606.12369) | new |
| `M4.D.1f` | C12 | Ye et al. 2026, TRAILS (2605.18890) | new |
| `M4.E.1a` | C7 | Li & Tao 2026 (2603.00113) | new |
| `M4.G.3` | C13 | Prasad 2026 (2607.07753) | new |
| `M6.3` | C15 | He 2026, VISA (2607.28027) | new |
| `M7.C.1e` | C15 | He 2026, VISA (2607.28027) | new |
| `M9.8` | C9 | He 2026, VISA (2607.28027) | new |
| `M10.B.4` | C23 | Zhou et al. 2026, PIMMUR (2509.18052) | new |
| `M10.B.5` | C18 | Prasad 2026 (2607.07753) | new |
| `M10.C.1a` | one per entry — C6, C8, C12, C13, C16, C19, C21, C26, C30, C32, C37, E-RE, E-SH, E-DR, DL §2.3, §2.6, §7.10(c), §7.10(e), and the owner's decision for `M11.C.41` | as each entry's marker | register |
| `M10.C.5` | C22 | Zhou et al. 2026, PIMMUR (2509.18052) | register |
| `M11.1b` | C17 | Prasad 2026 (2607.07753) | new |
| `M11.1c` | C21 | Ye et al. 2026, TRAILS (2605.18890) | new |
| `M11.1d` | C22 | Zhou et al. 2026, PIMMUR (2509.18052) | new |
| `M11.1e` | C20 | Kalluri 2026 (2603.01189) | new |
| `M11.1f` | DL §2.6 | Mou, Wei & Huang 2024 | new |
| `M11.4b` | C15, C16, C19, C26 | He 2026, VISA (2607.28027); Prasad 2026 (2607.07753); Kalluri 2026 (2603.01189); Blando et al. 2026 (2604.04543) | amendment |
| `M11.4c` | C19 | Kalluri 2026 (2603.01189) | new |
| `M11.4d` | C24 | Prasad 2026 (2607.07753) | new |
| `M11.4e` | C25 | Ye et al. 2026, TRAILS (2605.18890) | new |
| `M11.4f` | owner decision 2026-09-22 (`DESIGN_LESSONS` Q10), E-RM | owner; Liu 2026, SEAA (2609.17331) | new |
| `M11.C.35` | C8 | Holland et al. 2026 (2607.29546) | criterion |
| `M11.C.36` | C9 | He 2026, VISA (2607.28027) | criterion |
| `M11.C.37` | C15 | He 2026, VISA (2607.28027) | criterion |
| `M11.C.38` | C16 | Prasad 2026 (2607.07753) | criterion |
| `M11.C.39` | C18 | Prasad 2026 (2607.07753) | criterion |
| `M11.C.40` | E-RE | Liu 2026, SEAA (2609.17331) | criterion |
| `M11.C.41` | owner decision 2026-09-22 (answer to C19) | owner, as domain expert; `M1.C.3a` | criterion |
| `M11.D.15` | C4, DL §7.10(a) | Buffalo, Pearson & Klein 2026 (2603.11084); Liu 2026, SEAA (2609.17331) | criterion |
| `M11.D.16` | C5, DL §7.10(b) | Li & Tao 2026 (2603.00113); Liu 2026, SEAA (2609.17331) | criterion |
| `M11.D.17` | C10 | He 2026, VISA (2607.28027) | criterion |
| `M11.D.18` | C12 | Ye et al. 2026, TRAILS (2605.18890) | criterion |
| `M11.D.19` | C14 | Kurz 2025 (2512.18016) | criterion |
| `M11.D.20` | DL §7.10(d) | Liu 2026, SEAA (2609.17331) | criterion |
| `M11.D.21` | C29 | Holland et al. 2026 (2607.29546) | criterion |
| `M11.D.22` | C35 | Zhou et al. 2026, PIMMUR (2509.18052) | criterion |
| `M13.4` | C26 | Blando et al. 2026 (2604.04543) | amendment |
| `M14.A.1` | C10 | He 2026, VISA (2607.28027) | new |
| `M14.A.2` | C10 | He 2026, VISA (2607.28027) | new |
| `M14.A.3` | C10 | He 2026, VISA (2607.28027) | new |
| `M15.A.1a` | C2 | Buffalo, Pearson & Klein 2026 (2603.11084) | new |
| `M16.A.1a` | C6 | Li & Tao 2026 (2603.00113) | new |
| `M16.A.3a` | C9 | He 2026, VISA (2607.28027) | new |
| `M16.A.3b` | C11 | Buitrago López et al. 2026 (2606.12369) | new |
| `M16.A.3c` | C12 | Ye et al. 2026, TRAILS (2605.18890) | new |
| `M16.A.5a` | C41 | Kalluri 2026 (2603.01189) | new |
| `M16.A.7` | C23 | Zhou et al. 2026, PIMMUR (2509.18052) | new |
| `M16.A.8` | C20 | Kalluri 2026 (2603.01189) | new |
| `M16.A.9` | E-RE | Liu 2026, SEAA (2609.17331) | new |
| `M16.A.10` | C31 | Kurz 2025 (2512.18016) | new |
| `M17.A.1` | C26 | Blando et al. 2026 (2604.04543) | Phase E |
| `M17.A.2` | C27 | Blando et al. 2026 (2604.04543) | Phase E |
| `M17.A.3` | C25 | Ye et al. 2026, TRAILS (2605.18890) | Phase E |
| `M17.A.4` | DL §2.6 | Röchert et al. 2022 | Phase E |
| `M17.B.1` | C28 | Buffalo, Pearson & Klein 2026 (2603.11084) | Phase E |
| `M17.B.2` | C29 | Holland et al. 2026 (2607.29546) | Phase E |
| `M17.B.3` | C41 | Kalluri 2026 (2603.01189) | Phase E |
| `M17.B.4` | DL §7.10(f) | Liu 2026, SEAA (2609.17331) | Phase E |
| `M17.B.5` | C39, E-RE | Buitrago López et al. 2026 (2606.12369); Liu 2026, SEAA (2609.17331) | Phase E |
| `M17.B.6` | C40 | Sachdeva & van Nuenen 2025 (2510.10002) | Phase E |
| `M17.C.1` | C32, DL §2.6 | Li & Tao 2026 (2603.00113); Guan et al. 2026, Light Society | Phase E |
| `M17.C.2` | C30 | Sachdeva & van Nuenen 2025 (2510.10002) | Phase E |
| `M17.C.3` | C33 | Ye et al. 2026, TRAILS (2605.18890) | Phase E |
| `M17.D.1` | C34, E-RM | Sachdeva & van Nuenen 2025 (2510.10002); Liu 2026, SEAA (2609.17331) | Phase E |
| `M17.D.2` | E-RM, C34 | Liu 2026, SEAA (2609.17331); Sachdeva & van Nuenen 2025 (2510.10002) | Phase E |
| `M17.D.3` | C35 | Zhou et al. 2026, PIMMUR (2509.18052) | Phase E |
| `M17.D.4` | DL §7.10(c) | Liu 2026, SEAA (2609.17331) | Phase E |
| `M17.D.5` | DL §2.6 | Yang et al. 2024, OASIS | Phase E |
| `M17.E.1` | DL §2.3, DL §2.4 | Castellano, Fortunato & Loreto 2009 | Phase E |
| `M17.E.2` | E-DR, C16, C24, C31 | Liu 2026, SEAA (2609.17331); Prasad 2026 (2607.07753); Kurz 2025 (2512.18016) | Phase E |
| `M17.E.3` | C31 | Kurz 2025 (2512.18016) | Phase E |
| `M17.E.4` | C37 | Ye et al. 2026, TRAILS (2605.18890) | Phase E |
| `M17.E.5` | C38 | Prasad 2026 (2607.07753) | Phase E |
| `M17.E.6` | DL §2.1 | Axtell & Farmer 2022 | Phase E |
| `M17.F.1` | E-SH, C29 | Liu 2026, SEAA (2609.17331); Holland et al. 2026 (2607.29546) | Phase E |
| `M17.F.2` | DL §7.10(e), DL §2.5 | Liu 2026, SEAA (2609.17331); Axtell & Farmer 2022 | Phase E |
| `M17.G.1` | C36 | Ye et al. 2026, TRAILS (2605.18890) | Phase E |
| `M17.G.2` | C42 | Zhou et al. 2026, PIMMUR (2509.18052) | Phase E |
| `M17.G.3` | DL §2.6 | Axtell 2016 | Phase E |

**Marked edits without an ID of their own.** Front matter (revision, date); §0.1's Phase E paragraph; §0.2's
method-literature row; §0.3's counts (restated at step 7, below); `M3.D.4b`'s ten draw-class rows, every one
the sweep reader's proposal; four rows added to `M11.4`'s exceptions table (`M11.C.37`, `M11.C.38`, the
`M11.4c` form, `M17.A.1`'s `UNDETERMINED`); the Done-when cells of Phases B, C and D in `M13`, and a new
Phase E row carrying `M17` and `M11.C.8`; the `M14.A` stub table.

**Candidates judged already covered, and not entered** (candidates file §9): the engine driver surface —
reset, next, eval (`M16.B`); refactor-equivalence by draw order (superseded by C1); interval-valued initial
conditions (`M15.D.2`–`M15.D.4`); exact rational arithmetic (not adopted; byte identity plus C31 suffices); a
solo no-interaction baseline (extended by C34); information availability against awareness (the belief
layer and exogenous-flagged events — a one-line check that spell onsets enter as events, `M1.F.6`, is still
worth doing); one-component-at-a-time mechanism ablation (`M11`'s mutation protocol); readout frequency per
output (`DESIGN_LESSONS` §2.8); a single seeded generator (`M3.D.4`, now amended by C1); execution mode as an
assumption to test (§2.1, now `M17.E.6`); one-factor and factorial sweeps (§2.3, now `M17.E.1`); witness
radius with a visibility weight (per-hop fidelity); self-describing run files (`M16`); memory as digested
persistent state and event-driven interaction (`M1`, `M16.B.3`); turn order and initial event as
perturbations, and freezing a slow variable (§2.1, §2.6). The exploratory LLM-line items X1–X4 are not spec
content and were not entered.

**Design lessons noted, not specified** — no testable form is stated in the text, or the item is a cost
decision: §2.2's point that statistical-physics critical points and exponents do not carry to twelve agents;
§2.7's functional-form artefacts (a product with a zero term, equality created by rounding, accumulation with
no decay, division by a `functional_level` near zero); §2.8's snapshot-and-fork (a cost decision; under
`M3.D.4a` a fork is a plain state copy), naming of three intervention channels (`M17.D.3` declares the
channels but has no mid-run perturbation), appraisal and belief records citing event IDs, a `WITHHOLD` count
in readouts, and windowed trajectories for slow variables outside a shock; §2.9's ODD format and an
"ever varied" register column (partly met by `M10.B.4`, `M16.A.7` and `M17.E.3`); §2.10's candidate
functional shapes; §2.11's Latin-hypercube design and the history-matching question already on the
design-lessons question list; §2.12's supporting statements.

**Read at abstract level only; no requirement derived.** The eight papers of `DIGEST.md`'s 2026-09-21 entry
(2609.16395, 2609.15849, 2609.16344, 2609.21857, 2609.21636, 2609.21349, 2609.19913, 2609.21940), which were
not read in full and from which no candidate was drawn; the Light Society reference list
(`2026_Light_Society_2506.12078_model_design_refs.md`); and the catalogues `PREPRINT_SWEEP_2025-09_to_2026-09.md`
and `INDEX.md`. `SPEC_CANDIDATES_plain_language_2026-09-20.md` is explanation only and supplied no wording.

**The owner's answers of 2026-09-22, and what was done with each.** The fourteen questions this section
first listed, in their original order.

| # | Question | Answer | Done |
|---|---|---|---|
| 1 | Death: an exit from the field, or absorbed by the family? (C15, `M6.3`) | **Deferred for later review.** Guidance: relationship energy behaves like chemical bond energy and does not disappear | Guidance recorded in `M6.3` as not yet a requirement; `TODO.md` |
| 2 | Where method rationale lives | In `model_explainer.md` | Mirrored in explainer §18; every method citation in this spec now points there; §0.2 recasts the `papers/` files as evidence |
| 3 | `M17` in this document or split out | One master document | Recorded in §0.1 |
| 4 | C3's keys | Do the recommendation | The reader's six keys adopted as the recommendation; the four uncovered classes given recommended keys (`M3.D.4b`, marked *recommended rev10*) |
| 5 | C13's relief term | **Review later** | `M4.G.3` stays marked; `TODO.md` |
| 6 | C19's corpus ordering | Most mechanisms scale with differentiation of self and the stress being experienced: lower differentiation and higher stress mean more anxiety and more exaggerated patterns of functioning, such as more reactivity | New criterion `M11.C.41`, gated in Phase C: four two-arm directions over a 2×2 of level and stress. `M11.4c`'s mechanism ranking stays uninstantiated; strike it at approval unless a ranking turns up |
| 7 | The directions of `M11.C.35` and `M11.C.36` | Both confirmed | No change |
| 8 | `E-RM` within `M0.4` (`DESIGN_LESSONS` Q10) | Switching off a mechanism is a change; the owner then adopted the recommendation: such comparisons are allowed, as tests of the model only | New rule `M11.4f`: such comparisons are between two models, are reported as tests of structure, never as effects on a family, and are swept in Phase E. It reaches `M17.D.1`, `M17.D.2`, `M11.C.39` and `M11.C.40`, and — by the owner's decision — the approved ablation of `M10.C.4a`, which it leaves unchanged |
| 9 | `E-RM` and C34, one requirement or two (Q16) | **Needs review** | Left as `M17.D.1`(d) plus `M17.D.2`; `TODO.md` |
| 10 | Floors (Q15) | Keep as SHOULD | Recorded in `M17.D.4` |
| 11 | `E-DR` against the constant sweep (Q8) | Asked for a recommendation, then **approved** it | Kept separate, because they answer different questions; `M17.E.2` sweeps the same range `M17.E.1` samples |
| 12 | Ensemble size in Phases C and D | Adaptive | `M13.4` amends the fixed 1,000-seed ensembles; `M17.A.1`, `M17.A.3` and `M17.A.4` are built in Phase C, and `UNDETERMINED` does not pass a phase |
| 13 | The arm-blindness check from Phase B | Do the recommendation | `M11.D.22`, gated in Phase B |
| 14 | `CLAUDE.md` still says revision 6 and 427 | Yes, update after approval | `TODO.md`, together with the four other documents in the count check below |

**Consistency checks, run 2026-09-22 at the end of this revision.** No `M11.D` scan code exists for the v2
engine yet, but `tests/test_spec_consistency.py` implements the `M11.D.10`, `M11.D.11`, `M11.D.13` and
`M11.D.14` scans against this document and was run; the other checks were one-off Python and `grep`
scripts, not committed.

| Check | Result |
|---|---|
| New criteria numbered from `M11.C.35` (revision 9's table ended at `M11.C.34`) | pass — `M11.C.35`–`M11.C.41`; `M11.D` continues at `M11.D.15`–`M11.D.22` |
| Every ID matches `M\d+(\.[A-Za-z0-9]+)*`; no duplicates | pass — 518 defined IDs, 0 failures, 0 duplicates |
| Revision 9's IDs unchanged | pass — all 427 still defined, 0 removed, 91 added; extracted from both versions with the same pattern and diffed |
| `M11.D.11`, both directions | pass — every `M11.C` criterion's phase matches its `M13` Done-when cell (B 0, C 19, D 21, E 1) and no cell names an orphan; the project's three `M11.D.11` tests pass |
| `M11.D.13`, no subject-negated `MUST` | pass — the project's test, and a separate scan of the added text |
| Every marker resolves | pass — 136 markers; every part names a C-number heading in the candidates file, an `E-DR`/`E-SH`/`E-RM`/`E-RE` draft in `DESIGN_LESSONS` §7.8–§7.9, or a `DESIGN_LESSONS` section or §7.10 item, except three administrative forms (*owner decision 2026-09-22*, *first draft, rev10*, *register extension*) and the *reader's proposal* and *recommended rev10* tags on `M3.D.4b`'s rows |
| No quotation of eight or more words from a paper | pass — every added line compared as eight-word sequences against the `pdftotext` output of all 70 PDFs under `papers/`, including the fourteen sweep papers and SEAA, and the same comparison over the new `model_explainer.md` §18: 0 matches |
| §0.3's counts | restated above: 835 tokens, 79 named tests (revision 9: 663, 51). The project's `M11.D.14` test passes against them |
| `M14`'s coverage figures | nothing to restate — `M14` states no figures; `docs/spec_coverage.md` does not exist until implementation |
| Requirement count cited by other documents | **fails, and is left failing on this branch.** The project's requirement-count test finds `CLAUDE.md`, `README.md`, `CHANGELOG.md`, `docs/theory/_STATUS.md` and `agent_model_proposal.html` claiming 427 against the spec's 518. This revision may not edit `CLAUDE.md` or `docs/theory/`, and restating the others would present unapproved proposals as the count. Update all five at approval, with the count as approved |

**Adjacent issues found, not fixed.** `M11.2`'s note says the criteria table "now ends at 33" and `M11.3`
counts "4 of 33 criteria" and "27 unclassified"; at revision 9 the table already held 34 rows, and it now
holds 40. `M11.3`'s stressor classification has not been applied to the six new criteria. `M1.F.1a` sits
physically inside `M4.E`. Revision sections 4 and 5 are out of order below. These are approved text and
were left for the owner.

---

#### Approval — 2026-10-06

Revision 10 was approved by the owner on 2026-10-06, on these terms:

| Item | Decision |
|---|---|
| Scope of approval | All revision-10 text, plus `M11.F.10` (entered 2026-10-06 as a revision-11 proposal, approved with revision 10 because it is the owner's own decision and changes no mechanism) |
| The external review, `docs/REVIEW_spec_rev10_2026-09-23.md` | Approved without first revising for its findings, following the review's recommendation 9: *approve and build Phase B only*. Each finding is carried into the implementation plan as a blocker on the phase it affects. The spec is not changed for them at this revision |
| `M11.4c` | **Kept.** The revision-10 condition was to strike it unless a ranking of mechanisms turned up. The review found one in the ledger — `L07.4`: spouses' dynamics first, relationships outside the ego mass second, fusion intensity third — so the condition for striking is not met. Whether `L07.4` instantiates it is left to the phase that builds those mechanisms |
| `M4.G.3` | **Kept as written.** It is conditional and a SHOULD; it binds only if a term of the kind it names exists, so approving it decides nothing early |
| `M11.E` | The four human-review proposals are accepted as written |
| Still open | `M6.3` (disposition at death; blocks `M11.C.37` and Phase D) and the `E-RM`/C34 question (Phase E). Neither blocks Phase B |
| Revision-11 material in `TODO.md` | Held. Not part of this approval |
| Phase B plan, approved the same day | All nine recommendations (D1–D9) of `docs/implementation_plan_phase_b.md` adopted as written. Spec changes: `M4.C.1` pulled into Phase B (`M13`); `M1.A.21`, `M1.A.22`; `M2.3a` and Ravi's `basic_level`; `M3.C.2`; `M4.G.2a`; `M14.A.3`, `M14.A.4` and the filled register; `M11.D.17` reads "no writer in any phase" |

**Inline narratives moved from the bodies at revision 35:**

- `M10.C.1a`: **M10.C.1a** — *extended at revision 10.*
- `M11.4`: No instance exists at revision 10
- `M11.4b`: The rows added at revision 10 extend `M11.4`'s table, and the count in `M11.4`'s first sentence ("Three criteria") is superseded by the table itself, which already held six rows at revision 9; the list remains exhaustive.
- `M11.4c`: No criterion of this form is instantiated at revision 10.

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M13 (phase table, row B)`: **Added at revision 10:** M11.D.17 passes against the register as filled at plan time, and M11.D.22 passes.

### Revision 9 — the corpus-fidelity sweep, 2026-08-28

**Every quoted passage in this document was checked against the primary sources.** Five cold agents on a
different model, reading the source `.txt` files and forbidden the extractions, plus a deterministic string
match by the author over all 214 quotations.

| | |
|---|---|
| Quoted passages in requirement text | **214** |
| Located verbatim in the corpus (punctuation- and OCR-proof match) | **160** |
| Legitimate self-quotes of project documents | **52** |
| Unexplained after inspection | **0** |
| Requirements resting on a verified corpus quote | 94, **all judged** |

**One fabricated quotation existed and is fixed.** `M1.A.4e` read *"`KS11.7` says so in its opening line:
**The family diagram records**, per person: birth date…"*. That phrase appears nowhere in the book. It was a
paraphrase placed inside quotation marks and attributed to the source, and it was the evidence for revision
8's demotion of the four assessment domains. Corrected, and the demotion restated to what the source carries.

**The dominant class was modal inflation** — a hedged, permissive or illustrative source becoming a mandate:

| | Source | Had become |
|---|---|---|
| `M7.D.2a` | "**can** stabilize somewhat… **or** the regression can continue to get worse" | "**MUST** fall" — one branch mandated, the other erased |
| `M16.D.2` | "Bowen **suggested**… the family **could perhaps**" | "Bowen **required**" |
| `M1.A.11b` | genes "**perhaps** having a role"; theory "**does not rule out**" | channel **MUST** be constitutional |
| `M1.D.7l` | "a new balance, **such as** 55 or 60" | a regression **MUST** be **bounded** |
| `M1.A.18b` | KB07, **hedged**: undifferentiation is roughly what sets thinking hard, and loosening it would let the thinking **change faster** (K07.3) | a **ceiling** on the attainable value |

**Scope shifts, three of them introduced at revisions 7 and 8.** A phrase restricted to "**Some of those in
this group**" applied to a whole band (`M1.A.3c`); a **societal** trend used to ground an **individual**
mechanism (`M1.A.4h`, `M4.D.1a`); a consequence presented as the quotation's when the corpus arguably cuts
the other way — the actions that can make a system more flexible "are based on a **broad and long-range
assessment**" (`M4.D.1a`; `family_evaluation/fe03.md` · FE03.21).

**Evidence framing.** "An experiment and an independent replication" were two clinical accounts, one of them
the author confirming what he had been told (`M1.E.2a`). "Two families — home movies in both" was one family
(`M7.E.1d`). "Three statements, every one about the mover's anger" was two (`M5.D.4a`).

**Attribution.** ASR transcripts attributed to Bowen personally against the project's own rule (`M5.D.7a`);
words belonging to **Andrew Solomon**, quoted by Kerr, grounding a requirement (`M4.D.5c`); a line whose
speaker is genuinely ambiguous between Bowen and Kerr (`M1.A.18b`).

**What this says about the method.** Two warm failure-pattern sweeps and eight revisions had passed over all
of it. Every one of these was found by reading the **primary** rather than the extraction — and the
mechanical existence check, which is the part a language model does worst, was done with `grep` rather than
by an agent, after two false "not found"s taught that lesson. Hedge-level findings are backlogged in
`TODO.md` rather than fixed, per the bounded-loop rule.

---

### Revision 8 — what the estimator may read, 2026-08-28

Raised by the project owner across three points, each checked and each upheld. Together they replace the
estimator's observable set.

| | What changed | Where |
|---|---|---|
| **Demoted** | `M1.A.4e` presented **genogram intake fields** as "the estimator's observables". `KS11.7`'s own opening says they are what *"the family diagram records"*. They are now a weak prior at import and **MUST NOT** set an estimate | `M1.A.4e` |
| **New** | A **three-tier** reading: a single adverse event is mostly **load**; a chronic self-maintained pattern reads **functional** level under load correction; only a position held under pressure reads **basic** level | `M1.A.4g` |
| **New** | The discriminator is **which channel was selected under discomfort, at comparable load** — `M4.D.1a`'s mixing weight read backwards out of behaviour | `M1.A.4h` |
| **New** | The **system's reaction to a symptom** is the best-controlled reading in the model: one event, N observers, one moment, so load is constant **by construction** | `M1.A.4i`, `M11.C.34` |
| **New** | The circularity boundary stated precisely: symptom **magnitude** may not feed the estimator; the **channel selected** must, because it reads policy rather than accumulated load | `M1.A.4j` |
| **Generalised** | `M1.E.2`'s three reaction detectors were scoped to the coach. They are now on **every `Person`** — without them the family's own reaction is unreadable | `M1.A.19`, `M1.E.2` |

**Three things the corpus already said, which the spec had not carried through.**

1. `KS06.8` **already corrects** `KS05.10`: "**In terms of solid self, one's personal life is where the rubber meets the road**", and it is the intimate relationship "**and not how they manage themselves in their work lives**" that determines offspring level. `M1.A.4e` cited this correction **underneath the table it invalidates**, so the table still read as the instrument.
2. The outcomes in that table are **base-rate common**. A divorce or a job loss is an event a large share of the population has; it carries almost no information about who had it, and it confounds the load on a person with their functioning.
3. Ch10 generalises the neutral third to "**any third person… no matter what the subject matter**", and `agent_model_proposal.html` §10 records the conclusion outright — "**one rule seen from four angles… Implement it once**". `M1.E.2` implemented one of the four.

**The unification, which is the reason to believe it.** "Adhering to one's convictions under relationship
pressure" and "carrying discomfort rather than discharging it" are **one** observable, not two — `M5.F.5`
says so in a sentence, and `M4.D.1a` already carries the quantity as the mixing weight. Solid self is the position a person keeps **whatever the pressure**; pseudo-self is the **negotiable** part, which pressure from others can change (1979 Tape 2). Everything needed is already state the
model holds: the accommodation stock, the taboo set, gradable concession, the solid-self fraction. **No new
machinery.**

**And the load correction applies twice over.** Channel mix is *set by* level, so reading level back out of an
uncorrected run recovers its own input. `M1.A.4b` was already the answer and had not been extended to these
readings.

**Inline narratives moved from the bodies at revision 35:**

- `M1.A.4e`: **M1.A.4e** — *intake fields, and a **weak prior only**; demoted at revision 8.*
- `M1.A.19`: **Generalised off the external agent at revision 8.**

---

### Revision 7 — the scale is a continuum, 2026-08-28

Raised by the project owner: *Bowen's quadrants are bands across a continuum, not shift points.* Checked
against the primary and upheld.

| | What changed | Where |
|---|---|---|
| **Corrected** | `M1.A.3` required *"exactly one behavioural transition on `basic_level`, at 50"*. The licence is now a **slope** — continuous in level, with the joint-decision domain lagging every other domain at every level, and no discontinuity anywhere | `M1.A.3`, `M1.A.2` |
| **Guarded** | Removing the step **MUST NOT** flatten the model: the corpus asserts real, **non-monotone** structure over the range — emotionality peaks in the middle, and a stratum looks differentiated and is not | `M1.A.3c` |
| **Generalised** | **A band edge MUST NOT be a branch point anywhere** — 25, 50, 60, 70, 75. The scheme moved three times inside the corpus and the two authors give different edges; branching on one hard-codes a coordinate the source does not hold still | `M1.A.3d` |
| **Regraded, provisionally** | The capacity floor at 25 becomes a continuous falloff, applied on the principle rather than on a fresh reading — its source has **not** been re-read, so its location stands pending that | `M1.A.4d` |
| **Withdrawn as a target** | "the transition at 50" had been listed as a corpus-stated calibration target | `M10.C.2` |
| **Rewritten** | The import rule that no rating point may land on 50 — its reason went with the step, and the problem underneath is larger without it | `M15.B.3` |
| **Word corrected** | "regime boundary" → **turning point** in the sign-flip argument. Conclusion unchanged; the picture is a roll-off, not a cliff | `M15.D.4`, `M11.F.9(c)` |

**The evidence, since this overturns a MUST cited to Bowen's own hand.** Ch16 states it as a description with
hedges — the intellect "**begins** making **a few** decisions of its own". Ch21 has **no regime change at 50
at all** and calls the lower/upper transition **explicitly gradual** (`L21.1`, already marked `[corrected]`
in the ledger). The band scheme is **present 1966, absent 1972, present again 1976**, graded `[X]` in the
explainer as "not a constant of the theory". Kerr 1988 gives different edges entirely — 0–10, >60, >70
(`FE03.5`). Bowen revised the top twice and "**subsequently dropped the term scale**" (`KS05.3`). Ch16 is the
latest of the three and is **not** outvoted — but it describes a band, and this requirement had implemented
a cliff.

**This is the same failure as `M5.D.4` at revision 4**: a source *description* firmed up into a mechanism the
source does not assert. Two instances now, both caught by reading the primary rather than the extraction, and
neither catchable by a regex. A sweep for others of this shape is logged in `TODO.md`.

**Inline narratives moved from the bodies at revision 35:**

- `M1.A.3`: **M1.A.3** — *the licence is a **slope**, not a step; corrected at revision 7.*
- `M1.A.4d`: *Regraded at revision 7, by the same argument as `M1.A.3`, and the limits of that are worth stating.*
- `M15.B.3`: *Rewritten at revision 7.* (before "The earlier form required …")
- `M15.D.4`: *Revision 7 corrects the word: these were called "regime boundaries", which implies cliffs.*

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M1.A.3`: **Why this changed.**
- `M1.A.3`: The earlier form required *"exactly one behavioural transition on `basic_level`, at 50"*, which reads Ch16's description as a mechanism.
- `M1.A.3`: Ch16 is the latest of the three and is not outvoted — but it describes a band, and this requirement had implemented a cliff.
- `M15.B.3`: The earlier form required that no rating point land on "the transition at 50", reasoning that the modal rating would sit where the licence flips.
- `M15.B.3`: **`M1.A.3` no longer has a flip**, so that reasoning is gone — and the problem it named is **larger**, not smaller.

---

### Revision 6 — the run log, 2026-08-28

| | What changed | Where |
|---|---|---|
| **New module** | The run log and the readable trace. Six existing requirements already depended on a log; none of them said what one is | `M16` |
| **Exit condition made checkable** | Phase B's "the event log reads correctly" named no requirement and no test. It now names `M16.C.2` and `M16.T.1` | `M13` |
| **Engine purity** | The engine emits records; the caller persists them. The frozen engine's `sim_audit.csv` is named as the anti-pattern | `M16.B` |
| **Ordering** | `M14` was sitting after `M15`; modules are now in numeric order |  |

**Two things this settles.** A log records **effects beside causes** and the **selection rationale**, not
just the moves — without those an event log is a list, not a causal trace, and the causal trace is most of
the argument for the agent model over the grid. And the deterministic renderer is **not** the language
layer: rendering a finished log by template is reproducible and carries no interpretation, where narration
by a language model is Phase F, off by default, and never in the ensemble path (`M16.E`).

---

### Revision 4 — *Family Evaluation* (Kerr & Bowen, 1988), applied 2026-08-27

The sixth corpus source, folded in against the decisions recorded in `docs/decisions_family_evaluation.md`. **One correction, three amendments, and about twenty new requirements.**

| | What changed | Where |
|---|---|---|
| **Corrected** | `M5.D.4` was **inverted**. Ch13 says the mover's *freedom from* anger admits the peak; the spec said anger did. Settled by a re-read of the primary chapter, which mentions anger exactly once | M5.D.4, M5.D.4a, M11.C.32 |
| **Amended** | The channel prior is movable by a relational term and overridable by a constitutional one (A1, option c) | M1.A.11b, M1.A.11c |
| **Amended** | The transition at 50 keeps its licence implementation and gains an awareness **readout**; neither is reduced cognitive capacity (A2) | M1.A.3b |
| **Amended** | The dependence gate now binds the **slow** clock, not only the `I-POSITION` move (B1 tail) | M7.A.1a, M11.C.33 |
| **Reviewed, unchanged** | `M12.2` stands in full — Kerr 1988 names the locus of the first unknown, not the rule (A4, option b) | M12.2a |
| **New mechanisms** | Belief becomes a channel; cross-person reinforcement; a self-generated stress term; mutually protective channels; non-monotone lock-in; an objectivity gate on amplification; a `PREPARE` phase; a binder-unavailable event; emotional reserve; default tie deterioration | M9.6–M9.7, M4.D.6e, M4.A.5, M7.D.2c–2d, M4.C.8a, M5.D.2a, M1.F.9, M4.D.5d, M7.E.4 |
| **New constraints** | Pole assignment independent of sex; non-monotone coach contact; every criterion needs a stressor | M2.A.0g, M1.E.8, M11.3 |
| **New readout** | The eight-component family evaluation, with components 9 and 10 explicitly barred | M11.G |
| **New magnitudes** | Twelve stated bounds and shapes, admitted as **checks** and never as parameters | M10.C.4, M10.C.4a, M10.C.3a |
| **New prohibitions** | Power and punishment as mechanisms — the only `M12` entry stated by the author; no adjudication of trauma against process; no rights-as-regression readout | M12.5, M11.F.7, M11.F.8 |

**One item remains open and is not applied:** nothing. All nine decision items are resolved.

**Inline narratives moved from the bodies at revision 35:**

- `M5.D.4`: **M5.D.4** — *corrected at revision 4; the earlier form was inverted.*
- `M12.2a`: **M12.2a** — *reviewed at revision 4; **M12.2 stands in full**.*

### Revision 5 — the import question and what it exposed, 2026-08-27

Arising from a working session on whether the model can answer *"if you changed this one thing, what would happen to this family?"*

| | What changed | Where |
|---|---|---|
| **New guard** | Three clauses on speaking about a real family. (a) no output about a named family or person; (b) initialisation must carry its uncertainty; **(c) no counterfactual from parameters tuned to reproduce a known history** — a *correctness* clause, because fitting one arm breaks the cancellation `M0.4` depends on, invisibly and in one direction only | `M11.F.9` |
| **New module** | The family-diagram import contract — export format, the value/range split, four adapter traps, the envelope requirement, and fixture mode | `M15` |
| **Scope** | `M15` is Phase E but specified early, because the source application is under the project owner's control and the format is cheaper to fix before it exists than after | §0.1, `M13.3` |

**The finding worth keeping.** Initial conditions are not nuisance parameters. Invented constants cancel
between two arms because they do not interact with the intervention; **initial conditions are precisely what
the intervention acts on**, so their error crosses a regime boundary and flips the sign rather than shifting
both arms together. The model has at least five such boundaries and one of them (`M5.C.1a`) is a SAFETY
property with recorded harms. **Direction is the least robust output under mis-specified inputs, not the
most** — which is why `M15.D.2` requires an envelope over ranges and forbids a point direction.


### Undated narratives moved from the bodies at revision 35

- `M0.4`: *(Earlier revisions pointed at "four exceptions listed in M11"; no such list existed.
- `M1.D.7a`: *Their meanings were previously recorded nowhere except Pygame log strings in `src/main.py`, where the third was labelled "Climate"; `resource_pressure` is the accurate name for what Ch18 actually argues.*

**Moved from the bodies 2026-10-22, the phrases added that day (`docs/spec_revision_35_dispositions.md`, rows 219–262):**

- `M1.A.4e`: They are an **intake form**, and the earlier form of this requirement promoted them to "the estimator's observables".
- `M11.2`: *Restated 2026-08-28.
- `M11.2`: The earlier form named the range `M11.C.1–M11.C.16`, written when the table ended near 16.
- `M11.2`: The table now ends at 33, so seventeen criteria — including `M11.C.28`, `M11.C.30` and `M11.C.31`, all of them distributional claims a single run cannot establish — sat outside a bound nobody had moved.
- `M11.2`: It is stated over the whole set here so it cannot drift again.*
- `M11.2`: **A range bound over a set that grows is the shape `P29` names**, and `M11.D.9` already forbids it elsewhere in this document. It is stated over the whole set here so it cannot drift again.*
- `M11.F.9`: *(An earlier form said the bias was "unbounded".
- `M11.F.9`: That does not follow — over a bounded parameter space the difference is unidentified, not unbounded — and an unsupported strengthening is the exact error §10 records the first corpus pass making.)*
- `M11.F.9`: *Mechanism corrected 2026-08-28.* The earlier form said fitting absorbs the model's error "on one side only", which is wrong: under `M0.4` both arms share one parameter set, so nothing is absorbed asymmetrically. The real failure is non-identifiability plus loss of independence, which is a **stronger** objection, not a weaker one. The earlier form also stated as a general law that *the better the fit, the less the counterfactual can be trusted*. That holds **in the overfitting regime this model is in** — and only there. A better-specified model both fits better and extrapolates better, so the sentence is not a principle to reason from: an implementer could conclude that a deliberately poorer fit is safer, or that fitting *both* arms restores the symmetry. Neither follows.
- `M16.B.3`: *Corrected 2026-08-28. The earlier form required the whole of logging to be a pure observer, which contradicts this module's own preamble twelve lines above — an agent's delayed log is an **input** to a mechanism. The contradiction was invisible because `M16.T.3` was gated only in Phase B, which has no policy and no external agent, so it passed vacuously exactly where it was true and was never re-run where it became false.*

## The front matter's status line, as it stood at revision 34

APPROVED 2026-10-07 (revision 10 and 11 on 2026-10-06; revision 12, the Phase C prerequisites, on 2026-10-07; revision 13, the owner's reference family and pattern readouts, decided 2026-10-10; revision 14, the Phase D decisions, 2026-10-10; revision 15, the Phase D definitions and `M11.C.46`, 2026-10-11; revision 16, graded rejection in `M1.B.3c`, 2026-10-11; revision 17, nodal events, cutoff read from behaviour, `M11.C.17` and `M11.C.7`'s direction, 2026-10-11; revision 18, stress moves functioning and coaching or own practice opens the self-directed channel, 2026-10-11; revision 19, the stress floor, self-discovered perspective and perspective's steering, 2026-10-11; revision 20, the system's adjustment is a level that settles back and is not read by the estimator, and `M11.C.18` and `M11.C.20`'s mutation clauses name what carries them, 2026-10-11 and 2026-10-12; revision 21, holding a position stops the functioning exchange, 2026-10-12; revision 22, calm is relative to the person, 2026-10-12; revision 23, the estimator reads pseudo-self with its sign, 2026-10-12; revision 24, the symptom channels (Phase D B7) and `M11.C.22`'s control arm; revision 25, beliefs as a channel (B8); revision 26, the cross-person term weighted by the tie (B9); revision 27, borrowed pseudo-self settles back when the exchange stops — revisions 24 to 27 are Claude's recommendations of 2026-10-12, reviewed by the owner 2026-10-16: the owner asked for the work to proceed overnight without waiting for input; revision 28, the life course — death, income, a child's development, starting ages, acting age and the coach — applies the owner's decisions of 2026-10-13 (P13–P15), and the forms it gives them are Claude's recommendation, reviewed by the owner 2026-10-16, and the owner approved the part II plan that builds it on 2026-10-13, and it was built that day; revision 29, cutoff and focus — a held cutoff and tie-state readout for `M11.C.10`, learning from a witnessed cutoff (`M4.D.6f`), reactive and principled cutoff (`M1.B.3d`), chronic anxiety built over childhood (`M7.B.1a`), focus on a child's weakness (`M1.B.8a`) and focus steering acts (`M4.D.1g`), and `M11.C.2` read by age — applies the owner's decisions of 2026-10-13, and its forms are Claude's recommendation, reviewed by the owner 2026-10-16; its plan (§4.8) approved by the owner ("i approve proceed") and built 2026-10-14, with the review fixes in §4.8; revision 30, origin cutoff as an input (`M1.D.8a`), danger and the self-chosen principled cutoff (`M1.B.3e`), focus that locks in (`M1.B.8b`), `M11.C.10` read on ties to partners and parents at 200 seeds with a family-of-origin variant, and the danger premise `M11.C.47` — applies the owner's decisions of 2026-10-14, its forms Claude's recommendation reviewed by the owner 2026-10-16, its plan (§4.10) approved and built 2026-10-14; **revisions 24 to 30 reviewed by the owner 2026-10-16** (`docs/REVIEW_spec_revisions_24-30.md`): 81 of 85 entries approved as built, 4 changed (`M14.A`'s `channel_focus` and `tolerance` rows, `M11.C.14` restated, `M11.C.6` limit (a) restated, `M7.E.1f`'s band opened by the parents' acts); revision 31, the owner's review of revisions 24 to 30 applied — its plan (§4.11) approved by the owner 2026-10-16; part A, the documents, built 2026-10-16; part B, the code, config and records (`M11.C.14` as restated, `M7.E.1f`'s band, the criteria settings' grades), built 2026-10-16 with the owner's decisions on the version 1 premises (`M11.C.14`'s hold-back baseline, `M6.I.4`'s capacity rule for `M11.C.21`, `M11.C.23` reclassified, `M11.C.40`'s clause 2 reported) and every record regenerated once; `M11.C.21`'s reclassification and keeping the capacity rule decided by the owner 2026-10-17, the reclassification built 2026-10-17 with every record regenerated; revision 32, finishing version 1 — the version 1 status table, `M11.C.4`, `M11.C.29`, `M11.C.32` and `M11.C.22` resolved, `M11.C.7` and `M11.C.46` built, `M11.C.9` out of version 1 (for version 2), `M4.C.1c`'s nodal-event spike built, recorded mutations for `M11.C.11`, `M11.C.15` and `M11.C.39` — built 2026-10-17 under the owner's instruction "proceed using your own recommendations" and reviewed by the owner one decision at a time the same day, the nodal-event spike of `M4.C.1c` added at that review (plan §4.12); `M11.C.17` and `M11.C.6` held for a diagnosis, `M11.C.17` passing since the spike and `M11.C.6` restated, failing, accepted as a finding by the owner 2026-10-18; every record regenerated 2026-10-18; **version 1 complete**, `docs/version_1_status.md`, frozen at revision 32 and the tag `version-1`; **version 2 begins at revision 33** (version 2 plan Q9): revision 33, version 2 stage 1 — `M13.2` amended for the grid engine's retirement and `M8.5` amended so that presence decides whether a triangle is active — decided by the owner 2026-10-19 (`docs/implementation_plan_version_2.md` D1, D3) and built 2026-10-19; revision 34 — every quotation of the 1979 tapes and the Kerr–Bowen interviews paraphrased and cited, as those are ASR transcripts (`docs/proposal_asr_quotations_sp_1.md`, its §4 texts approved and its eight questions answered by the owner 2026-10-22: `M11.F.3` restated from *Family Evaluation*'s Epilogue, `M4.D`'s *Family Evaluation* quotation traced to `FE03.21`), and the stage 1 milestone review's wording fixes to `M2.A.0i`, Teodor's row, `M8`, `M11.1`, `M11.4` and `M13.1` (owner decisions D3, D4 and D6, 2026-10-21) — built 2026-10-22; nothing a run computes changed)

## Status text moved here 2026-11-11 (T-225)

Each part below stood in the named place at spec revision 58 and was replaced there by one sentence pointing to
`docs/STATUS.md`. Each is copied verbatim.

### The spec's front matter `status:` line

status: APPROVED; revision 58 (2026-11-10, wording only) wrote the owner's decisions of 2026-11-10 on the parts of revisions 51–55 that were pending review (`docs/review/2026-11-10_revisions_51_55_review_prep.md` §10): all were approved; R53-1 and R53-2 with a change, so that `M11.C.2`'s row and its version 2 note give the two mutants' numbers and say the record does not show which path carries the twelve-person pass; R55-14 to be decided again with T-209; and `M4.C.1e`'s and `M4.C.14`'s text, which revision 55 left under `M4.C.1f` and `M4.C.15`, is back under its own rules (F-1); the engine hash did not move (`d3779684dd53`). Revision 57 (2026-11-10, the version 2 definition plan's step 2) built the two changes the owner decided 2026-11-09 and held for the next batch that moves the engine hash: `M11.C.55` compares the relief predictor with the supply before the window and with chance, not with birth order, and reads the relief `relief_lead_weeks` (52) before the window rather than at its start (T-206); and `M11.C.48`'s baseline reads only uncut ties acted on by as many of their members as the cut tie, with a first cutoff that has no such tie left out of both arms and counted (`unsided_cutoffs`, T-185, the owner's Q3 (a)). The engine hash moved from `927550dfcb8a` to `d3779684dd53`; every record in scope was regenerated once on it at the plan's step 4 (2026-11-10 to 11, split across both Macs): no criterion's verdict moved, and two mutants of the Phase D mutation record did — `cutoff-blind-to-learned-value` from survived to red on `M11.C.48[phase_d]`, which meets W3, and `supply-by-birth-order` from reversed to red on `M11.C.55` (`docs/version_3_revision_57_changes.md`); the dispositions are the owner's at the plan's step 6. Revision 56 (2026-11-09, wording in `M11` only; the spec is not in the engine hash, which did not move, `927550dfcb8a`) wrote T-206's and T-208's probes into `M11.5`'s rows for `M11.C.52` and `M11.C.55` and `M11.C.52`'s criterion row, as the owner decided 2026-11-09 (relayed by another Claude session): neither pass is a finding about what its criterion names; `M11.C.55`'s two criterion changes are decided and held for the next batch that moves the engine hash, and `social_cues_enabled` stays off by default (`docs/review/2026-11-09_sc_pass_probes.md`; no rule, class or verdict changed). Revision 55 (2026-11-08, T-202), approved by the owner 2026-11-08 from the draft `docs/spec_revision_55_draft.md` with R55-Q1 and R55-Q2 as recommended, adds the social cues (`docs/proposal_social_cues.md`): a move's four signal channels (`M1.F.1c`), the cue reading, leak, attention load and cue beliefs (`M4.C.1e`, `M4.C.1f`, `M4.C.11` to `M4.C.15`, `M9.9`), the supply readout `M11.G.5`, and six composite criteria, `M11.C.50` to `M11.C.55`; all behind `social_cues_enabled`, off by default, so no existing run changed (the golden fingerprints hold); the engine hash moved from `0b363cb3186c` to `927550dfcb8a` and every record but the emergence audit and the version 2 sweep was regenerated once on it (`docs/version_3_revision_55_changes.md`); the departures from the draft, and the choices taken as recommended under the owner's overnight instruction approved by the owner 2026-11-10, are in `docs/spec_revision_log.md`. Revision 54 (2026-11-06, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) corrected `M11.5`'s note for `M11.C.42`: `M4.C.1d`'s contact is returned to its sender by a relieved receiver, not to a relieved seeker (T-199, Claude's recommendation under the owner's instruction to proceed, approved by the owner 2026-11-10, no rule, class or verdict changed); revision 53 (2026-11-06, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) restated `M11.C.2`'s mutation cell and added a sentence after its revision 31 measurement: on the twelve-person family the current mutation record has `witness-path-removed` red and `weakness-focus-and-steering-removed` surviving, the reverse of what the row said (T-171, Claude's recommendation under the owner's instruction of 2026-11-05 to proceed, approved by the owner 2026-11-10, no class and no verdict changed); revision 52 (2026-11-06, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) folded T-196's and T-197's probes into `M11.5`'s rows for `M11.C.48` and `M11.C.2` (T-198, Claude's recommendation under the owner's instruction of 2026-11-05 to proceed, approved by the owner 2026-11-10, no class changed): on the Phase B family matching on tie class detects no difference and no never-cut baseline exists; on the twelve-person family, with which child is picked held, no direction is detected over the three children; revision 51 (2026-11-05, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) wrote into `M11.5`'s rows for `M11.C.2` and `M11.C.48`, and into each criterion's row, that their within-run arms differ in a condition besides the one compared (T-194, T-195, decided by the owner 2026-11-05, no class changed): `M11.C.48`'s fail on the Phase B family is not a finding about the run before a cutoff, and `M11.C.2`'s fail on the Phase C family and pass on the twelve-person family are not separated from the children's difference in starting state; revision 50 (2026-11-05, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) wrote what carries `M11.C.48[phase_d]` into `M11.5`'s row for `M11.C.48`, the criterion's own row and its `M11.4` exception (T-180 and T-185, decided by the owner 2026-11-05, no class changed): the direction holds with all learning removed and comes in part from what the arms are made of, and the named mutant did not turn that row red; revision 49 (2026-11-05, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) took the emergence audit's survivors' wording into `M11.5`'s rows for `M11.C.15`, `M11.C.7`, `M11.C.22`, `M11.C.16`, `M11.C.27` and `M11.C.11` (T-186 to T-191, decided by the owner 2026-11-05, no class changed) and `M11.1g`'s scope sentence (T-192); revision 48 (2026-11-03, version 3's first revision, wording in `M11` only; the spec is not in the engine hash, which did not move, `0b363cb3186c`) added `M11.1g`, the emergence audit (T-182, `docs/plan_v3_emergence_audit.md`, approved by the owner 2026-11-03 with its Q1–Q7 as recommended; the plan named it `M11.1f`, an ID already held by the missing-move rule, so it is `M11.1g`); revision 47 (2026-11-02–03, after the tag `version-2`) changed `M11.C.48`'s readout (T-179, the owner's option (a) of 2026-11-02; the plan `docs/plan_t179_negative_run_contact_condition.md`, approved as written the same day): a first cutoff on a tie with no contact by its week is left out of both arms and counted (`no_contact_cutoffs`), as the baseline's uncut ties already were; the share of seeds with a matched cutoff is reported (`matched_seed`, added after learning-qa's review before the regeneration); T-177's sentence was added after the constants' `hold_gain` note; the engine hash moved from `09ca2b46c7e0` to `0b363cb3186c`, and every record but the sweep record was regenerated once on it (`docs/version_2_revision_47_changes.md`): `M11.C.48` fails with no difference rather than a reversal, and `M11.C.48[phase_d]` passes with its named mutant surviving (T-180); the owner decided both disposition rows 2026-11-03; the full sweep reran on the new engine 2026-11-03 to 2026-11-04 (T-181): only `M11.C.48`'s two keys moved, and W4 is met; revision 46 (2026-11-01, after the tag `version-2`) changed wording only: `M11.C.34`'s row and its `M11.5` row restated from T-173's two new mutants, both red (the weight fixed in the policy only; the learner off with `M4.D.1a`'s share kept): the pass does not hold without learning, and the premise limb is not shown, Claude's recommendation 2026-11-01, approved by the owner 2026-11-02 (T-178); nothing a run computes changed and the engine hash did not move (`09ca2b46c7e0`); revision 45 (2026-11-01) changed wording only, from the pre-tag milestone review's triage (the owner's answers of 2026-11-01, `docs/todo/2026-11-01_pre_tag_milestone_review.md`): revision 40's restatement of `M13`'s Phase C exit is approved (MR-22), `M5.D.3` records that the model fails it as a finding (T-158 (b)), `M5.D.5`'s coach rule is graded `[I]`, and `M11.C.34`'s row and its `M11.5` row say its pass runs through the premise share and its learned limb is untested; nothing a run computes changed and the engine hash did not move (`09ca2b46c7e0`); revision 44 (2026-10-31) built the batch from the owner's D4 and D5 of 2026-10-31 (`docs/version_2_definition_plan.md` §8): `M11.C.21`'s scripted `OVERFUNCTION` toward C1 ends at `t0` in both arms (T-161 (b)), and `M5.D.5`'s pull-up does not apply when the mover is the external agent (T-165), which retires revision 43's `coach-pull-up-removed`; the engine hash moved from `da5981f6ec0b` to `09ca2b46c7e0`, and every record was regenerated once on it: `M11.C.21` and `M11.C.17` fail (`docs/version_2_revision_44_changes.md`); the stage-end sweep reran on it, split across both Macs (2026-11-01, T-170; `docs/version_2_sweep_record.md`), and the owner decided `M11.C.21` and `M11.C.17` on their FAIL, each an accepted finding (owner 2026-10-31, `docs/version_2_dispositions.md`); revision 43 (2026-10-29) built the version 2 definition batch, each form Claude's recommendation under the owner's instruction of 2026-10-29, approved by the owner 2026-10-31 (D1): `M11.C.48`'s baseline leaves a first cutoff with no uncut tie out of both arms and counts it (T-123) and its seeds are 200 (T-163); `M11.C.34`'s row names its declared mutant (T-162), and `M11.C.11`'s (T-121), `M11.C.15`'s (T-120) and `M11.C.17`'s rows each name a mutant that removes the second path their first named mutant left, all in the Phase D mutation record; the engine hash moved from `6ce8be104767` to `da5981f6ec0b`, and every record was regenerated once on it: `M11.C.48` fails on both families and each new mutant turns its criterion red; revision 42 (2026-10-29) changed wording only: `M17.A.1` states how the sweep record shows a criterion refused at the rerun (the owner's choice of 2026-10-29, the wording approved by the owner 2026-10-31); nothing a run computes changed and the engine hash did not move (`6ce8be104767`); revision 41 (2026-10-28) built the stage 3 milestone review's triage batch (the owner's answers of 2026-10-28: T-131 (b), T-133 (b), T-145 (a), T-146; the forms Claude's recommendations under the owner's instruction of 2026-10-28, approved by the owner 2026-10-31): `M1.A.5f` (a target who would refuse the act is not a receiver; what moved is kept on `displaced_swing`), `M7.E.1f` (the parents' term leaves displaced coping out), `M5.D.4a`, `M5.F.4` and `M5.F.2c` (anger read again when a sequence's `DEFINE` is said), `M6.I.4a` (the week's start is the level at the end of the previous week), `M11.C.21`'s readout, and the register's `displaced_swing` row; the engine hash moved from `2a3b84e2d89a` to `6ce8be104767` and every record but the stage-end sweep was regenerated once on it, and the sweep was rerun on it 2026-10-29, split across both Macs (T-159); revision 40 (2026-10-28) changed wording only, from the stage 3 milestone review's triage (the owner's answers of 2026-10-28): `M5.F.4` and `M5.F.2a` and eleven other requirements paraphrased where they reused transcript phrases, `M5.F.4` states `FE04.13`'s two kinds, `M11.C.29`'s row names its plain `DISTANCE` baseline, `M13`'s Phase C exit reports `M11.C.49`'s verdict as a finding instead of requiring a pass (MR-22, as recommended, approved by the owner 2026-11-01), and the register's `bound_anxiety` row, `M16.B.2` and two pointers corrected; nothing a run computes changed and the engine hash did not move (`2a3b84e2d89a`); revision 39 (approved by the owner 2026-10-25 as `docs/spec_revision_39_draft.md`) is applied in full, in parts, each with its code: at stage 3 step 6 (2026-10-25) T-130's wording (`M1.F.6a`) and T-014's four answers (`M8`, `M8.1`, `M8.5`, `M13.1`, `M11.C.7` and its `M11.5` row, `M7.D.1a`), with `avoidance_available` removed from the code; at step 7 (2026-10-26) group C: `M1.A.5f` (displaced coping) new, `M1.A.5e`'s two edits (the exception and the `floor_held` ledger), `M1.A.4k`'s `floor_held` sentence, `M7.E.1f`'s sentence, `M6.I.4a` new, `M11.C.6`'s and `M11.C.21`'s mutation columns and their `M11.5` rows; at step 8 (2026-10-26) group F: `M5.F.4` rewritten (the demand share; the assertion threshold retired), `M5.F.2c`'s sentence, `M11.C.29`'s arm (D21), `M11.C.49` new and its `M11.5` row, and the Phase C exit condition; at step 9 (2026-10-26) group A: `M4.C.1d` (contact that relieves its receiver returns in part to its sender) new, `M4.D.3a`'s sentence (`TRIANGLE` in the oldest layer), `M10.C.1a`'s item, `M11.C.42`'s mutation column, `M11.C.42`'s and `M11.C.45`'s `M11.5` notes, `M1.C.1`'s sentence on `bound_anxiety`; at step 10 (2026-10-26) T-128: `M17.E.1` names the ratio `tie_wear_to_transfer_ratio` that the sweep draws in place of `tie_wear_rate` for a criterion whose run is longer than one slow tick, and every record was regenerated once on the final engine; revision 38 (2026-10-24) changed wording only, from the stage 2 milestone review's triage (its record of 2026-10-24 under `docs/todo/`): `M1.D.2b`'s decay and `M1.D.2c`'s reference level restated to what the code does (the owner's Q1), `M11.C.48` listed in `M11.4`'s exceptions (Q6), `M17.A.1`'s refusal placed before the rerun it refuses (MR-12), `M1.F.6a`'s source qualified, `M10.A.1`, `M10.A.2`, `M10.C.2`, two register rows and `M11.C.48`'s test names corrected; nothing a run computes changed, decided by the owner 2026-10-24; revision 37 (2026-10-23) added stage 2's detection-limit rule to `M17.A.1` and its sample rule to `M17.E.1`, wording in `M17` only, nothing a run computes changed, decided as recommended under the owner's instruction of 2026-10-22, approved by the owner 2026-10-24 (T-125); revision 36 (2026-10-22) built version 2's group G and the event sizes — `M1.D.2b`, `M1.D.2c`, `M1.F.6a`, `M7.C.1l`, `M7.D.1a`, `M11.C.48` — decided as recommended under the owner's instruction of 2026-10-22, approved by the owner 2026-10-24 (T-125); the history of every revision is in spec_revision_log.md

### This file's status paragraph

**Status: the record of every revision of `bowen_agent_model_spec_v2.md`, 4 to 58 (revision 58, the owner's decisions on the parts of revisions 51–55 pending review, with `M11.C.2`'s row restated and two misplaced blocks moved back, wording only, 2026-11-10; revision 57, `M11.C.55`'s relief predictor compared with chance and with prior supply and read before the window, and `M11.C.48`'s baseline matched on the tie's sides, the version 2 definition plan's step 2, 2026-11-10; revision 56, the owner's decisions on the social-cue probes written into `M11.5`, wording in `M11` only, relayed by another Claude session, 2026-11-09; revision 55, the social cues, behind a switch that is off by default, choices taken as recommended approved by the owner 2026-11-10, 2026-11-08; revision 54, `M11.5`'s note for `M11.C.42` names `M4.C.1d`'s relieved party correctly, wording only, approved by the owner 2026-11-10, 2026-11-06; revision 53, `M11.C.2`'s mutation cell restated to the current mutation record, wording only, approved by the owner 2026-11-10, 2026-11-06; revision 52, T-196's and T-197's probes in `M11.5`, wording only, approved by the owner 2026-11-10, 2026-11-06; revision 51, the within-run rows whose arms differ in `M11.5`, wording only, 2026-11-05; revision 50, what carries `M11.C.48[phase_d]` in `M11.5` and the criterion's row, wording only, 2026-11-05; revision 49, the emergence audit's survivors in `M11.5` and `M11.1g`'s scope, wording only, 2026-11-05; revision 48, `M11.1g`, the emergence audit, version 3's first revision, 2026-11-03; revision 47, `M11.C.48`'s readout reads both arms under one contact condition, after the tag `version-2`, 2026-11-02–03; revision 46, wording only, after the tag `version-2`, from T-173's two mutants, 2026-11-01; revision 45, wording only, from the pre-tag milestone review's triage, 2026-11-01; revision 44, the batch from the owner's D4 and D5, 2026-10-31; revision 43, the version 2 definition batch, 2026-10-29; revision 40 applied 2026-10-28, from the stage 3 milestone review's triage; revision 41, its hash-moving batch, the same day; revision 42, wording only, 2026-10-29). Moved out of the spec at revision 35, 2026-10-22; nothing a run computes changed.**

### `docs/theory/_STATUS.md`'s ▶ STATE line

> ## ▶ STATE — the corpus is closed. **Version 1 is complete (2026-10-18) and tagged `version-1` at `d62cfdc`; its spec is revision 32. Version 2 began at revision 33; stage 1 was built and its records regenerated 2026-10-19 and pushed 2026-10-20, and no verdict changed. Revision 34 (2026-10-22) changed wording only: the ASR quotations paraphrased (SP-1) and the stage 1 milestone review's wording fixes. Revision 35 (2026-10-22) moved the revision history into `spec_revision_log.md`, and the inline revision narratives of 129 bodies with it (`spec_revision_35_dispositions.md`, approved by the owner 2026-10-22); no rule changed. Revision 36 (2026-10-22, on the branch `claude/recursing-bohr-2393a1`) built version 2's group G (G1, G2) and the Holmes–Rahe event sizes — 581 unique IDs, 48 acceptance criteria — each choice decided as recommended under the owner's instruction of 2026-10-22, approved by the owner 2026-10-24 (T-125); the engine hash moved once and every record was regenerated. The stage 2 plan (`implementation_plan_version_2.md` §2) was drafted 2026-10-23 on the branch `stage-2-plan-pilot`, D8–D13 decided as recommended under the same instruction, approved by the owner 2026-10-24 (T-125). Its pilot was built the same day on that branch at spec revision 37 (`M17.A.1`'s detection limit and `M17.E.1`'s sample rule, wording only): `M11.C.16` held in 8 of 8 samples and `M11.C.42` in 0 of 8 (`version_2_sweep_record.md`), the full sweep, projected at 44 h as one run, ran instead in three batches that complete it (Phase C, part I and part II, 34 criteria, below), and `version_2_status.md` shows W1, W3 and W4 not met (D14–D16 decided as recommended, approved by the owner 2026-10-24 in T-125). Phase C's 14 directional criteria and Phase D part I's 13 were swept 2026-10-23 at 8 samples (`version_2_sweep_record.md`; part I's constant sets decided as recommended and listed in T-125, approved by the owner 2026-10-24). Revision 38 (2026-10-24) changed wording only, from the stage 2 milestone review's triage (`docs/todo/2026-10-24_stage_2_milestone_review.md`). Revision 39 (version 2 stage 3, approved by the owner 2026-10-25) is applied in full, in parts, each with its code: at step 6 (2026-10-25) T-130's wording and T-014's four answers, with `avoidance_available` removed and T-129's lint fixes; the engine hash moved from `66dcbb1e8ba5` to `f90285984f32` and no result changed. At step 7 (2026-10-26) group C: displaced coping (`M1.A.5f`), the floor-held ledger (`M1.A.5e`, `M1.A.4k`) and lent functioning returned with lost capacity (`M6.I.4a`), the spec now at 583 unique IDs; the engine hash moved to `b8e9ad1333e2` and the golden fingerprints moved; in the targeted run `M11.C.6` still fails (+0.041 ± 0.027, reported as read), `M11.C.2` passes on the Phase B family and fails on the twelve-person family, and `M11.C.21` fails (`docs/review/stage_3_step_7_criteria.md`). At step 8 (2026-10-26) group F: an I-position as a mixture of self-statement and demand by the mover's own self-channel weight (`M5.F.4`, the perspective threshold retired), `M11.C.29`'s arm and the new `M11.C.49`, the spec now at 584 unique IDs; the engine hash moved to `b819660f58b9` and the golden fingerprints moved; in the targeted run `M11.C.49` fails (family excess +2.2 ± 3.0) and `M11.C.29` fails, its genuine arm completing in 1 of 100 seeds, `M11.C.32`, `.18`, `.20` and `.33` pass, mutation-proved (`docs/review/stage_3_step_8_criteria.md`). At step 9 (2026-10-26) group A: a relieved receiver returns a share of an approach act's contact to its sender (`M4.C.1d`, `reciprocal_contact_share` 0.5, `[I]`) and `TRIANGLE` moves to layer 0 (`M4.D.3a`), the spec then at 586 unique IDs (602 unique IDs at revision 55, the social cues, T-202); the engine hash moved to `2a3b84e2d89a` and the golden fingerprints moved; in the targeted run `M11.C.42` and `M11.C.45` still fail and `M11.C.44` stops passing (T-142), `M11.C.16`, `M11.C.41` and the `M11.C.27` cells keep their verdicts (`docs/review/stage_3_step_9_criteria.md`). At step 10 (2026-10-26) T-128's named ratio was built in the sweep tool (`M17.E.1`), the engine hash did not move, and every record was regenerated once on `2a3b84e2d89a`, closing the open batch (D31): 6 of the status page's 63 rows differ from revision 38's: `M11.C.2[twelve-person family]`, `M11.C.7[one spouse over sided]`, `M11.C.10[family of origin]` and `M11.C.17` FAIL → PASS, `M11.C.44` PASS → FAIL, and `M11.C.49` new and failing (`docs/version_2_revision_39_changes.md`, `docs/version_2_status.md`); T-143 lists the mutants that no longer turn red. At step 11 (2026-10-27) the stage-end full sweep ran all 34 declared directional keys with the ratio, split across both Macs, on the same engine hash; the ratio entered 26 of them, W4 is met and T-128 is closed; `M17.E.1` stays partial until `M11.C.49`, which has no declared ranges, is swept (T-144) (`docs/version_2_sweep_record.md`, `docs/version_2_status.md`). At step 12 (2026-10-27) the reviews of stage 3's whole diff: the findings that do not move the engine hash were fixed; three that do (T-145, major: `M11.C.21`'s collapse is invisible to `M6.I.4a`; T-146; T-147) wait for the milestone review's triage batch, so the records regenerate once (Claude's recommendation, for the owner's review). The stage 3 milestone review (step 13, `docs/cycles/2026-10-27_milestone-review_v2-stage-3.md`) was triaged 2026-10-28: its wording fixes are spec revision 40, the engine hash unchanged; the owner chose T-131 (b) and T-133 (b), which with T-145–T-147 and T-149 form one hash-moving batch (`docs/todo/2026-10-28_stage_3_milestone_review.md`). That batch was built 2026-10-28 as spec revision 41 (`M1.A.5f`, `M7.E.1f`, `M5.D.4a`, `M5.F.4`, `M5.F.2c`, `M6.I.4a`, `M11.C.21`'s readout, the register's `displaced_swing`; T-148's generated `M11.C.16` sentences): the engine hash moved once, from `2a3b84e2d89a` to `6ce8be104767`, and every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_41_changes.md`). Four Phase D verdicts changed: `M11.C.21`, `M11.C.34` and `M11.C.7[joint over one spouse]` now pass, and `M11.C.7[one spouse over sided]` fails; `M11.C.44` fails at `learning_rate` 0.1 in the Phase C sweep record; `M11.C.34` has no mutant that turns it red (T-162). The stage-end sweep was rerun on the new hash 2026-10-29, split across both Macs (T-159): 33 of 34 keys have a fraction (`docs/version_2_sweep_record.md`), and `M11.C.48` is refused at the rerun, because it fixes 100 seeds of its own where its sample 2 needed 200 (`M17.A.1`; spec revision 42, wording only, records it; T-163). Revision 43 (2026-10-29 to 30, the version 2 definition batch; Claude's recommendations under the owner's instruction to proceed, approved by the owner 2026-10-31): `M11.C.48` leaves a first cutoff with no uncut tie out of both arms and runs 200 seeds (T-123, T-163), and `M11.C.11`'s, `M11.C.15`'s, `M11.C.17`'s and `M11.C.34`'s rows each name a mutant that turns them red; T-161 was built and withdrawn. The engine hash moved from `6ce8be104767` to `da5981f6ec0b` and every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_43_changes.md`): `M11.C.48` now fails on both families. The stage-end sweep reran on it 2026-10-30, split across both Macs (T-167): only `M11.C.48` and `M11.C.48[phase_d]` moved, each 0 of 8 and neither refused, and `docs/version_2_status.md` has W2, W3 and W4 met, W1 unmet on five rows that wait for the owner. The owner decided D1–D6 on 2026-10-31 (`docs/version_2_definition_plan.md` §8). Revision 44 (2026-10-31, the owner's D4 and D5, `docs/version_2_definition_plan.md` §8): `M11.C.21`'s scripted `OVERFUNCTION` ends at `t0` in both arms (T-161 (b)), and `M5.D.5`'s pull-up does not apply when the mover is the external agent (T-165), which retires revision 43's `coach-pull-up-removed`. The engine hash moved from `da5981f6ec0b` to `09ca2b46c7e0` and every record but the stage-end sweep was regenerated once on it on Mac Mini1 (`docs/version_2_revision_44_changes.md`): `M11.C.21` and `M11.C.17` now fail, and no other ensemble verdict changed. The stage-end sweep reran on it, split across both Macs (2026-11-01, T-170), and the owner decided both rows on their FAIL, each an accepted finding (2026-10-31); W1 to W4 are met. W5 and W8 were signed off by the owner 2026-11-01 (`docs/version_2_definition_plan.md` §5, `docs/REVIEW_version_2_outputs.md`), W6 and W7 hold on the last commit, and T-151 pins `ruff` and bounds NumPy. The owner chose a milestone review before the tag (2026-11-01); it ran the same day (`docs/cycles/2026-11-01_milestone-review_v2-pre-tag.md`) and its triage is spec revision 45, wording only, with MR-22 approved (`docs/todo/2026-11-01_pre_tag_milestone_review.md`). Version 2 is complete: the owner tagged `version-2` at `8c4e0bf` on 2026-11-01 (spec revision 45, engine hash `09ca2b46c7e0`; CI green on Python 3.11–3.13). Spec revision 46 (2026-11-01, after the tag) changed wording only: `M11.C.34`'s row and its `M11.5` row restated from T-173's two mutants, Claude's recommendation approved by the owner 2026-11-02. Spec revision 47 (2026-11-02–03, T-179, the owner's option (a)) reads both arms of `M11.C.48` under one contact condition: a first cutoff on a tie with no contact by its week is left out and counted. The engine hash moved from `09ca2b46c7e0` to `0b363cb3186c` and every record but the sweep record was regenerated once on it (`docs/version_2_revision_47_changes.md`): `M11.C.48` fails with no difference, and `M11.C.48[phase_d]` passes with its named mutant surviving (T-180); the full sweep reran on it 2026-11-03 to 2026-11-04, split across both Macs (T-181): only `M11.C.48`'s two keys moved against revision 44's sweep, and W4 is met. Version 3 began 2026-11-03: spec revision 48 adds `M11.1g`, the emergence audit (T-182, `docs/plan_v3_emergence_audit.md`); its tool is built and step 4 run (`docs/emergence_audit_record.md`, 2026-11-04): both controls hold, and L0 on the 13 in-scope rows leaves 10 surviving with learning off, `M11.C.48[phase_d]` among them (T-180), while `M11.C.34`, `M11.C.10[family of origin]` and `M11.C.2[twelve-person family]` go red; its carriers were run 2026-11-04 (T-182 step 6, stage `carriers`, 113 joint mutants): nine survivors have at least one carrier and `M11.C.48[phase_d]` has none among its seven; the nine T-items for the ten survivors (T-185 to T-193, 2026-11-04): T-186 to T-193 decided by the owner 2026-11-05, and spec revision 49 (2026-11-05, wording in `M11` only) wrote T-186 to T-191 into `M11.5` and `M11.1g`'s scope (T-192); T-180 and T-185 decided by the owner 2026-11-05, wording only, and spec revision 50 (2026-11-05, wording in `M11` only) wrote into `M11.5` and `M11.C.48`'s row that `M11.C.48[phase_d]`'s direction comes in part from what its arms are made of, not from learning; L1–L4 were not run, and the owner closed T-182 2026-11-05 without them; T-194 (2026-11-05, read only) found four within-run rows whose arms differ in a condition besides the one compared (`M11.C.48` on the Phase B family, both rows of `M11.C.2`, and `M11.C.11`'s return limb by design), and the owner decided them: wording at the next revision (T-195), two probes (T-196, T-197), `M11.C.11` reviewed; spec revision 51 (2026-11-05, wording in `M11` only) wrote T-195 into `M11.5` and the two criteria's rows, ahead of the probes (Claude's recommendation under the owner's instruction to proceed, approved by the owner 2026-11-10); T-196's probe (2026-11-05) detected no difference on the Phase B family under each matching tried on the unmodified engine, T-197's probe (2026-11-05, 600 seeds) found that with which child is picked held `M11.C.2[twelve-person family]`'s direction is not detected over the three children, and between the two children born into the run one remains with their early state held, at the edge of detection; spec revision 52 (2026-11-06, wording in `M11` only, T-198, approved by the owner 2026-11-10) folded both into `M11.5`; spec revision 53 (2026-11-06, wording in `M11` only, T-171, approved by the owner 2026-11-10) restated `M11.C.2`'s mutation cell to the current record, and five version 2 notes state the current cause where version 1's disposition text describes an earlier one; spec revision 54 (2026-11-06, wording in `M11` only, T-199, approved by the owner 2026-11-10) corrected `M11.5`'s note for `M11.C.42` to say `M4.C.1d`'s contact is returned to its sender by a relieved receiver; spec revision 58 (2026-11-10, wording only) wrote the owner's decisions of 2026-11-10 on the parts of revisions 51–55 that were pending review (`docs/review/2026-11-10_revisions_51_55_review_prep.md` §10): all were approved; R53-1 and R53-2 with a change, so that `M11.C.2`'s row and its version 2 note give the two mutants' numbers and say the record does not show which path carries the twelve-person pass; R55-14 to be decided again with T-209; and `M4.C.1e`'s and `M4.C.14`'s text, which revision 55 left under `M4.C.1f` and `M4.C.15`, is back under its own rules (F-1); the engine hash did not move (`d3779684dd53`); spec revision 57 (2026-11-10, the version 2 definition plan's step 2) built the two changes the owner decided 2026-11-09 and held for the next batch that moves the engine hash — `M11.C.55`'s relief predictor compared with the supply before the window and with chance, not with birth order, and read `relief_lead_weeks` (52) before the window (T-206), and `M11.C.48`'s baseline read on the uncut ties acted on by as many of their members as the cut tie, with a first cutoff that has no such tie left out of both arms and counted (`unsided_cutoffs`, T-185, the owner's Q3 (a)) — and the engine hash moved from `927550dfcb8a` to `d3779684dd53`, after which every record in scope was regenerated once on it at the plan's step 4 (2026-11-10 to 11, split across both Macs): no criterion's verdict moved, and two mutants of the Phase D mutation record did — `cutoff-blind-to-learned-value` from survived to red on `M11.C.48[phase_d]`, which meets W3, and `supply-by-birth-order` from reversed to red on `M11.C.55` (`docs/version_3_revision_57_changes.md`); the dispositions are the owner's at the plan's step 6; spec revision 56 (2026-11-09, wording in `M11` only) wrote T-206's and T-208's probes into `M11.5`'s rows for `M11.C.52` and `M11.C.55` (`docs/review/2026-11-09_sc_pass_probes.md`), as the owner decided 2026-11-09: neither pass is a finding about what its criterion names, `M11.C.55`'s two criterion changes are held for the next batch that moves the engine hash, and `social_cues_enabled` stays off by default; the engine hash did not move (`927550dfcb8a`); spec revision 55 (2026-11-08, T-202) added the social cues (`M1.F.1c`, `M4.C.1e`, `M4.C.1f`, `M4.C.11` to `M4.C.15`, `M9.9`, `M11.G.5`, `M11.C.50` to `M11.C.55`), all behind `social_cues_enabled`, off by default, so no existing run changed; the engine hash moved from `0b363cb3186c` to `927550dfcb8a` and every record but the emergence audit and the version 2 sweep was regenerated once on it (`docs/version_3_revision_55_changes.md`); its choices taken as recommended under the owner's overnight instruction were approved by the owner 2026-11-10 (`docs/spec_revision_log.md`); switching the cues on by default is the owner's later decision; the open items are in `TODO.md`. Work goes on `main` (owner, 2026-10-21).**

### `README.md`'s Status paragraph

**Version 1 is complete and frozen** at spec revision 32 and the tag `version-1` (2026-10-19). **Version 2 is complete** at spec revision 45 and the tag `version-2` (`8c4e0bf`, 2026-11-01); spec revision 46 (2026-11-01, after the tag) changed wording only: `M11.C.34`'s row and its `M11.5` row restated from T-173's two mutants, Claude's recommendation approved by the owner 2026-11-02. Spec revision 48 (2026-11-03, version 3's first revision, wording in `M11` only; the engine hash did not move) adds `M11.1g`, the emergence audit (T-182): its tool is built and L0 run on all 13 in-scope rows, 10 of which survive with learning off, and the carriers of those 10 run: nine have at least one, `M11.C.48[phase_d]` none (`docs/emergence_audit_record.md`). Spec revision 58 (2026-11-10, wording only) wrote the owner's decisions of 2026-11-10 on the parts of revisions 51–55 that were pending review (`docs/review/2026-11-10_revisions_51_55_review_prep.md` §10): all were approved; R53-1 and R53-2 with a change, so that `M11.C.2`'s row and its version 2 note give the two mutants' numbers and say the record does not show which path carries the twelve-person pass; R55-14 to be decided again with T-209; and `M4.C.1e`'s and `M4.C.14`'s text, which revision 55 left under `M4.C.1f` and `M4.C.15`, is back under its own rules (F-1); the engine hash did not move (`d3779684dd53`). Spec revision 57 (2026-11-10, the version 2 definition plan's step 2) built the two changes the owner decided 2026-11-09 and held for the next batch that moves the engine hash: `M11.C.55` compares the relief predictor with the supply before the window and with chance, not with birth order, and reads the relief `relief_lead_weeks` (52) before the window rather than at its start (T-206); and `M11.C.48`'s baseline reads only uncut ties acted on by as many of their members as the cut tie, with a first cutoff that has no such tie left out of both arms and counted (`unsided_cutoffs`, T-185, the owner's Q3 (a)). The engine hash moved from `927550dfcb8a` to `d3779684dd53`; every record in scope was regenerated once on it at the plan's step 4 (2026-11-10 to 11, split across both Macs): no criterion's verdict moved, and two mutants of the Phase D mutation record did — `cutoff-blind-to-learned-value` from survived to red on `M11.C.48[phase_d]`, which meets W3, and `supply-by-birth-order` from reversed to red on `M11.C.55` (`docs/version_3_revision_57_changes.md`); the dispositions are the owner's at the plan's step 6. Spec revision 56 (2026-11-09, wording in `M11` only) wrote T-206's and T-208's probes into `M11.5`'s rows for `M11.C.52` and `M11.C.55` (`docs/review/2026-11-09_sc_pass_probes.md`), as the owner decided 2026-11-09: neither pass is a finding about what its criterion names, `M11.C.55`'s two criterion changes are held for the next batch that moves the engine hash, and `social_cues_enabled` stays off by default; the engine hash did not move (`927550dfcb8a`). Spec revision 55 (2026-11-08, T-202) adds the social cues: a move's four signal channels, the cue reading, leak, attention load and cue beliefs, the supply readout `M11.G.5` and six composite criteria (`M11.C.50` to `M11.C.55`), all behind `social_cues_enabled`, off by default, so no existing run changed; the engine hash moved from `0b363cb3186c` to `927550dfcb8a` and the records were regenerated once on it (`docs/version_3_revision_55_changes.md`); switching the cues on by default is the owner's later decision. Spec revision 54 (2026-11-06, wording in `M11` only; the engine hash did not move; approved by the owner 2026-11-10) corrects `M11.5`'s note for `M11.C.42`: `M4.C.1d`'s contact is returned to its sender by a relieved receiver (T-199). Spec revision 53 (2026-11-06, wording in `M11` only; the engine hash did not move; approved by the owner 2026-11-10) restates `M11.C.2`'s mutation cell to the current record: on the twelve-person family `witness-path-removed` turns the pass red and `weakness-focus-and-steering-removed` does not; five version 2 notes state the current cause where version 1's disposition text describes an earlier one (T-171). Spec revision 52 (2026-11-06, wording in `M11` only; the engine hash did not move; approved by the owner 2026-11-10) folds T-196's and T-197's probes into `M11.5`: on the Phase B family `M11.C.48`'s fail stays no difference when matched on tie class, and on the twelve-person family `M11.C.2`'s pass is not separated from which child is picked (T-198). Spec revision 51 (2026-11-05, wording in `M11` only; the engine hash did not move) writes into `M11.5` that `M11.C.48` on the Phase B family and both rows of `M11.C.2` compare arms that differ in a condition besides the one compared (the tie types in the baseline; the two children's starting state and birth order), so `M11.C.48`'s fail is not a finding about the run before a cutoff, `M11.C.2`'s fail on the Phase C family is not a finding about projection alone, and its pass on the twelve-person family is not separated from that difference (T-194, T-195). Spec revision 50 (2026-11-05, wording in `M11` only; the engine hash did not move) writes what carries `M11.C.48[phase_d]` into `M11.5` and the criterion's row: its direction holds with all learning off and comes in part from what its arms are made of (how many members act on the tie, and who cuts), and, since it passes with learning removed, its named mutant did not turn it red (T-180, T-185). Spec revision 49 (2026-11-05, wording in `M11` only; the engine hash did not move) writes the owner's decisions on the audit's survivors into `M11.5`'s rows (T-186 to T-191, no class changed) and states `M11.1g`'s scope for a mixed criterion with only premise limbs (T-192). Spec revision 47 (2026-11-02–03, T-179, the owner's option (a)) reads both arms of `M11.C.48` under one contact condition: a first cutoff on a tie with no contact by its week is left out and counted. The engine hash moved from `09ca2b46c7e0` to `0b363cb3186c` and every record but the sweep record was regenerated once on it (`docs/version_2_revision_47_changes.md`): `M11.C.48` fails with no difference, and `M11.C.48[phase_d]` passes with its named mutant surviving (T-180); the full sweep reran on it 2026-11-03 to 2026-11-04, split across both Macs (T-181): only `M11.C.48`'s two keys moved against revision 44's sweep, and W4 is met. Where each criterion stood at the tag is in `docs/version_1_status.md`. Where each stands now is in `docs/version_2_status.md`. **Version 2** (`docs/version_2_plan.md`) began at revision 33: stage 1, one engineering batch with no new rule (the grid engine retired, exact float totals, the act classes in config, the Phase D records cached), was built and every record regenerated 2026-10-19 (`docs/implementation_plan_version_2.md` §1.10); no verdict changed (`docs/version_2_stage_1_changes.md`). Revision 34 (2026-10-22) changed wording only: the quotations of the 1979 tapes and the Kerr–Bowen interviews, which are ASR transcripts, are paraphrased and cited (SP-1), and the stage 1 milestone review's wording fixes are made; nothing a run computes changed. The paragraphs below record each phase as it was built. The status page, `docs/version_2_status.md`, says where each criterion stands now. Revision 35 (2026-10-22) moved the spec's revision history into `docs/spec_revision_log.md`, and the inline revision narratives of 129 requirement bodies with it; no rule changed. The owner approved its dispositions (`docs/spec_revision_35_dispositions.md`) on 2026-10-22. Revision 36 (2026-10-22, on the branch `claude/recursing-bohr-2393a1`, since merged into `main`) built version 2's group G and the Holmes–Rahe event sizes, each choice made as recommended under the owner's instruction of 2026-10-22 and approved by the owner 2026-10-24 (T-125). Every record was regenerated once on 2026-10-23 (`docs/version_2_revision_36_changes.md`). Revision 37 (2026-10-23, on the branch `stage-2-plan-pilot`) added stage 2's detection-limit rule and sample rule to `M17.A.1` and `M17.E.1`; nothing a run computes changed. Stage 2's constant sweep ran 2026-10-23 and 2026-10-24 over 34 directional criteria, split across two Macs (`docs/two_mac_sweep.md`). Revision 38 (2026-10-24) changed wording only, from the stage 2 milestone review's triage (`docs/todo/2026-10-24_stage_2_milestone_review.md`); nothing a run computes changed. Revision 39 (version 2 stage 3, approved by the owner 2026-10-25) is applied in full, in parts, each with its code: at step 6 (2026-10-25) T-130's wording and T-014's four answers, the engine hash moved to `f90285984f32` and no result changed; at step 7 (2026-10-26) group C, displaced coping, the floor-held ledger and lent functioning returned with lost capacity, which moved the hash to `b8e9ad1333e2` and leaves `M11.C.6` failing in its targeted run; at step 8 (2026-10-26) group F, an I-position as a mixture of self-statement and demand by the mover's level and the new `M11.C.49`, which moved the hash to `b819660f58b9` and leaves `M11.C.49` and `M11.C.29` failing in its targeted run; at step 9 (2026-10-26) group A, contact returned to the sender by a relieved receiver and `TRIANGLE` placed with distance, which moved the hash to `2a3b84e2d89a` and leaves `M11.C.42` and `M11.C.45` failing and `M11.C.44` no longer passing in its targeted run; at step 10 (2026-10-26) the sweep's named ratio (T-128), with the hash unchanged, and every record regenerated once: `M11.C.2[twelve-person family]`, `M11.C.7[one spouse over sided]`, `M11.C.10[family of origin]` and `M11.C.17` now pass, `M11.C.44` and the new `M11.C.49` fail (`docs/version_2_revision_39_changes.md`). At step 11 (2026-10-27) the stage-end sweep ran all 34 declared directional keys with `M17.E.1`'s named ratio, split across both Macs; the ratio entered the 26 whose run is longer than 52 fast ticks, and nothing a run computes changed (`docs/version_2_sweep_record.md`, `docs/two_mac_sweep.md`). The stage 3 milestone review (`docs/cycles/2026-10-27_milestone-review_v2-stage-3.md`) was triaged 2026-10-28 (`docs/todo/2026-10-28_stage_3_milestone_review.md`): its wording fixes are spec revision 40, with the engine hash unchanged, and its hash-moving fixes are spec revision 41. Revision 41 was built the same day: a target who would refuse a displaced act is not its receiver, and what displaced coping moved is kept on its own ledger and left out of the parents' term of a child's development; anger is read again when an I-position's `DEFINE` is said; lent functioning returns in the week a scripted drop falls into; the engine no longer imports the policy. The engine hash moved once, from `2a3b84e2d89a` to `6ce8be104767`, and every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_41_changes.md`), and the stage-end sweep was rerun on it 2026-10-29, split across both Macs (T-159): 33 of its 34 keys have a fraction, and `M11.C.48` is refused at the rerun, because it fixes 100 seeds of its own where a sample needed 200 (`M17.A.1`; spec revision 42, wording only; T-163). Four Phase D verdicts changed: `M11.C.21`, `M11.C.34` and `M11.C.7[joint over one spouse]` now pass, and `M11.C.7[one spouse over sided]` fails; `M11.C.44` fails at `learning_rate` 0.1 in the Phase C sweep record; `M11.C.34` has no mutant that turns it red (T-162). Revision 43 (2026-10-29 to 30, the version 2 definition batch; Claude's recommendations under the owner's instruction to proceed, approved by the owner 2026-10-31): `M11.C.48` leaves a first cutoff with no uncut tie out of both arms and runs 200 seeds (T-123, T-163), and `M11.C.11`'s, `M11.C.15`'s, `M11.C.17`'s and `M11.C.34`'s rows each name a mutant that turns them red; T-161 was built and withdrawn. The engine hash moved from `6ce8be104767` to `da5981f6ec0b` and every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_43_changes.md`): `M11.C.48` now fails on both families. The stage-end sweep reran on it 2026-10-30, split across both Macs (T-167): every key has a fraction, and `docs/version_2_status.md` has W2, W3 and W4 met, W1 unmet on five rows that wait for the owner. Revision 44 (2026-10-31, the owner's D4 and D5, `docs/version_2_definition_plan.md` §8): `M11.C.21`'s scripted `OVERFUNCTION` ends at `t0` in both arms (T-161 (b)), and `M5.D.5`'s pull-up does not apply when the mover is the external agent (T-165), which retires revision 43's `coach-pull-up-removed`. The engine hash moved from `da5981f6ec0b` to `09ca2b46c7e0` and every record but the stage-end sweep was regenerated once on it on Mac Mini1 (`docs/version_2_revision_44_changes.md`): `M11.C.21` and `M11.C.17` now fail, and no other ensemble verdict changed. The stage-end sweep then reran on it, split across both Macs (2026-11-01, T-170), and the owner decided both rows on their FAIL, each an accepted finding (2026-10-31); `docs/version_2_status.md`'s W1 to W4 are met. W5 and W8 were signed off by the owner 2026-11-01 (`docs/version_2_definition_plan.md` §5, `docs/REVIEW_version_2_outputs.md`), W6 and W7 hold on the last commit, and T-151 pins `ruff` and bounds NumPy.

### `docs/REVIEWER_READING_LIST.md` §8's "Fixed since this list was first drafted" entries

**Fixed since this list was first drafted:**

- 2026-10-22, spec revision 34: the spec, the explainer, the ledger and `agent_model_proposal.html` quoted the two
  speech-recognition sources verbatim. Each quotation is now a paraphrase with its citation
  ([<proposal_asr_quotations_sp_1.md>](<proposal_asr_quotations_sp_1.md>)); `decisions_for_approval.md` and
  `proposal_rev11_emergence.md` keep theirs under a frozen-record note. The spec wording held for revision 34 was fixed
  with it: `M11.4`'s count of exceptions, the "four" callers of the live-positions predicate in M8 and `M13.1` (three
  exist), `M2.A.0i` on Dr Halim, Teodor's "awaiting owner review", and the closing clause of the spec's status line.
- 2026-10-19 and 2026-10-20, on `plan-phase-b`: README described the retired grid engine as running; the checklist
  named an old spec revision; `_STATUS.md` said version 2 was not approved; the explainer's front matter had an old
  date; `requirements.txt` listed packages nothing imports.
- 2026-10-20: the fam-diag export ([review/phase_c_famdiag_seed7.json](review/phase_c_famdiag_seed7.json)) still named
  spec revision 32; it was regenerated, and a test now fails when it is out of date, as the trace and chart tests
  already did.
- 2026-10-20: tests now fail when a document restates a spec revision, a repo path or a review status that has changed
  ([plan_doc_claim_tests.md](plan_doc_claim_tests.md)). They found two proposals whose status lines still read "DRAFT"
  after the owner had decided every question, and three checklist labels; all were fixed.
- 2026-10-20: [spec_coverage.md](spec_coverage.md) read only the Phase C records and was titled "after Phase C". Part A
  of its plan changed the tool to read every ensemble and mutation record, name each with its hash, quote the owner's
  version 1 dispositions, and say "no test named for it" where it gave a bare phase.
- 2026-10-20: an ID marked "not done, no test named for it; its module was built in Phase C" (or D) was untested by
  name, not unbuilt. Part B of [plan_spec_coverage_phase_d.md](plan_spec_coverage_phase_d.md) gave each of those 165
  IDs, and each of the 74 earlier overrides, a judgment — the test that verifies it, *partial* with what is missing, or
  *not done* with the reason — which the owner reviewed group by group. The overrides file is now
  `tools/spec_coverage_overrides.json`.
- 2026-10-21: GitHub's default branch `main` stopped at spec revision 11, and this list and the README told a
  reviewer to avoid it. `main` was fast-forwarded to `plan-phase-b`, and both documents now point to `main`.
- 2026-10-21: the stage 1 milestone review's wording findings outside the spec. This list's entries for the criterion
  config files, the stage 1 comparison page and version 2's stages; the checklist's status for the cutoff decision;
  stale lines in `_STATUS.md` and the version 1 review guide; and the explainer's withdrawn "eight to ten generations"
  target and its grade for the one-year slow tick.
- 2026-10-24: the stage 2 milestone review's wording findings (`cycles/2026-10-24_milestone-review_v2-stage-2.md`;
  triage in `todo/2026-10-24_stage_2_milestone_review.md`). Spec revision 38: `M1.D.2b` and `M1.D.2c` restated to
  the code, `M11.C.48` in `M11.4`'s exceptions, and corrections in `M1.F.6a`, `M10` and the register. Outside the
  spec: the explainer's passages on `REDUCE_CUTOFF` and the cutoff's end, this list's status line and body, the
  checklist's labels, `_STATUS.md`'s state block, README's status page, and the two-Mac how-to.
- 2026-10-25: stage 3 step 6. `config/bowen/event_sizes.md` no longer calls its values unchecked, and four item
  names follow Holmes and Rahe's Table 3 (T-130); the spec's `M8` preamble, `M8.1`, `M8.5`, `M13.1`, `M11.C.7` and
  `M7.D.1a` state T-014's answers (spec revision 39, part 3); the explainer's §11.4, §11.5 and §13.1 follow them.
- 2026-10-26: stage 3 step 7, group C (spec revision 39, part 1). The spec's new `M1.A.5f` (displaced coping) and
  `M6.I.4a` (lent functioning returned with lost capacity), `M1.A.5e`'s floor-held ledger, `M1.A.4k`, `M7.E.1f`, the
  register and `M11.C.6`'s and `M11.C.21`'s rows; `config/bowen/stress_response.md`'s new *Displacing* table; the
  explainer's stress and pseudo-self passages. The targeted run's pages are `review/stage_3_step_7_criteria.md` and
  `review/stage_3_step_7_c2_mutants.md`; the unit mutation proofs `review/stage_3_unit_mutation_gate.md`.
- 2026-10-26: stage 3 step 8, group F (spec revision 39, part 2). The spec's rewritten `M5.F.4` (an I-position's
  demand share `1 − w`; the perspective threshold retired), `M5.F.2c`'s sentence, `M11.C.29`'s arm and the new
  `M11.C.49` with its `M11.5` row; `config/bowen/criteria.md`'s two rows and `script_phase_b.md`; the explainer's
  §5.6, §11.3 and §19.4. The targeted run's page is `review/stage_3_step_8_criteria.md`; the unit mutation proofs
  `review/stage_3_unit_mutation_gate.md`.
- 2026-10-26: stage 3 step 9, group A (spec revision 39, part 2). The spec's new `M4.C.1d` (contact returned to the
  sender by a relieved receiver), `M4.D.3a`'s sentence, `M1.C.1`'s, `M10.C.1a`'s item, `M11.C.42`'s mutation column,
  the `M11.5` notes for `M11.C.42` and `M11.C.45`, and the register's `acute_anxiety`, `felt_contact` and base appraisal
  rows; `config/bowen/event_kinds.md` (`TRIANGLE` at layer 0) and `constants.md`'s `reciprocal_contact_share`; the
  explainer's §5.2, §19.2 and §19.4. The targeted run's page is `review/stage_3_step_9_criteria.md`; the unit
  mutation proofs `review/stage_3_unit_mutation_gate.md`.
- 2026-10-26: stage 3 step 10, the batch's last commit (spec revision 39, part 3, T-128). `M17.E.1`'s sentence on the
  named ratio, `config/sweep/sweep.md`'s `## Named ratios`, and every record regenerated once on `2a3b84e2d89a`. What
  moved is in `version_2_revision_39_changes.md`; each criterion's status beside revision 38's in `version_2_status.md`.
- 2026-10-27: stage 3 step 12, the reviews of stage 3's whole diff. No rule and no record changed; tests added for
  `M6.I.4a`'s lenders and caps. Known and deferred to the milestone review's triage: T-145 (`M11.C.21`'s collapse falls
  between weeks, so `M6.I.4a` never sees it), T-146 and T-147, each moving the engine hash.
- 2026-10-28: the stage 3 milestone review's triage batch (spec revision 41; revision 40, the same day, changed
  wording only). The spec's `M1.A.5f` (a target who would refuse the act is not a receiver; the `displaced_swing`
  ledger), `M7.E.1f` (the parents' term net of it), `M5.D.4a`, `M5.F.4` and `M5.F.2c` (anger read again at `DEFINE`),
  `M6.I.4a` (the week's start at the previous week's end), `M11.C.21`'s readout, and the register's `displaced_swing`
  row; the explainer follows them. Every record but the stage-end sweep regenerated once on `6ce8be104767`; what moved
  is in `version_2_revision_41_changes.md`. `phase_c_completion_report.md` §11's sentences on `M11.C.16`, its two
  `M11.C.16` rows and the spec's `M11.5` row are generated from the mutant table (T-148). Left open: the stage-end
  sweep (T-159) and `M5.D.3` (T-158).
- 2026-10-29: the stage-end sweep rerun on `6ce8be104767` (T-159), split across both Macs after a cross-check (490
  entries equal): 33 of 34 keys have a fraction in `version_2_sweep_record.md`; `M11.C.48` is refused at the rerun,
  because it fixes 100 seeds of its own where its sample 2 needed 200 (`M17.A.1`), and the record shows it so (spec
  revision 42, wording only, the sentence pending the owner's review; T-163 raises its count with the next batch that
  moves the hash). `version_2_status.md`'s W4 is unmet on `M11.C.48` alone.
- 2026-10-30: the version 2 definition batch (spec revision 43, Claude's recommendations under the owner's instruction
  to proceed, pending the owner's review). `M11.C.48` leaves an unmatched first cutoff out of both arms and runs 200
  seeds (T-123, T-163); four Phase D mutants named in `M11.C.11`'s, `M11.C.15`'s, `M11.C.17`'s and `M11.C.34`'s rows.
  T-161 was built and withdrawn (its record has both forms for the owner). Every record but the stage-end sweep
  regenerated once on `da5981f6ec0b`; what moved is in `version_2_revision_43_changes.md`. `M11.C.48` fails on both
  families (an accepted finding, pending the owner); every new mutant is red, so W3 is met.
- 2026-10-31: the owner reviewed version 2's definition, step 7 (`version_2_definition_plan.md` §8): D1–D6 each
  taken as recommended. Revisions 41–43 approved; `M11.C.48`, `M11.C.48[phase_d]` and `M11.C.49` accepted as
  findings; `M11.C.34`'s pass reviewed; T-158 (b) kept as a finding. D4 (T-161 (b)) and D5 (T-165) move the engine
  hash and go in spec revision 44, after which `M11.C.21` and `M11.C.17` are decided again.
- 2026-10-31: spec revision 44, the owner's D4 and D5. `M11.C.21`'s scripted `OVERFUNCTION` ends at `t0` in both
  arms (T-161 (b)); `M5.D.5`'s pull-up does not apply when the mover is the external agent (T-165), and revision 43's
  `coach-pull-up-removed` is retired. Every record but the stage-end sweep regenerated once on `09ca2b46c7e0` (Mac
  Mini1); what moved is in `version_2_revision_44_changes.md`. `M11.C.21` and `M11.C.17` fail.
- 2026-11-01: the stage-end sweep reran on `09ca2b46c7e0`, split across both Macs (T-170): `M11.C.17` holds 3 of 8
  samples and `M11.C.21` 0 of 8. The owner decided both rows on their FAIL, each an accepted finding (2026-10-31,
  `version_2_dispositions.md`). `version_2_status.md`: W1 to W4 met.
- 2026-11-01: W5 to W8. The owner signed off the results of stage 3's groups C, F and A (W5; none moved its target
  criteria the way its proposal expected, each recorded as measured) and the outputs' framing (W8,
  `REVIEW_version_2_outputs.md`); CI is green on the last commit (W7) and T-151 pins `ruff` and bounds NumPy.
- 2026-11-02, after the tag: T-176 traced `M11.C.48`'s reversal to its readout, which counts an uncut tie only if it
  had a contact by the cutoff's week but counts a cut tie with none at a run of 0 (`review/t176_negative_run_trace.md`).
  The owner restated both disposition rows; whether the readout should change is T-179. No rule changed and the
  engine hash did not move.
- 2026-11-02: T-179, the owner chose option (a): a first cutoff on a tie with no contact by its week is left out of both
  arms and counted. The owner approved the plan (`plan_t179_negative_run_contact_condition.md`) as written the same day;
  built as spec revision 47 (below).
- 2026-11-03: spec revision 47 built (T-179, with T-177's sentence). The engine hash moved from `09ca2b46c7e0` to
  `0b363cb3186c`; every record but the sweep record was regenerated once on it, split across both Macs
  (`version_2_revision_47_changes.md`). `M11.C.48` fails with no difference (its interval contains zero), not the
  reversal; `M11.C.48[phase_d]` passes, but its named mutant `cutoff-blind-to-learned-value` survives, so the pass is
  not shown to come from the learned value (T-180). No other verdict moved. The owner decided both disposition rows
  (2026-11-03) and chose to sweep only `M11.C.48`'s two keys on the new engine, into the cache: the sweep record is
  stale until the full sweep reruns (T-181), and `version_2_status.md` shows W4 unmet until then.
- 2026-11-04: the full sweep reran on revision 47's engine (T-181), split across both Macs: only `M11.C.48`'s two
  keys moved (`M11.C.48` 3 of 8 held, `M11.C.48[phase_d]` 8 of 8), and `version_2_status.md` shows W4 met.
- 2026-11-05: spec revision 49, wording in `M11` only: the owner's decisions on the emergence audit's survivors
  (T-186 to T-191, no class changed) written into `M11.5`'s rows, and `M11.1g`'s scope sentence (T-192). The engine
  hash did not move (`0b363cb3186c`).
- 2026-11-05: spec revision 50, wording in `M11` only (T-180, T-185, the owner's decision): `M11.C.48[phase_d]` passes
  with all learning off, and T-185's trace and probe found its direction comes in part from what its arms are made of (a cut
  tie is more often one both members act on; the cutter's other ties run longer), not from `CUTOFF`'s learned value.
  `M11.5`'s row, the criterion's row and its mutation clause say so; the pass stays reviewed and is not a finding about
  learning. The engine hash did not move (`0b363cb3186c`).
- 2026-11-05: T-182, the emergence audit, closed. T-194's read-only check found four within-run rows whose arms differ
  in a condition besides the one compared: `M11.C.48` on the Phase B family, `M11.C.2` on the Phase C family,
  `M11.C.2[twelve-person family]`, and `M11.C.11`'s return limb (by design). T-196 and T-197 are the probes. Nothing ran
  and the engine hash did not move (`0b363cb3186c`).
- 2026-11-05: spec revision 51, wording in `M11` only (T-195, the owner's decision on T-194): `M11.5`'s rows and the
  criteria's rows say that `M11.C.48`'s fail on the Phase B family is not a finding about the run before a cutoff (its
  arms are unmatched as `[phase_d]`'s are, and its baseline mixes tie types and counts ties cut later), and that
  `M11.C.2`'s fail on the Phase C family and its pass on the twelve-person family are not separated from the two
  children's difference in starting state (and birth order). It went ahead of T-196 and T-197, Claude's recommendation
  under the owner's instruction to proceed, approved by the owner 2026-11-10. The engine hash did not move (`0b363cb3186c`).
- 2026-11-05: T-196, `M11.C.48`'s carrier probe on the Phase B family (`tools/c48_carrier_probe.py --family phase_c`,
  200 seeds, the engine and L0): matched on the cut tie's class no difference is detected; the arms are acted on by
  both members about equally often (0.77 against 0.78); at every matched cutoff all the uncut baseline ties are cut later, so no never-cut
  baseline exists. On the engine the fail is no difference detected (about ±0.14–0.19) under each matching tried;
  under L0 the comparisons matched on sides only just exclude zero. T-198 folds this into `M11.5` at the next
  revision. Nothing in the engine changed (`0b363cb3186c`).
- 2026-11-05: T-197, `M11.C.2[twelve-person family]` with its arms matched (`tools/c2_matched_probe.py`, the record's
  150 seeds and 450 more): the most-projected child is more often the eldest (Leo, 8 at week 0); with which child is
  picked held the direction is not detected over the three children (+0.17 ± 0.47 over 600 seeds); between Nadia and
  Pia one remains with their early state held, at the edge of detection (+0.80 ± 0.63). Read the row's pass as not
  separated from which child is picked, and not as a finding about projection alone. T-198 folds it into `M11.5`; the
  verdict is the record's, and nothing in the engine changed (`0b363cb3186c`).
- 2026-11-06: spec revision 52, wording in `M11` only (T-198): `M11.5`'s notes for `M11.C.48` and `M11.C.2` now carry
  T-196's and T-197's results, citing the probes, and revision 51's "among them" before the tie classes is removed.
  Claude's recommendation under the owner's instruction to proceed, approved by the owner 2026-11-10. The engine hash did
  not move (`0b363cb3186c`).
- 2026-11-06: spec revision 53, wording in `M11` only (T-171): `M11.C.2`'s mutation cell now states the current Phase
  D mutation record, where on the twelve-person family `witness-path-removed` turns the pass red and
  `weakness-focus-and-steering-removed` survives, the reverse of what the row said; a sentence after the revision 31
  measurement says so. `version_2_status.md` shows five version 2 notes beside version 1's disposition texts that
  describe earlier causes (`M11.C.2`, `M11.C.29`, `M11.C.42`, `M11.C.44`, `M11.C.45`); no status changed. Claude's
  recommendation under the owner's instruction to proceed, approved by the owner 2026-11-10. The engine hash did not move
  (`0b363cb3186c`).
- 2026-11-06: spec revision 54, wording in `M11` only (T-199): `M11.5`'s note for `M11.C.42` now says `M4.C.1d`'s
  contact is returned to its sender by a relieved receiver, where it said "returned to a relieved seeker". Claude's
  recommendation under the owner's instruction to proceed, approved by the owner 2026-11-10. The engine hash did not move
  (`0b363cb3186c`).
- 2026-11-08: spec revision 55, the social cues (T-202): a move's four signal channels (`M1.F.1c`), the cue reading,
  leak, attention load and cue beliefs (`M4.C.1e`, `M4.C.1f`, `M4.C.11` to `M4.C.15`, `M9.9`), the supply readout
  `M11.G.5` and six composite criteria (`M11.C.50` to `M11.C.55`), all behind `social_cues_enabled`, off by default,
  so no existing run changed. The engine hash moved from `0b363cb3186c` to `927550dfcb8a`; every record but the
  emergence audit and the version 2 sweep was regenerated once on it (`docs/version_3_revision_55_changes.md`). The
  departures from the approved draft and the choices taken as recommended under the owner's overnight instruction,
  approved by the owner 2026-11-10, are in `spec_revision_log.md`. Known problems: T-205, T-206, T-207.
- 2026-11-09: spec revision 56, wording in `M11` only (T-206, T-208, the owner's decisions of 2026-11-09): the probes
  of the two cue passes (`review/2026-11-09_sc_pass_probes.md`) are written into `M11.5`'s rows for `M11.C.52` and
  `M11.C.55`. Neither pass is a finding about what its criterion names. `M11.C.55`'s two criterion changes are decided
  and held for the next batch that moves the engine hash (T-206 open); `social_cues_enabled` stays off by default
  (T-205 closed); T-209 to T-211 opened. The engine hash did not move (`927550dfcb8a`). Known problems: T-206, T-207,
  T-209.
- 2026-11-09: T-207 closed (the owner: "Replay by behavior"). The LLM experiment's replay keeps a run when its replay
  from the cached responses reaches the committed run's behavior (the summary without its engine hash, and the
  choices) and refuses it otherwise, whatever the hash; the engine hash is provenance
  (`plan_v3_llm_agent_experiment.md` §8). The 31 replayed runs were restamped on `927550dfcb8a` by replay, with no
  live call; only their summaries' two hash fields moved. The engine hash did not move (`927550dfcb8a`). Known
  problems: T-206, T-209.
- 2026-11-10: spec revision 57, the version 2 definition plan's step 2 (T-185, T-206, the owner's decisions of
  2026-11-09): the two changes held for a hash-moving batch are built. `M11.C.55` compares its relief predictor with
  the supply before the window and with the run's own chance, not with birth order, and reads the relief
  `relief_lead_weeks` (52) before the window rather than at its start (T-206 stays open until the verdict is read at the regeneration). `M11.C.48`'s baseline reads only
  the uncut ties acted on by as many of their members as the cut tie, and a first cutoff with none of its own sides is
  left out of both arms and counted (`unsided_cutoffs`, T-185, the owner's Q3 (a)); this also changes `M11.C.48` on the
  Phase B family, whose fail is the owner's accepted finding of 2026-11-03. The engine hash moved from `927550dfcb8a`
  to `d3779684dd53`. No verdict was reread in that commit: the records are regenerated on the new hash at the plan's
  step 4, below. Known problems: T-209.
- 2026-11-11: the version 2 definition plan's step 4, the one regeneration on `d3779684dd53`, run 2026-11-10 to 11
  split across both Macs (the owner's Q8 (a)): every record in scope is current on that hash and the eleven
  revision-57 marks are off. `docs/version_3_revision_57_changes.md` is the comparison. **No criterion's verdict
  moved**, so `M11.C.48`'s fail on the Phase B family stands and the owner's acceptance of it (2026-11-03) still
  applies, and `M11.C.48[phase_d]` and `M11.C.55` still pass. Two mutants of the Phase D mutation record moved:
  `cutoff-blind-to-learned-value` from survived to red on `M11.C.48[phase_d]`, which retires that criterion's
  surviving-mutant status and meets W3, and `supply-by-birth-order` from reversed to red on `M11.C.55`. Both
  criteria's effect sizes moved under their new readings (`M11.C.48[phase_d]`'s `negative_run` from +0.344 to
  +0.0977, `M11.C.55`'s `predicted_main_supplier` from +0.76 against birth order to +0.38 against prior supply, with
  a second readout +0.38 against chance). **What any of this means is not decided here:** the dispositions are the
  owner's, one criterion at a time, at the plan's step 6. `docs/spec_coverage.md` gained three done IDs (`M11.1a`,
  `M13.4`, `M17.A.1`) because their covering tests are no longer expected failures. Known problems: T-209; the
  version 2 sweep record (on `0b363cb3186c`) and the emergence audit record still stand on earlier hashes by decision
  and rerun at the plan's steps 7 and 5, so their three record-current tests are strict expected failures.
- 2026-11-10: spec revision 58, wording only: the owner's decisions on the parts of revisions 51–55 pending review
  (`docs/review/2026-11-10_revisions_51_55_review_prep.md` §10). All were approved. R53-1 and R53-2 with a change: `M11.C.2`'s row
  and its version 2 note give the two mutants' numbers and say the record does not show which path carries the
  twelve-person pass, and the revision 31 mutation sentence moved to the revision log. R55-14 is to be decided again
  with T-209. F-1 fixed: `M4.C.1e`'s and `M4.C.14`'s text is back under its own rules. F-2, F-3 and F-4 were not
  acted on. The engine hash did not move (`d3779684dd53`).
- 2026-11-11: the version 2 definition plan's step 5 (`docs/implementation_plan_version_2_definition.md` §4.2): the
  emergence audit rerun on `d3779684dd53`, split across both Macs, and `docs/emergence_audit_record.md` current; its two
  strict expected failures are off. 13 rows in scope (with `M11.C.52` and `M11.C.55`), 9 survive L0, each with at
  least one carrier. `M11.C.48[phase_d]` now has two carriers, C1 and C2, the policy's reading of level, where the record
  it replaces had none. Step 6: the four failing cue rows carry Claude's recommendation to accept each as a finding
  (`docs/version_2_dispositions.md`); the owner decided them as recommended the same day, so W1 is met. T-213 holds
  the audit's recommendations, approved by the owner 2026-11-11. Known problems: the version 2 sweep record still stands on
  `0b363cb3186c` and reruns at step 7, so its record-current test is a strict expected failure.
- 2026-11-11: the version 2 definition plan's steps 6 to 8. The owner decided the four cue rows and T-213 as
  recommended. The stage-end sweep ran on `d3779684dd53`, split across both Macs, and `docs/version_2_sweep_record.md`
  is current: against the sweep before, only `M11.C.48` (3 to 4 of 8) and `M11.C.48[phase_d]` (8 to 5 of 8) moved, and
  `M11.C.52` (6 of 8) and `M11.C.55` (8 of 8) are swept for the first time. `docs/version_2_status.md` reads W1–W4 met
  on the current engine; the next point is the owner's call on a tag (the plan's §10). Known problems: the 2026-11-11
  whole-repo review's items T-214 to T-233 are open.

### `docs/REVIEWER_READING_LIST.md`'s status line

**Status: approved by the owner 2026-10-20 (drafted 2026-10-19); revised 2026-10-21 and 2026-10-22, not yet reviewed by the owner:
"Before you start" (after `main` was brought up to date), §8's 2026-10-21 entry, §9's link to the milestone review
brief, and corrections from the stage 1 milestone review (§2's entry for the two criterion config files, §5's
entry for the stage 1 comparison, §6's entry for the source-quality notes, §7's entry for version 2's plan, and §8's
entries for what that review left open and fixed), and the SP-1 proposal's entries in §7 and §8, updated 2026-10-22 when it was built at spec revision 34; §3's row for the generated indexes and the current-rules view, and §3's row for the spec's revision log (revision 35), added 2026-10-22; revised 2026-10-23 and 2026-10-24, not yet reviewed by the owner: §5's rows for the version 2 status page, the sweep record, the two-Mac how-to and the revision 36 changes page, and §7's rows for stage 2 (2026-10-23–24), and the stage 2 milestone review's corrections ("Before you start", §2's row for the revision log, §6's row for the source-quality notes, §7's rows for version 2's plan and the group G proposals, and §8's entries; 2026-10-24), and §7's row for stage 3's plan and "Before you start"'s note on it (2026-10-24; revision 39's draft added 2026-10-25); revised 2026-10-28, not yet reviewed by the owner: the stage 3 milestone review's corrections ("Before you start"'s row for `main` and §7's row for stage 3's plan cut to pointers at the plan's status line, the owner's choice; §2's row for the spec; §5's rows for the status page and the sweep record; §9's row for the TODO index and the changelog); and, the same day, revision 41's entries ("Before you start"'s row for `main`, §2's row for the spec, §5's row for the revision 41 changes page, §8's 2026-10-28 entry).**

### `docs/REVIEWER_READING_LIST.md` §3's row for the spec (its revision list)

Version 1 is revision 32 (at the tag); revision 33 began version 2 and changed no rule; revision 34 (2026-10-22) changed wording only, paraphrasing the quotations of the two speech-recognition sources (SP-1); revision 35 (2026-10-22) moved the revision history out of the spec into `spec_revision_log.md`, and the inline revision narratives of 129 bodies with it (`spec_revision_35_dispositions.md`, approved by the owner 2026-10-22); no rule changed; revision 36 (2026-10-22) built version 2's group G and the Holmes–Rahe event sizes (`M1.D.2b`, `M1.D.2c`, `M1.F.6a`, `M7.C.1l`, `M7.D.1a`, `M7.D.2a`, `M11.C.48`); revision 37 (2026-10-23) added stage 2's detection-limit rule and sample rule to `M17.A.1` and `M17.E.1`, wording only; revision 38 (2026-10-24) changed wording only (the stage 2 milestone review); revision 39 (2026-10-25–26) built stage 3's groups C, F and A, T-128's named ratio and T-014's answers; revision 40 (2026-10-28) changed wording only (the stage 3 milestone review); revision 41 (2026-10-28) built that review's hash-moving batch (`M1.A.5f`, `M7.E.1f`, `M5.D.4a`, `M5.F.4`, `M5.F.2c`, `M6.I.4a`, `M11.C.21`'s readout, the register's `displaced_swing`); revision 42 (2026-10-29) changed wording only (`M17.A.1`: how the sweep record shows a criterion refused at the rerun); revision 43 (2026-10-29 to 30) built the version 2 definition batch (`M11.C.48`'s unmatched first cutoffs and seeds, T-123 and T-163; mutants named for `M11.C.11`, `M11.C.15`, `M11.C.17` and `M11.C.34`), Claude's recommendations, approved by the owner 2026-10-31; revision 44 (2026-10-31) built the owner's D4 and D5: `M11.C.21`'s scripted lending ends at `t0` in both arms (T-161 (b)), and `M5.D.5`'s pull-up does not apply to an external mover (T-165); revision 45 (2026-11-01) changed wording only, from the pre-tag milestone review's triage, and is the tag `version-2`'s; revision 46 (2026-11-01, after the tag) changed wording only: `M11.C.34`'s row and its `M11.5` row restated from T-173's two mutants, Claude's recommendation approved by the owner 2026-11-02. Revision 47 (2026-11-02–03, T-179) reads both arms of `M11.C.48` under one contact condition and moved the engine hash to `0b363cb3186c`. Revision 58 (2026-11-10, wording only) wrote the owner's decisions of 2026-11-10 on the parts of revisions 51–55 that were pending review (`docs/review/2026-11-10_revisions_51_55_review_prep.md` §10): all were approved; R53-1 and R53-2 with a change, so that `M11.C.2`'s row and its version 2 note give the two mutants' numbers and say the record does not show which path carries the twelve-person pass; R55-14 to be decided again with T-209; and `M4.C.1e`'s and `M4.C.14`'s text, which revision 55 left under `M4.C.1f` and `M4.C.15`, is back under its own rules (F-1); the engine hash did not move (`d3779684dd53`). Revision 57 (2026-11-10, T-185, T-206) changed `M11.C.55`'s compared readouts and `M11.C.48`'s baseline and moved the engine hash to `d3779684dd53`, ahead of the regeneration. 602 numbered requirements since revision 55 (the social cues, T-202): 

### `CLAUDE.md`'s row for the spec (its status cell)

**Version 1 complete 2026-10-18; version 1 is frozen at v2.0 revision 32 and the tag `version-1`. Version 2 complete 2026-11-01 at revision 45 and the tag `version-2` (`8c4e0bf`). Revision 58 (2026-11-10, wording only) wrote the owner's decisions of 2026-11-10 on the parts of revisions 51–55 that were pending review (`docs/review/2026-11-10_revisions_51_55_review_prep.md` §10): all were approved; R53-1 and R53-2 with a change, so that `M11.C.2`'s row and its version 2 note give the two mutants' numbers and say the record does not show which path carries the twelve-person pass; R55-14 to be decided again with T-209; and `M4.C.1e`'s and `M4.C.14`'s text, which revision 55 left under `M4.C.1f` and `M4.C.15`, is back under its own rules (F-1); the engine hash did not move (`d3779684dd53`). Revision 57 (2026-11-10, the version 2 definition plan's step 2) built the two changes the owner decided 2026-11-09 and held for the next batch that moves the engine hash: `M11.C.55` compares the relief predictor with the supply before the window and with chance, not with birth order, and reads the relief `relief_lead_weeks` (52) before the window rather than at its start (T-206); and `M11.C.48`'s baseline reads only uncut ties acted on by as many of their members as the cut tie, with a first cutoff that has no such tie left out of both arms and counted (`unsided_cutoffs`, T-185, the owner's Q3 (a)). The engine hash moved from `927550dfcb8a` to `d3779684dd53`; every record in scope was regenerated once on it at the plan's step 4 (2026-11-10 to 11, split across both Macs): no criterion's verdict moved, and two mutants of the Phase D mutation record did — `cutoff-blind-to-learned-value` from survived to red on `M11.C.48[phase_d]`, which meets W3, and `supply-by-birth-order` from reversed to red on `M11.C.55` (`docs/version_3_revision_57_changes.md`); the dispositions are the owner's at the plan's step 6. Revision 56 (2026-11-09, wording in `M11` only) wrote T-206's and T-208's probes into `M11.5`'s rows for `M11.C.52` and `M11.C.55` (`docs/review/2026-11-09_sc_pass_probes.md`), as the owner decided 2026-11-09: neither pass is a finding about what its criterion names, `M11.C.55`'s two criterion changes are held for the next batch that moves the engine hash, and `social_cues_enabled` stays off by default; the engine hash did not move (`927550dfcb8a`). Revision 55 (2026-11-08, T-202) added the social cues (`M1.F.1c`, `M4.C.1e`, `M4.C.1f`, `M4.C.11` to `M4.C.15`, `M9.9`, `M11.G.5`, `M11.C.50` to `M11.C.55`), all behind `social_cues_enabled`, off by default, so no existing run changed; the engine hash moved from `0b363cb3186c` to `927550dfcb8a` and every record but the emergence audit and the version 2 sweep was regenerated once on it (`docs/version_3_revision_55_changes.md`); its choices taken as recommended under the owner's overnight instruction were approved by the owner 2026-11-10. Revision 54 (2026-11-06) corrected `M11.5`'s note for `M11.C.42`: `M4.C.1d`'s contact is returned to its sender by a relieved receiver (T-199, Claude's recommendation approved by the owner 2026-11-10; wording in `M11` only, the engine hash did not move). Revision 53 (2026-11-06) restated `M11.C.2`'s mutation cell to the current record, `witness-path-removed` red and `weakness-focus-and-steering-removed` surviving on the twelve-person family (T-171, Claude's recommendation approved by the owner 2026-11-10); wording in `M11` only; the engine hash did not move. Revision 52 (2026-11-06) folded T-196's and T-197's probes into `M11.5`'s rows for `M11.C.48` and `M11.C.2` (T-198, Claude's recommendation approved by the owner 2026-11-10, no class changed): on the Phase B family matching on tie class detects no difference; on the twelve-person family, with which child is picked held, no direction is detected over the three children; wording in `M11` only; the engine hash did not move (`0b363cb3186c`). Revision 51 (2026-11-05) wrote into `M11.5`'s rows for `M11.C.2` and `M11.C.48`, and each criterion's row, that their within-run arms differ in a condition besides the one compared (T-194, T-195, no class changed): `M11.C.48`'s fail on the Phase B family is not a finding about the run before a cutoff; `M11.C.2`'s fail on the Phase C family is not a finding about projection alone, and its pass on the twelve-person family is not separated from the children's difference in birth order and starting state; done ahead of T-196 and T-197, Claude's recommendation approved by the owner 2026-11-10; wording in `M11` only; the engine hash did not move (`0b363cb3186c`). Revision 50 (2026-11-05) wrote what carries `M11.C.48[phase_d]` into `M11.5`'s row, the criterion's row and its `M11.4` exception (T-180, T-185, no class changed): its direction holds with all learning removed and comes in part from what its arms are made of, and, since it passes with learning removed, its named mutant did not turn it red; wording in `M11` only; the engine hash did not move (`0b363cb3186c`). Revision 49 (2026-11-05) wrote the owner's decisions on the emergence audit's survivors into `M11.5`'s rows (T-186 to T-191, no class changed) and `M11.1g`'s scope sentence (T-192), wording in `M11` only; the engine hash did not move (`0b363cb3186c`). Revision 48 (2026-11-03, version 3's first revision) added `M11.1g`, the emergence audit (T-182), wording in `M11` only; the engine hash did not move (`0b363cb3186c`). Revision 46 (2026-11-01, after the tag) changed wording only: `M11.C.34`'s rows restated from T-173's two mutants, approved by the owner 2026-11-02; the engine hash did not move (`09ca2b46c7e0`). Spec revision 47 (2026-11-02–03, T-179, the owner's option (a)) reads both arms of `M11.C.48` under one contact condition: a first cutoff on a tie with no contact by its week is left out and counted. The engine hash moved from `09ca2b46c7e0` to `0b363cb3186c` and every record but the sweep record was regenerated once on it (`docs/version_2_revision_47_changes.md`): `M11.C.48` fails with no difference, and `M11.C.48[phase_d]` passes with its named mutant surviving (T-180); the full sweep reran on it 2026-11-03 to 2026-11-04, split across both Macs (T-181): only `M11.C.48`'s two keys moved against revision 44's sweep, and W4 is met. Version 2 began at revision 33 (stage 1, built 2026-10-19: the grid engine retired, `M8.5` amended; no rule changed). Revision 42, built 2026-10-29 on `main` with T-159's stage-end sweep, changed wording only: `M17.A.1` says how the sweep record shows a criterion refused at the rerun (the owner's choice; the sentence approved by the owner 2026-10-31); the engine hash did not move (`6ce8be104767`). Revision 41, built 2026-10-28 on `main` from the stage 3 milestone review's triage batch (T-131 (b), T-133 (b), T-145 (a), T-146, T-147, T-149, and T-148's generated `M11.C.16` sentences), moved the engine hash once, from `2a3b84e2d89a` to `6ce8be104767`, and the golden fingerprints moved; every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_41_changes.md`), and the stage-end sweep was rerun on it 2026-10-29, split across both Macs (T-159; `docs/version_2_sweep_record.md`: 33 keys with a fraction, `M11.C.48` refused at the rerun, T-163). Revision 45 (2026-11-01) changed wording only, from the pre-tag milestone review's triage (`docs/todo/2026-11-01_pre_tag_milestone_review.md`); the engine hash did not move. Revision 44 (2026-10-31, the owner's D4 and D5, `docs/version_2_definition_plan.md` §8): `M11.C.21`'s scripted `OVERFUNCTION` ends at `t0` in both arms (T-161 (b)), and `M5.D.5`'s pull-up does not apply when the mover is the external agent (T-165), which retires revision 43's `coach-pull-up-removed`. The engine hash moved from `da5981f6ec0b` to `09ca2b46c7e0` and every record but the stage-end sweep was regenerated once on it on Mac Mini1 (`docs/version_2_revision_44_changes.md`): `M11.C.21` and `M11.C.17` now fail, and no other ensemble verdict changed. Revision 43, built on `main` (2026-10-29 to 30, the version 2 definition batch; Claude's recommendations under the owner's instruction to proceed, approved by the owner 2026-10-31): `M11.C.48` leaves a first cutoff with no uncut tie out of both arms and runs 200 seeds (T-123, T-163), and `M11.C.11`'s, `M11.C.15`'s, `M11.C.17`'s and `M11.C.34`'s rows each name a mutant that turns them red; T-161 was built and withdrawn. The engine hash moved from `6ce8be104767` to `da5981f6ec0b` and every record but the stage-end sweep was regenerated once on it (`docs/version_2_revision_43_changes.md`): `M11.C.48` now fails on both families. Revision 40, built 2026-10-28 on `main` from the stage 3 milestone review's triage, changed wording only (transcript phrases paraphrased, `M5.F.4` states `FE04.13`'s two kinds, `M13`'s `M11.C.49` exit restated); the engine hash did not move (`2a3b84e2d89a`). Revision 39, approved by the owner 2026-10-25 as `docs/spec_revision_39_draft.md`, is applied in full on `main`, in parts, each with its code: at stage 3 step 6 (2026-10-25) T-130's wording (`M1.F.6a`) and T-014's four answers (`M8`, `M8.1`, `M8.5`, `M13.1`, `M11.C.7`, `M7.D.1a`), with `avoidance_available` removed and T-129's lint fixes; the engine hash moved from `66dcbb1e8ba5` to `f90285984f32` and no result changed (the golden fingerprints hold); at step 7 (2026-10-26) group C (`M1.A.5f` displaced coping, `M1.A.5e`'s and `M1.A.4k`'s `floor_held`, `M7.E.1f`, `M6.I.4a`), the hash moved to `b8e9ad1333e2` and the golden fingerprints moved; at step 8 (2026-10-26) group F (`M5.F.4`'s demand share, the assertion threshold retired, `M5.F.2c`, `M11.C.29`'s arm, `M11.C.49` new), the hash moved to `b819660f58b9` and the golden fingerprints moved; at step 9 (2026-10-26) group A (`M4.C.1d` contact returned by a relieved receiver, `reciprocal_contact_share`, `M4.D.3a`'s `TRIANGLE` at layer 0), the hash moved to `2a3b84e2d89a` and the golden fingerprints moved; at step 10 (2026-10-26) T-128 (`M17.E.1`'s named ratio, in the sweep tool and `config/sweep/sweep.md`) and MR-23; the engine hash did not move (`2a3b84e2d89a`), every record was regenerated once on it, and the open batch closed (`docs/version_2_revision_39_changes.md`); at step 11 (2026-10-27) the stage-end sweep ran with the named ratio, split across both Macs (`docs/version_2_sweep_record.md`): T-128 closed, `M17.E.1` partial until `M11.C.49` is swept (T-144), the engine hash unchanged. At step 12 (2026-10-27) the reviews of stage 3's whole diff: no rule changed and the engine hash did not move; three findings whose fixes move it (T-145, T-146, T-147) wait for the milestone review's triage; the triage (2026-10-28) put them in one batch with the owner's T-131 (b) and T-133 (b) and T-149 (`docs/todo/2026-10-28_stage_3_milestone_review.md`). Revision 38, built 2026-10-24 on `main` from the stage 2 milestone review's triage, changed wording only (`M1.D.2b` and `M1.D.2c` restated to the code, the owner's Q1; `M11.C.48` added to `M11.4`'s exceptions, Q6; corrections in `M1.F.6a`, `M10` and the register); nothing a run computes changed and the engine hash did not move. Revision 37, built 2026-10-23 on the branch `stage-2-plan-pilot`, added stage 2's detection-limit rule and sample rule to `M17.A.1` and `M17.E.1`, wording in `M17` only; nothing a run computes changed and the engine hash did not move. Revision 36, built 2026-10-22 on the branch `claude/recursing-bohr-2393a1`, built version 2's group G (G1, G2) and the Holmes–Rahe event sizes (`M1.D.2b`, `M1.D.2c`, `M1.F.6a`, `M7.C.1l`, `M7.D.1a`, `M7.D.2a`, `M11.C.48`), each choice decided as recommended under the owner's instruction of 2026-10-22, approved by the owner 2026-10-24 (T-125). Revision 35, built 2026-10-22, moved the revision history out of the spec into `docs/spec_revision_log.md`, and the inline revision narratives of 129 requirement bodies with it (and, the same day, 44 more sentences a longer phrase list found), each kept, moved or rewritten as the current rule (`docs/spec_revision_35_dispositions.md`, 262 rows, approved by the owner 2026-10-22); no rule changed (model ergonomics, Part E). Revision 34, built 2026-10-22, changed wording only: the quotations of the 1979 tapes and the Kerr–Bowen interviews paraphrased and cited (SP-1), and the stage 1 milestone review's wording fixes. Revision 32 built 2026-10-17 (finishing version 1: Claude's recommendations, reviewed by the owner one at a time the same day, with `M4.C.1c`'s nodal-event spike added; plan §4.12); revision 31 built 2026-10-16 (part A documents; part B code, config and every record regenerated, with the owner's version 1 premise decisions); revision 30 built 2026-10-14 (revision 12 approved 2026-10-07; revisions 24–30 reviewed by the owner 2026-10-16)**

### `CLAUDE.md`'s suite line

- **A red suite is never normal — 1474 tests: 1472 pass and 2 are strict expected failures** (each marked `xfail(strict=True)` with a reason naming why, so it turns the suite red if it starts passing: `M5.B.3`'s third-party cost (G1's A6); and `test_m5d3_abort_is_the_usual_first_outcome`, which no longer holds after spec revision 41's T-133 (T-158, kept as a finding by the owner 2026-10-31). No record-current test is marked: the version 2 sweep record's mark came off at the version 2 definition plan's step 7, the stage-end sweep on `d3779684dd53` (2026-11-11). The emergence audit record's and the audit's scope test's marks came off at the plan's step 5 (2026-11-11, T-213; the owner's Q7 (a) of 2026-11-09). Spec revision 57's eleven marks came off at the plan's step 4 (T-185, T-206), the one regeneration of every other record on the engine hash `d3779684dd53`, run 2026-11-10 to 11 split across both Macs, the Phase D ensemble part II and mutation records on Mac Mini1 (the owner's Q8 (a) of 2026-11-09; `docs/version_3_revision_57_changes.md`)). Stage 3's open batch closed at step 10: `tests/open_batch.py`'s `OPEN` is None and no test carries its mark. Measured 2026-11-11 on this Mac with `python3 -m pytest tests/`, at spec revision 58 and after the step 7 sweep; counts are as collected by the default run; the 58 `ensemble`-marked criterion tests are deselected by `pytest.ini` and run with `python3 -m pytest -m ensemble`). The dated history of counts is in `CHANGELOG.md`, in the entry of 2026-10-22 that moved it out of this file.
