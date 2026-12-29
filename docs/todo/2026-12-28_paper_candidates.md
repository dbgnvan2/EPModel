# Paper candidates — reviewed for inclusion, 2026-12-28 batch

⟦batch: paper-method proposals (2026-12-28)⟧

Provenance: `papers/SWEEP_READING_REPORTS_2026-12-28.md`, `papers/SPEC_CANDIDATES_plain_language_2026-12-28.md`.
Holding item: T-357 in `docs/todo/2026-09-27_paper_material.md`.

Sort: PB1 and PB2 apply to the exploratory virtual-family arm (`VF.11`, `VF.32`, `VF.37`, `VF.14`,
`config/state_wording.md`) only. RT1–RT3 and ES1–ES3 target the v2 engine / Phase E and wait for it.

Review method: each candidate was asked four questions — is the gap real (does the spec already cover it?),
is it in scope (a mechanism / inference-validity / reporting-rule addition, not an imported scoring device the
engine has no analogue for), is it blocked (an owner theory decision, another candidate, or an unbuilt module),
and is it worth the running cost.

## Verdict table

| Item | Source candidate | Verdict |
|---|---|---|
| T-358 | RT1 | include |
| T-359 | RT2 | include |
| T-360 | RT3 | include |
| T-361 | PB1 | include (virtual-family line only) |
| T-362 | PB2 | include (virtual-family line only) |
| T-363 | ES1 | include |
| T-364 | ES2 | include |
| T-365 | ES3 | include-with-dependency |

No candidate was merged — each targets a distinct readout rule, control arm or test form (recovery anchors and
confirmation window, tie burden integral, tie-coordinate coupling, brief counts, no-memory arm, applicability
three-state, verdict provenance, trigger-withheld mirror). None rejected: every candidate reached Section B
already past the reader's own overlap grep against `docs/bowen_agent_model_spec_v2.md`,
`docs/virtual_family_spec.md`, `papers/SPEC_CANDIDATES_from_preprints_2026-09-20.md`, and prior
`SPEC_CANDIDATES_plain_language_*.md` files, and none proposes a device the rule-based engine has no analogue
for (no LLM scoring import into the engine; PB1/PB2 are confined to the VF line).

Vocabulary check: grepped `docs/bowen_agent_model_spec_v2.md` and the spec-candidate files for `unconfirmed`,
`burden`, `confirmation window`, `trigger-withheld`, `mirror arm`, `sign-divergent`, `composite`, `no-memory`
— no prior candidate claims them; `floor` hits only `M17.D.4`'s upper bound on a null arm (hence RT1's naming
caution), and `eligibility` hits prior candidates PR1/PW3 (denominators), which ES1 is scoped to extend rather
than duplicate. No proposed candidate here names a specific free sub-ID; each is scoped to an existing section
(M11, M16, M17, M1; VF.11, VF.32, VF.37) for a future revision to slot in.

---

- [ ] T-358 ⟨later⟩ **Credit recovery and repair against an absolute level and a confirmation window.**
  Every `M11.C` criterion and `M17.B` readout that scores recovery, repair or improvement of a bounded
  quantity (a tie's `bond_energy`, `conductance`, `distance_bound_anxiety` stock; a person's `acute_anxiety`)
  must report the absolute level recovered to beside the recovery statistic and be recomputed under two
  pre-declared anchors (an absolute level floor on the same readout, and the arm's own last pre-event level; both
  `[I]`, swept per `M17.E.1`); where the per-seed arm direction flips between anchors it must be reported as
  level-dependent and must not carry the `mechanism` claim grade (`M17.G.1`). `M1.D.2c` counts a tie repaired
  only when the return has held for a declared confirmation window; a reversed return is one unfinished
  episode, not repair-then-new-event.
  Where it lands: `M11` (beside `M11.4d`), `M17.B`, `M1.D.2c`; computed from `M16.A` tick log.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 1 (RT1), §4.4/Table C6 (Psyche-R1 Rec7 35.3%
  falling to 8.8%/5.9% under anchors 0.40/0.50) and §3.3 (7-turn confirmed recovery).
  Dependencies: anchors must be named apart from `M17.D.4`'s floor. Cost: low.

- [ ] T-359 ⟨later⟩ **A shock's burden on a tie as a baseline-anchored window integral.**
  For every shock protocol (`M17.F.1`), Phase E must report per tie and per arm the burden over the declared
  post-event window `W`: the window mean of the shortfall below the tie's anchor `r` (its `reference_level` at
  the event, `M1.D.2c`, or last pre-event value), separately for `conductance`, `bond_energy` and the
  `distance_bound_anxiety` stock, with `r` printed and a declared floor on the denominator (`[I]`, the paper's
  0.10 form). Where arms differ in pre-event level, a single-week before/after difference must not be the sole
  readout (mean reversion reproduces it without the mechanism).
  Where it lands: `M17.B` (beside `M17.B.4`), `M17.F.1` clause; computed from `M16.A` tick log.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 1 (RT2), Eqs. 5–6, Prop. 1 (§3.2), §4.5
  (ρ = 0.38/0.47; Simpson's reversal after controlling starting state).
  Dependencies: none. Cost: low to medium (analysis code, declared window/floor).

- [ ] T-360 ⟨later⟩ **Report both tie coordinates together; flag sign divergence; no composite index.**
  Every criterion whose readout is one attribute of a tie (`conductance`, `bond_energy`, a directed
  `functioning_balance`) must report the other two attributes' paired per-seed change beside it and flag any
  seed where they move oppositely as sign-divergent rather than netting them. No reporting path may publish a
  single composite "relationship" score or one "improvement" scalar mixing calm-period drift with post-event
  recovery/repair; a calm-period mechanism criterion must not pass on a post-event recovery difference (or the
  reverse).
  Where it lands: `M17.B` (readout and reporting rule); `M11` criterion form.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 1 (RT3), §4.2 (opposite-sign decoupling in
  8.9%/10.8% of 36,890 turns; collaboration advancing while bond erodes), §4.4 (calm-phase leaders bottom-two
  on Rec7).
  Dependencies: distinct from `AP5` (other members' outcomes); limit the three-coordinate obligation to tie-
  attribute readouts. Cost: low.

- [ ] T-361 ⟨later⟩ **Give the `VF.11` state brief decaying counts over two windows.**
  The `VF.11` state brief must carry, per tie to a person with a card, the engine's own delivered-event counts
  over a short and a long declared window (`brief_count_weeks_short` 4, `brief_count_weeks_long` 52, `[I]`) and
  weeks since the last delivered event, each rendered as a banded phrase from `config/state_wording.md` (never
  / once / sometimes / most weeks, bands `[I]`), read from the delivered-event record and not from `VF.14`
  memory, passing `VF.3`'s scan for pattern and role words. Virtual-family line only.
  Where it lands: `VF.11`, `config/state_wording.md`, V3–V4 wording probes; not the v2 engine.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 2 (PB1), §2 eq (3), §4.3 (timing part recovers
  all 0.040 nats on X5, separated 5/5; 30-day frozen loses 21–31%).
  Dependencies: caution — would give the arm repetition sensitivity the reference engine lacks (`AV2` closed);
  conflicts with `M1.B.2` if read into the engine. Cost: low.

- [ ] T-362 ⟨later⟩ **Add a no-memory control arm beside `VF.37`'s state-blind arm.**
  Every VF test in which agents read `VF.14` memory must also run a third arm with `VF.14` retrieval
  suppressed (card, state brief and scene only) at the same seeds and report every readout in all three arms;
  where the no-memory and full arms do not differ beyond `VF.35`'s repeat spread, the report must say memory
  carried no measurable weight for that readout. Virtual-family line only.
  Where it lands: `VF.32` (test definition), `VF.37` (controls), `harness.py`.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 2 (PB2), §4.4 Table 3 (PPlug-BV without its
  vector costs +0.0529 nats coupons, +0.0834 X5, separated 5/0), §4.1–4.2 (descriptor plateau, ladder).
  Dependencies: one more live arm per test (~+50% calls under `VF.40`). Cost: low-to-medium calls, no engine
  change.

- [ ] T-363 ⟨later⟩ **Applicability confirmed on what the policy read, with "unconfirmed" a third state.**
  For every `M11.C` criterion whose treated arm credits a mechanism, the Phase E record must give per arm and
  per seed three counts of the person-weeks its trigger could apply in: satisfied in state and confirmed in
  what the policy read (perceived set after per-hop fidelity and any `M4.C.12` cue error, `M4.B.1`/`M1.F.4`,
  as target or witness); satisfied in state but not confirmed in that read set; absent. A criterion whose
  trigger is confirmed in fewer than a declared share of treated-arm runs (`[I]`) must be reported as
  **unexercised** and must not be recorded as a pass, fail or mechanism result; arms differing in count (i)
  beyond a declared ratio must report direction alongside count. Generalises `M11.1f` and adds a third state.
  Where it lands: `M11.1h` (new, beside `M11.1f`); a new observer record class in `M16.A`; `M17.B`.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 3 (ES1), §3.4.1–3.4.2 Alg. 1 (`Active ∧ Breach ∧
  EvidenceOK`), §5.1.2 Table 5 (336 C2 configurations, zero confirmed activations — 240 unconfirmed, 96
  unactivated), §5.2.1 (C3–C1: violations +2.60 pp while activation 68.92%→74.31%).
  Dependencies: overlaps prior PR1/PW3 denominators — same record can carry all three; threshold share `[I]`,
  swept. Cost: low to medium.

- [ ] T-364 ⟨later⟩ **A failing criterion names its earliest divergent tick and the path that produced it.**
  When an `M11.C` criterion fails, or goes red under a named mutant (`M11.1d`), the verdict record must carry
  the earliest tick where the arms' readout diverges past its declared margin, plus the causal slice for that
  tick (selection records used, events in the read sets `M4.B.2`, effect records `M16.A.4`), classified
  deterministically into declared classes: (i) decision whose read set predates the trigger's delivery
  (per-hop latency); (ii) effect carried from an earlier tick or lasting exogenous spell; (iii) move reached
  by tie-break/fallback (`M4.D.1f`, `M16.A.3c`); (iv) fresh decision after delivery. In class (i)–(iii) the
  criterion must not be reported as evidence against the mechanism until that path is excluded, and the class
  must be reported beside any pass as well.
  Where it lands: `M11` verdict record (beside `M11.1d`); consumes `M16.A.2`–`A.4`; `M17.B`/`M17.G`.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 3 (ES2), §3.4.2–3.4.3 (earliest witness `min(W)`,
  CE ⟨x, r, τ_rel, t_v⟩), §5.2.2 (908 of 949 violating trials were pre-cue pending requests).
  Dependencies: none. Cost: low (observer-side read of existing records).

- [ ] T-365 ⟨later⟩ **A trigger-withheld mirror arm, and "not discriminating" when the direction survives.**
  Every `M11.C` criterion that credits a mechanism must also run a mirror arm with the mechanism enabled on
  the treated arm's settings (same `[I]` constants, policy, family) and the applicability condition withheld
  (trigger states declared absent over the window: no nodal event, no third party for the triangle, no
  distress/withdrawal cue, cut-off tie held open); built only through `M17.D.3`'s declared channels. The
  direction must not hold in the mirror beyond a declared floor; where it does, the criterion must be reported
  as **not discriminating its trigger from the mechanism's mere presence** in `M17.D.2(c)`'s wording. A
  criterion that cannot enable its mechanism without its trigger must declare that and the rule making it so
  instead of carrying an arm.
  Where it lands: Phase E arms, `M17.D.1(f)`; each criterion's declaration row; the mirror fixture as a
  `M15`/`M2` family file with schedule.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-28.md` Part 3 (ES3), §4.2 Table 2 (R12 negative-control
  requirement), §5.1.2 Table 5 (R12 activated on 48 GPT / 47 DeepSeek configurations, 0.00% post-activation
  violations), §4.3.1/§5.2.3 Table 8 (paired templates with the prohibited stage omitted: R03 0.00% v 6.25%;
  R11 0.00% v 41.67%).
  Dependencies: medium cost — one declared fixture per criterion; a mirror pass is not an equivalence claim
  (`M11.4a` discipline). Cost: medium.
