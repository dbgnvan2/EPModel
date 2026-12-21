# Paper candidates — reviewed for inclusion, 2026-12-21 batch

⟦batch: paper-method proposals (2026-12-21)⟧

Provenance: `papers/SWEEP_READING_REPORTS_2026-12-21.md`, `papers/SPEC_CANDIDATES_plain_language_2026-12-21.md`.
Holding item: T-350 in `docs/todo/2026-09-27_paper_material.md`.

Sort: PH2 and PH3 apply to the exploratory virtual-family arm (`VF.11`, `VF.14`, `config/state_wording.md`)
only. EI1, EI2, PH1 and DT1 target the v2 engine and wait for it; DT1 carries an owner decision if adopted as
a mechanism (its reporting half does not).

Review method: each candidate was asked four questions — is the gap real (does the spec already cover it?),
is it in scope (a mechanism / inference-validity / reporting-rule addition, not an imported scoring device the
engine has no analogue for), is it blocked (an owner theory decision, another candidate, or an unbuilt module),
and is it worth the running cost.

## Verdict table

| Item | Source candidate | Verdict |
|---|---|---|
| T-351 | EI1 | include |
| T-352 | EI2 | include |
| T-353 | PH1 | include |
| T-354 | PH2 | include (virtual-family line only) |
| T-355 | PH3 | include (virtual-family line only) |
| T-356 | DT1 | include-with-dependency |

No candidate was merged — each targets a distinct mechanism or reporting rule (control-arm ladder, activity-
volume reporting, two-level readout, wording-band occupancy, memory retrieval weighting, belief-write gate).
None rejected: every candidate reached Section B already past the reader's own overlap grep against
`docs/bowen_agent_model_spec_v2.md`, `papers/SPEC_CANDIDATES_from_preprints_2026-09-20.md`, and prior
`SPEC_CANDIDATES_plain_language_*.md` files, and none proposes a device the rule-based engine has no analogue
for (no LLM-scoring import).

Vocabulary check: grepped `docs/bowen_agent_model_spec_v2.md` and the spec-candidate files for `donor`,
`dead_band`, `belief_dead`, `band occupancy`, `band_dominant`, `coherence_bound`, `state_range_floor` — no
hits (the only `signal-fidelity` hit is candidate CO2 in `docs/todo/2026-09-27_paper_material.md`, a different
mechanism). No proposed candidate here names a specific free sub-ID (e.g. `M17.A.5`); each is scoped to an
existing section (M9, M10, M11, M17; VF.11, VF.14) for a future revision to slot in, so there is no
ID-collision risk to resolve at this stage.

---

- [ ] T-351 ⟨later⟩ **Non-contingent donor-stream control arm (exposure without contingency).**
  Phase E should provide a sixth named control arm (`M17.D.1(f)`) in which the family receives, on the
  treatment arm's declared schedule (same weeks, dyads, move kinds, intensities, durations), an event stream
  replayed from a donor run of a same-composition family on a disjoint seed; the family's own acts must not
  alter the replayed stream, and every replayed event enters flagged `exogenous` (`M1.F.1`) with donor seed and
  stream hash in the `M16.A.1` header. Where a criterion's claimed mechanism is reciprocity or focal
  specificity and its direction also holds in this arm, the criterion must be recorded as not discriminating
  contingency from exposure and must not carry the `mechanism` claim grade (`M17.G.1`).
  Where it lands: Phase E, `M17.D.1` (new arm) and `M17.D.2(c)` reporting wording; `M16.A.1` header; `M1.F.1`.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-21.md` Part 1 (EI1), paper §5.3/Table 1/Table 2/Fig. 2a
  (Synthetic 1.135 v Placebo 1.145, Δ +0.010, 95% CI [−0.100, 0.113]) and §4.3 donor construction.
  Dependencies: needs a donor log → declared exogenous schedule replay path and a role mapping held
  identity-preserving (`M1.A.20`); replayed acts are not the family's own pseudo-self and must be excluded
  from the `M6.I.4` ledger and conservation invariants. Cost: medium.

- [ ] T-352 ⟨later⟩ **Activity volume reported beside the contrasted readout.**
  For every `M11.C` criterion whose treatment arm enables, suppresses or redirects a mechanism, the Phase E
  report must give per arm and per seed the delivered-event volume (events per living person-month and total
  acts emitted) beside the contrasted readout; where arm volumes differ by more than a declared ratio, the
  criterion must report conditioned on matched event count (as `M11.1e` already requires for asymmetric
  constants) or carry its claim grade capped at exploratory.
  Where it lands: `M11.1e` (extension) / Phase E reporting; uses `M16.A.8` per-event counts.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-21.md` Part 1 (EI2), paper §4.4/Table 1 (compute and slot
  budget matched across conditions) and §5.5/Table 3 (14.5% v 55.5% unchanged).
  Dependencies: none. Cost: small — a reporting obligation over existing logged counts.

- [ ] T-353 ⟨later⟩ **Report the two levels separately (functional range vs estimated basic-level movement).**
  Every ensemble report must state, per person and per arm, separately: the range of `functional_level` over
  the run and the movement of the estimated `basic_level` (`M1.A.4k`) from its initial value at each
  reporting tick. A person whose estimated `basic_level` moves by more than `coherence_bound` without a
  completed differentiating sequence (`M5.D.7a`), or whose `functional_level` range falls below
  `state_range_floor`, must be flagged as a two-level failure rather than read as a null or a result. Both
  constants invented, `[I]`.
  Where it lands: M17 reporting (beside `M17.B.2` trajectory classification), read from the M16 run log;
  optionally an M11 flagged check. Must stay a flag, not an acceptance test.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-21.md` Part 2 (PH1), paper §3.10 criterion 5 and §3.9
  (whole-trait expression; momentary behaviour varies around a trait nearly as much as people differ).
  Dependencies: none. Cost: small — two readouts over existing logs, two `[I]` constants.

- [ ] T-354 ⟨later⟩ **Report band occupancy of the state-wording brief, quantiled rather than fixed-cut.**
  Every report of an agent-arm run using `VF.11` must state, for each state dimension the
  `config/state_wording.md` table renders, the share of calls falling in each band; where one band holds more
  than `band_dominant_share` of calls, the report must say the rendering carried little variation for that
  dimension, and a null result on that dimension must not be read as the agent disregarding its state. The
  table's thresholds should sit at quantiles of the declared population distribution (equiprobable bands)
  where they now sit at fixed absolute values. All constants `[I]`. Virtual-family line only.
  Where it lands: `VF.11`, `config/state_wording.md`, the V3 wording tests; not the v2 engine.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-21.md` Part 2 (PH2), paper Def 3.3 / Prop 3.4 (K-level
  rendering at equipercentile thresholds: correlation 0.798 (K=2), 0.891 (3), 0.947 (5), 0.989 (16)).
  Dependencies: changing thresholds re-baselines the bench and any recorded wording probe; the report half
  alone has none. Cost: small.

- [ ] T-355 ⟨later⟩ **Weight `VF.14` memory retrieval by the agent's strain then and now.**
  The retrieval score that selects which `VF.14` entries an agent is shown should include the agent's own
  state: weight an entry by the engine's recorded excess anxiety in the week the entry was made and by the
  agent's excess anxiety now, beside recency and the people present; the weight is `[I]`. Entries must still
  be the agent's own or the engine's records, so `VF.16` is unchanged. Virtual-family line only; the corpus
  does not speak to recall, so this is an invention under the line's `[I]` convention.
  Where it lands: `VF.14` (retrieval), exploratory line only.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-21.md` Part 2 (PH3), paper Def 3.11 / Eq. 3.8 (emotional-
  congruence term and state-dependent temperature, grounded in Bower 1981).
  Dependencies: none. Cost: small — an added term in the retrieval score.

- [ ] T-356 ⟨later⟩ **Bind belief writes to a departure from the held value, not to the delivery.**
  `M9.8`'s tie belief and `M9.9`'s cue belief must not move when the perceived value lies within a declared
  band of the value already held; the write occurs only for a delivery whose perceived value falls outside it.
  An observation the person already expected must leave the store unchanged; the band is a named `[I]`
  constant (`belief_dead_band`); the log must allow write count and per-write step to be read beside the
  belief−truth discrepancy so a lower write rate is not mistaken for an inert belief. A band of zero must
  reproduce the present smoothing rule exactly and is the mutant that must turn the gate's test red.
  Where it lands: M9 (`M9.8`, `M9.9` write rules), constant in `M10.C`, directional criterion in `M11.C`,
  readout under `M17.B.3`/`M17.E.1`.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-21.md` Part 3 (DT1), paper App. A–C ("No Update on Success"
  rule; empty patch) and §V-G (9.3% of test steps returned an empty patch because prediction already matched
  ground truth). ARGUED as a design principle; the gate was never ablated.
  Dependencies: owner decision — a mechanism change to the belief layer with an invented threshold
  (`M10.A.2` tension); re-measures `M11.C.54` and `M11.C.36`. Reporting-only fallback (write count and step
  size beside the discrepancy readout) needs no new constant and no owner decision. Cost: low to moderate.
