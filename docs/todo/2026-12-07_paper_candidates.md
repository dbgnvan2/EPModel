# Paper candidates — reviewed for inclusion, 2026-12-07 batch

⟦batch: paper-method proposals (2026-12-07)⟧

Provenance: `papers/SWEEP_READING_REPORTS_2026-12-07.md`, `papers/SPEC_CANDIDATES_plain_language_2026-12-07.md`.
Holding item: T-334 in `docs/todo/2026-09-27_paper_material.md`.

Sort (2026-12-09), engine versus the virtual family arm. The engine is frozen until Stage 6, so its items wait.
- Engine only, wait for Stage 6: T-323, T-324, T-326, T-327, T-332, T-333.
- Already met in the arm: T-322 (the turn record keeps the first reaction beside the act taken, VF.12, and the
  transcript beside the coding); T-325 (the coder sees no thought and no state, `mediator.py:39`; no check reads
  the thought field).
- Apply to the arm at Stage 2 or later, when coach styles are compared across seeds: T-328, T-329.
- Apply to the bench now: T-330, T-331 (T-336 in `docs/todo/2026-12-09_vf_emotion_conviction.md`).

Review method: each candidate was asked four questions — is the gap real (does the spec already cover it?),
is it in scope (a mechanism / inference-validity / reporting-rule addition, not an imported scoring device the
engine has no analogue for), is it blocked (an owner theory decision, another candidate, or an unbuilt module),
and is it worth the running cost.

## Verdict table

| Item | Candidate | Verdict |
|---|---|---|
| T-322 | CO1 | include |
| T-323 | CO2 | include |
| T-324 | CO3 | include |
| T-325 | CO4 | include |
| T-326 | RH2 | include |
| T-327 | RH3 | include |
| T-328 | RH4 | include |
| T-329 | RH5 | include |
| T-330 | PC1 | include |
| T-331 | PC2 | include |
| T-332 | SN1 | include |
| T-333 | SN2 | include |

No candidate was merged — each targets a distinct mechanism or reporting rule (Event logging, run-log
diagnostics, acceptance-test template, counterfactual-arm discipline). None rejected: every candidate reached
Section B already past the reader's own overlap grep against `docs/bowen_agent_model_spec_v2.md`,
`papers/SPEC_CANDIDATES_from_preprints_2026-09-20.md`, and prior `SPEC_CANDIDATES_plain_language_*.md` files,
and none proposes a device the rule-based engine has no analogue for (no LLM-scoring import).

Vocabulary check: grepped `docs/bowen_agent_model_spec_v2.md` for "signal fidelity", "collapse round",
"regression to the mean", and "game-theoretic reference point" — none present, confirming these are genuinely
new reporting/mechanism gaps, not restatements of existing spec text. No proposed candidate here names a
specific free sub-ID (e.g. `M17.A.5`); each is scoped to an existing section (M11, M16, M17) for a future
revision to slot in, so there is no ID-collision risk to resolve at this stage.

---

- [ ] T-322 ⟨later⟩ **Log intended vs. delivered move as two separate fields.**
  An `Event` record should retain both the sender's originally selected move and the move actually delivered
  after any noise/garbling, as two separate retrievable fields, so downstream acceptance tests can be scored
  against the true selection rather than only the observed outcome.
  Where it lands: M1 (objects/events, extends the existing per-hop fidelity field); M16 (run log). No existing
  requirement ID claims this; free to assign on adoption.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 1 (CO1), paper §3.1/Fig. 3's intended-vs-delivered
  signal distinction.
  Dependencies: none. Cost: small — one additional field on an existing object, no new subsystem.

- [ ] T-323 ⟨later⟩ **Per-tie signal-fidelity readout in the run log.**
  M17's reporting layer should compute and log, per person per run, a measure of association between a
  person's declared/communicative move and their immediately following move, to support detecting "all talk,
  no follow-through" patterns as a diagnostic, not a decision input.
  Where it lands: M17 reporting; M16 run log.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 1 (CO2).
  Dependencies: benefits from T-322 (uses the intended/delivered split as its input pair). Cost: small — a
  post-hoc statistic over existing logged fields.

- [ ] T-324 ⟨later⟩ **Acceptance-test template: diffuse vs. excludable-tie punishment dynamics.**
  M11 should include an acceptance-test family asserting a directional difference in how long a defecting or
  exploitative move persists unaddressed when the affected tie is one among several non-excludable
  participants (e.g. a triangle's outside position) versus a single excludable dyad — mirroring the theory's
  claim that triangles diffuse responsibility.
  Where it lands: M11 (acceptance tests); draws on M1's Triangle object (inside pair / outside member).
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 1 (CO3).
  Dependencies: none beyond the existing Triangle object. Cost: medium — a new acceptance-test family, no new
  mechanism.

- [ ] T-325 ⟨later⟩ **Narrator trace must never substitute for engine state as an intent readout.**
  M16's trace renderer and any narrator-line component must be documented as a rendering of underlying state
  (anxiety, beliefs, chosen move), never as an independent oracle on intent; any acceptance criterion needing
  "what the person really intended" must read the engine's own state, not a generated narrative string.
  Where it lands: M16 (run log / readable-trace renderer); cross-references M3.D (determinism).
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 1 (CO4).
  Dependencies: none. Cost: small — a documentation/discipline rule, not new code.

- [ ] T-326 ⟨later⟩ **Report collapse-onset tick and inter-arm delay, not only the endpoint.**
  Where a counterfactual-arm effect accrues gradually over ticks, M11 acceptance tests should additionally
  report the first tick at which the effect reaches a stated threshold and the delay between arms reaching
  that threshold, not only the final-state comparison.
  Where it lands: M11 (acceptance tests) / M16 (run log — needs to expose per-tick trajectory, not just
  endpoint).
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 2 (RH2), paper's "collapse round" t½ metric
  (Eq. 11, §3.5/§5.3/Table 9).
  Dependencies: needs M16's run log to expose per-tick series where it currently may only retain endpoints —
  check before scoping as trivial. Cost: medium.

- [ ] T-327 ⟨later⟩ **Classify final states into named categories, not variance alone.**
  Where an acceptance test or report characterizes a family-level outcome with a single dispersion statistic,
  it must also classify runs into named final-state categories (e.g. "one camp," "two camps," "near-split,"
  "diffuse") rather than relying on variance alone, since a given variance value is compatible with very
  different qualitative outcomes.
  Where it lands: M11 (acceptance tests / reporting), M16 (run log rendering).
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 2 (RH3).
  Dependencies: none. Cost: medium — a new classification rule over existing state.

- [ ] T-328 ⟨later⟩ **Flag conclusions whose effect sign is inconsistent across seeds.**
  Where a run-ensemble report computes a treatment-vs-control difference, it must additionally report whether
  the effect's sign is consistent across all seeds in the ensemble (not just a significant pooled mean), and
  flag as "unstable" any conclusion whose sign differs across seeds.
  Where it lands: M11 (acceptance tests) / Phase E (ensemble runner).
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 2 (RH4), paper's sign-agreement finding (14–23 of
  36 seeds, §5.4 Table 10 panel B).
  Dependencies: none — complements the existing ensemble/never-single-run discipline. Cost: small.

- [ ] T-329 ⟨later⟩ **Screen mitigation effects for regression-to-the-mean.**
  Where mitigation/intervention effect sizes are evaluated against a counterfactual baseline, the report
  should check whether the effect size correlates with how far the baseline itself had already moved, i.e.
  screen for regression-to-the-mean before attributing an intervention effect.
  Where it lands: M11 (acceptance tests), especially Phase E counterfactual-arm comparisons.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 2 (RH5).
  Dependencies: none. Cost: small — a post-hoc correlation check over existing arm data.

- [ ] T-330 ⟨later⟩ **Bundled-manipulation disclosure rule for counterfactual arms.**
  When a counterfactual arm differs from its baseline in more than one mechanism simultaneously, the run log
  and any report of that arm's result must state explicitly which mechanisms differ and must not claim the
  effect isolates any single one of them; isolating a single mechanism's effect requires a dedicated
  single-mechanism arm.
  Where it lands: M11 acceptance tests / Phase E ensemble runner reporting rules.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 3 (PC1).
  Dependencies: none. Cost: small — a reporting-discipline rule.

- [ ] T-331 ⟨later⟩ **Verbosity/length confound check for derived readouts.**
  Any acceptance test or Phase E readout that could covary with run length or event volume (e.g. symptom load,
  cutoff duration) should report its association with raw event/tick count alongside the primary effect, so a
  result is not an artifact of "more ticks = more opportunity to accumulate X."
  Where it lands: M11 acceptance tests; Phase E reporting.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 3 (PC2).
  Dependencies: none. Cost: small — a post-hoc correlation check.

- [ ] T-332 ⟨later⟩ **Game-theoretic reference-point distance readout for triangle decisions.**
  A Family-level acceptance test (Phase E) should compute, for any triangle or three-plus-person subgroup
  decision point (e.g. a nodal-event response, a coalition against a cutoff member), a game-theoretic
  reference point — e.g. a symmetric Nash-bargaining-style split of the "anxiety budget" allocation under that
  triangle's declared payoffs — and report the signed distance between the engine's emergent allocation and
  that reference point as a run-log statistic, not as a pass/fail gate.
  Where it lands: M17 (Phase E: ensemble runner / counterfactual arms), alongside M11 acceptance-test reporting
  conventions.
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 4 (SN1), paper's NBS definition and distance/rank
  metrics (Eq. 2, 6–8, §2.6).
  Dependencies: none for the reporting metric itself; the owner should confirm a reference-point distance stat
  is wanted as a reportable readout (not a scoring gate) before this is scoped further. Cost: medium —
  introduces a new game-theoretic reference computation.

- [ ] T-333 ⟨later⟩ **Run-log divergence attribution must name the specific structural mechanism.**
  When a run-log event attributes a divergence between expected and observed group-level outcome (e.g. a
  triangle stabilizing around a symptomatic member rather than resolving), the log entry must name the
  specific structural mechanism responsible (which tie, which policy rule, which invariant) rather than
  reporting only the aggregate divergence, following the SHOWN/ARGUED distinction already used in the spec's
  own citation style.
  Where it lands: M16 (run log / readable-trace renderer).
  Evidence: `papers/SWEEP_READING_REPORTS_2026-12-07.md` Part 4 (SN2).
  Dependencies: none. Cost: small — a reporting-discipline rule over existing attribution logic.

---

Twelve candidates (CO1–CO4, RH2–RH5, PC1–PC2, SN1–SN2) from four deep-reviewed papers became twelve items
(T-322–T-333), none merged (each targets a distinct mechanism or reporting rule), none rejected on merit,
none carrying a hard scoping dependency — T-323 and T-326 note soft dependencies (reuse of another item's
field; confirming the run log already exposes per-tick trajectories) that do not block drafting. Nothing is
built and nothing enters the spec until the owner assigns this set to a revision.
