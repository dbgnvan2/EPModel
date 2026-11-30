# Paper candidate review — 2026-11-30 batch

Provenance: `papers/SWEEP_READING_REPORTS_2026-11-30.md` (Parts 1–4) and
`papers/SPEC_CANDIDATES_plain_language_2026-11-30.md`. Holding item: T-303 in
`docs/todo/2026-09-27_paper_material.md`.

**Review method.** Each candidate was asked four questions: (1) is the gap real — does the v2 spec already
cover it? (2) is it in scope — mechanism, inference validity, or reporting, not an imported scoring device?
(3) is it blocked — on an owner theory decision, another candidate, or an unbuilt module? (4) is it worth the
running cost? Overlap checks grepped `docs/bowen_agent_model_spec_v2.md`,
`papers/SPEC_CANDIDATES_from_preprints_2026-09-20.md`, `papers/SPEC_CANDIDATES_plain_language_*.md`, and
`docs/todo/2026-09-27_paper_material.md`.

## Verdict table

| Item | Source candidate | Verdict |
|---|---|---|
| T-304 | CI1 | include |
| T-305 | CI2 | include |
| T-306 | CI3 | include-with-dependency |
| T-307 | CA1 | include |
| T-308 | CA2 | include |
| T-309 | CA3 | include |
| T-310 | CA4 | include-with-dependency |
| T-311 | CA5 | include |

No candidate rejected. CI4 and CI5 (from the CI paper) were read but already covered by `M11.D.16`/`M3.D.4–D.5`
and `M17.A.1`/`M17.D.4` respectively — the reader did not write them up as numbered candidates, so there is
nothing to review here. SS (2611.31543) and MT (2611.33327) are both digested as 0-candidate reads for the same
reason; see their report sections for the overlap citations.

## Items

- [ ] T-304 ⟨later⟩ **Seed, not agent, is the unit of replication.**
  Phase E's ensemble runner MUST treat the *seed* (one full run of the 12-person family) as the unit of
  replication for any `M11.C` acceptance criterion. Reports that break a readout down by individual agent or
  triangle within a single seed MUST be labeled descriptive only, never used to inflate the effective sample
  size behind a CI or p-value. Lands at: M17 (ensemble runner/readouts) and hardens `M11.2`'s existing
  "ensemble-level testing" language with an explicit non-independence rationale; no new requirement ID needed,
  this amends `M11.2`'s wording. Evidence: `SWEEP_READING_REPORTS_2026-11-30.md` Part 3, candidate CI1 — the
  paper's §3.4 "Unit of analysis" argument and Table 9's ICC(1) up to 0.129 / design-effect up to 1.91 among
  agents sharing one run. Dependencies: none — pure reporting-discipline hardening. Cost: low, no new mechanism.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-305 ⟨later⟩ **Intra-run clustering diagnostic in the run log.**
  When M17's readout schema reports a directional criterion with a within-seed agent- or dyad-level breakdown
  (e.g. `M11.C.2`'s symptom-concentration test), the run log SHOULD additionally report an estimated
  intra-class correlation (or comparable clustering measure) across the 12 agents of that family, so readers
  can judge whether within-seed pooling would have overstated precision. Lands at: M16 (run log) / M17.G
  (robustness audit record) as a new optional diagnostic field, free ID `M17.G.<next>` (confirm against current
  M17.G count before use — none assigned yet in the spec as of 2026-11-30). Evidence:
  `SWEEP_READING_REPORTS_2026-11-30.md` Part 3, candidate CI2 — Table 9's ICC(1)-and-design-effect template.
  Dependencies: logically follows T-304 (same underlying statistic). Cost: small, pure post-hoc stat on
  already-logged state; no purity conflict with M16.B.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-306 ⟨later⟩ **Matched-processing-load control for external-agent contact tests.**
  Where a Phase E arm compares a family with an added external agent (coach/doctor/teacher) against a baseline
  without that contact (e.g. `M11.C.17`'s coached-vs-uncoached arms), the baseline SHOULD be checked against a
  further control matching the *volume* of internal appraisal/processing the contacted arm receives (e.g.
  extra self-directed appraisal cycles) but withholding the external tie itself — bounding how much of any
  measured effect is "more deliberation" versus "the specific relationship." Lands at: M11 (acceptance tests,
  `M11.C.17` family) / Phase E arm design guidance. Evidence: `SWEEP_READING_REPORTS_2026-11-30.md` Part 3,
  candidate CI3 — modeled on the paper's C6 solo-generation control (Finding 5, §3.2), which reproduces part but
  not all of the interaction effect. **Dependency / owner decision needed:** what "matched processing volume
  without the tie" means in EPModel's non-LLM rule engine (e.g., extra appraisal passes with no new inbox
  event) must be defined before this is a testable requirement — not yet scoped. Cost: moderate.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-307 ⟨later⟩ **Relevance-weighted attention-budget cap on Event incorporation.**
  An `Event` of type information-delivery SHOULD carry a `relevance` value in [0,1] (how closely it matches the
  receiving Person's current beliefs/concerns), separate from raw intensity/length; a Person's per-tick
  information-processing capacity (`attention_budget`) MUST cap how much total relevance-weighted content is
  actually incorporated into beliefs/anxiety that tick, with excess content contributing to anxiety/symptom
  load but not belief updates. Lands at: M1 (Event fields) / M4 (policy — belief update rule) / M10
  (parameters); free field names, no ID collision found. Evidence: `SWEEP_READING_REPORTS_2026-11-30.md` Part
  4, candidate CA1 — the paper's E = ρ·min(N,K) formalism; empirically, effective (used + relevant) content was
  ~10% of delivered feed, and anxiety rose regardless of relevance. Dependencies: none, but overlaps CA2/CA3 —
  design together. Cost: low-moderate, one or two numeric fields plus a cap rule; invented constant must be
  labelled per M10 convention.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-308 ⟨later⟩ **Exposure-driven anxiety floor independent of relevance ("anxiety-as-tax").**
  Receiving/processing any inbound Event MUST impose a nonzero chronic/acute anxiety increment proportional to
  its volume, independent of the event's relevance or valence; relevance MAY reduce the processing-effort
  component but MUST NOT zero out the exposure-anxiety increment. Lands at: M4 (policy, anxiety update) / M11
  (acceptance test — mutate out the volume term, confirm an ensemble-level test goes red). Evidence:
  `SWEEP_READING_REPORTS_2026-11-30.md` Part 4, candidate CA2 — decision anxiety rose at all three relevance
  tertiles (0.28/0.29/0.41) even where burden barely rose. Dependencies: none. Cost: low, one additive term;
  invented magnitude must be labelled; no conflict with purity/determinism.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-309 ⟨later⟩ **Targeted-advice vs. broadcast Event subtypes with distinct relevance priors.**
  The Event taxonomy MUST distinguish `targeted-advice` (single sender, addressed to one Person, informed by
  that Person's own state) from `broadcast-information` (same content delivered to many Persons regardless of
  state); targeted-advice Events SHOULD carry a higher default per-character relevance prior than broadcast
  Events of the same move type. Lands at: M1 (Event taxonomy) / M10 (default parameter priors); grepped for
  "information overload", "institutional agent", "effective information", "digital divide" — no existing
  requirement covers this. Evidence: `SWEEP_READING_REPORTS_2026-11-30.md` Part 4, candidate CA3 — one short
  agent-specific rank-mentor speech outperformed a 4× longer generic feed on every decision-quality measure.
  Dependencies: complements T-307 (attention-budget cap uses this relevance prior) — design together. Cost:
  low-moderate, mostly a taxonomy/default-parameter addition.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-310 ⟨later⟩ **Informational vs. emotional support acting on different state variables.**
  A support-type Event (from a coach/doctor/teacher/extended-family Person) MUST be tagged as
  information-bearing, affect-only, or both; an affect-only support Event MUST NOT alter a receiving Person's
  beliefs or decision inputs, but MAY cause the receiver to re-process/re-attend to previously-received-but-
  unused information already in their inbox history. Lands at: M1 (Event tag) / M4 (policy — the re-attend-to-
  old-inbox-content effect is itself new, nonobvious machinery). Evidence:
  `SWEEP_READING_REPORTS_2026-11-30.md` Part 4, candidate CA4 — the supportive mentor added no facts yet caused
  agents to go back and use 0.60 more previously-ignored items, with no further anxiety reduction; ties to the
  optimal-matching-of-support-to-stressor-type literature (Cohen & Wills 1985; Cutrona 1990) the paper cites.
  **Dependency / owner decision needed:** the "unused inbox history" retrieval mechanism is new machinery beyond
  a simple tag and needs scoping before full adoption. Cost: moderate.
  ⟦batch: paper-method proposals (2026-11-30)⟧

- [ ] T-311 ⟨later⟩ **Affirmation-of-flagged-risk logging rule.**
  When a support-type Event from an external agent affirms a Person's current decision/position, the engine
  SHOULD log (M16) whether that position was previously flagged as fragile/risky by another Event in the same
  window, so run-traces can surface affirmation-of-a-bad-position as a distinct, auditable pattern. Lands at:
  M16 (run log / readable-trace) / M11 (diagnostic, not necessarily a gating acceptance test). Evidence:
  `SWEEP_READING_REPORTS_2026-11-30.md` Part 4, candidate CA5 — the supportive mentor called a fragile
  single-safe-choice list "a way out you left for yourself" right after the rank mentor flagged it as risky.
  Dependencies: none — pure observer-only logging addition, consistent with M16.B purity. Cost: low.
  ⟦batch: paper-method proposals (2026-11-30)⟧

## Closing note

Eight candidates (CI1–CI3, CA1–CA5) from four deep-reviewed papers became eight items (T-304–T-311), none
merged — each addresses a distinct mechanism or reporting rule with no overlapping requirement text. Six are
ready to adopt as stated (T-304, T-305, T-307, T-308, T-309, T-311); two (T-306, T-310) carry an explicit
scoping dependency the owner needs to resolve before they can be written as testable requirements. CI4, CI5, SS
and MT produced no items — confirmed already covered by existing spec requirements during the reads, not
asserted from memory.
