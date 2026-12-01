# Rerun: reading report for the 2026-11-16 Agent Papers Digest

Independent second pass, produced 2026-11-16 by the `agent-papers` skill in a Claude chat session. It does not
replace `papers/SWEEP_READING_REPORTS_2026-11-16.md`; it exists so the two can be compared
(`COMPARISON_2026-11-16.md` in this folder). The candidate list in section 3 was fixed before the existing
report's Part B sections were read. Independence is partial: the existing files' headings and the DIGEST.md
screening entry had already been seen when the skill was being written.

**Status: none of these candidates is in the spec.**

## 1. Source and screen

Source: Gmail, "Agent Papers Digest — 2026-11-16 (1/3)"; its body lists all 11 papers. Messages 2/3 and 3/3
were not opened. Screen against the level criterion:

| arXiv ID | Paper | Screen | Read |
|---|---|---|---|
| 2611.10641v1 | Same Contacts, Different Rooms | candidate | full text incl. appendix |
| 2611.11212v1 | Deterministic Narrative Gravity | candidate | full text (no appendix exists) |
| 2611.11064v1 | GARP | candidate | full text |
| 2611.10508v2 | Imperfectly Imperfect | surfaced adjacent | MAIN TEXT ONLY (sections 1-6); appendices A-B not read |
| 2611.12392v1 | SPACE | surfaced adjacent | MAIN TEXT ONLY (sections 1-7, Limitations); appendices A-F not read |
| 2611.15655 | Event-Affect Decoupling | adjacent, not read | single-agent memory retrieval; no interacting agents |
| 2611.02988 | Can You Predict the Next Mind? | adjacent, not read | single-model forecasting benchmark |
| 2611.18436 | Silicon Sampling Protocol | out on level grounds | survey scale |
| 2611.12344 | Synthetic Population Fragility | out on level grounds | population/mobility scale |
| 2611.10999 | Differentiable ABM supply chains | out on level grounds | operations scale |
| 2611.13947 | Regional traffic simulation | out on level grounds | population scale |

The screen matches the existing DIGEST.md entry.

## 2. Reports (compact)

### Part 1: Same Contacts, Different Rooms (2611.10641v1)

- [PAPER] Not a simulation: every meeting starts from initial stances and the readout is "a one-step response
  to the people present" (§3). Sequential runs with state updates are named as the next step, not done (§6).
- [PAPER] Design: six members, three schedules with identical pair-contact matrices (120 dyadic contacts, 60
  moved). Meeting counts are 40, 40 and 26; "the schedules equate pair contacts but not meeting count or
  tokens" (§3 Schedules; §6 Limitations).
- [PAPER] Resize moves group support more than regroup: RMS 4.36 vs 2.59 pp, difference 1.77 [1.50, 2.03], in
  6/6 models and 81/84 model-topic cells (§5.1, Table 1).
- [PAPER] Signed resize effect flips by model (-0.34 to +3.19 pp) but is +1.72 pp toward the core's initial
  majority in every model (§5.1, Fig. 2b).
- [PAPER] The static-network and meeting-wise predictions of one rule differ by an exact Jensen gap of the
  sigmoid, bounded by (sqrt(3)/36)·Var of the meeting logits (Eq. 4-5, Appendix C); dispersion tracks the gap
  with log-log r = 0.97 (Fig. 4b). With 1/n weights the network predicts zero difference while meeting-wise
  predictions differ by up to 8.46 pp RMS (Table 8).
- [PAPER] Influence is sub-additive in these models: four peers exert 1.16-1.28 times the influence of two
  (Table 6); summing pairwise effects gives R² of -0.71 to -3.12 in five of six models (§5.2).
- [PAPER] Scope statement: the claims "should not be read as estimates of human group behaviour" (Ethical
  Statement); six small open-weight models (1.2B-4B).
- [INFERENCE] The Jensen-gap result is mathematics and transfers to any readout that averages a bounded or
  saturating quantity. The size and direction findings are about small LLMs and do not transfer to a
  theory-sourced human model.

Not transferable / cautions: one-step readout only; majority amplification and the sublinear exponent are
LLM measurements; the format analysis is "an exploratory analysis of saved measurements" (Appendix E).

### Part 2: Deterministic Narrative Gravity (2611.11212v1)

- [PAPER] Determinism is scoped: "run-to-run determinism for a fixed execution environment, not invariance
  across hardware or software versions" (§2.1.3).
- [PAPER] Two H100 nodes with different driver versions gave identical SHA-256 digests; RTX 5080 vs H100
  branched at turn 2 on complex prompts (§2.1.4).
- [PAPER] State carried between calls broke determinism: with `keep_alive=-1`, identical runs "diverged early
  at T2 due to accumulated KV cache state"; `keep_alive=0` removed it (Table 2 note).
- [PAPER] Hashes are taken after "temporal-field filtering" of prompts, payloads, responses and normalised
  JSON (§2.1.4).
- [PAPER] Architecture: an LLM classifies incoming speech into pressure and novelty items; a Python engine
  computes dissonance and picks one of four modes by fixed thresholds (0.65, 0.50, 0.25); gated "inner
  voices" are rendered as prose and injected (§2.3).
- [PAPER] Evaluation: 7 models × 3 friction levels × 2 conditions = 42 six-turn sessions, one per cell.
  Condition labels were blinded for coding by the two authors, 95.2% initial agreement (§2.4.1).
- [PAPER] Headline: open terminal state in 12/21 scaffolded sessions (9/9 for official ≥12B models) vs 0/21
  ablated (Abstract, §3.1).
- [INFERENCE] Cautions. (a) One deterministic session per cell, so no variance estimate exists. (b) The only
  ablation removes the whole scaffold, so no component (doubt gate, voices, habituation) is tested alone.
  (c) Conclusion 1 claims "absolute reproducibility" on RTX 5080 and H100, which §1.4 and §2.1.4 contradict.
  (d) The outcome coders are the authors.

Not transferable / cautions: every mechanism here exists to counter LLM sycophancy; EPModel has no LLM in
the decision path (`M3.D.6`). Only the reproducibility engineering transfers.

### Part 3: GARP (2611.11064v1)

- [PAPER] Traits compile to numeric parameters as well as prompt text because "a personality that only colors
  text does not change what a small model's agent does" (§I; §III-A4).
- [PAPER] Closeness = familiarity × max(sentiment, 0) scales emotion contagion (§III-A6).
- [PAPER] Editing a trait "re-derives ... the decay rates from their pre-trait base" (§III-A4, Live editing).
- [PAPER] A warmth multiplier of 1.375 gave 0.41 vs 0.40 after the same apology, "smaller than the variation
  we saw across runs"; it was raised to 1.75 (§VI c).
- [PAPER] Repeated evidence: "Four near-duplicate notes about coffee outweighed a single note about a party";
  the system now keeps "one summary per conversation in memory" (§VI d, e).
- [PAPER] Relayed information: under first-heard-wins, a time invented by an uninvited agent blocked the
  host's later correction; the host's statement now takes precedence (§VI e).
- [PAPER] Evaluation: 25/27 runs passed log-based checks; personality variants were "recorded until its goal
  passes, at most three takes" (§V-C). No human raters, no subsystem ablation (§VII).
- [INFERENCE] Evidence quality is low for spec purposes: design descriptions and authors' anecdotes, no
  controlled experiment, and selection on outcome in the personality pairs.

Not transferable / cautions: the closeness formula contradicts `M1.B.8` and `M15.C.1` (negative feeling binds
a family as well as positive); needs/affordance/planning machinery is LLM game-agent engineering.

### Part 4: Imperfectly Imperfect (2611.10508v2) — main text only

- [PAPER] Self-report traits recover (calibration R² .74-.93 NFC, .79-.96 Big Five); performance does not:
  all Claude Sonnet 4.6 agents score 4/4 on both CRTs at every assigned level, variance zero, calibration
  "cannot be estimated" (§5.1).
- [PAPER] A matching mean hides a wrong distribution: Sonnet 5's CRT2 mean shift is +0.16 (interval includes
  0) yet the distribution diverges (JS 0.42) (§5.1, Fig. 1).
- [PAPER] Two tests that correlate .36 in people correlate .88-.97 in the three runs that vary (§5.4).
- [PAPER] Behaviour is compressed in one direction: 8-11 of 15 coded behaviours exceed people by ≥20 points,
  every such gap an excess (§5.5).
- [PAPER] "Preserved means not detectably different, not shown identical"; verdicts are uncorrected, so about
  one in twenty reads as a departure under perfect fidelity (§4.4).
- [INFERENCE] Every finding is a comparison against a human sample. EPModel has no human data, so only the
  shape of two checks could transfer: a graded parameter that yields a degenerate readout, and two readouts
  that should be distinct coming out as one.

Not transferable / cautions: all failure modes are LLM persona-prompting failures; EPModel's policy is a
rule, not a prompted model.

### Part 5: SPACE (2611.12392v1) — main text only

- [PAPER] MBTI Thinking/Feeling variants trained by DPO on four 3B-8B models; "prompting can shift generation
  style" while trained tendencies persist (Abstract).
- [PAPER] Capability roughly stable under training: 22 of 24 accuracy changes below 1.2 points (§6.1, Table 3).
- [PAPER] Under opposing prompts 73.9% of 138 comparisons are retained and 26.1% reversed (Table 4).
- [PAPER] "The absence of reversal alone does not establish that its influence is unchanged" (§4.4); e.g.
  31.3% → 66.3% against Base 74.3% (Fig. 8a).
- [INFERENCE] Single-model benchmark with no interacting agents. It bears on the closed LLM-agent experiment
  line, not on the rule-based engine.

Not transferable / cautions: MBTI T/F is the only dimension in the main text; effects vary by task and model.

## 3. Candidate additions

Five candidates. Three papers return one or two; SPACE returns NONE.

### R-SC1 — A composite readout declares where its nonlinearity sits relative to averaging
- **Proposed requirement:** Any readout that averages a bounded, clamped or saturating quantity over events,
  persons or seeds MUST declare whether the nonlinear step is applied before or after the averaging, and
  SHOULD report the dispersion of the values being averaged.
- **Where:** M17 (Phase E reporting); a named dimension under `M17.G.1`.
- **Evidence:** Eq. 3-5, Appendix C, Fig. 4b, Table 8. **SHOWN** (formal identity plus measurement). The
  identity does not depend on the agents being LLMs.
- **Changes:** adds a reporting rule; inference validity.
- **Overlap check:** `M11.1c` covers float summation order (numerically equivalent re-encodings); `M17.G.1`
  lists "same-tick aggregation" as an audit dimension. Neither covers placement. Not in earlier candidates.
- **Cost / risk:** low; no conflict with standing rules.

### R-SC2 — Arms that repackage the same contacts declare which exposure totals are held fixed
- **Proposed requirement:** When arms differ in who is present together for the same contacts (the first case
  is `M11.C.7`'s joint, one-spouse and sided arms), the arm specification MUST state which exposure totals are
  held fixed — events per tie, number of occasions, total intensity delivered — and which are not, and the
  run log MUST verify the fixed ones.
- **Where:** M17.C, extending `M17.C.3` from initial structure to exposure.
- **Evidence:** §3 Schedules and §6 Limitations (pair contacts equated, meeting count and tokens not); §5.1
  shows packaging alone changes the outcome. **SHOWN** that packaging matters in LLM collectives; the design
  rule is **ARGUED**.
- **Changes:** adds a test-design rule; inference validity.
- **Overlap check:** `M17.C.3` covers number of ties, total conductance, bond energy, generation structure.
  It does not cover event exposure.
- **Cost / risk:** low. `M11.C.7` already fixes "the coach's parameters and schedule"; this makes the fixed
  totals explicit and logged.

### R-DG1 — The byte-identity claim is scoped to a recorded execution environment
- **Proposed requirement:** The log header (`M16.A.1`) MUST carry the interpreter version and machine
  architecture, and `M3.D.5`'s byte-identity MUST be claimed only within one recorded environment; results
  from two environments MUST NOT be merged until a cross-check has shown them identical.
- **Where:** M16.A.1, M3.D.5.
- **Evidence:** §2.1.3 and §2.1.4. **SHOWN** for GPU inference. That a pure-Python engine using `math` can
  differ across platforms is **INFERENCE**.
- **Changes:** reporting rule; inference validity.
- **Overlap check:** the spec has no mention of platform or interpreter. The practice already exists outside
  the spec: `docs/two_mac_sweep.md` and `tools/two_mac_sweep.py` compare Python, CPU, macOS and NumPy and run
  a cross-check before every split. This candidate would put the existing practice into the spec.
- **Cost / risk:** low. Header bytes change, so stored digests change once.

### R-GA1 — One occasion is one piece of evidence for a belief (weakest of the five)
- **Proposed requirement:** A belief write (`M9.8`) SHOULD count a relayed account of an occasion the person
  has already received as the same evidence, not as a further observation.
- **Where:** M9 (belief layer), with `M1.F.4` and `M9.4`.
- **Evidence:** §VI d-e. **ARGUED** from two anecdotes in an LLM memory system, no experiment. Transfer to
  EPModel is **INFERENCE**.
- **Changes:** mechanism change; needs one `[I]` rule for identifying an occasion.
- **Overlap check:** `M9.8` writes from delivered events by an `[I]` smoothing rule and is silent on repeats.
  `M4.G.1` hardens tie state on repeated moves, a different object.
- **Cost / risk:** this is a mechanism with no source in the Bowen corpus. Whether repetition should count
  in a family is a theory question for the owner; the paper cannot answer it.

### R-GC1 — Readouts the theory treats as distinct must not come out as one (owner decision needed)
- **Proposed requirement:** For each declared pair of readouts the theory holds distinct, Phase E SHOULD
  report their across-person correlation per arm and flag a pair above a declared `[I]` ceiling as
  indistinguishable in this configuration.
- **Where:** M17.B.
- **Evidence:** §5.4 (.36 in people, .88-.97 in agents). **SHOWN** for prompted LLM agents; transfer is
  **INFERENCE**, and EPModel has no human correlation to compare against.
- **Changes:** reporting rule; inference validity.
- **Overlap check:** `M11.C.29` and `M11.C.19` test two specific distinctions; no general rule.
- **Cost / risk:** the ceiling is invented and the pairs must be chosen by the owner; a badly chosen pair
  yields a check that can only fail.

### Checked and already covered (not written up)
- Second run sees no state from the first (DNG Table 2 note) — `M11.D.6`, `test_m11d6_second_run_is_clean`.
- Same-seed byte identity across processes — `M11.D.5`, `M16.T.5`.
- Graded parameter with a readout stuck at a bound (Imperfectly Imperfect §5.1) — the readout-saturation rule
  (C24, in the spec beside `M11.4a`) and `M11.4e`.
- Not detectably different is not equivalent (§4.4) — `M11.4a`. Uncorrected multiplicity — `M11.4e`, `M17.A.3`.
- Effect smaller than run-to-run variation (GARP §VI c) — `M17.A.4`, `M17.A.1`.
- Accept-until-pass captures (GARP §V-C) — `M11.2`.
- Scenario rule scoped to its scene (GARP §III-A6) — `M17.D.3`.
- Traits as numeric parameters; derived values recomputed from base (GARP §III-A4) — `M10.A.1`.
- Arm-blind coding (DNG §2.4.1) — the engine is arm-blind (`M17.D.3`); human trace reading is outside the v2 spec.
- Co-presence recorded per event (Same Contacts §6) — `M1.F.1`, `M1.F.1b` (witness sets computed per event).

### Considered and rejected
- Sublinear influence of co-present others and majority amplification as an EPModel mechanism (Same Contacts
  §5.1-5.2): measured on 1.2B-4B LLMs, and the paper says not to read it as human group behaviour.
- A novelty channel with a doubt gate (DNG §2.3.3): a design description; the paper never tests it alone.
- Residual-fraction reporting (SPACE §4.4): a magnitude ratio, in a project whose corpus supports directions
  and not magnitudes; `M17.A.4` and `M17.E.2` already handle size.
- Capability-only arm (SPACE §4.2): no EPModel object it clearly constrains.

## 4. Owner questions
1. R-GA1: does repetition of one occasion count as more evidence in a family? Theory question.
2. R-GC1: which pairs of readouts does the theory hold distinct enough to check?
3. R-DG1: put the two-Mac environment practice into the spec, or leave it as tooling?
