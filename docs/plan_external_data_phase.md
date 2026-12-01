# Plan — the external data phase: published studies as checks, and possibly as calibration targets

*Status: **draft for the owner**, written by Claude 2026-11-19 at the owner's request ("create a specification for this
phase of work on the model. It's a separate complex phase."). Nothing here is approved. Section 2 lists the decisions
the owner must make before any of it is built; D1 decides whether this phase stays inside the current spec or amends
§0.5. Spec revision numbers below were written when revision 66 was the last applied; revision 72 is the last applied
now (`docs/STATUS.md`, 2026-11-30).*

## 1. Why

The reinterpretation of van Dijk et al. (2020) compared the model with a meta-analysis of 115 samples of divorced
families. After revision 65 (`docs/proposal_reactivity_conflict_divorce.md` §4.1) the model reproduces some of the
published pattern and misses the rest:

| Association | Model, rev 65 | van Dijk et al. (2020), pooled |
|---|---|---|
| Interparental conflict and child focus (role diffusion in the meta-analysis) | .09 [−.02, .20] | .31 |
| Interparental conflict and child symptoms | .29 | .15 to .19 |
| Child focus and child symptoms | .52 | .14 to .22 |

Conflict occupies about 15% of weeks on average and up to 72% in the most conflictual family. A divorce did not raise
conflict between the former spouses. Published trajectories suggest that may be correct on average: in the Australian
separated-parents studies (Qu et al., 2014, reported by AIFS) reports of "lots of conflict or fearful" fell from 17% to
14% (fathers) and 20% to 17% (mothers) over about five years, and 4% of parents described the relationship negatively
at every wave.

The corpus supplies directions, orderings and mechanisms and almost no magnitudes (§0.5). Published family studies
supply magnitudes: base rates, distributions, correlations and some lagged effects. This phase sets out how they may be
used without destroying the model's value as a test of the theory.

## 2. What the spec allows now, and the decisions the owner must make

The current spec permits external numbers as **checks** only:

- `§0.5` and `M0.4`: acceptance tests assert directions between arms, not thresholds.
- `M10.C.2a`: one external target (Skowron & Friedlander, 1998, r = .64) "MAY be used to check an ensemble's
  differentiation–anxiety coupling and MUST NOT be used to set a parameter."
- `M10.C.4`, `M10.C.3a`: stated bounds and shapes are checks on output, never settable.
- `M10.B.4`: constants are frozen before the acceptance suite runs; a later change that moves an outcome makes the
  result post-hoc.
- `M11.F.9(c)`: a run whose parameters were adjusted to reproduce an observed outcome is a fit, never a comparison;
  the fit is non-identifiable with 60–90 free `[I]` parameters.
- `M11.F.10`: the model "has no measurements to calibrate against" and is "a consistency engine for one theory, not a
  predictive model of families."

Calibrating any constant to published family data therefore requires a spec amendment. It also changes what the model
is: a model tuned to family data is partly a model of families as measured, not only of the theory as read.

| # | Decision | Options | Claude's recommendation |
|---|---|---|---|
| D1 | Role of external data | (a) **checks only**, within `M10.C.2a`'s rule, extended to a register of targets; (b) **checks, then calibration** of a declared, small subset of `[I]` constants against base rates only, with relations held out; (c) full calibration | (a) first, as stage 1. Decide (b) only after stage 1 shows which checks fail and by how much. (c) is not recommended: it makes the held-out tests circular |
| D2 | Family structure for the runs | Phase C family as now; a family with two or more children and a separation | Two or more children, so the sibling contrast (the paper's Prediction 3) can be read; separation at a declared week |
| D3 | Who extracts the data | Claude from published text; the owner; a research assistant | Claude drafts each register entry from the published text; the owner approves each before it is used |
| D4 | Study quality criteria | Declared before selection (§3.2) | As in §3.2 |
| D5 | Held-out list | Declared before any run (§3.4) | As in §3.4 |
| D6 | Whether to request the coded data from van Dijk et al. | Email the corresponding author; or extract from the primary studies | Ask first. No supplementary data or data deposit was found on PubMed, the Utrecht repository or the project page, and the Elsevier page did not load; the full text should be checked for an Appendix A or a data availability statement |

## 3. Work packages

### 3.1 WP1 — The external data register (`docs/theory/_EXTERNAL_DATA.md`, new)

The pattern of `docs/theory/_EXTERNAL_MEASURES.md`, one entry per statistic, not per study. Each entry carries:

- the full citation and DOI;
- sample: N, population, country, family type (intact, separated, step), child age;
- design: cross-sectional, longitudinal (waves and spacing), diary, sibling;
- the measure of each variable and its reporter (parent, child, observer);
- the statistic, its uncertainty, and the page or table it comes from;
- the limits that **MUST** travel with it in any report (shared-method variance, sampling frame, era);
- its role: `check`, `calibration` (only if D1 = b) or `held-out`, set once and never changed after a run has read it;
- whether the entry was read in full text or only in an abstract or summary.

Candidates already found (2026-11-19). None has been extracted yet; each needs reading in full before entry.

| Source | What it could supply | Read so far |
|---|---|---|
| van Dijk et al. (2020), *Clin. Psychol. Rev.* 79, 101861; corrigendum 88, 102060 (content not yet read) | pooled correlations among conflict, seven parenting dimensions and child internalizing and externalizing; moderators | full text earlier in the project; corrigendum not read |
| Primary studies of the meta-analysis, especially the longitudinal ones (26.5% of correlations) and those measuring role diffusion or triangulation | lagged associations; base rates (means, SDs) of conflict and symptom scales | not yet listed |
| Qu et al. (2014), AIFS separated-parents studies | post-separation conflict trajectory over about five years; share consistently negative | AIFS web summary |
| Jenkins, Simpson, Dunn, Rasbash & O'Connor (2005), *Child Dev.* 76, 24–39 | child externalizing predicts later marital conflict (+), stronger in stepfamilies; siblings differ in being argued about | press release and secondary summary only |
| Schermerhorn, Cummings, DeCarlo & Davies (2007), *J. Fam. Psychol.* 21, 259–269 | children's dysregulated responses predict later discord (+.35); agentic responses predict less (−.31) | full text |
| McCauley, Sloan, Xia & Fosco (2021), *J. Fam. Psychol.* 35, 128–137 | on high-triangulation days adolescents report more interparental conflict and parents do not | full text, coefficients from a summary, to verify |
| Jenkins, Rasbash & O'Connor (2003), *Dev. Psychol.* 39, 99–113 | marital dissatisfaction goes with more differential treatment of siblings | abstract only |
| Kamp Dush, Kotila & Schoppe-Sullivan (2011), *J. Fam. Psychol.* 25, 356–365 | supportive coparenting declines after dissolution | full text |
| "Detouring in the family system as an antecedent of children's adjustment problems", *J. Fam. Psychol.* (2020), doi 10.1037/fam0000727 | a direct test of detouring | not read (page did not load) |
| Maccoby & Mnookin (1992), *Dividing the Child* | shares of cooperative, conflicted and disengaged coparenting after separation | not read |
| Skowron & Friedlander (1998) | DSI–trait anxiety r = .64 (already `M10.C.2a`) | in register |
| The owner's estimate: conflictual divorced couples 25–75% of weeks, others about 3% | a check, `[I]`, already recorded in the reactivity proposal §3 | — |

### 3.2 Study quality criteria (D4)

Declared before selection, so that selection is not a hidden form of tuning. An entry is admitted when it has a stated
sampling frame, N ≥ 100 families, and a published statistic with its uncertainty. Longitudinal designs and reports from
more than one informant are preferred and flagged; a single-reporter cross-sectional statistic is admitted only as a
check and is labelled so. Every excluded candidate is listed with its reason.

### 3.3 WP2 — Measurement mapping (`config/external/mapping.md`, new)

Each register entry names the model readout it is compared with, and the mapping is graded `[I]`. Rules:

- Scale-free statistics (correlations, signs, shares above a declared threshold, ratios across arms) are preferred,
  because they do not need a mapping of units.
- A mean or SD from a questionnaire scale is compared only after an explicit, declared transform, and the transform is
  part of the registered target.
- Proposed correspondences, to be checked against the code: interparental conflict as the share of weeks with a
  `CONFLICT` act on the marital or former-marital tie, and its summed intensity; child focus as the parents' projection
  and triangling acts toward a child, with role diffusion described as a partial indicator; child symptoms as
  `symptom_load`. The readouts used in `Claude outputs/divorce_meta_probe/prediction_run.py` are the starting point.
- Reporter matters. A target from parents' reports is compared with a readout of the parents' **beliefs** where the
  model carries them (`M9.5`), not with ground truth; McCauley et al. (2021) is the case where the two differ.

### 3.4 WP3 — Registration (`docs/external_data_registration.md`, new)

Before any run reads a target, the registration file lists every target with its role, its readout, its mapping, the
comparison rule (inside the published 95% interval; sign; ordering) and what counts as a miss. Its hash is recorded in
the run's record. Proposed split, for D5:

| Role | Targets |
|---|---|
| Calibration (only if D1 = b) | post-separation conflict trajectory and the share consistently high-conflict (Qu et al., 2014); the owner's 25–75% and 3% estimate; base rates of conflict and symptoms from primary studies, once extracted |
| Held out | the three pooled correlations of the table in §1; the sign of child problems → later conflict (Jenkins et al., 2005); the signs of dysregulated and agentic responses → later discord (Schermerhorn et al., 2007); the parent–adolescent discrepancy (McCauley et al., 2021); the sibling contrast and the lagged conflict response to child focus (the paper's Predictions 3 and 4) |

The held-out targets include the ones on which Bowen theory and spillover differ. Tuning to them would remove the
model's ability to say anything about that difference, so they are never calibration targets under any option.

### 3.5 WP4 — The separated family scenario (`config/bowen/scenarios/`, new file)

A family of two parents and at least two children, a separation at a declared week, and at least five model years
after it, so that the waves of Qu et al. (about 15 months, 27 months and 5 years after separation) can be read. Stress,
level spread and seeds are declared in the scenario file. Uses revision 65's `SEPARATION` and `DIVORCE` events. The run
is long; it follows `two_mac_sweep.md` for splitting.

### 3.6 WP5 — Stage 1: checks only (D1 = a)

Run the registered scenario with every constant as it stands. Report each target as met, missed (with direction and
size) or not computable. Nothing is changed afterwards. Output: `docs/external_data_check_record.md`, carrying
`M11.F`'s framing block.

### 3.7 WP6 — Stage 2: calibration (only if the owner chooses D1 = b after stage 1)

- The owner declares the constants that may move (a short list, each `[I]`, with a range) and the calibration targets
  they may be set against. The number of constants **MUST NOT** exceed the number of calibration targets.
- Method: a grid or rejection sampling over the declared ranges (approximate Bayesian computation), accepting every
  parameter set whose outputs fall within each calibration target's declared tolerance. The whole accepted set is kept,
  not a best fit.
- Identifiability is reported: the spread of each constant across the accepted set, and the share of the prior range
  it covers.
- The calibration tool **MUST NOT** read a held-out target. This is enforced in code (§4) as well as by review.
- After calibration the constants are frozen (`M10.B.4`) and their values recorded with the registration hash.

### 3.8 WP7 — The held-out run

Run once on the frozen constants (stage 1's, or every accepted set from stage 2). For stage 2, each held-out result is
reported across the whole accepted set: a result that holds in every accepted set is reported as such; one whose sign
varies across the accepted set is reported as not identified (`M11.F.9(c)` point 3). Every result, met or missed, goes
in `docs/external_data_heldout_record.md`, with the label **fit** on calibration targets and **test** on held-out ones.
No constant changes after this run; a later change starts a new registration.

## 4. Acceptance criteria and their tests

Each test is written first and seen to fail.

| # | Criterion | Test |
|---|---|---|
| 1 | The register parser fails loudly on a missing field, an unknown role or a non-finite statistic (`M10.B.2`) | `tests/test_external_data.py::test_register_rejects_a_malformed_entry` |
| 2 | Every registered target names a readout that exists and runs on the scenario | `::test_every_target_has_a_computable_readout` |
| 3 | The calibration tool cannot load a held-out entry: it raises if asked | `::test_calibration_refuses_a_heldout_target` |
| 4 | The held-out runner refuses to run if the registration hash differs from the one recorded at calibration, or if a calibrated constant changed after it | `::test_heldout_run_refuses_a_changed_registration` |
| 5 | A target's role cannot change once a record has read it | `::test_a_read_targets_role_is_frozen` |
| 6 | Every record carries `M11.F`'s framing block and labels each row fit or test | `::test_record_labels_fit_and_test` |
| 7 | (Stage 2) The number of calibrated constants does not exceed the number of calibration targets | `::test_calibration_is_not_underdetermined_by_count` |
| 8 | (Stage 2) The accepted set, not a single best set, reaches the held-out run | `::test_heldout_runs_every_accepted_set` |

Stage 1 moves no engine code. A new scenario file moves the config hash, not the engine hash. Stage 2 changes constant
values in `config/bowen/constants.md`, which moves the config hash and makes every engine-keyed record stale; the
regeneration follows the usual rule, and `config/bowen/constants_changes.md` records each change with its reason
"calibrated, external data phase".

## 5. Spec changes (revision 67, draft, for the owner)

- **M10.D (new) — External data.** The register, the quality criteria, the mapping rule, the registration and the
  fit/test labelling, as in §3.
- **M10.C.2a** gains a sentence: further external targets are admitted through `M10.D`, as checks.
- If D1 = b: **§0.5** gains an exception naming `M10.D` as the one route by which a declared constant may be set from
  external data; **M11.F.10** is restated so that the model "has no measurements in the corpus to calibrate against" and
  any calibrated constant is named in every output that uses it; **M10.B.4** applies to calibrated constants unchanged.
- **M11.F.9(c)** is unchanged and applies in full: a calibrated run compared with a known outcome is a fit.

## 6. Order

1. Owner decisions D1–D6.
2. WP1 and WP2 drafted by Claude; each entry approved by the owner.
3. WP3, the registration, approved and hashed.
4. WP4 scenario and the tests of §4 (1, 2, 5, 6), then stage 1 (WP5).
5. Owner decides whether to go to stage 2. If yes: tests 3, 4, 7, 8, then WP6.
6. WP7, once.
7. The paper's Appendix A gains a section reporting the result, labelled fit or test row by row.

Review and push as for every batch: one full `learning-qa` pass and one correctness pass over the diff; the suite run
and its exit line read before any git command.

## 7. What is not in this phase

- Tuning to any held-out target, including the conflict–child-focus correlation.
- Any claim about a particular real family (`M11.F.9`).
- Any claim to reproduce measured differentiation (`M10.C.2b`).
- Changes to mechanisms. A held-out miss that points to a mechanism goes to the TODO list as a separate proposal, as
  revision 65 did.

## 8. Risks

- **Non-identifiability.** Even with base rates only, many parameter sets may fit; stage 2's accepted-set reporting
  exists for this reason.
- **Construct mismatch.** Role diffusion is not child focus; questionnaire conflict is not an act count. The mapping
  carries these as `[I]`, and a miss may be a mapping failure rather than a model failure.
- **Selection.** Choosing studies after seeing the model's output would be tuning by another route; §3.2 is declared
  first for this reason.
- **Population.** Most studies are from the US, UK, Netherlands and Australia, mostly clinic or community samples of
  particular eras; no target is a norm.
- **Scope drift.** Calibration toward family data moves the model from "consistency engine for one theory" toward a
  model of measured families. The owner decides how far, under D1.

## References

AIFS. *Understanding parenting disputes after separation* (reports Qu et al., 2014). https://aifs.gov.au/node/35306
Jenkins, J. M., Rasbash, J., & O'Connor, T. G. (2003). *Developmental Psychology*, 39(1), 99–113. doi:10.1037/0012-1649.39.1.99
Jenkins, J., Simpson, A., Dunn, J., Rasbash, J., & O'Connor, T. G. (2005). *Child Development*, 76, 24–39.
Kamp Dush, C. M., Kotila, L. E., & Schoppe-Sullivan, S. J. (2011). *Journal of Family Psychology*, 25(3), 356–365. doi:10.1037/a0023652
Maccoby, E. E., & Mnookin, R. H. (1992). *Dividing the child*. Harvard University Press.
McCauley, D. M., Sloan, C. J., Xia, M., & Fosco, G. M. (2021). *Journal of Family Psychology*, 35(2), 128–137. doi:10.1037/fam0000785
Schermerhorn, A. C., Cummings, E. M., DeCarlo, C. A., & Davies, P. T. (2007). *Journal of Family Psychology*, 21(2), 259–269. doi:10.1037/0893-3200.21.2.259
Skowron, E. A., & Friedlander, M. L. (1998). *Journal of Counseling Psychology*, 45(3), 235–246.
van Dijk, R., van der Valk, I. E., Deković, M., & Branje, S. (2020). *Clinical Psychology Review*, 79, 101861. doi:10.1016/j.cpr.2020.101861. Corrigendum: 88, 102060.
