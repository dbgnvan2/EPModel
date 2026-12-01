# Reading reports: five papers, full reads (2026-11-16 digest)

Produced 2026-11-16 from the 2026-11-16 method-literature digest. Three papers are the deep-review
candidates the sweep flagged in `DIGEST.md`/`INDEX.md` (individual/small-group ABM): *Same Contacts,
Different Rooms* (2611.10641), *Deterministic Narrative Gravity* (2611.11212) and *GARP* (2611.11064).
Two more were surfaced by screening because they map directly onto EPModel core concerns: *More Than Just
Style / SPACE* (2611.12392, the persona-to-behaviour gap) and *Imperfectly Imperfect* (2611.10508, graded
diversity versus variance collapse). All five were read in full from `pdftotext -layout` output by five
readers working under `sweep_readers_brief_2026-09-19/READER_TASK.md`. Each reader checked for overlap by
keyword search in the current spec (`docs/bowen_agent_model_spec_v2.md`),
`SPEC_CANDIDATES_from_preprints_2026-09-20.md`, the earlier `SPEC_CANDIDATES_plain_language_*.md` files, and
`docs/todo/2026-09-27_paper_material.md`'s held-for-later-revision section. Reports are reproduced as
written; only heading levels were changed. NG4/NG5 and GP5 are narrator-line only and do NOT enter the v2
spec.

**Status: none of these candidates is in the spec.** A plain-language explanation with examples is in
`SPEC_CANDIDATES_plain_language_2026-11-16.md`.

| Part | Paper | Candidates |
|---|---|---|
| 1 | Gu et al. 2026, *Same Contacts, Different Rooms: Meeting Format Shapes LLM Group Influence* (2611.10641v1) | MF1, MF2, MF3, MF4, MF5 |
| 2 | Colmenero-Fernández & Ortega Alvarado 2026, *Deterministic Narrative Gravity* (2611.11212v1) | NG1, NG2, NG3; narrator-only NG4, NG5 |
| 3 | Molino et al. 2026, *GARP: Real-Time Generative Agents on Local Hardware* (2611.11064v1) | GP1, GP2, GP3, GP4; narrator-only GP5 |
| 4 | Liu et al. 2026, *More Than Just Style: Benchmarking Personality Influence (SPACE)* (2611.12392v1) | SP1, SP2, SP3, SP4, SP5 |
| 5 | Weatherhead et al. 2026, *Imperfectly Imperfect: Graded Cognitive Diversity* (2611.10508v2) | GC1, GC2, GC3, GC4 |

Two loose ends the readers reported: `READER_TASK.md` cites a `DESIGN_LESSONS.md` that is not present in
`sweep_readers_brief_2026-09-19/`, and this batch's papers were all read against the brief plus the spec's
own rule numbers instead.

---

# Part 1: Same Contacts, Different Rooms — Meeting Format (2611.10641v1)

Gu, Cao & Zhu, *Same Contacts, Different Rooms: Meeting Format Shapes LLM Group Influence Beyond Pairwise Contact Counts*, arXiv 2611.10641v1 (physics.soc-ph), 7 Nov 2026. Read in full from the pdftotext -layout conversion (661 lines). Six open-weight models, 14 debate topics, 161,280 contact-matched configurations.

## A. Report

### 1. Simulation formalism
[PAPER] This is not a simulation and has no engine. There is no tick, no state update, no scheduling and no seeding of agent behaviour: "every meeting starts from the members' initial stances, so the readout is a one-step response to the people present" (§3, Readout and group support), and the authors state the sequential version is the *next* study, "not yet run" — "the natural next step is to run the contact-matched resize and regroup schedules as sequential meetings with state updates" (§6, Limitations).
[PAPER] What it does carry formally is an aggregation identity. Group support is a mean over members of a per-meeting mean (Eq. 1, person weighting), and the two ways of placing that mean — "applies Eq. 1 to p̂_ie" meeting-wise versus averaging logits then applying the sigmoid once (Eq. 3) — differ by an exact quantity they derive as the Jensen gap of the sigmoid (Eq. 4), with a Taylor bound |J_i| ≤ (√3/36)·Var_e(z_ie) (Eq. 5, Appendix C).
[INFERENCE] For M3/M16 the only usable content is negative: nothing here bears on clocks, ordering, determinism or batch semantics, because nothing is scheduled. The positive content is that the *unit of exposure* (a meeting) is a level the per-tick machinery does not have, and that where a nonlinearity sits relative to an averaging step is a modelling decision with a computable size.

### 2. Agent architecture
[PAPER] Agents are as thin as they can be made: each member holds "one human-written argument on each side, and its initial stance determines the side it argues"; within a run "all members … are instances of one base model and differ only in stance and argument" (§3, Members and topics). No memory, no policy, no goals, no learning, no state that survives a meeting.
[PAPER] The response is read off the model as a single number: the logit difference ℓ_ie between the two option tokens, converted by p_ie = σ(ℓ_ie) (§3). The authors flag this readout's hazards themselves — label biases, divergence from generated text (§2), and they reproduce the main contrast with a full-answer likelihood readout on two topics, 12/12 cells (Table 3).
[INFERENCE] Nothing transfers to M4's policy. That is a feature of the paper's design, not a shortfall: because the agents hold no state, the difference between schedules can only be the format. EPModel cannot copy this — its persons carry anxiety, level, beliefs and a learned policy — which is exactly why the format effect has to be *tested* there rather than assumed.

### 3. Interaction and network structure — the paper's whole content
[PAPER] A contact-matched intervention: base is 2T + 5P (40 meetings), regroup replaces the four triads P with four others P′ (40 meetings), resize replaces the ten triads among members 1–5 with six five-person meetings (26 meetings). All three share one pair-contact matrix of 120 dyadic contacts, and "each intervention removes and adds 60" exposures (Figure 1, Figure 1d). Members 1–5 attend 22 meetings in base and regroup, 16 in resize; member 6 attends 10 in all three (Figure 1 caption).
[PAPER] Magnitude: resize RMS 4.36 pp against regroup 2.59 pp, a difference of 1.77 pp [1.50, 2.03]; larger for resize in 6/6 models (per-model 0.79–2.94 pp, ratio 1.28–2.31) and in 81/84 model–topic cells (Table 1, Figure 2a, §5.1).
[PAPER] A static contact network cannot represent regrouping at all: base and regroup share every c_ij and m_i, so "the network predicts a regroup effect of exactly zero" (§4, Aggregation placement); the Static-network column is 0.00 (constr.) for every model in the regroup block of Table 4. Yet pairwise rules applied meeting by meeting explain 30–76% of the regroup effect — Size weights R² 0.76 (LFM2.5-1.2B), 0.62 (Granite4.2-3B), 0.30 (Gemma4-E2B); Stance weights 0.70 (Granite) and 0.22 (MiniCPM5-2B) (§5.2, Figure 3b, Table 4).
[PAPER] Direction: resize moves support **toward the majority of the merged members** by 1.72 pp [1.41, 2.02], every model's interval above zero (0.61–2.85 pp), 80/84 cells (Table 1, Figure 2c). Regrouping "has no direction": majority-directed shift ≤ 0.03 pp in every model, all its signed effects by core composition within ±0.11 pp (Table 1, Figure 2c, §5.1). With three or four initial supporters resizing raises support in all six models; with one or two it lowers support in 8 of 12 model–composition cells (Figure 2b).
[PAPER] "Larger meetings act as majority amplifiers" (§5.1), and the meeting-wise Size rule reproduces 2.26 of the observed 2.85 pp for Granite4.2-3B and 0.65 of 1.72 pp overall, against 0.08 pp for the static network (Table 1, Table 7).
[PAPER] Influence in a room is sublinear in the number of people in it: per-peer weights fall from w₂ = 0.50–0.77 to w₄ = 0.29–0.49, so four peers exert 1.16–1.28 times the total influence of two, "a sublinear growth with exponent 0.21–0.36" (§5.2, Table 6). The additive rule is worse than nothing: Sum R² is −0.71 to −3.12 for five of six models (§5.2, Figure 3a).
[INFERENCE] This is the paper's transferable claim for EPModel, and it lands on a real gap. EPModel decomposes every exchange into a sender, its targets and a computed witness set, each with its own edge latency (M1.F.1b, M3.C.1), and a witness appraises from its own state and its two ties only (M4.C.9) — no term anywhere reads *how many other people were there*. Nothing records that four of this week's deliveries happened in one room: assemblies have no identity across events. So EPModel can say who overheard a remark and cannot say that four remarks happened at one table, and the base-versus-regroup contrast is not expressible in it at all.
[INFERENCE] Two mechanisms are being conflated in the paper and should be kept apart in EPModel: (a) **co-presence as state** — which acts shared a room; (b) **room size as a term in appraisal** — the same act in front of four people is not the same as in private. (a) is bookkeeping the theory needs; (b) is a claim to be tested, since the paper measures a stated support, not a felt load.

### 4. Initialization
[PAPER] The initial-configuration space is **enumerated, not sampled**: per topic, three disjoint five-member cores × ten outside members as the sixth × all 2⁶ = 64 stance patterns gives 1,920 configurations per model–topic, and 6 × 14 × 1,920 = 161,280 matched configurations; the released condition-level table has 311,040 rows including robustness stages (§3, Appendix A).
[PAPER] The transferable discipline is the separation of fitting from prediction: Size and Stance weights come from a separate micro-experiment (0–6 opponents, 0–3 allies, 64 items, 19 topics, 11 models), fitted with the target topic excluded, "so every group-level prediction below is out of sample" (§4; Appendix D).
[INFERENCE] Enumerating a small discrete space rather than drawing from it is what lets them report 81/84 cells instead of a mean. EPModel already does this for triads (M17.G.2) and draws its persons; a candidate to extend enumeration to any discrete subspace with ≤ a few hundred cells (which of the three sinks carries the load; which child is the projection focus) is worth considering but is close enough to M17.G.2 that it is **already covered** in spirit — flagged, not written up.

### 5. Calibration and validation
[PAPER] There is no validation against human groups, and the authors say so: the claims "should not be read as estimates of human group behaviour" (Ethical Statement), and "every agent is an LLM, so the findings describe LLM collectives rather than human groups" (§6, Limitations).
[PAPER] Robustness is extensive and reported as cell counts, not only means: person weighting 1.77 [1.50, 2.03] with 81/84 cells; incidence weighting 2.53 [2.26, 2.79] with 84/84; six further topics 1.68 [1.41, 1.97] with 35/36; five additional models on those topics 1.30 [1.22, 1.37] with 30/30; a full-answer likelihood readout on two topics 1.68, 12/12 (Table 3, §5.1).
[PAPER] Intervals are percentile 95% from a topic-cluster bootstrap (14 topics, 20,000 draws); "the six models are treated as fixed", and the pooled estimate resamples topics jointly across models (§3, Inference; Appendix E).
[INFERENCE] Treating model as a fixed factor and reporting per-model beside the pooled figure is the right form for EPModel too, where the "model" axis collapses to seeds and configurations: a pooled mean over a fixed factor, presented as if it sampled that factor, is the error to avoid. The paper's cell counts (81/84) are the readout that makes a 1.77 pp mean honest.

### 6. Reported failure modes and negative results
[PAPER] For two of six models no low-parameter pairwise rule beats the no-change baseline on resizing: Phi4-mini and Qwen3.5-4B have R² ≤ 0.01 (§5.2, Figure 3a, Table 4).
[PAPER] A wrong aggregation is actively harmful: summing pairwise effects overshoots, Sum R² between −0.71 and −3.12 for five of six models; even the same Size weights placed on the static network score −0.38 to +0.09 on resize (Table 4, §5.2).
[PAPER] The best weight form is configuration-specific: Size beats 1/n by +0.33 [0.13, 0.51] (Granite) and +0.12 [0.06, 0.19] (Gemma); Stance adds +0.10 [0.05, 0.14] (MiniCPM); LFM and Qwen are best served by the simple mean; Qwen's Stance term is −0.56 (Table 5, §5.2).
[PAPER] Placement helps three models and not the others: meeting-wise Size over the same weights on the network adds 0.58 [0.32, 0.84] R² for LFM and 0.51 [0.38, 0.64] for Granite, improving all 14 topics, while the other four agree to within 0.02. The split is explained by the dispersion of meeting-conditional logits — 7–14 for the three where placement matters, 0.25–0.88 for the three where it does not (§5.3, Figure 4a, Figure 4b).
[PAPER] Raw signed effects flip while relative effects do not: resize's mean signed effect is model-specific, from −0.34 pp (Phi4-mini) to +3.19 pp (Gemma4-E2B), but "relative to the initial majority of members 1–5 it is consistent" at +1.72 pp (§5.1, Table 1).
[PAPER] The stated residual confound: "the schedules equate pair contacts but not meeting count or tokens" (26 against 40 meetings), so the contrast is "a format intervention at a fixed pair-contact budget rather than at fixed meeting count or token cost" (§3, Schedules; §6, Limitations).
[INFERENCE] Three lessons for EPModel: an aggregation error can be worse than reporting no change at all; a mechanism's magnitude *and* its best functional form are configuration-specific, so only an ordinal claim travels; and a "matched" design that matches one budget and not another must name both.

### 7. Software engineering
[PAPER] Code repository public with model revisions pinned to ten hex digits; the supplementary holds the condition-level table, the transferred weights, all derived statistics and "the scripts that generate every table and figure", with the bootstrap seed declared (20261105) (Table 2, Appendix E).
[INFERENCE] Nothing new for M16.B beyond what it already requires (self-describing logs, single-script regeneration); the one addition worth naming is that the *pinned model revision* plays the role EPModel's config hash plays, and the paper treats a change of revision as a new experiment rather than a rerun.

### 8. Small-N systems, emotional states, family units, long horizons
[PAPER] Six members; one step; no long horizon; no emotion, no family, no household. The paper is silent on every one of these — its members debate policy motions, and its "group support" is a stance on a motion.
[INFERENCE] The only structural gift is the small-group regime itself: at six members they could enumerate and report every cell, which is the regime EPModel is in at twelve. The nearest thing to a family claim is that a room's prevailing position is amplified by size and its composition-independent reshuffling is not — and that is a hypothesis EPModel can test, not a result it can import.

### Not transferable / cautions
- **No magnitudes.** Every pp figure, weight, and exponent is a property of six small open-weight LLMs. Nothing here licenses a number in EPModel; the w₂/w₄ ratio (1.16–1.28× for double the peers) is at most an anchor for the *shape* of a sublinear term, graded `[I]` and swept.
- **The authors disclaim the human transfer explicitly** (§6, Ethical Statement). Any use in a human-family model is `[INFERENCE]` and must not be presented as evidence about families.
- **The readout is an attitude, not a feeling.** p_ie is a probability of stating support in one step from a fixed stance; EPModel's appraisal is a felt deviation from a contact optimum. "Larger rooms amplify the prevailing position" is a testable direction in EPModel, never a finding.
- **No policy, memory, learning or state update exists here**, so nothing about decision architecture, adaptation or drift can be sourced from the paper.
- **The effect is measured with no adaptation.** The paper does not know whether the format effect survives sequential meetings with state updates — it says that run is the next step. Any EPModel claim inherits that unknown, and the 26-versus-40 meeting confound travels with every number above.

## B. Candidate additions to the EPModel spec

### MF1 — A room is state: assemblies recorded apart from tie contact counts
**Proposed requirement.** A `Family` **MUST** record, per fast tick, the **assemblies** that occurred — each a set of two or more persons co-present in the same setting for the same acts — as state distinct from the tie-contact account. The delivered-contact counts per tie **MUST NOT** be sufficient to reconstruct the assembly record, nor it them. An `Event` **MUST** carry the identifier of the assembly it was emitted in, or none when it was private.

**Where it would live.** M1 (a new `Assembly` object beside `Triangle`, and an `Event` field listed in `M1.F.1`); M3.E (the visibility component decides co-presence, as it already decides witnesses); M16.A.2 (the field set the log records).

**Evidence.** [PAPER] Base and regroup share one 120-dyad contact matrix and each removes and adds 60 exposures (Figure 1d), so a network predicts "a regroup effect of exactly zero" (§4), yet regroup moves group support by 2.59 pp RMS and meeting-wise rules explain 30–76% of it (Table 1, Table 4, §5.2). [PAPER] "A log of who talked to whom is therefore not a sufficient record of an LLM interaction environment" (§6). Strength: **SHOWN** for LLM collectives; **INFERENCE** as a requirement on a family model.

**What it changes.** Adds a mechanism and a state object. The theory reason is not the paper's: a triangle is not a room, and Bowen's family projection happens where the family is *together* — the table, the session, the holiday. EPModel currently decomposes every exchange into sender → targets → computed witnesses with per-edge latency, so the same table conversation and the same four remarks scattered over a week are identical weeks in the log. Inference validity: without assemblies there is nothing for a format arm (MF4) to vary.

**Cost / risk.** Moderate: a new object, an assembly schedule in the family config (who is in which room when: household evenings, the Sunday call, the therapy session), and a log field. Determinism is unaffected — assembly identity is structural, so it can enter a draw key under `M3.D.4a`. Two real risks: (a) the room's aggregate must **not** become a policy read — a person may learn what the room holds only through events it perceives, or `M4.B.2` is broken and the family gets a global view no member has; (b) the cheap version, deriving assemblies from co-residence and tie conductance alone, cannot distinguish packaging and so defeats the purpose — the schedule has to be declared, which means authoring it `[I]`.

### MF2 — Influence from co-present others is sublinear in the count and directed toward the room's prevailing position
**Proposed requirement.** Where a person receives deliveries in one fast tick from several senders co-present in one assembly, the felt change **MUST** be a sublinear function of their number: the batch's total appraisal gain **MUST** scale as n^γ with γ < 1 declared `[I]`, and an implementation in which the batch's effect is their sum (γ = 1) is a failing implementation. The batch's direction **MUST** be signed by the receiver's deviation from the position the assembly's majority already holds, so that a larger assembly **MUST** amplify the prevailing position rather than average it away.

**Where it would live.** M4.C (appraisal), with the exponent in M10 (`[I]`) and the direction as an `M11.C` criterion.

**Evidence.** [PAPER] Per-peer weights fall from w₂ = 0.50–0.77 to w₄ = 0.29–0.49; four peers exert 1.16–1.28 times two; "sublinear growth with exponent 0.21–0.36" (§5.2, Table 6); the additive rule scores R² −0.71 to −3.12 (Table 4). [PAPER] Resize shifts support toward the core majority by 1.72 pp [1.41, 2.02] in every model, 80/84 cells, while regrouping's shift is ≤ 0.03 pp (§5.1, Table 1, Figure 2c); with one or two initial supporters resize *lowers* support in 8 of 12 cells (Figure 2b). Strength: **SHOWN** for LLM groups; **INFERENCE** for a family.

**What it changes.** Corrects an implicit additivity. Several deliveries in one tick currently land as a sum (the additivity is stated for `M4.C.1d`'s reciprocal returns, and nothing carries a count term), and this makes the count of co-present others a variable for the first time. Adds a test: the same number of acts toward one person, packaged as four co-present senders against four separate weeks, must move that person more in the co-present arm, and a mutant that sums the batch linearly must turn it red.

**Cost / risk.** Low: one exponent, one batch multiplier, one criterion. It does not conflict with `M6.I.1` — the term reduces the load *created*, and destroys no held anxiety. Risk: γ and the amplification share are invented, so only the ordinal claims are safe; and the paper's direction is about a stated support, so the "amplifies the prevailing position" limb is a hypothesis about felt anxiety, not a transferred result. Requires MF1's assembly identity to be testable at all.

### MF3 — A composite readout must declare its aggregation placement, and report the dispersion the placement collapses
**Proposed requirement.** Every composite readout that folds per-event or per-person quantities through a nonlinear transform **MUST** declare its **aggregation placement** — the transform applied per unit and the results combined, or the units pooled and the transform applied once — and where the two differ the readout **MUST** be labelled with the placement it used rather than treated as a rounding variant. For each such readout the run report **MUST** carry the dispersion of the per-unit values that the placement collapses, since that dispersion bounds the difference between the placements.

**Where it would live.** M16.A (the readout record) and M11.G (the family-evaluation readout), with the per-unit dispersion read from the per-delivery effects already logged at `M16.A.4`; the criterion convention in M17.G.

**Evidence.** [PAPER] The two placements differ by the Jensen gap of the sigmoid, |J_i| ≤ (√3/36)·Var_e(z_ie) (Eqs. 4–5, Appendix C); holding weights identical and changing only the placement adds 0.58 [0.32, 0.84] and 0.51 [0.38, 0.64] R² for two models, improves all 14 topics, and changes nothing for the other four — the split being set by logit dispersion, 7–14 against 0.25–0.88 (§5.3, Figure 4). [PAPER] With 1/n weights both arms have identical effective edge weight of 1/4 and the network predicts exactly zero, yet the meeting-wise prediction differs by up to 8.46 pp RMS (Appendix Table 8): "equal effective edge weights do not imply equal predictions" (§5.3). [PAPER] "The logit dispersion predicts the size of the gap almost perfectly (log–log r = 0.97)" (§5.3). Strength: **SHOWN** (formal and experimental).

**What it changes.** Adds a reporting rule and closes a silent equivalence. The spec's only trace of this is a re-encoding mutant over "changed float summation order in same-tick aggregation"; nothing states where a nonlinearity sits relative to an averaging step, and `M4.C.2`'s defended-above-threshold gain and `M4.C.1`'s two-sided deviation are both nonlinear. It changes both fidelity and validity: the same family can read as two different families depending on the placement, with no rule broken.

**Cost / risk.** Low. The per-delivery effects are already logged, so the dispersion is computable from the log with no new engine state; determinism untouched. Risk: it must stay a diagnostic. A dispersion reported as a target invites tuning the model to make it small.

### MF4 — A packaging arm declares which exposure budgets it matches, and a format comparison is reported as an ordering of three
**Proposed requirement.** A counterfactual arm that varies **packaging** — which persons are co-present, in what assembly, how often — **MUST** declare which exposure budgets it holds fixed (delivered contacts on every tie; total contacts; total acts) and which it does not (assembly count; total delivered intensity), and the run log **MUST** verify the fixed ones equal across arms before the criterion is read. A format comparison **SHOULD** be reported as an ordering across at least three packaging arms — dyads only, triads, whole family — not only as one two-arm difference.

**Where it would live.** M17.D (named control and structural arms), beside `M17.C.3`.

**Evidence.** [PAPER] The three schedules share one pair-contact matrix and each intervention removes and adds exactly 60 exposures (Figure 1d), yet meeting counts differ, 40/40/26, "so the contrast is a format intervention at a fixed pair-contact budget rather than at fixed meeting count or token cost" (§3, Schedules; §6, Limitations). [PAPER] The contrast is reported across five predictors and six models as an ordering of R², not as one difference (Figure 3, Table 4). Strength: **SHOWN** as a design; **INFERENCE** as a requirement.

**What it changes.** Adds a test-design convention. `M17.C.3` holds *structural* totals fixed — number of ties, total conductance, bond energy, generation structure — and says nothing about delivered contact counts, so a format arm could match ties and still differ in who was in the room. It also forces the residual confound into the record instead of the limitations paragraph.

**Cost / risk.** Low, Phase E only, but dependent on MF1 (there must be an assembly schedule to vary). One real conflict: `M0.4` requires each criterion to be a direction between **two** arms, and a three-arm ordering is not one. Either write it as two pairwise directions in the same cell (packaging beats dyads; triads beat dyads) or add it to `M11.4`'s exhaustive exception list — and `M11.4` says a criterion that is neither is a defect, so this cannot be left implicit.

### MF5 — Criteria state the reference they are measured against, and report the raw shift beside the relative one
**Proposed requirement.** A criterion asserting that an arm moves a person or a family **toward** or **away from** a position **MUST** name the reference the shift is measured against — the person's own usual level (`M1.A.5e`), the family's prevailing position at the arm's start, or the initial majority — and **MUST NOT** be written as a bare signed change. Where the raw signed change and the reference-relative shift disagree in sign, both **MUST** be reported and the disagreement **MUST NOT** be read as a failure of the mechanism.

**Where it would live.** M11 (criterion-writing convention, alongside `M11.4`/`M11.5`), reported through M16.A and M17.G.1.

**Evidence.** [PAPER] Resize's mean signed effect is model-specific, from −0.34 pp (Phi4-mini) to +3.19 pp (Gemma4-E2B), yet "relative to the initial majority of members 1–5 it is consistent" at +1.72 pp [1.41, 2.02] with every model's interval above zero (§5.1, Table 1). [PAPER] The raw effect also flips with composition — resizing raises support with three or four initial supporters and lowers it with one or two, 8 of 12 cells (Figure 2b) — while the majority-relative direction does not. Strength: **SHOWN** for LLM groups; **INFERENCE** as a convention.

**What it changes.** A reporting and test-writing rule, improving inference validity. Several criteria are written as bare directions ("rises", "falls"), and under a mechanic that is relative by nature a configuration can flip the raw sign without the mechanism failing — the result is then either suppressed as a failure or explained away after the fact. Naming the reference makes the claim falsifiable before the run.

**Cost / risk.** Trivial: a field in the criterion record and a second readout. Risk: it must not become a licence to re-reference failure away — the requirement is that the raw quantity is reported *beside* the relative one, which is what the paper does (Table 1 carries both columns), and a criterion whose relative shift depends on which reference was chosen is not established.

---

# Part 2: Deterministic Narrative Gravity — ABM-LLM Reproducibility (2611.11212v1)

Colmenero-Fernández & Ortega Alvarado, *Deterministic Narrative Gravity: Bridging Theory of Mind and Historical Simulation through ABM-LLM Architectures*, arXiv 2611.11212v1 (cs.MA), 8 Nov 2026; to appear in the *Journal of Computer Applications in Archaeology*. Read in full from the pdftotext -layout conversion (1,358 lines). Seven Gemma configurations 4B–31B × three scene-friction levels × scaffolding on/off = 42 six-turn sessions, 21 paired comparisons, one run per cell, seed fixed at 42.

## A. Report

### 1. Simulation formalism
[PAPER] One agent acts per turn; strictly alternating dyad, six turns. Per turn the LLM does one job — classify the interlocutor's last message into a typed JSON with per-item impact values in [0,1] on two channels (§2.3.3) — and a pure-Python engine does the rest: one scalar, thresholded into exactly one of four behavioural modes ("passed through a rigid threshold filter", §2.3.4-3), 0–3 non-exclusive "inner voices" gated on three further thresholds (§2.3.5, Table 3), then two generation modules (§2.3.6). There is no tick, no batch, no simultaneity, no scheduling, no witness and no third party except as narrated content.

[PAPER] Determinism is bought by removing the source of variation, not by controlling it: `temperature 0.0`, `top_p 0.0`, `top_k 1`, `seed 42`, static `num_ctx 8192`, `num_batch 512`, `OLLAMA_FLASH_ATTENTION false`, and `keep_alive 0` forcing a full model reload per call (Table 2). The one experiment on this is stated plainly: with `keep_alive=-1` the same runs "diverged early at T2" on H100 "due to accumulated KV cache state"; `keep_alive=0` removed it (§2.1.3).

[PAPER] Verification: 100% SHA-256 agreement within an environment; two independent H100 nodes on different drivers (580.126.09 vs 570.195.03) bit-identical for a full session; RTX 5080 against H100 branched numerically at T2 while keeping the same terminal category (§2.1.4). Their own scoping: "repeatability under specified conditions, not universal deterministic inference" (§1.4).

[INFERENCE] Nothing here about clocks, ordering or batch semantics — a two-agent turn loop has none of the problems M3 exists to solve. The transferable piece is in item 7 and candidate NG1: they are the only paper in this batch that *measures* whether two runs are the same run, and locates the divergence.

### 2. Agent architecture
[PAPER] Two parameters per agent, both fixed at turn zero and "never overwritten": `E0`, the initial prediction and planned strategy, and `sw ∈ [0,1]`, the "self-weight" — the priority the agent gives its own objectives over the other's (§2.3.1–2.3.2). `sw` enters as `D = min(1, d_press · (0.5 + sw · 0.5))`, so `sw = 0.8` transmits 90% of received pressure and even `sw = 0` transmits half (§2.3.2).

[PAPER] The mutable half is `M0`, the agent's model *of the other*: what the other wants now, fears now, what I discovered, opportunities — refreshed each turn from the perception JSON and re-injected into the generation prompt, so that the character "can tactically adapt its perception of the other" while its own identity stays fixed (§2.3.6).

[PAPER] No learning, no memory consolidation, no goals beyond `E0`, and no heterogeneity beyond two hand-written characters (`sw` 0.8 and 0.7, §2.3.8). Scaling is only across models, not across persons.

[INFERENCE] The frozen-stance / liquid-model-of-the-other split is the right shape and EPModel already has it in two places: `basic_level` "MUST NOT be directly writable by any move" (`M1.A.4`) is the frozen half, and `M9.8`/`M9.9` (beliefs about ties not one's own; believed cue vector per partner, written only from perceived cues) is the liquid half — with the added discipline that in EPModel it is written from events *after fidelity* and only the policy may read it (`M4.B.2`). Already covered; no change.

[INFERENCE] The `0.5` floor in the multiplier is worth one line: even a maximally self-weighted agent takes half the press. EPModel gets the same property for free, since steepness divides by `functional_level` and so never reaches zero (`M4.C.1a`, with `functional_level_floor`), so the paper's constant has no analogue need. Already covered.

### 3. Interaction and network structure
[PAPER] One dyad, and the "ABM" is centralized: the engine computes the numbers for whichever character's turn it is, and per-agent affective engines are named as *future* work, "toward a system where each agent possesses an independent affective engine" (§4.2 item 1). No ties with conductance, no triangles, no witnesses, no coalescence. The only "group" is the accumulation of the other's turns in context, which they call "simulated group pressure" (§4.1.1) — a metaphor for a prompt, not a structure.

[INFERENCE] Nothing for `M1.C` or `M1.F`. The negative lesson is sharp and worth stating in a review: a two-person turn loop with a frozen stance cannot produce triangles, cutoff, projection or symptom concentration, which is the same deficiency that retired the grid engine for having no dyads — here the ceiling is one dyad *and* no third parties.

### 4. Initialization
[PAPER] Hand-authored, one instance: Artai owes 10 coins, holds 3, plans to invent outlaws; Enko needs the 10 for a collapsed roof and a sick daughter; three friction levels vary only Artai's coins (§2.2, §2.3.1, §2.3.8). `E0` and `sw` are produced by one LLM call at T0 and then frozen out of the numeric path (§2.3.1). No distribution over initial conditions, no re-initialization, no sensitivity to them; the only varied axis is the model configuration.

[INFERENCE] Setting an initial condition with an LLM and then freezing it is defensible and is what makes their determinism claim true — but it also means the initial condition *is* the result at n = 1 per cell. EPModel's `M15` importer running families as ranges and reporting envelopes exists precisely because this design cannot tell a mechanism from a starting point.

### 5. Calibration and validation
[PAPER] No calibration to any external quantity: no target, no comparison group, no instrument. The five 1–5 Likert dimensions (coherence, character fidelity, memory authenticity, negotiation-arc quality, friction calibration) are declared to have a "referential, diagnostic role" and not to be "the conclusive pillar" (§2.4.2).

[PAPER] The primary readout is a binary terminal-state code — `VN = Open` when a concrete commitment extends past turn 6, `VN = Closed` otherwise — plus a five-type inventory of content invented beyond the prompt (new character, new good, future commitment, secondary branch, world expansion), each event scored quality 1–3 and uptake 1.0/0.5/0.0, with "effective quality" as detection rate × mean quality (§2.4.3–2.4.4). Coding was blinded to condition and model, by the two authors, 95.2% initial agreement, consensus for the remainder (§2.4.1).

[PAPER] Design is a full 7 × 3 × 2 factorial, 42 sessions, 21 pairs, one run per cell at seed 42 (§2.4.1). No variance, no interval, no test, and no sweep of any invented constant. The headline is 9/9 official ≥12B with scaffolding against 0/21 with it off (§3.1), 12/21 overall (abstract).

[PAPER] The limitations are stated: no historical validation, expert panels deferred (§2.5); six turns now, 50–100 proposed (§4.2 item 2); the study is "scoped as a proof-of-concept", not confirmatory (§1.4.1).

[INFERENCE] The one claim shape that survives their own design is a **count of independent systems** — 9/9 official ≥12B, 0/6 sub-12B, 3/6 aggressively quantized — because each configuration is a separate system and the count is a robustness statement across them. That is the analogue of `M17.E.1`'s sweep, which EPModel has and they do not: with no constant swept, a direction that holds only in a narrow band of the invented 0.65/0.50/0.25 thresholds cannot be told from one that holds across the range.

[INFERENCE] The treatment is confounded and the paper half-admits it: scaffolding adds prompt length, call count and content at once, and the ≤8B failure is attributed to *context overload* (§3.2) — an admission that the treatment changed capacity as well as mechanism. So "scaffolding causes openness" is not identified. EPModel's one-mechanism-per-arm discipline (`M11.1d`, `M11.1c`) is what this design lacks.

### 6. Reported failure modes, biases, negative results
[PAPER] ≤8B under scaffolding: context saturation, specular repetition ("Enough! Enough!", SIM06/SIM20), REINFORCEMENT mode in 53–80% of turns, degraded coherence and fidelity (§3.2, §3.5.1).

[PAPER] Aggressive community quantization (31B-IQ4): collapse into ASSIMILATION in 86.7% of turns, behaving "like sub-4B models" (§3.2). ≥12B official: NEGOTIATION in 67% of turns and negotiation quality +1.55 points against ablation (§3.2).

[PAPER] Unscaffolded: closure 21/21, including out-of-profile insults (SIM31, SIM39) (§3.5.1). Identity errors under load: the chief's daughter taken for his own (SIM13), a sword mistaken for a plough (SIM27), a rivet-staring loop with an invented surcharge (SIM10) (§3.5.1).

[PAPER] The one infrastructure failure in the corpus: an empty turn from the technical layer was read by the other agent as a "hostile and contemptuous silence" and adapted to coherently (SIM35, §3.5.3). It is reported as a virtue.

[PAPER] Their central mechanism claim: injecting `Dissonance = 0.71` as text leaves the model sycophantic — "the model would treat it as decorative text" — and only first-person prose changes the output distribution (§2.3.7, §3.4).

[INFERENCE] Two of these land on readouts EPModel already has: mode-lock is `M16.A.9`'s per-channel repertoire entropy, and role confusion has no analogue because there are no personas. The empty-turn case is the only one with a mechanism lesson; EPModel covers most of it already (`M4.C.1c` reads absence through the standing "too little" term, `M9.5` keeps truth and belief apart in readouts), so it is flagged rather than written up: the residual gap is only that a *technical* non-arrival is not a distinct cause in the log, and the case for it is one anecdote.

[INFERENCE] The decorative-number finding is the strongest single result for the owner's exploratory LLM line, and it is a claim about transformers, not about rule engines: a persona given "acute anxiety 34" gets nothing, and one given "Tom has been sleeping badly and keeps finding reasons to be in the garage" moves. It belongs to Phase F, not to v2 (NG4).

### 7. Software engineering
[PAPER] Containerised pipeline (Docker Compose), Streamlit dashboard, model manifest pinning exact Ollama tags including community quantizations (§2.1.1), and a *tracer* repository of pre-computed full-simulation records — dialogue, per-turn Python signals, inner-voice logs, prompt-response digests — inspectable "without running inference" (Data Availability).

[PAPER] A SHA-256 digest at every system call over prompts, payloads, responses and normalised JSON, with temporal-field filtering so timestamps cannot break identity; digests published per session (`L1 ABM_ON 6fbbc7ac…1d387`, `L1 ABM_OFF 2aae1302…74395`) (§2.1.4).

[INFERENCE] This is the paper's real contribution and it exposes two holes in `M16`: `M16.A.1`'s header carries seed, config hash, spec revision, family id and the activation/visibility versions, but **not** the interpreter, dependency set or platform — so `M3.D.5`'s byte-identity claim is currently unqualified and untestable across machines (NG1); and nothing localises a failed reproduction beyond "the logs differ". Their ability to say *T2* rather than *somewhere* is the difference between a passing test and a usable one.

### 8. Small-N, emotion, family, long horizon
[PAPER] Two persons, one dyad, six turns, no third party. Anxiety is one scalar per turn computed from the last message only, with no stock, no chronic level, no decay and no conservation (Table 2 formulae; §2.3.4). The only temporal memory is `η(t) = max(0.50, 1 − 0.12·t_mode)`, counting consecutive turns in the same mode, floored at half (§2.3.4).

[PAPER] Long horizon is named as an open limit, with 50–100 turns proposed "to measure the limits of affective habituation (η(t))" (§4.2 item 2).

[INFERENCE] On every dimension that matters to EPModel this is the opposite end of the scale: 2,080 ticks against 6, twelve persons against 2, conserved anxiety against one recomputed scalar, three symptom channels against none. It offers no magnitude, no mechanism and no validity evidence for a family over decades. `η(t)` is the closest thing to a slow process here and it is a three-line anti-loop term: EPModel's `M4.G.3` already covers the conditional form (geometric decay of a repeated move's credited relief, swept), flagged as already covered.

### Not transferable / cautions
- **n = 1 per cell, one seed, no interval.** "100% against 0%" is 9/9 and 0/21 with no variance and no test. Not an effect size; do not cite it as one. The +1.55 "negotiation quality" is a 1–5 Likert score by the two authors on 21 pairs.
- **Confounded treatment.** Scaffolding adds prompt length, call count and content together, and their own explanation of the small-model failure concedes that the arm changed capacity as well as mechanism.
- **Invented constants, never labelled or swept.** 0.65 / 0.50 / 0.25 for the modes, 0.12 and the 0.50 floor for habituation, α_δ 0.30, and 0.40 / 0.50 / 0.30 for the voices are round numbers with no range, no sensitivity analysis and no statement that they are invented. This is exactly the practice `M10.C.1` forbids and `M17.E.1` exists to expose.
- **Their headline virtue is EPModel's error.** "Legitimate diegetic amplification" at quality 3.0 includes *inventing a tribe*, *inventing a healer mother*, *inventing a prior trade in ox hides* (§2.4.4, §3.3). In a fixed twelve-person family, inventing a person or a prior relationship is fabrication; a scoring rule that rewards it must not be imported with the vocabulary.
- **Determinism is not reproducibility of inference.** Temperature zero and one seed give exactly one trajectory per cell, which is why the design cannot say anything about variance. EPModel's determinism is a precondition for ensembles (`M17`), never a substitute.
- **Cross-architecture divergence was tolerated because the category held** (§2.1.4). Legitimate, but it means their reproducibility claim is about a coarse terminal code, not about the trajectory.
- **Author-coded outcomes, two authors, no independent rater.** Blinding helps; agreement on their own outputs does not test the instrument.

## B. Candidate additions to the EPModel spec

### NG1 — The determinism claim is environment-scoped, and a divergence is located rather than merely detected
**Proposed requirement.** `M16.A.1`'s log header **MUST** also carry the interpreter version, the identity of the dependency set, and the platform, and `M3.D.5`'s byte-identity claim **MUST** be stated as a claim about one pinned environment, since the same seed on a different interpreter, library or CPU may legitimately diverge. The log **MUST** carry a digest per fast tick, and a comparison path **MUST** report the first tick at which two runs' digests differ, with the fields that differ there, so that a failed reproduction is a located difference and not "the logs differ".

**Where it would live.** M16.A (header field set, `M16.A.1b`), a restatement of `M3.D.5`, and the determinism test at `M11.D.5`; the comparison path sits outside the engine beside the trace renderer (`M16.B`).

**Evidence.** [PAPER] Two independent H100 nodes with different driver versions returned bit-identical digests for a full session, while RTX 5080 against H100 branched at T2 and kept the same category (§2.1.4); the authors scope the result themselves — "not invariance across hardware or software versions" (§2.1.3) — and give the divergence a name and a turn. Strength: **SHOWN** for their substrate; **INFERENCE** that an interpreter-level difference matters as much for a Python engine.

**What it changes.** Adds a reporting rule, a test and a tool; changes no mechanism, so it touches inference validity only. `M3.D.5` currently asserts that two runs with the same seed "MUST produce byte-identical event logs" with no qualifier, and `M16.A.1` justifies itself on exactly that claim — so today the claim is either false on a second machine or unfalsifiable on the first, and nothing in the suite can tell which.

**Cost / risk.** Low. The per-tick digest is a hash of the normalised tick record the log already holds, and the first-divergence report is a diff over digests, not over state. No conflict with `M3.D.4a` (keys are unchanged) or `M16.B` (the comparison reads logs, writes nothing). One risk to flag for the owner, since it edits an approved requirement: scoping `M3.D.5` **MUST NOT** become a licence to skip the test — the pin becomes part of the run record, and a change to it makes the previous result unverified rather than still true.

### NG2 — A declaration of novelty in the situation, with a gate on whether it may revise belief
**Proposed requirement.** An `Event` **MUST** be able to declare a `novelty` component beside its contact and impingement components: the part of its content that tells the receiver something about the situation it did not already hold. Appraisal **MUST** read `novelty` on its own channel, and only novelty the receiver could check and that changes its material situation **MUST** revise a belief (`M9`); novelty that fails either test **MUST** be able to raise `acute_anxiety` without revising anything the person believes.

**Where it would live.** M1.F (the field on `Event`), M4.C (a third appraisal channel alongside contact and impingement), M9 (the belief write, generalising `M9.3`'s institutional hysteresis), M10 (`[I]` constants), M11 (a new criterion).

**Evidence.** [PAPER] Perception is split into two typed channels — pressure, "demands, requests for money, threats" that "seek to make the agent yield", and novelty, "information not anticipated in E0" — where each novelty item must pass three questions before it is allowed to transmit doubt: is it verifiable by the agent, is it coherent with its world knowledge, does it "change its actual situation (not just the conversation)" (§2.3.3, `pasa_duda` flag). Doubt then *attenuates* the pressure effect rather than adding to it (`d_eff = D·(1 − δ·α_δ)·η(t)`, α_δ 0.30, §2.3.2–2.3.4). Strength: **ARGUED** — the gate is a design assertion, and the paper never ablates it against an ungated version.

**What it changes.** Adds a mechanism. Every belief write in the spec today is from an observed move (`M9.6`'s attribution, `M9.8`'s smoothed tie belief, `M9.9`'s cue expectations), plus `M9.3`'s institutional act — which is already the thin end of this wedge: a diagnosis writes "who is sick" and verbal denial cannot reverse it. What is missing is the ordinary case, and the theory wants it: `M9.7` already commits the model to chronic anxiety running on "what might be" rather than on what is, which requires a believed situation to be the thing that anxiety is *about*. As it stands a person can be soothed or stung by an act but cannot be *informed* by it, so "the family was told something and the anxiety fell" and "the family was soothed and the anxiety fell" are the same run. Both fidelity and validity.

**Cost / risk.** Medium. The cheap form is available and is what I recommend: attach `novelty` to exogenous and institutional events only (a diagnosis, a job loss, a school report, a death) and leave the nine moves' event kinds untouched, so `M5.A.1`'s fixed repertoire is not disturbed and no move gains an informational reading. The gate's two tests are `[I]` and want a sweep, since a gate that is too permissive makes the model a machine for being talked out of anxiety — the opposite of what the corpus claims — and one that is too strict changes nothing. Two binding constraints: `M9.2` still stands, so the gate tests the receiver's ability to check and the situation's materiality, **never** the sender's emotional loading; and the channel may move belief and anxiety but **MUST NOT** discharge the tie's deviation, or it becomes a second, undeclared relief mechanism.

### NG3 — A run is a fresh run: no state survives it, and the determinism test proves it
**Proposed requirement.** The engine **MUST** hold no state across runs — no memoised quantity, cache or module-level accumulator that a later run in the same process can read — and the determinism test **MUST** run the same seed three ways: twice within one process, and once in a fresh process, requiring all three logs identical. A run whose log depends on which run preceded it **MUST** be reported as contaminated, not as a result.

**Where it would live.** M3.D (beside the mutable-generator-state ban in `M3.D.4a`, generalised from the RNG to all residual state) and `M11.D.5`; the three-way invocation belongs to the Phase E runner (`M17.B`).

**Evidence.** [PAPER] The single control experiment in the paper: identical runs on H100 diverged at T2 with `keep_alive=-1` because of accumulated KV-cache state, and setting `keep_alive=0` to rebuild the cache every call "completely eliminated this divergence" (§2.1.3 note). The cause was residual state in the serving process, not the seed. Strength: **SHOWN** in their substrate; **INFERENCE** that the same class of bug is the one a 2,080-tick engine is most exposed to.

**What it changes.** Adds a test, and separates two failures that `M3.D.5` currently conflates: "the same seed on a different machine differs" (NG1) and "the same seed differs depending on what ran before it" (this one). The second is the dangerous one for EPModel, because Phase E runs thousands of runs in one process: an inherited cache makes run *k* depend on run *k−1* and quietly breaks the per-seed pairing that `M11.4e` and `M17.A.3`'s whole inference rests on, with no symptom except a direction that will not reproduce.

**Cost / risk.** Very low: one test, three invocations of an existing run, and a diff. Consistent with `M3.D.4a` and `M16.B`; it strengthens rather than relaxes anything. The only real cost is discipline — a deliberate in-process cache (a precomputed config, a lookup table) becomes illegal inside the engine and has to live in the loader.

### NG4 — Narrator line only: affect is described, not numbered *(does not enter the v2 spec)*
In the exploratory LLM line, any agent given felt state — a persona, a narrator, a scene reader — **MUST** be given it as first-person described state, and a numeric field in a prompt **MUST NOT** be counted as a control. [PAPER] Their statement is unambiguous: an injected `Dissonance = 0.71` "would treat it as decorative text" and the model stays sycophantic, while the same quantity rendered as the Shadow's whisper moves the output distribution (§2.3.7, §3.4). Why it matters for the owner's question about a "15-year-old brat": telling the model Sam's anxiety is high does nothing measurable; describing what Sam is doing while anxious is the only lever the paper has evidence for. Consequence for measurement too — a protocol that sets a stylometric readout by putting a number in the prompt is measuring nothing.

### NG5 — Narrator line only: the reader of a trace is arm-blind *(does not enter the v2 spec)*
Where a trace is given to a human or an LLM to judge — "does this read like a family in trouble" — the arm and condition labels **MUST** be stripped, the two traces presented in randomised order, and the judgement recorded per reader with an agreement figure. [PAPER] They blinded condition and model while coding 42 transcripts and report 95.2% initial agreement with consensus resolution (§2.4.1); they also had only the two authors reading their own outputs, which is the limit of the practice rather than its refutation. EPModel's readouts are computed, so this bites only in Phase F and in the owner's own reading of traces — which is exactly where an arm he built is the arm that will read right.

### Checked and already covered
- Frozen slow parameter, never rewritten by behaviour (`basic_level`) — `M1.A.4`: already covered.
- A mutable model of the other, written only from what is perceived — `M9.8`, `M9.9` under `M4.B.2`: already covered.
- Non-zero reactivity at the top of the scale (their 0.5 multiplier floor) — `M4.C.1a` division by `functional_level` with `functional_level_floor`: already covered, no constant needed.
- Habituation of a repeated move with a floor (their `η(t)`) — `M4.G.3` conditional geometric decay, swept: already covered in form; theirs is an anti-loop device, and importing it as a mechanism would suppress the rigidity the theory predicts.
- Concentration of the repertoire as a pathology signature (53–80% / 86.7% of turns in one mode) — `M16.A.9` per-channel entropy, `M11.C.40`: already covered.
- No single-run assertion, no n = 1 rates, paired per-seed differences — `M11.2`, `M17.A.1`, `M17.A.3`, `M11.4e`: already covered; this paper is the case study for why.
- LLM out of the decision path — `M3.D.6`: already covered, and their architecture is the same discipline.
- Constants invented and labelled — `M10.C.1`; theirs are invented and unlabelled: not a candidate, a caution.

---

# Part 3: GARP — Real-Time Generative Agents, appraisal emotion + Big Five parameters (2611.11064v1)

Molino, Chia, Bianchi, Chen, Szerlip (Studio Atelico / Together AI), 8 Nov 2026. Reimplementation of Generative Agents inside Godot 4.6 with a Rust GDExtension, running the whole loop on a local 3B model (Llama 3.2 3B Instruct Q4_K_M, all-MiniLM-L6-v2 embeddings, Apple M1 Max), §III, §IV.F.

## A. Report

### 1. Simulation formalism

- **Continuous time, not ticks.** The original Generative Agents ran "on discrete time ticks"; GARP uses a configurable clock with a speed multiplier, default 300× (one wall-second = five game-minutes, so a game day is ~4.8 wall-minutes) [PAPER] §I, §III.
- **The clock is set by compute, not by the phenomenon.** "the clock speed is the inference budget" [PAPER] §IV.A. At 300×, one 13-second generation spans about an hour of game time; the five-agent party runs at a quarter of the default speed so its conversations fit inside the party [PAPER] §IV.A, §V.B. [INFERENCE] A time step chosen so the hardware can keep up silently sets the model's temporal resolution, and results across machines are then not comparable. EPModel's fixed weekly tick has the opposite property and is the better choice, but this is the clearest statement I have seen of what goes wrong when the tick is chosen last.
- **Decisions are computed ahead of use and can be stale.** An agent starts choosing its next activity 20 wall-seconds before the current one ends, because the decision chain measures ~20 s; the paper notes the lead "must be set in wall-seconds" [PAPER] §IV.A. If inference overruns, "agents simply continue their previous activities", which "can mask decision latency" [PAPER] §IV.F. [INFERENCE] This is the cost of asynchronous update: an act lands on state that has since moved. EPModel's same-tick batching (M1.F.8) buys exactly what GARP gives up here.
- **Determinism: partial and local.** No seeding is described; runs reproduce "end-to-end behaviour", not states, and "Event timing can change who is present and the context the model receives" [PAPER] §V.C. The relationship-appraisal call runs at temperature 0 so "a conversation is always judged the same way" [PAPER] §III.A6; an optional prompt-level cache keyed by prompt hash "allows deterministic replay" [PAPER] §IV.D. [INFERENCE] Replay-by-cache is not determinism: it reproduces a path already taken, and cannot be re-run under a changed parameter.
- **Scheduling:** perception is event-driven ("triggers cognitive processing only when the environment changes") [PAPER] §III.A7; a conversation is reserved like an object, and at a gathering a conversation "only pauses the gathering" rather than ending it [PAPER] §III.A9 — a two-level exclusivity rule, adjacent to EPModel's tie-level vs group-level occupancy.

### 2. Agent architecture

- **Hierarchical plan tree.** Daily schedule of 5–8 activities → hourly subtasks (second call) → optional 5–15 minute tier; a buffer-zone lookahead decomposes upcoming blocks 15–30 minutes early; the tree is revised when the environment changes [PAPER] §III.A1, Algorithm 1. Plan prompt receives personality, prior reflections, current emotion and needs above 0.6 [PAPER] §III.A1.
- **Emotion = LLM appraisal, four dimensions.** `EmotionState` holds primary label, intensity [0,1], valence [−1,1], and a natural-language description; appraisal runs on "salient events" and is given personality, emotional baseline, the situation, and "a trajectory of 20 states" for temporal continuity [PAPER] §III.A3, Fig. 6. [INFERENCE] This is the nearest published analogue to EPModel's M4.C, and it differs in one respect worth noting: appraisal reads the **recent trajectory**, not only the current level, so the same event lands differently on a rising and a steady trajectory. EPModel has no trend term in appraisal (M4.C.1 reads deviation and its change; M4.C.3a accumulates time above the floor for symptoms only).
- **Emotion does not decay.** Needs rise on a clock; emotion does not — "a fear or a low mood stands until something in the situation answers it" [PAPER] §III.A4. [INFERENCE] A deliberate game-design negative, and the opposite of M1.A.8's decay toward the chronic floor. It produces characters who carry an unanswered mood indefinitely; EPModel's return-to-baseline is the theoretically right choice (M4.C.3a cites the failure to return as the damage mechanism).
- **Contagion is bounded per exchange and gated by closeness.** After a conversation, dialogue is scanned for emotional keywords and a valence nudge applied, "capped at ±0.1 per conversation", modulated by closeness = familiarity × max(sentiment, 0) [PAPER] §III.A3, §III.A6. [INFERENCE] The cap is a cheap guard against one exchange moving a tie wholesale; the closeness formula is a one-sided detector EPModel explicitly forbids (M11.F.6, M15.C.1) — a hostile but highly invested tie transmits **more** in EPModel, not less.
- **Six needs, per-hour rates, per-character profile.** hunger 0.03, rest 0.022, hygiene 0.015, social 0.022, fun 0.015, comfort 0.011 per game-hour; urgent above 0.6; a need an action relieves holds still while the action runs [PAPER] §III.A5. Social need is relieved by company (+0.25 on joining, +0.2/hour present, +0.5 per conversation) [PAPER] §III.A5. [INFERENCE] "Holds still while the action runs" is the small correctness detail that stops a sleeping agent waking tired — the same class of bug as an off-by-one in a tick loop, and worth remembering when M4.E applies relief.
- **Relationship state: three channels plus time.** familiarity [0,1], trust [0,1], sentiment [−1,1], last interaction; appraised per participant after every conversation by an LLM call that returns named bands, each mapped to a fixed numeric delta ("much warmer" +0.45, "a little warmer" +0.1, "much less trusting" −0.4), clamped per conversation (±0.6, ±0.5, 0.3) [PAPER] §III.A6, Fig. 10. [INFERENCE] Two transferable points: the **constant lives in code/config while the model only supplies an ordinal label** (they moved to this after the model returned −0.05 for a stranger it had described as a likely thief, then chose "much colder" when offered named options — §VI-a); and a single conversation has a **declared maximum effect**.
- **Memory.** Structured records (description + subject/predicate/object + observer UUID + timestamps + location + type + poignancy 1–10 + emotion at encoding + vector); four-factor retrieval S = 6.0P̂ + 3.0D̂ + 0.5R̂ + 1.5E with mood-congruent boosts (+1.0 exact match, +0.5 any emotional memory); Ebbinghaus alternative R = exp(−0.693·Δt/(24σ)), σ ∈ [1,5], +0.2 per retrieval, rising with emotional intensity [PAPER] §III.A2, Eq. 1. [INFERENCE] Mood-congruent recall is the mechanism that makes an anxious person's history confirm their anxiety — theoretically apt for Bowen (the family's version of its own history) and absent from EPModel, but adding it would duplicate M4.C.12's threat bias on meaning unless it is confined to the belief read.
- **Reflection** at cumulative poignancy > 50, producing thought-type memories [PAPER] §III.A10; **urgent thoughts** keep memories with poignancy ≥ 7 in a FIFO buffer of 3 and inject them into every conversation prompt, compensating for "small models' tendency to lose important context across separate LLM calls" [PAPER] §III.A9.
- **Action selection is filtered, not searched.** 50+ affordances → 3–8 by F = 0.7·sim + 0.2·prox + 0.1·owned, then a four-stage pipeline (dedupe identical descriptions, expanding radius from 300 px, relax threshold to 0.25, cap 8) [PAPER] §III.A8, Eq. 3. Latency 20 s → 8 s at 50 vs 8 candidates [PAPER] §VI-f. A random fallback guarantees a valid action [PAPER] §III.A8.

### 3. Interaction and network structure

- **Dyads only.** No triangles, no groups, no third-party structure: pairwise relationships and pairwise conversations, plus a "gathering" concept (a party pauses but is not ended by a chat) [PAPER] §III.A9. [INFERENCE] This is exactly the gap the EPModel brief names in the retired grid engine — GARP is a 20-agent system with no third party in it, so nothing transfers on triangles, and nothing could.
- **Information diffuses by conversation only**, and **relayed content mutates**: paraphrasing "sometimes changed an event's time or owner"; under a first-heard-wins rule "prevented later invitations from the host from correcting it", fixed by letting "the host's statement takes precedence over a second-hand account" [PAPER] §VI-e. They also keep one memory summary per conversation, "which reduces repeated evidence from the same exchange" [PAPER] §VI-e. [INFERENCE] For EPModel, the second half is the transferable one (see GP1): the first half is a defect of free-text memory that a typed `Event` record (M1.F.1) cannot have.
- **Contagion is the only group-level effect** described; it runs post-conversation, per pair, capped, closeness-modulated [PAPER] §III.A3.

### 4. Initialization

- Personas are JSON files: free-text personality, graded traits, background, emotional baseline, a needs profile (per-character decay rates), optional initial relationships [PAPER] §III.A.
- **Four graded axes from opposed pairs** (extraverted/introverted, organized/disorganized, curious/conventional, warm/direct), at most one pole per axis, each grade a qualifier (a bit, quite, very, extremely) with weight g ∈ {0.25, 0.5, 0.75, 1.0}; an unstated axis is silent, deliberately following Dwarf Fortress's neutral band: "a character is defined by a few strong, named deviations from ordinary" [PAPER] §III.A4.
- **Traits compile into three targets at load:** prompt text, voice exemplars, and numeric parameters — need decay ×(1+0.5g) for the matching pole and ×(1−0.4g) for the opposite, rates clamped to [0.005, 0.08] per game-hour; chat initiation p′ = max(p(1−0.6g), min(0.3,p)); warmth scales positive sentiment/trust deltas ×(1+g) and negative ×(1−0.3g) [PAPER] §III.A4, Eq. 2.
- **Neuroticism is deliberately excluded**: "safety-tuned models under-express negative affect when prompted with the trait", so "volatility lives in the emotional baseline and the appraisal system instead" [PAPER] §III.A4. [INFERENCE] An independent system arriving at EPModel's own architecture — reactivity is state plus an appraisal function, not a trait.
- **No sensitivity analysis of initial conditions**; no distribution over personas; one persona file per character, authored [PAPER] §III.A, §VII.

### 5. Calibration and validation

- **No calibration.** Need decay rates and consolidation parameters are hand-tuned (§VII); the retrieval weights (6.0/3.0/0.5/1.5) are stated without derivation [PAPER] §III.A2, §VII.
- **Validation is log-based goal attainment.** Nine scenarios × three repetitions on one build: 25 of 27 runs passed; the twenty-agent town and the personality pairs were outside that sweep [PAPER] §V.C. Birthday party: full attendance in 7 of 11 runs, at least four guests in 11 of 11 [PAPER] §V.C.
- **The personality contrasts are N = 1 per cell.** "recorded until its goal passes, at most three takes" (5 of 6 variants passed first take; the introverted variant took three) [PAPER] §V.C, Table V. [INFERENCE] This is best-of-N selection reported as an outcome, and it is precisely what M11.2 forbids: a table of accepted captures cannot distinguish a trait effect from run-to-run variance — which the paper itself demonstrates in §VI-c.
- **They say what they did not do:** "did not test believability with human raters"; the personality evaluation "covers three pairs and four axes"; no test of whether observers distinguish smaller trait changes; memory drift over weeks not measured [PAPER] §VII. [INFERENCE] Honest, and the list is the right one: goal attainment is a macro proxy that a broken mechanism can satisfy.

### 6. Reported failure modes and negative results

- **Schema-valid output can still be unusable**: "a response can still be unusable even when it matches the schema" [PAPER] §VI-a.
- **Adding a graded trait sentence to the plan prompt broke the plan format**, "collapsing one agent's day into a single block", so planning gets bare adjectives only [PAPER] §III.A4, §VI-c. [INFERENCE] The clearest case in the paper that extra context can destroy structure — worth carrying to the narrator line.
- **Dates**: one agent scheduled a 2 Jan event for the current day despite explicit instruction; filled-in examples leak ("repeated in an unrelated jam-session run and saved as a commitment") [PAPER] §VI-b.
- **Duplicate memories dominate**: "Four near-duplicate notes about coffee outweighed a single note about a party"; a fix that prioritised today's commitments "also retrieved stale fragments and duplicates, and fewer coordination runs passed", so they removed it [PAPER] §VI-d.
- **Trait effect below the noise floor**: a warmth multiplier of 1.375× produced 0.41 and 0.40 after the same apology, "a difference smaller than the variation we saw across runs"; they raised it to 1.75×, which "reads on camera" [PAPER] §VI-c. [INFERENCE] A documented false null — the mechanism worked and the readout could not see it. This is GP3.
- **Conversation ownership**: at a dinner party a second conversation overwrote the first; at a birthday party a queued chat began three game hours later, when the party ended [PAPER] §VI-g.
- **Coordination failure with no execution failure**: in 4 of 11 party runs the guest "remembered the invitation but omitted it from their daily plan" — "The arrangement was made and remembered, but did not survive daily planning" [PAPER] §V.C, §VII. [INFERENCE] A state that is carried and never read at decision time. This is GP2.

### 7. Software engineering

- **Three layers** (Godot scene tree / cognitive singletons / Rust GDExtension), two interchangeable inference backends behind one API, ~25 `LMFunction` template subclasses with JSON-schema enforcement and fallbacks [PAPER] §III, Fig. 2. [INFERENCE] The cognitive layer is a set of **singletons** — global mutable managers. That is the architecture EPModel's purity rule (M16.B) and per-arm isolation forbid, and it is why GARP cannot run two arms in one process.
- **Five caches** with declared size and eviction (embedding LRU 1000; affordance embeddings per scene; retrieval 50; chat cooldown per persona pair with a 16.7 game-minute TTL; optional prompt→response) [PAPER] Table II. Affordance embeddings are shared across agents because they are properties of objects, not agents: 500 → 50 calls in a 50-affordance, 10-agent scene [PAPER] §IV.D. [INFERENCE] The general rule worth stealing: **cache the things that belong to the world, not to the agent**.
- **Workload is stated**: ~130 chat calls + ~80 embedding calls per agent per simulated day (grand total ~210); ~13 s per 3B generation; 10 agents sequential ≈ 4.7 wall-hours [PAPER] Table I, §IV. Cost per agent per simulated hour: GA ~$25, Affordable GA ~$0.75, Lyfe ~$0.50, GARP cloud ~$0.04, GARP local $0.00 — explicitly "estimates from different configurations and pricing assumptions" [PAPER] Table VI.
- **Graceful degradation and independent subsystem switches**: every call has a fallback; the minute-level tier, the emotion system and the needs system "can each be disabled independently, which cuts call volume by up to 30%" [PAPER] §V.E. [INFERENCE] Subsystem toggles are ablation switches; in EPModel they must be test-only overrides (the M10.B.5 shape), never config defaults.

### 8. Small-N, emotion, household, long horizon

- 1–5 agents per scenario and a 20-agent town; no household or family unit; horizon is **one simulated day per scenario**, with the coordination scenes running two days [PAPER] §V.B. [INFERENCE] Nothing transfers on long-horizon dynamics: no multi-year drift, no maturation, no death, no intergenerational anything. The one long-horizon claim — consolidation σ rising per retrieval — is a within-day memory effect, not a developmental one.
- Emotional state is a single 4-field record per agent, no chronic/acute distinction, no floor, and no conservation of any kind: relationship channels move freely and are not balanced against anything [PAPER] §III.A3, §III.A6. [INFERENCE] EPModel's M6.I.4 conservation has no counterpart here; a GARP tie can warm without anyone paying for it.

### Not transferable / cautions

- **The decision path is an LLM** (appraisal, action selection, relationship appraisal, conversation). Directly forbidden by M3.D.6; nothing in §III.A4's trait-to-parameter design needs a model to execute it once the slopes are written down.
- **closeness = familiarity × max(sentiment, 0)** is the one-sided detector EPModel forbids (M11.F.6) and the "warmth wired to investment" error M15.C.1 names. Do not import the formula; import only the idea of a declared per-exchange cap.
- **Continuous time with a compute-set resolution**, decisions pre-computed and possibly stale, no seeding, no byte-identical replay. All four are the opposite of M3.D.4/M3.D.5 and all four are argued for by hardware pressure, not by the phenomenon.
- **Best-of-N accepted captures** (§V.C) and **N = 1 per personality contrast** are the reporting pattern M11.2 and M17.B exist to prevent. Their Table V should be read as anecdote, and the paper says so.
- **No third party, no group structure, no conservation, no chronic anxiety** — the four things EPModel is mostly about. GARP is useful for parameterisation, logging and failure taxonomy, not for theory.
- **A 3B model's prompt fragility** (§VI-b, §VI-c) is a narrator-line constraint, not an engine one; do not let it migrate into the v2 spec.

## B. Candidate additions to the EPModel spec

### GP1. Evidence for a belief is weighted per distinct source-and-occasion, not per retelling

- **Proposed requirement.** Each belief write (`M9.6`'s attribution, `M9.8`'s tie beliefs, `M9.9`'s cue beliefs) **MUST** carry the source and the occasion of its evidence, and evidence for the same content from the same source in the same tick or week **MUST** count once, at its highest fidelity rather than as a sum. No single person's same-week restatements **MUST** be able to move another person's belief by more than `belief_single_source_cap` (`[I]`) of the way.
- **Where it would live.** M9 (belief layer), with the cap in M10.C.1a's `[I]` list and a field on the belief record in M16.A.5.
- **Evidence.** SHOWN. Four near-duplicate notes about coffee outweighed one about a party and the agent planned the coffee meeting; the attempted fix (prioritise today's commitments) retrieved "stale fragments and duplicates" and made coordination worse; the fix that held was one summary per conversation, which "reduces repeated evidence from the same exchange" (PAPER §VI-d, §VI-e).
- **What it changes.** Adds a mechanism and a parameter. Inference validity mainly, theory fidelity secondarily: `M9.6`'s attribution already moves by `attribution_rate × summed fidelity`, so three witnesses to one story in one tick move a person's attribution three times as far as one — a counting artefact, not a family process. It also gives the belief layer the property Bowen describes (a family's account of itself is confirmed by being repeated) without letting arithmetic do the work.
- **Cost / risk.** One dedup key and one clamp on the belief write path; `M9.6`'s rate must be re-specified against a per-source count, which moves an existing constant. Risk: a cap that is too tight would suppress the legitimate multigenerational accretion the belief layer exists to carry, so the cap needs a sweep (`M17.E.1`) and `M11.F.9` is untouched — no history is being fitted.

### GP2. Every declared read is counted, and a field read zero times is reported inert

- **Proposed requirement.** The run log **MUST** record, per declared read in `M14.A.2`'s register, the number of ticks on which that read changed a selection, an appraisal or a belief write, and a run whose count for a declared read is zero **MUST** report that read as **inert**. A state field the register lists as read by no mechanism **MUST** fail at load.
- **Where it would live.** M14.A (the register) and M16.A (the log), with a check in M11.D alongside `M11.D.17`'s no-writer check.
- **Evidence.** SHOWN. In 4 of 11 birthday-party runs a guest "remembered the invitation but omitted it from their daily plan"; the paper's summary is that the arrangement "did not survive daily planning" (PAPER §V.C, §VII). The record was written and never read at decision time.
- **What it changes.** Adds a reporting rule and a load-time check, and with it a test. `M14.A.2` requires each mechanism to *list* what it reads; nothing verifies that the list is true of a running engine. `M11.1b`'s severing mutants catch this for the inputs a criterion depends on, and only there; a field no criterion reaches can be carried for 2,080 ticks and never touched, and every test stays green. This is the cheapest available defence against decorative state in a 427-requirement spec.
- **Cost / risk.** Instrumentation at each read site, and a counter per (mechanism, field) — a log record class only, so `M16.B.3` and `M3.D.5` hold (logging stays a pure observer; no state changes). The "changed a selection" clause needs a definition of influence that survives ties and near-ties; the robust form is "the selected outcome differs under `M11.1b`'s permutation of this input", computed offline from the recorded propensity vector (`M16.A.3`) rather than in the engine. Risk of false "inert" on rare moves: report it as a count with the move's occurrence count beside it, never as a bare zero.

### GP3. A failed criterion carries an amplification control, so a null is not read as a disconfirmation

- **Proposed requirement.** Every directional criterion that fails its pre-declared margin **MUST** be accompanied by a manipulation check: a test-only amplified run (the mechanism's governing `[I]` constant raised by a declared factor through `M10.B.5`'s override shape) in which the readout **MUST** move in the asserted direction. A criterion whose direction appears only under amplification **MUST** be reported as **underpowered at the reference operating point**, not as disconfirmed, and the amplified run **MUST NOT** count as a pass.
- **Where it would live.** M11 (beside `M11.1f`) and the report in M17.A.
- **Evidence.** SHOWN. A warmth multiplier of 1.375× produced 0.41 against 0.40 after the same apology, "a difference smaller than the variation we saw across runs"; at 1.75× the contrast was visible (PAPER §VI-c). The mechanism was doing something; the constant was too small for the readout to resolve it.
- **What it changes.** Adds a test and a reporting rule. `M17.A.2` reports statistical power where the null stands, and `M17.A.4` sets a minimum effect margin, but neither can tell "too few seeds" from "the constant is below the model's own week-to-week movement" — a property of the mechanism that no ensemble size repairs. In a model with 60–90 free parameters and no calibration data, that distinction is the difference between a finding about Bowen and a finding about arithmetic.
- **Cost / risk.** One extra arm per failed criterion, run once, logged beside the verdict. Risk: it is a route to shopping for a pass. Mitigation is in the requirement — the amplified run is never a pass, is reported as a manipulation check with its factor named, and `M10.B.4`'s post-hoc rule already sets the precedent for how a changed constant is recorded. No conflict with `M11.F.9`: the amplification is a declared test override, not a fit to a known history.

### GP4. A parameter edit or import re-derives from the declared base, never from the current derived value

- **Proposed requirement.** Where a parameter is set from config or from an import (`M15`), every value derived from it **MUST** be recomputed from the declared base value on each change, and a change **MUST NOT** be applied as a delta to an already-derived value. The run log **MUST** record the base value each derived value was computed from.
- **Where it would live.** M10.B (config) and M15.B (import mapping).
- **Evidence.** SHOWN as practice, not as experiment: releasing a personality slider "the decay rates from their pre-trait base", and changing one trait of one persona is the whole point of their three contrast pairs (PAPER §III.A4, §V.B). Their design keeps one write path from base to derived for exactly this reason.
- **What it changes.** Adds a checking rule. Fields derived per tick from `basic_level` (M10.A) are stateless and cannot compound; the exposure is the fields set once from config or import — the `[I]` register, `M15.B`'s ranges, and any scenario's scripted parameter — where a second edit or a second import on top of the first silently stacks. An imported family run twice would then differ from one run once, with no record of why.
- **Cost / risk.** Small: a base-value column on the register row and a recompute-on-write rule in the loader. No conflict with `M10.B.4` (which records constant values, not their provenance) or `M10.B.2` (fail-loudly parsing). The weakest of the four: it protects against an implementer's mistake rather than adding a mechanism, and if the loader is stateless from the start it costs nothing to satisfy and nothing to omit.

### Already covered — flagged, not written up

- **Personality/temperament as explicit numeric parameters rather than prose** — EPModel's core choice (brief; M10.A/M10.C). GARP's contribution is a recipe, not a requirement: one pole per opposed axis, grade weight g, `rate × (1 + 0.5g)` / `(1 − 0.4g)` with a clamp, all compiled at load. **Already covered in substance**; the narrator line is where the recipe belongs (see GP5 in `plain_GP.md`).
- **"does not change what a small model's agent does"** (prompt wording colours text only, §III.A4) — the persona→behaviour gap already recorded as DP1/DP2 and as `SPACE` in the 2026-11-16 digest. **Already covered.**
- **Warmth/valence wired to tie strength** — GARP's closeness = familiarity × max(sentiment, 0) is the one-sided detector `M11.F.6` forbids and the error `M15.C.1` names. **Already covered** (as a prohibition).
- **Fallback and tie-break in selection, with the failure flagged** — `M4.D.1f`, `M16.A.3c`, `M11.D.18`. GARP's random fallback and schema fallbacks are less rigorous. **Already covered.**
- **Single-run assertions / best-of-N** — `M11.2`, `M11.4`, `M17.B.1`. The paper's §V.C accepted-capture protocol is the pattern the spec already outlaws. **Already covered.**
- **Determinism and replay** — `M3.D.4`/`M3.D.5` and `M16.A.1`'s config hash are stronger than anything here; GARP's temperature-0 appraisal and prompt cache are the LLM-line analogue of the rule *Deterministic Narrative Gravity* (2611.11212) already carries in the same sweep. **Already covered.**
- **Logging as a pure observer; graceful degradation; per-call reasoning field** — `M16.B`, `M4.D.1f`, `M11.D.18`. **Already covered.**
- **Thresholds emit their margins** — `M16.A.10`. GARP has nothing comparable. **Already covered.**

---

# Part 4: SPACE — Benchmarking Personality Influence (2611.12392v1)

Liu, Wang, Chen & Liu, *More Than Just Style: Benchmarking Personality Influence in Large Language Models*, arXiv 2611.12392v1 (9 Nov 2026). 37 pp, 4 models (Llama 3.2 3B, Llama 3.1 8B, Qwen2.5 3B/7B), MBTI Thinking/Feeling as the personality dimension, DPO+LoRA variants plus fixed inference-time prompts.

**What it is:** a benchmark and evaluation protocol, not a simulation. There is no agent, no memory, no network, no clock, no dyad, no feedback loop longer than three choices. Its relevance to EPModel is entirely in *how it isolates a disposition's effect on behaviour from the other things that also change behaviour* — which is exactly the persona → behaviour problem, and the reason the paper is worth a Part.

---

## A. Report

**1. Simulation formalism — none; a four-condition contrast instead.**
- [PAPER] §4.1, Fig. 2: four conditions per model — Base; Base + prompt; DPO-trained variant; trained variant + *opposing* prompt. The 2×2 is (intrinsic preference: absent/present) × (instruction: absent/present). Aligned and opposing prompts give the interaction cell. "Each unmodified model serves as Base" (§4.1).
- [PAPER] §4.4: the comparisons are named so each answers one question — Base vs prompted Base = the instruction; Base vs trained = the training; trained vs trained+prompt = what the instruction does to the preference; combined vs Base under the same prompt = what training adds with the instruction held fixed.
- [PAPER] §4.3, Table 1: a three-level task hierarchy, borrowed explicitly from human social-information-processing work (Dodge & Price 1994) and Bandura 1989 on feedback — situational *interpretation*, individual *decision*, *interactive* decision. Interpretation uses the same information judged differently (Circa, CommitmentBank, FOMC); individual decision uses the same alternatives (Choices13k, machine selection, delayed rewards); interactive decision uses histories and feedback (INSPIRED, Frames, bargaining).
- [PAPER] §5: fixed task templates and output requirements across conditions, greedy decoding, matched inputs. Scale: 32,602 Circa inputs, 1,009 CommitmentBank, 4,160 machine-selection games, 119 INSPIRED and 282 Frames dialogue prefixes (Table 5, p.11).
- [INFERENCE] The transferable form for EPModel is not the LLM: it is that a disposition claim needs a *held-fixed* contrast on both sides. EPModel currently varies the person (arms differ in `basic_level`) or the family; it has no arm that holds the person's parameters fixed and changes only what is *told* to them, which is the paper's whole design (see §B, SP4).

**2. Agent architecture — two channels that do not overwrite each other.**
- [PAPER] §4.1, §A.3: the instruction is a fixed prefix "reapplied at each model turn", i.e. it must be re-supplied; it is not absorbed. The trained preference is in the weights and needs no re-supply. Prompting moved the questionnaire from 63.0% to 93.5% Feeling choices, training to 82.6% (Table 2, p.5) — both shift the self-report.
- [PAPER] §6.3, Table 4: under an explicitly opposing instruction, 73.9% of 138 comparisons kept the trained direction and 26.1% reversed. By level: interpretation 78.6% retained, individual decision 68.8%, interactive 78.1%.
- [PAPER] §6.3, Fig. 8(a): the instruction works and does not win. Feeling variant picks low-information machines 31.3% (Base 74.3%); with a Thinking prompt 66.3% (Base with the same prompt 78.6%) — a 12.3 pp residue.
- [PAPER] §6.3, Fig. 8(b): it can also win — Feeling 69.7% high-variance choices falls to 24.4% under a Thinking prompt, below Base's 54.5%. "opposing instructions can reverse behavioral shifts in some situations."
- [INFERENCE] This is formally the shape of M4.D.1a: an automatic channel that is always on and a self-directed channel that must be actively maintained, with differentiation setting the mix. The paper's contribution to that analogy is empirical: an instruction that is re-applied every turn still loses to the underlying preference most of the time, and where it wins it often overshoots. A rule-based model cannot have this failure, but a *criterion* for EPModel that asserts "the position holds under pressure" can pass for the wrong reason (see SP1, SP2).

**3. Interaction and network structure — almost nothing; one finding worth keeping.**
- [PAPER] No network, no dyad, no third party. The "interactive" level is a two-party exchange with a dialogue history and, in one task, programme-generated feedback capped at three choices (§A.1, p.11).
- [PAPER] §D.5, Table 31: the first action and the final outcome are different readouts. Qwen 3B programmed bargaining: Feeling variant exits on 15.72% of first actions but ends disengaged in 48.24% of histories (Base 7.35%, Thinking 0.26%) — the divergence, the paper notes, is "not fully represented by the first action alone" (p.21).
- [INFERENCE] Directly usable: EPModel's first-move readout (which of nine moves) and its end-of-episode readout (tie state, symptom, position) are separate claims, and the paper shows the second can be three times the first. Any "did the role govern behaviour" claim that reads only the move is under-reading.

**4. Initialization — and one discipline worth copying.**
- [PAPER] §A.4–A.5: DPO with LoRA, lr 1e-5, β = 1.0, rank 32, seed 42, 12,159 preference pairs, "without a held out validation split" — situational tasks supply the separate inputs.
- [PAPER] §A.5: "No MBTI or benchmark score selects the stopping point." Early stopping reads DPO loss only. This is the paper refusing to tune the model on the thing it then measures.
- [PAPER] §6.1, Table 3: the variants are close to Base on capability — 22 of 24 absolute accuracy changes below 1.2 pp; largest decline 2.25 pp (Llama 3B Thinking, BoolQ); largest prompt-driven decline 5.65 pp (Llama 3B ARC-Easy).
- [INFERENCE] The stopping rule is the model of the rule EPModel needs for its constants (already proposed as C23 in the 2026-09-20 batch): no quantity from the acceptance suite may select a constant. SPACE is another worked instance.

**5. Calibration and validation — the strongest part of the paper, and the part to steal from.**
- [PAPER] §6.1 + §B: a *third measurement* sits between the manipulation and the behaviour. Capability benchmarks (GSM8K, ARC-Easy, BoolQ) exist so that "the Feeling variant behaves differently" cannot be read as "the Feeling variant got worse at the task". They report the capability changes they did find at the same prominence as the ones they did not: prompting lowered ARC-Easy in all six prompted conditions (§B.3, p.13).
- [PAPER] §E.1, p.22: paired permutation tests swapping conditions "within whole source clusters" (3,375 Circa question groups; 26 machine-selection participants; 27 FOMC years), exhaustive enumeration below 20 nonzero cluster differences, else 99,999 random swaps plus one; effect sizes with marginal 95% bootstrap percentile intervals from 19,999 paired cluster resamples.
- [PAPER] §E.1: multiplicity is declared per family — trained-variant family 24 tests, prompt 18, combined 36, decision/interaction 48, interpretation label 36, performance 72, feedback 72, capability passage-sensitivity 6/8/12 — Holm at α = .05 within each. "Intervals are marginal and are not adjusted for multiple comparisons."
- [PAPER] §E.1: three honest ceilings, stated in one place — "A result that is not significant does not establish equivalence or noninferiority"; "These analyses do not estimate variability across training seeds"; "No significance test is applied to the retention rate."
- [PAPER] §E.5, p.30: where the design is too thin, they say so and stop. "None of the 72 feedback comparisons passes Holm correction." Two authored versions per domain → "reported descriptively rather than treated as established effects", nominal bootstrap CIs withheld.
- [PAPER] §E.3–E.6: 34 of 36 interpretation label tests and 56 of 72 performance tests survive Holm; the tables print raw and adjusted p, plus a separately corrected one-sided degradation p for capability.
- [INFERENCE] All of this maps onto EPModel at N=12 seeds with no modification except the unit (seed instead of cluster). What is *not* here and would be needed: no seed-level replication of training, so the paper cannot separate "this variant's effect" from "this training run's effect". EPModel's ensemble is the analogue and already specified.

**6. Failure modes, biases, negative results.**
- [PAPER] **The retention convention is vacuous in 24 of 138 cells.** §D.2, p.16: reversal requires ΔD·ΔC < 0, and "Zero initial or combined shifts count as retained by convention." [INFERENCE, computed from Tables 15–18]: 24 of the 138 rows have ΔD exactly zero and every one of them is scored "Retained"; 19 of those 24 sit at exactly 0% or 100% in the baseline (e.g. Travel: time and cost, Llama 8B, all four conditions 100.00). A further 2 rows have the counter-pressure return the response exactly to Base (FOMC Llama 3B Feeling 0.99→0.66→0.99; FiQA-SA Qwen 7B Feeling 41.60→45.44→41.60) and are also "Retained". So at least 26 of the 102 retained cells are retained by arithmetic rather than by evidence.
- [PAPER] **Retention is not preservation.** §D.1, p.16: "Retention does not imply unchanged individual answers or unchanged effect magnitude." [INFERENCE, computed]: of the 78 retained rows with a nonzero trained shift, 13 keep half or less of it under the opposing instruction; the machine-selection case the paper highlights (Fig. 8a) keeps 19% of a 43.0 pp shift and is still called retained.
- [PAPER] **A label shift confounded with an output-format shift.** §C.1, p.14: for Llama 3.1 8B, "970 of 1,009 F guided outputs explicitly begin with UNCERTAIN (96.13%)", and only 77 Feeling outputs obey the strict single-label format against 580 Base and 819 Thinking. Among the 75 inputs strictly formatted in all three conditions, UNCERTAIN is 36 / 27 / 37 — no difference. The paper's own conclusion: the pattern "does not establish an effect independent of output format." This is the single most transferable failure in the paper.
- [PAPER] **Non-response can swamp the readout.** App. F, Table 61, p.36: unparseable rates reach 94.3% (Llama 3B, CommitmentBank, E/I pole A, trained) and 88.6% (S/N, same model). "High unparseable rates in some interpretation conditions … limit behavioral interpretation."
- [PAPER] **Effects are model- and task-specific, with real nulls.** Table 15: FiQA-SA 100% retained (6/6) against risk choice 37.5% (3/8); Qwen 7B shows a null on risk choice in all four contrasts (§E.4); Qwen 3B Frames ACCEPT is 1.42 / 2.84 / 1.42 (Tables 27). The pooled 73.9% hides a range from 0% to 100%.
- [PAPER] **Instruction effects on capability are real and small.** §E.6.5: "Small score changes should therefore not be equated with proven capability equivalence." Good discipline; also a caution against reading the 1.2 pp story as "capability untouched".
- [PAPER] Limitations, p.9: "personality in this study refers to underlying behavioral preferences … rather than human psychological traits", and whether they resemble human traits "remains an open question". §3.1: T/F is one MBTI axis; other axes in App. F are only partly consistent (I, N, P raise UNCLEAR more than their opposites in all three models, §F.1).
- [PAPER] §6.2.2, Fig. 5: presentation alone moves behaviour — stating the expected payoff with probabilities and payouts unchanged changes 82.5% of Thinking choices and 50.0% of Feeling choices (Llama 3.1 8B). Same information, different salience, different person-sensitivity.

**7. Software and observability.**
- [PAPER] Code and benchmark specification released (abstract, github.com/Niklauseik/SPACE-training).
- [PAPER] §E.1, p.22: the statistics are run on "frozen per input outputs" — generation and analysis are separated, so every table is re-derivable without re-running a model. This is the discipline EPModel's M16 run log needs to make possible: the log is the artifact, the analysis is downstream of it.
- [PAPER] Every cell label, every family size, and every withheld interval (NA) is printed rather than dropped. §E.1 also names the resolution limit of its own p-value: the smallest Monte Carlo p "is a resolution limit, not an exact tail estimate."
- [PAPER] §A.6, Table 6: 392.2 GPU-hours total (97.9 training, 294.3 evaluation) on one GH200 per job.
- [INFERENCE] No experiment-configuration or arm-registry machinery is described; the four conditions are hard-coded in the paper's design, not in a runner. Nothing to borrow on the engineering side beyond the freeze-then-analyse split.

**8. Small-N, emotional states, family units, long horizon.**
- [PAPER] Nothing about emotion, family, households, symptoms, stress, or anything longer than three model turns. The paper is a caution about claims, not a source of mechanism.
- [PAPER] On small N, two usable statements: §E.5's refusal to interval-estimate a two-version design, and §E.1's marginal (not simultaneous) intervals. EPModel at N=12 seeds is in the same regime for every composite readout, and worse for per-person ones.
- [PAPER] The three-level hierarchy is the only structural idea that survives the transfer: interpretation → choice → enacted sequence, with feedback. It is also how EPModel is already organised (appraisal → move → tie/triangle state), which is why the paper's *per-level* results (Table 4; Table 15) are the ones that transfer.

**Overlap check.** No mention of SPACE anywhere in `docs/bowen_agent_model_spec_v2.md`, `papers/SPEC_CANDIDATES*`, or `docs/todo/2026-09-27_paper_material.md`; this is the first pass on it. Related ground already covered elsewhere: multiplicity/Holm (M11.4e, C25); degenerate-arm statistics (M11.4e); readout saturation for nulls (M11.4d, C24); thin-design/undeclared-precision reporting (C26 `UNDETERMINED`, M11.4a); persona spread and behaviour-consistency floors (X2, WA1, WA2); an LLM "neutral" baseline being a persona (DP1); load-matched channel reading (M1.A.4b, M1.A.4h); constants not tuned to the tests (C23); sign retention as a distribution (MD3); per-opportunity denominators (PR1).

### Not transferable / cautions

- **No mechanism transfers.** No state representation, no event scheduling, no tie, no triangle, no anxiety, no time. Everything below is a rule about *how to read a two-arm difference*, not about what to put in the model.
- **The dependent variable is a token choice under greedy decoding**, one sample per input. Within a condition there is no sampling variance; all variance is across inputs and across models. EPModel's variance is across seeds. The paper's cluster-resampling logic survives the change of unit; its effect sizes mean nothing for EPModel.
- **T/F is a weak instrument.** A 46-item MBTI questionnaire (App. B.1) is the only direct check that the manipulation worked, and the paper uses self-report as verification and behaviour as the outcome — the same split the owner has flagged as a trap ("any estimate of differentiation is biased by borrowed pseudo-self").
- **The paper's headline (73.9% retained) should not be quoted at EPModel.** A quarter of its retained cells are retained by convention, not by evidence (§D.2), and it applies no test to the rate at all (§E.1). Cite the design, not the number.
- Anthropomorphism caution is stated by the authors themselves (Limitations, p.9): these are "behavioral preferences", not traits. For EPModel's LLM line this is a floor, not a finding.

---

## B. Candidate additions to the EPModel spec

Five candidates. All are inference-validity rules for two-arm reading; none adds a Bowen mechanism, and none changes a constant's value.

### SP1. A retention claim needs a live effect to retain

**Proposed requirement.** Where a criterion asserts that an assigned role, position or channel **survives** a counter-pressure, the *reference* arm's own shift **MUST** first be shown distinguishable from zero at the ensemble's declared resolution; a cell whose reference shift is zero **MUST** be reported as **no effect to retain**, not as retention, and the number of such cells **MUST** be reported beside every retention figure. A retention readout whose counter-pressure returns the response exactly to the reference value **MUST** be classified as **erased**, not retained.

**Where it would live.** M11 (acceptance tests) + Phase E reporting.

**Evidence.** §D.2, p.16: reversal requires ΔD·ΔC < 0, and "Zero initial or combined shifts count as retained by convention." Tables 15–18 (pp.16–19): [INFERENCE] 24 of 138 cells have ΔD = 0 and every one is scored "Retained"; 19 of the 24 sit at exactly 0% or 100%; 2 more return exactly to Base and are also "Retained". §D.1: "Retention does not imply unchanged individual answers" (p.16). SHOWN (the defect is visible in the paper's own tables).

**What it changes.** Adds a test and a reporting rule. It corrects a classification step EPModel would otherwise inherit: a criterion of the form "the person still behaves in role under X" passes automatically when the role does nothing in the unpressured arm — and EPModel's role parameters are `[I]` inventions, so a null in the reference arm is a live possibility, not a remote one. Improves inference validity only.

**Cost / risk.** Near zero: one sign test and one integer per criterion, both already computable from the per-seed arm differences M11 keeps. No conflict with M3.D.4/D.5 (determinism), M3.D.6 (no LLM in the decision path), M11.F.9 (no fitting), M16.B (engine purity). It is an addition to `M11.4d`'s family — that requirement rules out a *null at a bound*, this rules out a *retention over a null* — and should be written as its sibling rather than as a new section.

### SP2. A sign test cannot see attenuation: report the residual fraction

**Proposed requirement.** Where a criterion asserts that a mechanism or a held position **persists** under a counter-pressure, it **MUST** report the residual as a fraction of the arm difference measured with the counter-pressure absent, and **MUST** declare a floor `residual_floor` (`[I]`) in `M10`; a residual below the floor **MUST** be reported as **attenuated to floor**, not as retained. A criterion sensitive only to sign **MUST** say so in its own text, and **MUST NOT** be cited as evidence that the mechanism still governs behaviour.

**Where it would live.** M11 (criteria wording) + M10 (the declared floor).

**Evidence.** §4.4, p.4: "the absence of reversal alone does not establish that its influence is unchanged." Fig. 8(a), p.8: a 43.0 pp trained shift (74.33 → 31.30) leaves the variant at 66.30 under the opposing instruction — 8.0 pp from Base, and 12.3 pp from Base under that same prompt (78.6) — scored "Retained" with [INFERENCE] 81% of the shift gone. §D.1: "Retention does not imply … unchanged effect magnitude." [INFERENCE] 13 of the 78 retained cells with a nonzero shift keep ≤50% of it. SHOWN.

**What it changes.** Adds a reporting rule and tightens existing criteria. EPModel's most theory-loaded criteria are exactly this shape — a position held while the other pursues (M1.B.5's read of holding), a self-directed share under raised load (M4.D.1a), a coach's effect surviving the family's reaction (M11.C.17). Under a sign-only reading each passes at 1% of its unpressured size, which is the counterfeit-position trap reached by a different route. Improves inference validity; indirectly theory fidelity, because a mechanism that only nominally survives is not the mechanism the theory describes.

**Cost / risk.** Low: one ratio per affected criterion and one declared `[I]` constant, which `M10.A.2` obliges the owner to justify against the interview's economy principle — so it should be one global floor, not a per-criterion constant. Partial overlap to declare honestly: `M11.4c` asserts an *ordering* of effect strengths across mechanisms, which is a different claim, and `MD3` (2026-11-09) asks for sign retention as a distribution — SP2 is about the size of what survives, neither of those. No conflict with any stated rule.

### SP3. The uncoded share is a channel: report it beside every move-share comparison

**Proposed requirement.** Every per-person move-share readout **MUST** report, per arm, the share of fast ticks on which the person emitted **no coded move** — `WITHHOLD` (`M4.D.1b`), no activation (`M3.E.1`), or no move legal on the tie's state — and a move-share comparison between two arms **MUST** be reported as **confounded** when that share differs between them by more than a declared margin. The difference in the uncoded share **MUST** appear as its own number in the report, never only inside the denominator.

**Where it would live.** M16 (run log, as a new logged share) + M11 (the confound flag).

**Evidence.** §C.1, p.14: the Feeling variant's UNCERTAIN rate on CommitmentBank reaches 96.13% while strict-format compliance collapses from 580 to 77 outputs, and on the 75 inputs that are cleanly formatted in all three conditions the label rates are 36 / 27 / 37 — no difference. The paper concludes the pattern "does not establish an effect independent of output format" (p.14). SHOWN.

**What it changes.** Adds a logged quantity and a reporting rule. EPModel has a genuine absorbing state — `WITHHOLD` is defined as a *selection* distinct from every move (`M4.D.1b`) and still changes tie state — so a policy change that shunts mass into `WITHHOLD` will move the nine-move distribution without any move being chosen differently. Without the reported share, "the low-differentiation arm pursues less" and "the low-differentiation arm is too depleted to act" are the same table. This is the same family of error as the paper's, one substitution away. Improves inference validity.

**Cost / risk.** Low: the quantity is already in the log's step-8 record (M16 row for `WITHHOLD`); the requirement is that it be *reported as a share per arm* and allowed to veto a move-share claim. `PR1` (2026-10-12) is adjacent and does not cover it: PR1 fixes a *rate's* denominator by legality, SP3 guards a *distribution's composition* against a moving unclassified share — the two should be written to reference each other. No conflict with M16.B: the share is a pure function of the log.

### SP4. A capacity-only arm where the manipulated parameter also moves capacity

**Proposed requirement.** Where an arm changes a parameter that also enters a capacity quantity — `life_energy` budget (`M6.I.4`), symptom load (`M7.D.1`), or activation (`M3.E.1`) — the criterion **MUST** additionally run a **capacity-only arm** in which those quantities are set to the treatment arm's realised values while the disposition parameter is held at the reference value; a treatment effect that the capacity-only arm reproduces **MUST** be reported as a capacity effect, not as an effect of the disposition.

**Where it would live.** Phase E arms (M17, not yet specified) + M11.

**Evidence.** §6.1, Table 3, pp.5–6: the paper's third measurement is a capability benchmark, run so that a behavioural difference cannot be read as a degraded model; 22 of 24 changes are below 1.2 pp against behavioural shifts up to 48.5 pp (Fig. 3, Table 12). §B.3 and §E.6.5 report the capability changes that *did* appear and refuse to call small changes equivalence. ARGUED as design, SHOWN as numbers.

**What it changes.** Adds a mechanism-neutral arm and a classification rule. In EPModel the confound is structural rather than incidental: `basic_level` reaches `life_energy`, symptom hazard and activation, so "the low-level person pursues less" and "the low-level person cannot afford to pursue" are the same arm. `M1.A.4b`/`M1.A.4h` already require this discipline for the *estimator* — a channel mix read "at comparable load" — and SP4 extends it to two-arm criteria, where it currently does not apply. Improves inference validity, and protects the owner's readout trap about counterfeit position-taking.

**Cost / risk.** Moderate: one extra arm per affected criterion, and the arms must share seed and parameter set (`M3.D.4a`) or the differencing that makes `[I]` constants cancel (`M11.F.9(c)`) is lost. Risk worth naming: a capacity-only arm is a change to the model, so by `M11.4f` it may only be reported as a test of the model's structure, never as an intervention on a family. It must also be run across `M17.E.1`'s constant sweep before its direction is relied on.

### SP5. A role claim is reported at three stages, and a one-stage claim is labelled

**Proposed requirement.** Any claim that a person's assigned role governs their behaviour **MUST** be reported at three readouts separately — the appraisal of the arriving event (`M4.A`), the move selected (`M4.D`), and the trajectory over the episode (`M6`/`M7`) — and a claim supported at one stage **MUST** be labelled **single-stage**. A stage at which the role shows no effect **MUST NOT** be omitted from the report.

**Where it would live.** M11 (claim wording) + Phase E readouts.

**Evidence.** §4.3, p.4: the three levels are justified from Dodge & Price 1994 (interpretation, response selection, enactment) and Bandura 1989 (enacted action generates feedback); the paper evaluates them separately because "a tendency can remain … while becoming substantially weaker" (§4.4). Per-task spread, Table 15, p.16: FiQA-SA 100% retained against risk choice 37.5%; INSPIRED and Frames mostly null for Qwen 7B (Table 28, Table 27). §D.5: first action and final outcome diverge by a factor of three (15.72% vs 48.24%, Qwen 3B). SHOWN.

**What it changes.** Adds a reporting rule. Overlap to declare: `AM4` (2026-10-26) already requires a dispositional claim over ≥2 *behaviour channels*, and that is not the same axis — a person can be consistent across channels at one stage (say, pursue and over-function together) and inconsistent across stages (appraise the event as a threat, then act calmly), which is precisely the persona → behaviour gap the owner is asking about. Stage separation is what makes the gap locatable: the paper's own interpretation-vs-choice split is where its reversals concentrate. Improves inference validity; adds no mechanism.

**Cost / risk.** Low–medium: no new state, but the appraisal readout must be logged as a distinct record rather than inferred from the move, or the three stages collapse back into one. No conflict with M16.B (all three are log-derived), M3.D.4/D.5 (readouts are pure observers), or M11.F.9.

### Flagged as already covered (not written up)

- Holm/multiplicity within declared families, and a statistic defined for degenerate arms — **M11.4e**; SPACE's declared family sizes (24/18/36/48/72/12/6/8) are a worked instance, not a new rule.
- A null at a saturated baseline is an assay limit — **M11.4d** / **C24**.
- A "tendency gone" claim needs a check that the tendency was there before (the persona-spread floor) — **X2**, **WA1**, **WA2**.
- A null must carry an equivalence bound and achieved power; a thin design reports `UNDETERMINED` rather than an interval — **M11.4a**, **C26**.
- Constants must not be selected by anything in the acceptance suite (SPACE §A.5's stopping rule is a clean instance) — **C23**.
- Report a position-holding readout as a distribution across persons, not a mean — **MD3**.
- An LLM baseline is itself a persona — **DP1**.

---

# Part 5: Imperfectly Imperfect — Graded Cognitive Diversity (2611.10508v2)

Weatherhead, Newell, Belbasis, Salim · NeurIPS 2026 (Evals & Datasets) · arXiv 2611.10508v2.
Read in full from `pdftotext -layout` (main text + Appendices A–B).

**Scope note, because it decides what transfers.** This is not an interaction simulation. Each "agent" is one
independent simulated survey respondent; 471 of them per run; one model call per block; no agents ever interact, no
time passes, there are no events and no scheduling (§4.2–4.3, A.5 Table 4). What it does contain is the cleanest
published measurement this sweep has of the thing EPModel's owner is currently asking about: nine parameters were
assigned at graded levels across a population, and the paper measures whether behaviour came out graded or collapsed
to a point.

## A. Report

### 1. Simulation formalism
- One persona = one respondent; 471 personas per run; four blocks in a fixed order (BRT → reasoning → NFC → BFI), one
  call per block, conversation history retained across blocks for that persona [PAPER] §4.3, A.5 Table 4.
- The only ordering check in the paper: the reasoning block was re-given to 150 profiles with no prior history, and
  "Claude Sonnet 4.6 produced no lures with or without history" [PAPER] §4.3, A.6 — carryover ruled out by rerun, not
  by argument.
- Configuration runs share one fixed panel of 150 synthetic profiles (30 at each reflection level, seed 42), so a
  difference between configurations is not a difference between samples; the paper says a random draw "does not
  guarantee" coverage of the low levels where lures are diagnostic [PAPER] A.6.
- No agents, no dyads, no network, no synchronous/asynchronous question. Nothing here for M3.

### 2. Agent architecture
- Persona = demographics + five BFI traits + Need for Cognition + one reflection level 0–4, set at the 20th, 40th,
  60th and 80th percentiles of familiarity-adjusted CRT2 scores [PAPER] §4.2.
- Two renderings of the same profile: numeric scale values, or lexical graded verbal descriptors [PAPER] §4.3, A.6.
- No policy, memory, reflection or learning of its own — the only carried state is the conversation. Nothing
  transferable on decision rules; everything transferable is about *whether an assigned parameter reaches behaviour*.
- The central result is the split within one agent: questionnaire traits realise, performance does not. JS divergence
  from people .10–.20 for NFC and .11–.24 averaged over the Big Five, against .34–.74 for the two reflection tests
  [PAPER] §5.1, Fig. 1.

### 3. Interaction / network structure
None. Independent draws: "every synthetic run used the same 471 profiles, sampled without replacement" [PAPER] §4.2.
No influence, thresholds, tie dynamics or distortion. Nothing for M1.B/M1.C/M4.C.

### 4. Initialization
- A 5,000-profile synthetic bank built by Gaussian copula on the human reference (rank-Gaussianised, latent
  correlation matrix estimated, mapped back through empirical inverse CDFs), with demographic variables drawn from
  targeted conditional distributions; each full run draws 471 without replacement; human-derived runs use the 471 real
  profiles [PAPER] §4.2, A.4.
- The paper checks the layer it added before reading anything from it: the bank's mean CRT2 "is within 0.005 points of
  people's" (JS 0.0004), and the specified 471 profiles diverge from the final reference at JS 0.0023 [PAPER] A.4.
- A parameter is only assigned where a reference scale exists: the bCRT is never given a level because a level on it
  "would refer to nothing a model could know" [PAPER] §4.2.
- Profile provenance is not the binding constraint: synthetic and human-derived profiles give identical CRT2 and bCRT
  divergences in the four Claude Sonnet 4.6 conditions (.73/.73 and .74/.74) [PAPER] Fig. 1, Table 1.

### 5. Calibration and validation
- Five fidelity families: marginal (JS, mean shift, variance ratio), calibration (specified-to-realised slope, R²,
  RMSE, MAE), association (Δρ over construct pairs), transfer (trait→behaviour slopes), error-type (correct / intuitive
  lure / other / missing) [PAPER] §3, A.2.
- Calibration R² is .74–.93 for NFC and .79–.96 for the Big Five, and **not estimable** for both reflection tests in the
  four Claude Sonnet 4.6 runs, "because every agent scored 4/4 and there is no variation to calibrate" [PAPER] §5.1,
  Fig. 1 caption, Table 1.
- Verdicts are words read off intervals in a declared precedence order (not estimable → introduced → reversed →
  exaggerated/weakened → preserved → indeterminate), and the paper states the limit of its own strongest word:
  "Preserved means not detectably different, not shown identical"; no correction is applied across pairs, so "about one
  target in twenty is expected to read as a departure even under perfect fidelity" [PAPER] A.2.
- Cells with fewer than 20 events or non-events are declared "unstable", fitted, reported, and left out of the transfer
  tally [PAPER] §4.4, A.2.
- The human reference itself had to be corrected: participants had seen the CRT2 items, and the familiarity-adjusted
  lure rate is 34.4% unseen-only against 22.8% raw, +11.6 pp — every CRT2 target in the paper is the adjusted figure
  [PAPER] A.3 Table 2.
- The masking example worth carrying: Claude Sonnet 5's CRT2 mean shift is +0.16 (95% interval −0.01 to +0.33), i.e.
  not detectably different from people, yet only 20% of its agents score 2 or 3 of 4 against 73% of people [PAPER] §5.1,
  §6. A mean-level test passes while the distribution is a different population.

### 6. Reported failure modes
- **Total collapse.** In the four Claude Sonnet 4.6 runs every agent scores 4 of 4 on both tests "whatever reflection
  level its persona specifies": scores shift up by 1.53 (CRT2) and 2.56 (bCRT) points on a four-item scale, "variance is
  zero, and calibration R² cannot be estimated" [PAPER] §5.1. Thirteen of the 28 construct pairs are not estimable in
  those runs, because both test scores are constant [PAPER] §5.4, Fig. 3.
- **Partial collapse at the ceiling.** The other three runs vary but pile up at the top: 49–82% score 4 of 4 on bCRT
  against 8% of people, 7–35% score 1–3 against 69% [PAPER] §5.1. Their variance nonetheless *exceeds* people's
  (CRT2 variance ratio 1.21–2.78): spreading mass to the floor is not spreading it like people do.
- **Over-coupling of supposedly distinct measures.** CRT2 and bCRT correlate at .36 in people and at .88–.97 in the
  three runs that vary on them [PAPER] §5.4.
- **One-sided distortion.** 8–11 of the 15 coded behaviours per run differ from people by at least 20 pp, and "every
  such difference is an excess": no run falls more than 2 points below people where a shortfall was possible
  [PAPER] §5.5, Table 1, Fig. 4A.
- **The parameter works but the level is wrong.** Personas told the lowest reflection level consult regulators in
  57–78% of responses against 84–100% at the highest — while people sit at 23–34% at every level [PAPER] B.7. A real
  dose-response on top of a mis-set baseline; the paper uses the dose-response to argue against a pure default.
- **Regime dependence.** Turning thinking off removes most lures in Claude Sonnet 5 and DeepSeek V4-Pro; GPT-5.6 Sol
  produces one lure in 2,400 responses across two reasoning efforts [PAPER] §5.3. The absence is a model property, not a
  harness artefact: temperature, retained history and item order change nothing, and only a framing that tells the
  persona plausible wrong answers are correct role performance produces lures (10.2% of answers) [PAPER] A.6.
- **Format affects self-report only.** Lexical prompts give worse NFC divergence (.15/.17 against .10/.12) and worse
  BFI divergence, and no reflection score moves; BRT prevalence error is higher under both lexical conditions
  [PAPER] §5.2, Table 1.

### 7. Software engineering
- Code and data released with per-run identifiers (Table 7); every scoring vote released; one coding rubric used for
  people and agents alike [PAPER] A.7, A.8.
- Scoring reliability is reported against a blinded human annotation (86.4%, κ = .79 first version; 99.2% after the
  annotation's own errors were corrected) and explicitly labelled "a consistency check rather than an independent
  validation" [PAPER] A.7.
- Configuration choice was pre-declared with a tie-break: lower JS wins, "a difference under 0.02 would go to numeric"
  [PAPER] A.6.

### 8. Small-N, emotion, family, long horizon
Nothing on any of the four. The nearest item is an emotional-expression readout that saturates at a constant: worry
about the medication is voiced in 96–99% of responses in six runs, so its steering model is declared unstable
[PAPER] §5.5.

### Not transferable / cautions
- Population-level distribution matching is the paper's whole target and EPModel has no target population; the
  transferable part is narrower — *does behaviour vary with the parameter that was assigned*, which needs no human data.
- Everything model-specific does not transfer: thinking regimes, prompt formats, post-training, and a retired model
  snapshot [PAPER] Table 1 note. EPModel's policy is a finite-state rule, which removes the entire class of failure this
  paper is about — and also removes its defence.
- The paper's remedy (vocabulary of verdict words, intervals, minimum event counts, multiplicity caveat) is built on 471
  per cell. EPModel has 12 persons per run. Any distributional or correlational readout adopted from here is estimated on
  n = 12 and will have intervals wide enough to be uninformative unless a minimum count is declared with it.
- "More spread is better" is *not* the lesson. The paper wants human-like spread; EPModel's theory predicts a skewed
  population (most people low, few high — `kerr_book/ks05.md` · KS05.4). What transfers is that spread must be *read* and
  reported, not maximised.
- Do not import the paper's "graded" as "normally distributed along the scale": its own graded target is bimodal at the
  ends (§5.1, §6).

## B. Candidate additions to the EPModel spec

### GC1. A graded-parameter sweep reports estimability before it reports an ordering
**Proposed requirement.** Every criterion that sweeps a graded parameter over declared levels (`M11.C.38`, and any
successor) **MUST** report, per level, the realised readout's spread (SD or IQR) and the slope of the realised readout
on the specified level with its R²; where the realised readout is constant across two or more levels, those levels
**MUST** be reported **NOT ESTIMABLE** and the ordering verdict **MUST NOT** be read, so a sweep whose levels are all
constant is **void**, not passed.

**Where it would live:** M11 (criterion form, `M11.C.38`'s row and `M11.4`'s list); Phase E reporting (`M17.C`).

**Evidence.** SHOWN — `M11.C.38`'s assertion form is a monotone ordering across four or more levels, and this paper's
four Claude Sonnet 4.6 conditions produce exactly the case that form cannot see: every agent at 4 of 4 at every
assigned level, "variance is zero, and calibration R² cannot be estimated" (§5.1, Fig. 1). Under ties, an ordering
assertion is either vacuous or decided by tie-handling; the paper's own label for it is `n/e`, not "failed".

**What it changes.** Adds a test and a verdict word. It corrects a real vacuity risk in `M11.C.38`: the criterion as
written can be satisfied by a readout that does not move at all if the comparison is read on ties, and the mutation
clause cannot catch that because there is nothing for the mutant to suppress. Improves inference validity, and answers
the owner's live question directly — it makes "the parameter produced no graded difference" a *stated outcome with a
word*, rather than a null that looks like a pass.

**Cost / risk.** Low: an observer over the existing `M4.E.1` event stream, no engine change, no new state. It must be
worded to agree with `M11.4e`, which already requires the direction statistic to be defined when an arm has zero
variance; GC1 is the level-to-level counterpart and should cite it rather than restate it. No conflict with `M0.4`
(the requirement is a validity gate on a criterion, not a threshold), `M3.D.4`–`M3.D.5`, or `M11.F.9`.

### GC2. A ceiling on the coupling of readouts the theory treats as distinct
**Proposed requirement.** For every pair of readouts whose distinctness the theory asserts — chronic against acute
anxiety, symptom load against `functional_level`, the two channels' `M16.A.9` entropies — the Phase E report **MUST**
give the between-person correlation over the ensemble with an interval, and a pair whose interval's lower bound exceeds
a declared ceiling **MUST** be reported **NOT DISTINGUISHED**, with no claim of two separate effects resting on it.

**Where it would live:** Phase E readout registry (new `M17.C` requirement, or a `M16.A` log field it computes from).

**Evidence.** SHOWN — CRT2 and bCRT correlate at .36 in people and at .88–.97 in the three runs that vary on them, the
paper's "largest departure" (§5.4), and 13 of its 28 pairs are "not estimable" in the four constant runs (Fig. 3). The
failure is not that a measure is wrong; it is that two measures stop being two.

**What it changes.** Adds a reporting rule and a readout. Nothing in the spec constrains the coupling between readouts:
`M17.C.1` declares the correlation structure of *initial conditions*, not of outputs, and `M17.B.5` reports move marginals
and transitions but not inter-readout redundancy. This is the check that tells the owner whether fifteen parameters are
fifteen knobs or one knob wearing fifteen names — the collapse question asked of readouts instead of persons. Improves
inference validity.

**Cost / risk.** Low, but two cautions must be written into it or it will misfire. At n = 12 persons a correlation
interval is very wide, so the ceiling binds only on gross redundancy and the requirement must declare a minimum persons
count (empty cells reported as not estimable, per GC1's word). And the ceiling value is `[I]` — the paper's target is a
*human* correlation that EPModel does not have, so the number here must be argued from the theory's claim that the
quantities are distinct, not copied from .36.

### GC3. An arm difference is reported beside each arm's absolute level and end-mass
**Proposed requirement.** Every arm comparison **MUST** report each arm's absolute level of the readout alongside the
difference, together with the share of persons sitting at a bound of that readout in each arm; a comparison in which
most persons in both arms sit at the same bound **MUST** be reported as a shift along a saturated readout and **MUST
NOT** be reported as a graded effect.

**Where it would live:** Phase E reporting (`M17.A`/`M17.B`; the `M17.B.2` regime vocabulary is the natural carrier).

**Evidence.** SHOWN — the paper's clearest case is a parameter that does move the readout and still sits in the wrong
place: 57–78% consulting regulators at the lowest told level against 84–100% at the highest, where people are at 23–34%
at every level (§5.5, B.7). The same masking appears at readout level: a CRT2 mean that does not differ detectably from
people (+0.16, 95% −0.01 to +0.33) with a distribution that piles at the ends, 20% at 2–3 of 4 against 73% (§5.1, §6).

**What it changes.** Adds a reporting rule. `M17.A.4`'s minimum effect margin and `M17.B.2`'s per-seed regime
classification are adjacent but answer different questions — the second classifies a *state trajectory* as settled at a
bound, not the cross-person share of a *readout* per arm — so the spec currently can report "arm A exceeds arm B" for two
arms that are both, say, pinned at the anxiety floor. Improves inference validity.

**Cost / risk.** Low, pure reporting. Risk of duplication with `M17.B.2`: if the owner prefers, this can be written as
one clause appended to `M17.B.2` rather than a new requirement. No conflict with any stated rule.

### GC4. Verify the drawn initial states against `D0` before reading anything from the run
**Proposed requirement.** Before a run's departures are interpreted, the runner **MUST** report the realised draw from
`D0` against its declaration — per attribute the mean and range, and for every pair `D0` states a correlation for, the
realised correlation — each within a declared tolerance; a draw outside tolerance **MUST** fail the run, not be
reported.

**Where it would live:** `M17.C.1` (amendment) and `M15` for imported families.

**Evidence.** ARGUED — the paper reports the check on the layer it added (bank mean CRT2 within 0.005 points of people's,
JS 0.0004; specified 471 profiles against the final reference, JS 0.0023, A.4), and treats profile provenance as
established before interpreting agent departures. No result in the paper turns on the check failing; its strength is
that a careful design reports it at all.

**What it changes.** Adds a test. `M17.C.1` requires `D0` to be declared with its correlation structure and requires
four variance components to be reported separately, but nothing verifies that the sampler actually produced `D0`; with a
12-person family and a joint draw, a mis-drawn dependence structure is indistinguishable at readout from a mechanism
result. Improves inference validity, cheaply.

**Cost / risk.** Low. At 12 persons only gross mismatch is detectable, and the requirement must say so rather than imply
the draw is verified in distribution; the tolerance is `[I]`.

### Already covered, not written up
- `M11.C.38`'s monotone ordering over four or more levels already carries this paper's "graded parameter orders its
  readout" (and `M17.E.2` carries dose-response for a constant): GC1 adds only the estimability/void clause.
- The cross-person spread test against an identical-parameter arm is already proposed as WA1 (2026-10-04 batch); the
  "specified-to-realised calibration" here is the same instrument, and GC1 is the level-to-level half it lacks.
- "Absence of evidence is not a finding" — the paper's "preserved means not detectably different" (§A.2) is `M11.4a`'s
  equivalence bound and achieved-power rule, already in the spec.
- Minimum event counts before a rate is interpreted (§4.4, A.2) are `M11.4a` plus `M17.A.1`'s UNDETERMINED outcome.
- One fixed, stratified panel across configuration comparisons (A.6) is PW1 (2026-10-04 batch, turning-point coverage)
  plus `M17.C.1`/`M17.C.2`; nothing new.
- The mode/regime dependence of the failure (§5.3) is `M17.E.6`'s alternative activation regime, already in the spec.
- The paper's verdict-word vocabulary and "not estimable" for constant runs are the model for GC1/GC2, not a separate
  proposal.

---
