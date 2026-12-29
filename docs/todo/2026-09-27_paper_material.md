# Held for a later revision — paper material, 2026-09-27 (labelled "revision 11" until 2026-10-07)

> **Relabelled 2026-10-07 (spec revision 12, P12).** Revision 11 became the emergence revision and revision 12 the
> Phase C prerequisites. Nothing in this section is part of either. It waits for the owner to assign it to a revision.
>
> **For the Phase D plan (revision 12, P10):** criteria for Bowen's two falsifiers of the budget (`L09.2`, `L16.2`) and
> `L15.1`'s delayed symptom after a loss; decide `L03.4`'s two-rung avoidance ladder and `L03.5`'s illness in the mover.
>
> **Phase C plan prerequisites from revision 11:** rework Phase B's base appraisal (`appraise_base.py`, now `M4.C.1`–`M4.C.1b`),
> standing load (`standing_load.py`, now `M4.C.1c`) and triangle activity (`recompute.py`'s `tension_activation_threshold`
> and `test_m1c3_triangles_are_inoperative_when_calm`, now amended `M1.C.3`). Define the pattern readouts `M5.A.1a`
> requires before any criterion reads them. Decide the five rule groups revision 11 marked for review.

The owner decided on 2026-09-27 that nothing from the 2026-09-27 paper batches enters revision 10, which is
under external review. All of it waits for revision 11. None of it is a requirement yet.

**One exception, by owner instruction on 2026-10-06:** `M11.F.10` (the "virtual family" term may not be used
without `M11.F`'s framing) was entered in the spec text directly, marked ⟦proposed rev11 · owner decision
2026-10-06⟧. **Approved with revision 10 the same day**, so it is no longer a revision-11 item. Rationale: `model_explainer.md` §1.1.

- [x] T-081 ⟨later⟩ **Method proposals from the two 2026-09-27 batches.** 36 candidates. First batch: J1–J4, SV1–SV4, PD1–PD4,
  X5–X9, in `papers/SWEEP_READING_REPORTS_2026-09-27.md`. Second batch: BB1–BB5, MM1–MM4, AD1–AD3, TM1–TM6, X10,
  in `papers/SWEEP_READING_REPORTS_2026-09-27b.md`. Plain-language versions with examples are in
  `papers/SPEC_CANDIDATES_plain_language_2026-09-27.md` and `…-27b.md`. Candidates labelled X are for the
  exploratory narrator line only and do not enter the v2 spec.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: MM1 and SV2, the batch's two mechanism candidates, are carried by T-082 and T-083; the rest are method conventions for `M17`, still a revision-10 draft, with no current use, and the X items are for the narrator line. The text stays in `papers/`.
- [x] T-082 ⟨later⟩ **Owner answer: anxiety shapes beliefs (answers MM1).** Anxiety makes a person's beliefs about others more
  subjective. It also biases risk assessment upward, so the same event is read as more threatening. For revision 11:
  - belief writes (`M9.8`, and the per-person belief store) read the receiver's own anxiety, not only the events
    delivered;
  - the weight on the receiver's own state rises with anxiety;
  - the threat bias points one way, upward;
  - direction graded `[user]`, strength graded `[I]`;
  - check `M4.C.5` and FE05.10 for corpus support before raising the grade;
  - `M9.2` still binds: a threat-biased reading is not automatically false.
  ⟦batch: final engine batch⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Adopt as a mechanism: corpus support for the direction is K12.8, K04.7, FE05.10 and KS10.6; the strength is `[I]`. **Final engine batch:** `M9.8`'s belief write mixes in the receiver's own state with a weight that rises with the receiver's anxiety, and biases the reading upward only. Guard: MM1's identical-events probe with a label-only null arm; `M9.2` still binds.
  *Done 2026-11-19 in spec revision 65 (the final engine batch), Claude's recommendation, pending owner review: `M9.8`: the receiver's own anxiety biases its reading of a tie's tension upward only (`belief_anxiety_scale` 10, `[I]`); `M9.2` binds. Guard: `test_m98_t082_the_same_events_read_more_tense_by_an_anxious_receiver`, mutation-proved.*

  MM1's probe (identical events, only the receiver's anxiety differs, plus a label-only null arm) becomes the test.
- [x] T-083 ⟨later⟩ **Owner answer: how coaching enters a family (answers SV2).**
  - **Coach.** Present from t0 in every run.
  - **Knowledge.** A family learns that coaching exists only through an outside event, which reaches one or more
    named people at a declared tick.
  - **What makes an arm.** Arms differ by that knowledge event, meaning whether it happens, when, or who receives it.
    If both runs receive the same event on the same tick, it is shared history, not an arm, and not what the
    comparison tests.
  - **After the event.** Everything is the family's own dynamics: whether to try coaching, how many sessions, and
    whether to stop once relief comes or continue. The owner expects lower-differentiated people to stop once
    relieved more often, graded `[user]`; corpus support for relief lowering motivation is ledger L14.6 and L14.2.
  - **Spread.** Once one person knows, knowledge spreads through ordinary ties, mostly to those closest and safest.
    A partner is almost always told. Spread is therefore an output of the model, not part of the arm definition. The
    exception is an arm in which the person is instructed not to tell their partner: that instruction is declared
    as part of the knowledge event.
  - **Reporting.** The headline result compares runs where the family learned about coaching with runs where it
    did not. Never tried, tried and stopped, and continued are reported underneath as a breakdown, never as the
    comparison itself.
  - **Where it sits in the spec.** Next to `M1.E.7f` (family-relative entry threshold and rejection hazard) and
    `M1.E.8` (low optimum for contact frequency).
  ⟦batch: final engine batch⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Adopt the owner's answer as `M17`'s arm definition; the coach already exists (`M1.E.7`–`7f`). **Final engine batch (spec text only):** in `M17.D`, an arm is a declared knowledge event (who, when) through `M17.D.3`'s channels, spread is an output, and the headline compares knew against did not know, with never tried, stopped and continued as a breakdown.
  *Done 2026-11-19 in spec revision 65 (the final engine batch), Claude's recommendation, pending owner review: `M17.D.1` gains the null-coach control arm (e) (text; the arm is not built).*
- [x] T-084 ⟨later⟩ **Method proposals from the two 2026-10-04 batches.** Added 2026-10-04 by owner decision; held for revision 11
  on the same terms as the 2026-09-27 batches. 59 candidates, including narrator-line items.
  - **Batch a.** The five papers from the 2026-09-28 sweep: WA1–WA5, CD1–CD4, CB1–CB3, BV1–BV3, PW1–PW3, plus
    WA-X1, CD-X1 and PW-X1. In `papers/SWEEP_READING_REPORTS_2026-10-04.md`.
  - **Batch b.** 21 papers from the owner's 25-paper digest of 2026-09-15 to 09-30. The other four had already been
    read. Candidates: PF1–PF3, AQ1–AQ3, RP1–RP2, PP1–PP2, EN1, TP1, PM1–PM2, RA1–RA2, NG1–NG3, RZ1–RZ2, AN1,
    AG1–AG2, AR1, AT1–AT3, EV1–EV4, plus AQ-X1, RP-X1, TP-X1, PM-X1, NG-X1, IT-X1, AN-X1 and AT-X1. In
    `papers/SWEEP_READING_REPORTS_2026-10-04b.md`.
  - **Plain-language versions.** `papers/SPEC_CANDIDATES_plain_language_2026-10-04.md` and `…-04b.md`.
  - **X-labelled candidates.** As before, these are for the exploratory narrator line only.
  - **Interactions with earlier proposals.** TP1 should be folded into BB5. PM2 and EV4 extend the MM1 test. EV1 and
    WA5 build on the SV2 answer. AR1's wording must be reconciled with PD4's "never select".
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: method and reporting candidates for `M17` with no current use; the X items are for the narrator line. The text stays in `papers/`.
- [x] T-085 ⟨later⟩ **Open owner questions from the 2026-10-04 batches.** Each one blocks the candidate named. The full list is at
  the end of each plain-language file.
  - **Silent mechanisms** (theory decisions):
    - **RA1.** How a move's target is chosen, and whether anxiety shifts targeting toward the sender of the latest
      upset.
    - **PM1.** How long a per-person belief persists between writes. L09.4 may point the opposite way from the memory
      literature.
    - **BV1.** What a "situation", a "decision domain" and a "demand type" are. `M1.A.3`, `M1.A.3a`, `M1.A.14d` and
      the `M1.A.4c` estimator read them, and nothing represents them.
    - **BV3.** What `M4.D.1a`'s mixing weight reads.
    - **AN1.** Whether an event in flight is delivered after the sender dies or the tie is cut off.
    - **RZ1.** Whether belief items are coupled.
    - **RZ2.** Whether confirming writes are stronger than contradicting ones.
    - **WA2.** Whether more fused families react more alike to one event.
    - **EV4.** Whether anxiety weighs more on indirect evidence.
    - **Carry-over.** Whether a withheld move carries over to the next tick.
    - **EN.** Whether any stochastic term may persist across ticks.
  - **Arm and framing decisions:**
    - **NG1.** Whether an arm may separate spouses' levels against `M2.A.0c`.
    - **AT1, AT2.** Whether model "anxiety" is described as felt, and whether the consistency-engine framing becomes
      a requirement.
  - **Corpus item found while checking, not from a paper.** FE05.17 (protecting children from one's own problems
    transmits them) is marked testable in `fe05.md`, but no `M11` criterion covers it.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: each question blocks a candidate closed with T-084, T-087 or T-088. FE05.17 is cited by `M1.B.9`, `M1.B.10`, `M1.B.10a`, `M1.F.5` and `M4.D.5a`, so its mechanism is built; projection is emergent and is not given its own criterion here.
- [x] T-086 ⟨later⟩ **Owner questions from the 2026-09 maturity-and-emotion conversation.** Added 2026-10-05. These four ideas
  come from Claude's reasoning in `docs/archive/conversation_agents_maturity_emotion_2026-09.md` §4, not from a paper or
  the corpus. Each is `[I]` until corpus support is found. None is a requirement, and each needs an owner decision
  before it can become a proposal.
  - **Goals and shared resources.** Each person holds weighted goals (closeness, achievement, money, autonomy,
    relief), and a family-level ledger of time, money and attention that pursuing those goals uses up. Conflict comes
    from goals competing for the same resources. Check against `M1.A.10` (`life_energy` split between relationship
    and goal-directed activity) before adding anything; it may already be the place for this.
  - **Three cost terms on an act.** An act carries relief now, a cost to the actor later, and a cost to others
    (tie tension, others' goals blocked). Drinking is the example: relief now, cost later. Qualifications are the
    reverse: cost now, payoff later. Check against `M1.A.4g` (substance use as a chronic `functional_level`
    pattern), `M4.D.6a` (reversed at revision 11: the automatic channel now learns from felt relief) and `M7.D`.
  - **An outside world with delayed returns.** School, jobs and legal risk return outcomes after a delay, with some
    chance involved. Without this, "qualifications pay off" can never come out of a run. This would be a new
    exogenous source; check it against `M1.E` and the scripted-event source.
  - **A horizon that changes with age.** The reinforcement horizon is short in adolescence, lengthens through the
    twenties, and nodal events can shift it. At present `M4.D.6b` declares one fixed horizon. This bears on
    `M4.D.1a`'s design decision that a longer horizon cannot reach differentiation: the decision stands, and a
    horizon that changes with age would act on the automatic channel only (`M4.D.6d`). The Redish full read
    (2026-10-05) gives this no support: his discount factors are fixed and never change with age or experience, and
    he states discounting is not the cause of addiction in his model. Any support would have to come from elsewhere.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: all four ideas are `[I]` with no corpus support (Redish gives none for an age horizon), and no claim of the model depends on them. `M1.A.10` is the place for goals and resources if one is ever adopted.
- [x] T-087 ⟨later⟩ **Method proposals from the 2026-10-05 full reads.** Added 2026-10-05 by owner request; held for revision 11 on
  the same terms as the earlier batches. Three papers that had been catalogued at abstract level since 2026-09-17:
  Redish 2004 (TD1–TD3), Park et al. 2023, Generative Agents (GA1–GA4, GA-X1, GA-X2), Argyle et al. 2022, Out of One,
  Many (OM1–OM3, OM-X1). In `papers/SWEEP_READING_REPORTS_2026-10-05.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-10-05.md`.
  - **Interactions with earlier proposals.** GA1 adds to PM1. GA2 is close to RZ1 and could be folded into it. TD1
    may make `M4.G.3`'s separate habituation term unnecessary, and shows `M4.D.6a`'s "converges on CUTOFF by
    construction" assumes an additive update the spec never states. *That clause was removed at revision 11, when `M4.D.6a` was reversed; TD1's point about the update form still applies to `M4.D.6`.* OM1 sits next to `M10.C.2a`.
  - **Owner questions.** TD2: is an old pattern held down or erased when it goes quiet? GA1: does belief fading run on
    time since written or time since last used? GA2: does a derived belief outlast its evidence?
  - **Catalogue gap found by the Argyle reader.** The three later silicon-sampling papers (2609.10280, 2609.15849,
    2609.16395) had not been read in full. *Closed 2026-10-05: read in batch b, below.*
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: belief fading (GA1) and derived-belief lifetime (GA2) have no ledger support; OM1 is a method item; TD1's point on the update form is recorded under `M4.D.6`.
- [x] T-088 ⟨later⟩ **Method proposals from the 2026-10-05 batch b (silicon sampling).** Added 2026-10-05 by owner request; held for
  revision 11 on the same terms. Total Simulated Survey Error 2609.10280 (TS1–TS4, TS-X1), Before You Poll 2609.15849
  (BP1–BP5, BP-X1, BP-X2), Silicon Sampling Country Assumptions 2609.16395 (SC1–SC5, SC-X1, SC-X2). In
  `papers/SWEEP_READING_REPORTS_2026-10-05b.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-10-05b.md`.
  - **Interactions with earlier proposals.** SC4 amends OM2. SC5 could be folded into SC1. BP4 could be folded into
    CB1 or OM1. TS4 extends PW3 and PD4 from filtering and selection to weighting. BP2's inert arm builds on the SV2
    answer. TS2's readout alternatives must exclude the `M11.F.6` traps.
  - **Owner answer: BP2's inert arm (answered 2026-10-05).** Coach quality, one of `M1.E.7d`'s three landing
    conditions, is a declared setting that can be set to null. The inert arm is therefore an ordinary arm, set through
    a declared channel (`M17.D.3`). It is not a model change under `M11.4f`. For revision 11:
    - coach quality is a declared per-agent attribute, and its null value is `[I]`;
    - the inert arm matches the coach arm on timing, contact schedule, tie formation and event intensity, and differs
      only in coach quality;
    - it is added as a fifth control arm, (e), in `M17.D.1`.
  - **Owner answer: BP1's dependency list (answered 2026-10-05).** The list of `M11.C` criteria an intervention result
    depends on is **derived** from `M11.1d`'s minimal rule sets, not declared by hand. For revision 11:
    - a criterion is on the list when its minimal rule set shares a rule with the mechanism chain the result runs
      through;
    - the list is computed before the run and logged with the result in `M17.G.1`;
    - BP1 therefore depends on `M11.1d`'s rule sets being complete for every criterion.
  - **At approval of revision 10 or in revision 11.** The spec's line recording 2609.15849 and 2609.16395 as "read at
    abstract level only" is out of date. Left unchanged while revision 10 is under review.
  ⟦batch: final engine batch⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Adopt the owner's BP2 answer; close TS, SC and BP1 (BP1 needs `M11.1d`'s rule sets complete for every criterion, which they are not). **Final engine batch (spec text only):** add `M17.D.1`'s fifth control arm (e), coach quality set to null through `M17.D.3`, matching the coach arm in everything else.
  *Done 2026-11-19 in spec revision 65 (the final engine batch), Claude's recommendation, pending owner review: New `M17.D.1a` defines the knowledge-event arm, its shared-history rule, spread as an output and the headline comparison (text; not built).*
- [x] T-089 ⟨later⟩ **Method proposals from the 2026-10-12 batch.** Added 2026-10-17 by owner request; held for revision 11 on the
  same terms as the earlier batches. Six papers read in full from the 2026-10-12 method-literature digest: Fu 2026,
  *"Hot-Blooded" vs "Cold-Blooded"* (2610.11951; HB1, HB2), Peng et al. 2026, *MASC* (2610.08250; MC1, MC2), Deng et
  al. 2026, *SPIN — Cognitive-Affective Personality Inference* (2610.08328; SP1, SP2, SP3), Wang et al. 2026,
  *Socio-Foundation* (2610.08967; SF1, SF2), Wang et al. 2026, *Prompts versus Rules* (2610.11015; PR1, PR2, PR3,
  PR4), and Fraile Navarro 2026, *Latent Identity Reversion* (2610.01490; IR1, IR2, IR3, narrator/LLM line only). The
  four deep-review candidates flagged in `DIGEST.md` were Hot-Blooded, MASC, SPIN and Socio-Foundation (PAIR 2610.07523
  was adjacent and not read in full); *Prompts versus Rules* and *Latent Identity Reversion* were surfaced by screening
  the wider digest. In `papers/SWEEP_READING_REPORTS_2026-10-12.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-10-12.md`.
  - **Scope note.** Unlike the earlier batches, none of the sixteen candidates is a theory change — all are
    inference-validity, reporting, or mutant-convention items for Phase E (`M17`). HB1/HB2 (per-readout reliability and
    the over-discreteness flag), MC1/MC2 (scripted-trajectory control arm; readouts must not reuse decision-path
    internals), SP1/SP2/SP3 (complexity-matched mutants; state-bypass collapse signature; tiny-N paired checks state
    the minimum p-value), SF1/SF2 (report dispersion as SD with extrema, never SE/CI; normalization bounds fixed and
    declared), PR1/PR2/PR3/PR4 (per-opportunity move rates; monotonicity on adjacent pairs with tie fraction; bound
    non-linearity to the input distribution; dispersion readout for artificial uniformity).
  - **Narrator-line items (do not enter the v2 spec).** IR1 (per-turn persona re-anchoring), IR2
    (represented-vs-enacted identity probe), IR3 (log the scaffold state) — same treatment as the X-series.
  - **Owner questions.** None about theory. The only owner decisions are adoption ones: whether to fold these into
    Phase E (`M17`) reporting/mutant conventions, and whether IR1–IR3 join the existing X-series protocol items.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: inference, reporting and mutant-convention items for `M17`, none a theory change, with no current use.
- [x] T-136 ⟨later⟩ **Method proposals from the 2026-10-26 batch.** Added 2026-10-26 by owner request; held for a later
  revision on the same terms as the earlier batches. Six papers read in full from the 2026-10-26 method-literature
  digest: Wu et al. 2026, *AgentMonopoly* (2610.29330; AM1–AM4), Bai et al. 2026, *Consistent but Biased: Chair
  Personas* (2610.31325; CP1–CP3), Kang et al. 2026, *What Makes a Social Agent's Interactions Effective* / HICO-Bench
  (2610.20195; HC1–HC4), Siahkamari et al. 2026, *To Manipulate or Not* (2610.28875; MN1–MN4), Kwok et al. 2026,
  *Beyond Small Talk* / TraDE (2610.29413; DS1–DS4), and Yonezawa 2026, *Affective Viscosity* (2610.29674; AV1, AV2).
  The five deep-review candidates flagged in `DIGEST.md` were AgentMonopoly, Chair Personas, HICO-Bench, To Manipulate
  or Not, and TraDE; *Affective Viscosity* was surfaced by screening the wider digest because its accumulating-negative-
  affect model bears on the chronic-anxiety mechanism. In `papers/SWEEP_READING_REPORTS_2026-10-26.md`; plain-language
  version in `papers/SPEC_CANDIDATES_plain_language_2026-10-26.md`.
  - **Scope note.** 17 of the 21 candidates are inference-validity items — tests (AM1–AM3, HC1–HC3, DS1, MN3, CP2) and
    reporting rules (AM4, CP1, MN1, MN2, MN4, DS2–DS4), mostly Phase E (`M17`) / `M11` / `M16` readouts. Three are
    *mechanism* changes needing an owner theory decision: CP3 (anxiety-driven avoidance resolves to deferral or
    buck-passing, not inaction; buck-passing gated on accountability), AV1 (symptom/discharge gated by time-integrated
    load, not instantaneous anxiety), AV2 (appraisal sensitizes to repeated same-source events). HC4 (inter-judge
    agreement for the LLM line) is narrator-line only.
  - **Narrator-line items (do not enter the v2 spec).** HC4 — same treatment as the X-series.
  - **Owner questions.** CP3 (does Bowen rule out paralysis, or is avoidance always distance/triangle?), AV1 (is symptom
    onset gated by accumulated load rather than acute spikes?), AV2 (does a repeated same-source provocation escalate
    until discharge?). The other 18 are adoption decisions only: fold into Phase E (`M17`) reporting/mutant conventions,
    and whether HC4 joins the X-series protocol items.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: the three mechanism candidates (CP3 buck-passing, AV1 a load-gated symptom, AV2 sensitisation) have no ledger support; the rest are method items.
- [x] T-249 ⟨later⟩ **Method proposals from the 2026-11-02 batch.** Added 2026-11-02 by owner request; held for a later
  revision on the same terms as the earlier batches. Three papers read in full from the 2026-11-02 method-literature
  digest: Pan et al. 2026, *Your Agent Acts Differently When You're Around* / PRESENT (2610.36435; UP1, UP2, UP4, UP5),
  Lin et al. 2026, *Exploring AI Peer in Collaborative Mathematics Learning* (2610.38990; AP1, AP2, AP3), and Marks &
  Vollberg 2026, *The psychophysics of affect in large language models* (2610.40985; PA1, PA2, PA3, PA4). PRESENT was the
  one deep-review candidate flagged in `DIGEST.md`; the other two were surfaced by screening because they map onto the
  persona → behaviour gap and appraisal → state (affect) concerns respectively. In
  `papers/SWEEP_READING_REPORTS_2026-11-02.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-11-02.md`.
  - **Scope note.** Three of the eleven candidates are *mechanism* / theory changes needing an owner theory decision: AP1
    (a Person's role lives in appraisal/beliefs, not as a `Person` attribute), AP3 (appraisal is timing-dependent —
    premature support appraisable as controlling, withheld support as abandonment), PA1 (appraisal's intensity → felt
    anxiety mapping is reference-relative, not a fixed linear gain). The other eight are inference-validity, reporting,
    or mutant-convention items for Phase E (`M17`) / `M11` / `M16`: UP1 (presence-without-content control arm), UP2
    (behavioral counts per opportunity, exposure-controlled), UP4 (validate any readout instrument against an independent
    annotation before tests cite it), UP5 (random-effects pooling preserving between-source disagreement), AP2
    (differentiation readouts must not collapse "smooth/useful" into "mature"), PA2 (parenthesise unidentifiable
    parameters under near-deterministic behavior), PA3 (mechanism must beat a per-unit flexible baseline, not only a
    pooled one), PA4 ("does X drive behavior" only interpretable where X is present in the decision context).
  - **Narrator-line items (do not enter the v2 spec).** None this week — no X/IR-labelled candidates.
  - **Owner questions.** AP1 (does Bowen's relational account require roles to be held in appraisal rather than as
    `Person` attributes?), AP3 (is appraisal genuinely timing-dependent — premature vs withheld support?), PA1 (is the
    intensity → felt-anxiety mapping reference-relative with diminishing sensitivity, or a fixed linear gain?). The
    other eight are adoption decisions only: fold into Phase E (`M17`) reporting/mutant conventions.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: AP1, AP3 and PA1 have no ledger support, and `M4.C.1a`/`M4.C.2` already map intensity nonlinearly; the rest are method items.
- [x] T-250 ⟨later⟩ **Method proposals from the 2026-11-09 batch.** Added 2026-11-09 by owner request; held for a later
  revision on the same terms as the earlier batches. Four papers read in full from the 2026-11-09 method-literature
  digest: Djurdjevac Conrad et al. 2026, *Measuring Model-Specific Alignment Drift* (2611.03980; MD1–MD4), Greiche et al.
  2026, *A Framework for Context Enrichment and Selective Robustness* (2611.06914; SR1, SR2), Downes et al. 2026, *Same
  Method, Different Task / Bitter Lesson* (2611.05717; BL1, BL2), and Boone et al. 2026, *Does Personality Persuade?*
  (2611.06572; DP1–DP3). The two deep-review candidates flagged in `DIGEST.md` were Alignment Drift and Selective
  Robustness; *Bitter Lesson* and *Does Personality Persuade?* were surfaced by screening because they map onto the
  inference-validity stance and the persona → behaviour gap respectively. In
  `papers/SWEEP_READING_REPORTS_2026-11-09.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-11-09.md`.
  - **Scope note.** None of the eleven candidates is a theory change — all are inference-validity, reporting, or
    mutant-convention items for Phase E (`M17`) / `M11` / `M16` / `M1.A`: MD1 (opposite-coded indicators + internal-
    consistency and straight-lining reporting for composite readouts), MD2 (no-interaction control preserves
    self-expression and is subtracted per arm, refining C34), MD3 (sign retention + per-person displacement reported as
    distributions, not means), MD4 (robustness claimed as ordering preservation, not parameter preservation), SR2
    (readout imputation must be disclosed with a direction-preservation sensitivity check), BL1 (survivorship imputation
    bounds on readouts computed over living persons), BL2 (non-binding-consequence mutant for bundled state-plus-
    consequence mechanisms, complementing C17).
  - **Narrator-line items (do not enter the v2 spec).** SR1 (declared function per context block in the LLM line), DP1
    (an unconditioned/"neutral" LLM baseline is itself a persona and must be measured), DP2 (cross-trait spillover in Big
    Five prompting must be measured and reported), DP3 (LLM-assisted annotation requires forced evidence, human oversight,
    and condition-blindness) — same treatment as the X-series.
  - **Owner questions.** None about theory. The only owner decisions are adoption ones: whether to fold MD1–MD4, SR2,
    BL1 and BL2 into Phase E (`M17`) reporting/mutant conventions, and whether SR1 and DP1–DP3 join the existing X-series
    protocol items. MD3 carries one minor dependency: "sign retention" needs a declared position axis (which position is
    being held) before it can be written as a readout.
  ⟦batch: paper-method proposals (owner adoption decisions)⟧ *(triage 2026-11-17, Claude's recommendation, pending owner review)*
  *Decision 2026-11-17 (Claude's recommendation 2026-11-17, pending owner review):* Closed: none of the eleven is a theory change; method and narrator-line items only.
- [x] T-270 ⟨later⟩ **Method proposals from the 2026-11-23 batch.** Added 2026-11-23; held for a later revision on the
  same terms as the earlier batches. Six papers read in full from the 2026-11-23 method-literature digest: Chai et al.
  2026, *Alliance Rupture and Repair in Simulating Cognitive Behavioral Therapy Dialogues* (2611.27544; AL1–AL5), Zhou
  et al. 2026, *On Evaluating User Simulators for Interactive Agents* (2611.24892; US1–US5), Keskin et al. 2026,
  *Personalized Affective Perception via Continual Learning in Human-Agent Negotiation* (2611.14247; AP1–AP5), Qin et
  al. 2026, *PsyWorld: Profile-Conditioned World Modeling for Human Behavior Prediction* (2611.24999; PS1, PS2), Amar
  2026, *MANGO Arena: Same Seeds, Different Chains* (2611.23613; MG1–MG4), and Zhu et al. 2026, *Probe What-If Worlds
  Before You Ship* (2611.14700; PW1–PW4). All six were the digest's deep-review candidates. In
  `papers/SWEEP_READING_REPORTS_2026-11-23.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-11-23.md`.
  - **Scope note.** Twenty-five candidates, of which six are model changes (AL1–AL3, AP1, AP2, MG2) and nineteen are
    test, reporting or mutant conventions. None is a theory change in the sense of a new mechanism the corpus demands.
    AL1–AL3 are the batch's only structural gap: EPModel has no repair a person can choose and fail. `RECONCILIATION`
    (`M4.A.2`) frees the tie's whole stock when it fires and `M5.D.2a` requires only the mover's own I-POSITION sequence
    to be failable, so "smoothed over" and "worked out" cannot currently be told apart — AL1 (staged, failable repair),
    AL2 (repair aimed at the strained attribute of the tie, not the tie), AL3 (graded per-subject register with
    bypass/addressed durability). AP1–AP2 are appraisal-side: a per-tie cue scale and a bounded change-amplification
    (the spec has `M9.9`'s per-tie cue location and one level-derived slope in `M4.C.14`, but no per-tie spread). MG2 is
    a record change: the pre-mask selection score, which `M4.D.1e`/`M16.A.3b` (legality) and `M1.B.3c` (refused
    delivery) do not cover. The remaining nineteen are conventions for `M17`, `M11`, `M16` and `M1.A`: US1 (fault
    injection over declared inputs with declared detection coverage), US2 (control retention at fixed mutant survival,
    no composites), US3 (per-seed classification of which member the mechanism landed on), US4 (exposure-adjusted
    readouts; a shorter run must not score better), US5 (a plausibility judgement never enters a verdict), AP3 (any
    adaptive mechanism tested in three rungs), AP4 (a read-and-updated quantity is read from the previous tick's end),
    AP5 (counterpart and joint readouts plus a path check for a named channel), PS1 (a directional readout reports how
    many persons carried it), PS2 (act selected vs act delivered), MG1 (person-tick census, forced outcomes never
    counted as choices), MG3 (confirmatory replication on a fresh pre-declared seed block), MG4 (append-only ensemble
    records, no superseded verdict quoted bare), PW1 (a composite criterion's composition dimension may not read
    "unaudited"), PW2 (one guardrail readout per criterion with a bound declared in advance), PW3 (split cumulative
    readouts into reach and per-event effect), PW4 (the resampling unit is the seed's family, never the person-week),
    AL4 (successes as a rate over opportunities, a chance that arose and drew nothing is a failure), AL5 (every
    interval names what it resamples, nested version printed beside the naive one).
  - **Narrator-line items (do not enter the v2 spec).** None this week — no X/IR-labelled candidates from any of the six
    papers.
  - **Owner questions.** MG3's cost (confirm every passing criterion on a fresh block, only criteria that a report cites
    as a finding, or only gating criteria? the reader recommends the middle), MG2's vocabulary (is "the move the person
    was heading for and could not make" a family readout or a trace observation only? the model has no intentions), MG1's
    fifth census class (does a deferred I-POSITION step, `M5.D.9`, get its own class or a flag?), and the AL question:
    does the theory permit a repair attempt that fails, and is the bypassed/addressed distinction one EPModel is entitled
    to represent? Dependencies: PS2 is only meaningful with the social cues switched on; AP4 needs a declared
    read-order before it can be written as a requirement; AL5's nested interval needs the `D0` family draws to be
    recorded per ensemble.
  *Done 2026-11-23:* reviewed for inclusion against revision 67; decomposed into T-271–T-293 in
  `docs/todo/2026-11-23_paper_candidates.md` — twenty-three items from twenty-five candidates (AL5 and PW4 merged into
  T-275, US4 and PW3 into T-279), no candidate rejected on merit, three carrying an owner decision. Nothing built;
  nothing enters the spec until the owner assigns it to a revision.
- [x] T-303 ⟨later⟩ **Method proposals from the 2026-11-30 batch.** Added 2026-11-30; held for a later revision on the
  same terms as the earlier batches. Four papers read in full from the 2026-11-30 method-literature digest: Alisch et
  al. 2026, *Reproducible Social Structure Emerges From Free-Form Interaction Among LLM Agents* (2611.31543; SS,
  0 candidates), Yan et al. 2026, *Who Attributes a Mind to Whom? Mutual Theory of Mind in Simulated User-Assistant
  Conversation* (2611.33327; MT, 0 candidates), Zheng et al. 2026, *Social Interaction Breaks Replicate Independence in
  Controlled-Clone LLM Agents* (2611.29581; CI1–CI3), and Dai & Liu 2026, *Decision and Support Mechanisms under
  Platform Information Overload: A Generative-Agent Experiment on College Application* (2611.34709; CA1–CA5). All four
  were the digest's deep-review candidates; SS and MT yielded no new candidates because their transferable lessons are
  already in the v2 spec. In `papers/SWEEP_READING_REPORTS_2026-11-30.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-11-30.md`.
  - **Scope note.** Eight candidates, all reporting/mechanism additions to the method layer (not a theory change in the
    Bowen-corpus sense): CI1 (seed, not agent, is the unit of replication for ensemble stats), CI2 (intra-run
    clustering/ICC diagnostic in the run log), CI3 (matched-processing-load control to separate "contact helps" from
    "attention helps" in coach-effect tests), CA1 (relevance-weighted attention-budget cap on Event incorporation),
    CA2 (exposure-driven anxiety floor independent of relevance), CA3 (targeted-advice vs. broadcast Event subtypes
    with different default relevance priors), CA4 (informational vs. emotional support acting on different state
    variables, including a delayed re-attention effect), CA5 (affirmation-of-flagged-risk logging rule). CI4 and CI5
    were read but are already covered (M11.D.16, M3.D.4–D.5; M17.A.1/M17.D.4) and not written up as candidates.
  - **Narrator-line items (do not enter the v2 spec).** None this week.
  - **Owner questions.** None about Bowen theory — all eight are method/inference-validity or Event-taxonomy
    mechanisms. CA3/CA4 need a decision on how deep the Event-taxonomy change goes (a new tag vs. a new mechanism with
    retrieval machinery); CI3 needs a decision on what "matched processing volume without the tie" means in a
    non-LLM rule engine before it can be written as a testable requirement.
  *Done 2026-11-30:* reviewed for inclusion against revision 72; decomposed into T-304–T-311 in
  `docs/todo/2026-11-30_paper_candidates.md` — eight items from eight candidates, none merged (each is a distinct
  mechanism or reporting rule), none rejected on merit, two (CI3, CA4) carrying a scoping dependency before full
  adoption. Nothing built; nothing enters the spec until the owner assigns it to a revision.

- [ ] T-357 ⟨later⟩ **Method proposals from the 2026-12-28 batch.** Added 2026-12-28; held for a later revision
  on the same terms as the earlier batches. Three papers read in full from the 2026-12-28 method-literature
  digest: Liang et al. 2026, *Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for
  Multi-Turn Emotional Support* (2612.36246; RT, RT1–RT3), Dhruv & Das 2026, *PPlug with Behavioral Vectors:
  Time-Aware Individual Simulation Beyond Static Personas* (2612.32516; PB, PB1–PB2 — virtual-family line
  only), and Li et al. 2026, *EmoSafe: Specification-Driven Automated Testing of Socio-Emotional Safety in
  Embodied Agents* (2612.33970; ES, ES1–ES3). RT was the digest's deep-review candidate; PB and ES were
  surfaced adjacent reads. In `papers/SWEEP_READING_REPORTS_2026-12-28.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-12-28.md`. The digest's two emails had been archived out of the
  INBOX before this run and were processed on the owner's mention.
  - **Scope note.** Eight candidates. Six for the v2 engine / Phase E: RT1 (recovery and repair credited
    against absolute anchors and a confirmation window; `M11`/`M17.B`, `M1.D.2c`), RT2 (shock burden on a tie
    as a baseline-anchored window integral; `M17.B`/`M17.F.1`), RT3 (report both tie coordinates together, flag
    sign divergence, no composite index; `M17.B`/`M11`), ES1 (applicability confirmed on what the policy read,
    "unconfirmed" as a third state; `M11.1h` + a new `M16.A` record), ES2 (a failing criterion names its
    earliest divergent tick and path class; `M11` verdict record), ES3 (a trigger-withheld mirror arm;
    `M17.D.1(f)`). Two for the virtual-family line only: PB1 (`VF.11` state brief carries decaying counts over
    two windows plus weeks since last event, banded), PB2 (a no-memory control arm beside `VF.37`'s
    state-blind arm).
  - **Narrator-line items (do not enter the v2 spec).** None this week.
  - **Owner questions.** None about Bowen theory. One scoping decision: ES3 adds one declared mirror fixture
    per `M11.C` criterion (medium cost, arm count grows); RT1 introduces two `[I]` anchors whose names must
    not collide with `M17.D.4`'s "floor" and a confirmation window that makes "repaired" later than
    `M1.D.2c`'s third-by-third return; PB1 would conflict with `M1.B.2` if read into the engine and is held to
    the VF brief.
  *Done 2026-12-28:* reviewed for inclusion against the current spec revision; decomposed into T-358–T-365 in
  `docs/todo/2026-12-28_paper_candidates.md` — eight items from eight candidates, none merged, none rejected on
  merit. Nothing built; nothing enters the spec until the owner assigns it to a revision.

- [ ] T-350 ⟨later⟩ **Method proposals from the 2026-12-21 batch.** Added 2026-12-21; held for a later revision
  on the same terms as the earlier batches. Three papers read in full from the 2026-12-21 method-literature
  digest: He et al. 2026, *Explicit Interaction Does Not Automatically Provide Predictive Value in LLM-Agent
  Social Simulation* (2612.12613; EI, EI1–EI2), León & Wachter 2026, *Parametric Humans: A Psychologically
  Grounded Model of Human Personalities for Large Language Models* (2612.19303; PH, PH1–PH3 — PH2 and PH3
  apply to the exploratory virtual-family line only), and Sun et al. 2026, *Adaptive Digital Twins of Social
  Media Users: A Reflective LLM Framework for Long-Horizon Behavior Modeling* (2612.16747; DT, DT1). One was
  the digest's deep-review candidate (EI); the other two were surfaced adjacent reads. In
  `papers/SWEEP_READING_REPORTS_2026-12-21.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-12-21.md`.
  - **Scope note.** Six candidates. EI1 (non-contingent donor-stream control arm, `M17.D.1(f)`), EI2
    (activity-volume reporting beside any mechanism-contrast readout, extends `M11.1e`), PH1 (report
    `functional_level` range and estimated `basic_level` movement separately; two-level failure flag)
    and DT1 (belief writes on `M9.8`/`M9.9` gated on a departure from the held value via `belief_dead_band`)
    are for the v2 engine; PH2 (band occupancy of the `state_wording.md` brief, quantile bands) and PH3
    (state-weighted `VF.14` memory retrieval) are for the exploratory virtual-family line only. Four are
    inference-validity / reporting or test additions; DT1 is a mechanism addition.
  - **Narrator-line items (do not enter the v2 spec).** None this week.
  - **Owner questions.** One: DT1 changes `M9.8`/`M9.9` from an every-delivery smoothing rule to a
    surprise-gated write with an invented dead-band constant (a parameter-count tension against `M10.A.2`),
    and the paper never ablated its gate; if declined as a mechanism its reporting half (write count and step
    size beside the discrepancy readout) needs no new constant. PH2's quantile-threshold option would
    re-baseline the wording bench and any wording probe already recorded.
  *Done 2026-12-21:* reviewed for inclusion against the current spec revision; decomposed into T-351–T-356 in
  `docs/todo/2026-12-21_paper_candidates.md` — six items from six candidates, none merged, none rejected on
  merit, one (T-356, DT1) carrying an owner decision if adopted as a mechanism. Nothing built; nothing enters
  the spec until the owner assigns it to a revision.

- [x] T-334 ⟨later⟩ **Method proposals from the 2026-12-07 batch.** Added 2026-12-07; held for a later revision
  on the same terms as the earlier batches. Four papers read in full from the 2026-12-07 method-literature
  digest: (unidentified authors) 2026, *Multi-Level Analysis of Communication in Multi-Agent LLM Games*
  (2611.40554; CO, CO1–CO4), (unidentified authors) 2026, *Redundancy Is Not Independence: Measuring and
  Delaying Opinion Homogenization in Multi-Agent LLM Systems* (2611.37216; RH, RH2–RH5 — RH1 already
  covered), (unidentified authors) 2026, *PsyCogSim: Creating and Evaluating Psychiatry Interview Transcript
  Generation using Cognitive Model based Synthetic Patient Simulation* (2612.04775; PC, PC1–PC2 — PC3/PC4
  already covered), and (unidentified authors) 2026, *Steering Multistakeholder Negotiations Towards a
  Balanced Solution with LLM Agents: A Food Safety Case Study* (2611.38305; SN, SN1–SN2). All four were the
  digest's deep-review candidates. In `papers/SWEEP_READING_REPORTS_2026-12-07.md`; plain-language version in
  `papers/SPEC_CANDIDATES_plain_language_2026-12-07.md`.
  - **Scope note.** Twelve candidates, all reporting/mechanism additions to the method layer (not a theory
    change in the Bowen-corpus sense): CO1 (log intended vs. delivered move as two fields), CO2 (per-tie
    signal-fidelity readout), CO3 (diffuse/non-excludable-tie punishment-dynamics acceptance-test template),
    CO4 (narrator trace must never substitute for engine state as an intent readout), RH2 (report the
    collapse-onset tick and inter-arm delay, not only the endpoint), RH3 (classify final states into named
    categories, not variance alone), RH4 (flag conclusions whose sign is inconsistent across seeds), RH5
    (screen mitigation effects for regression-to-the-mean against the baseline's own prior movement), PC1
    (bundled-manipulation disclosure rule for multi-mechanism counterfactual arms), PC2 (verbosity/length
    confound check for derived readouts), SN1 (game-theoretic reference-point distance readout for
    triangle/subgroup decisions, reported not gated), SN2 (run-log divergence attribution must name the
    specific structural mechanism). None rejected on merit; none carry an explicit scoping dependency.
  - **Narrator-line items (do not enter the v2 spec).** None this week.
  - **Owner questions.** None about Bowen theory — all twelve are method/inference-validity or reporting-rule
    mechanisms for M11/M16/M17. No blocking decisions identified.
  *Done 2026-12-07:* reviewed for inclusion against the current spec revision; decomposed into T-322–T-333 in
  `docs/todo/2026-12-07_paper_candidates.md` — twelve items from twelve candidates, none merged, none
  rejected on merit, none carrying a scoping dependency. Nothing built; nothing enters the spec until the
  owner assigns it to a revision.

- [ ] T-312 ⟨later⟩ **Method proposals from the 2026-11-16 batch.** Added 2026-11-16 by owner request; held for the next
  revision. Written 2026-11-16 as T-247 but never committed; restored 2026-11-30 from a local stash under a new ID
  (T-247 was reused for another item). Five papers read in full from the 2026-11-16 digest (11 catalogued): Gu et al. 2026, *Same Contacts, Different
  Rooms* (2611.10641; MF1–MF5), Colmenero-Fernández & Ortega Alvarado 2026, *Deterministic Narrative Gravity* (2611.11212;
  NG1–NG3, plus narrator-only NG4, NG5), Molino et al. 2026, *GARP* (2611.11064; GP1–GP4, plus narrator-only GP5), Liu et
  al. 2026, *SPACE — More Than Just Style* (2611.12392; SP1–SP5) and Weatherhead et al. 2026, *Imperfectly Imperfect*
  (2611.10508; GC1–GC4). Reports in `papers/SWEEP_READING_REPORTS_2026-11-16.md`; plain language in
  `papers/SPEC_CANDIDATES_plain_language_2026-11-16.md`.
  - **Scope note.** Four candidates are *mechanism* proposals that need an owner theory decision before adoption: MF1 (an
    assembly is a state object, not derivable from tie contact counts), MF2 (co-present influence is sublinear in count and
    directed at the room's prevailing position), NG2 (`novelty` as a third appraisal channel behind a gate) and MF4/MF5's
    reference-position rule. The rest are inference-validity, reporting, estimator and reproducibility items (MF3, NG1,
    NG3, GP1–GP4, SP1–SP5, GC1–GC4). MF4 also conflicts with `M0.4`'s two-arm rule / `M11.4`'s exception list and needs a
    reconciliation, not just an addition.
  - **Narrator-line items (do not enter the v2 spec).** NG4, NG5, GP5.
  - **Owner questions.** (1) Accept MF1/MF2 as engine state — i.e. does a gathering become a first-class object? (2) Does
    NG2's novelty channel belong in v2 or only in the exploratory LLM line? (3) How to reconcile MF4's three-arm ordering
    with the existing two-arm rule.
