# Method-literature digest — agent-based simulation of human behaviour

Weekly sweep notes from the `agent-simulation-research` cron job. Newest first.
Completely separate from the Bowen corpus in `docs/theory/`.

---

## 2026-12-28 — 9 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-12-28, the
`agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional
agents, and the bridging section; arXiv submitted 2026-12-15 … 2026-12-24, continuing from the 2026-12-21
digest's window ending 2026-12-18). Nine papers across two PDF-chunk emails (1/2, 2/2); no download gaps —
all nine present under `~/Downloads/agent-papers/`. Versions: 2612.36246 and 2612.27167 are v2; the rest are
v1 (verified against the arXiv API `id_list` and the PDF stamps). Three deep-reviewed (one candidate, two
surfaced adjacent). Both emails of this date had been archived out of the INBOX before the run, so it was
processed on the owner's mention only.

1. **SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model** — 2612.41259 — (see paper) —
   FIDELITY. Unified social world model (TRACE-TREE: 10,000 information cascades over a 22.1 million-account
   network) that aggregates individual actions into group and population counts with top-down collective
   forecasts guiding selective per-agent reasoning; SocietyFold-4B cuts next-generation share-count MAE by
   29.4% vs the best zero-shot result among nine LLMs and adaptive inference cuts final-cascade-size MAE 61%
   with 93.4% fewer tokens.
2. **Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in
   Multi-Agent LLMs** — 2612.37618 — (see paper) — DYNAMICS. VoteSim simulates electoral systems over
   sociopolitical topics with personalized voter agents who deliberate and rank policies; finds proportional
   representation best satisfies pluralistic group preferences, so aggregation rule shapes the simulated
   society.
3. **PPlug with Behavioral Vectors: Time-Aware Individual Simulation Beyond Static Personas** — 2612.32516 —
   (see paper) — TRAIT. Proves four information-theoretic limits showing static persona descriptors cannot
   separate behaviourally distinct segments with matching profiles, and adds a time-aware behavioural vector
   to a frozen LM with bounded recursive posteriors; beats frozen, persona and in-context simulators in 10 of
   12 comparisons across three logs (top-tenth coupon redemption 49.9% vs 31.1% for persona prompting).
4. **Multi-Agent Negotiation: Disentangling Role-Based Social Biases from Incentives in LLMs** — 2612.35473 —
   (see paper) — TRAIT. Holds game structure and incentives fixed while varying role framing; stronger-
   reasoning models change interactive strategy in response to role names without losing negotiation
   performance, smaller models are more sensitive to role construction, and private scratchpads show negative
   sentiment toward other agents that outcome metrics conceal.
5. **How Communication Resource Disparities Hinder Cooperation and Coordination among Autonomous LLM
   Agents** — 2612.24761 — (see paper) — DYNAMICS. Latency-asymmetry iterated-game framework across several
   games (Prisoner's Dilemma among them): low-latency agents increasingly exploit high-latency partners, so
   unequal communication access alone produces exploitation without intent.
6. **From Semblions to Language in the Motivated Emotional Mind Model** — 2612.37634 — (see paper) — ARCH.
   Extends the Motivated Emotional Mind model with "semblions", hierarchical associative memory structures
   linking sign forms to sensory content, context, needs and actions; in three simulated learning phases (two
   independent sets of 30 histories) comprehension reaches ~80% and request selection 96%, and resetting state
   or weakening feedback while strengthening the corrective cue raises correction accuracy from ~13% to 77%.
7. **EmoSafe: Specification-Driven Automated Testing of Socio-Emotional Safety in Embodied Agents** — 2612.33970
   — (see paper) — METHOD. Turns literature-grounded human-confirmed safety requirements (autonomy, consent,
   comfort, boundaries) into formal specifications with applicability, temporal-constraint and
   evidence-sufficiency conditions; closed-loop interaction tests with phase-triggered stimuli, temporal
   safety oracles and counterexamples — agents show no violations in normal execution but violate active
   requirements under boundary changes and history-dependent conflicts.
8. **Feeling Better Is Not Relating Better: Dynamic Working-Alliance Evaluation for Multi-Turn Emotional
   Support** — 2612.36246 — (see paper) — TIES. RelTrajEval scores the working alliance (emotional bond,
   task collaboration) as a trajectory over multi-turn dialogues — five metric sets (baseline, velocity,
   centroid, recovery deficit, survival recovery) plus a jump-ODE latent model and an early-trajectory
   forecaster — over 11 models, 112 scenarios and 1,232 dialogues; valence metrics miss failures the alliance
   trajectories reveal and drift across clients.
9. **Object-side Representation Engineering: Social Representations and their Function in Large Language
   Models** — 2612.27167 — (see paper) — TRAIT. Extracts linear directions encoding a model's social
   impressions of a given entity (170 traits, three open models up to 70B): representations track human
   impressions, organize around valence and dominance, are entity-bound, and steering them changes whom a
   model turns to, code-review leniency, and tacit collusion in games.

Facets with nothing new this week: ADAPT, MECH — no paper this week was primarily about continual learning of agent policy or a mechanistic RL/TDRL model (MEM is an agent architecture).

### Deep-review candidates

- **candidate, deep-reviewed:** Feeling Better Is Not Relating Better: RelTrajEval (2612.36246, prefix RT) —
  dyadic relationship trajectory (bond + collaboration, rupture and repair) at human–supporter-dyad scale,
  bearing on tie dynamics and on inference validity (valence readout vs relationship readout). → RT1–RT3.
- *Adjacent, surfaced and read:* **PPlug with Behavioral Vectors** (2612.32516) — single-user consumer
  prediction, but its static-descriptor fidelity ceiling and time-varying behavioural state bear on the
  persona→behaviour gap and the virtual-family line's static persona briefs. → PB1–PB2 (virtual-family line only).
- *Adjacent, surfaced and read:* **EmoSafe** (2612.33970) — embodied robot safety, but the
  specification→test→oracle→counterexample method and the "normal execution passes; boundary change /
  history-dependent conflict fails" finding bear on M11 acceptance-test design. → ES1–ES3.
- **adjacent, not read:** SocietyFold (2612.41259) — population-scale social world model; adaptive multi-scale
  inference is a forecasting technique, above EPModel's level.
- **out on level grounds:** Simulating Democratic Deliberation / VoteSim (2612.37618) — population-level
  electoral aggregation.
- **adjacent, not read:** Multi-Agent Negotiation Role Bias (2612.35473) — negotiation game with fixed
  incentives; role framing matters, but non-relational game setting.
- **adjacent, not read:** Communication Resource Disparities (2612.24761) — iterated game (PD et al.);
  latency asymmetry is infrastructure, not a family mechanism.
- **adjacent, not read:** From Semblions to Language / MEM (2612.37634) — single embodied developing agent;
  the persistence-vs-correction trade-off is the transferable piece (exploratory line only).
- **out on level grounds:** Object-side Representation Engineering (2612.27167) — mechanistic
  interpretability of single models' internal impressions; no multi-agent or family process.

---

## 2026-12-21 — 11 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-12-21, the
`agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional
agents, and the bridging section; arXiv submitted 2026-12-08 … 2026-12-18, continuing from the 2026-12-07
digest's window ending 2026-12-04). Eleven papers across three PDF-chunk emails (1/3, 2/3, 3/3); no download
gaps — all eleven present under `~/Downloads/agent-papers/`. Versions: all eleven are v1 (verified against
the arXiv API `id_list`). Three deep-reviewed (one candidate, two surfaced adjacent).

1. **S2Bench: Evaluating Large Language Models for Survey-Grounded Social Simulation** — 2612.30427 — (see
   paper) — FIDELITY. Crosses seen/unseen respondents with seen/unseen questions into four generalization
   settings over ~0.4 billion survey triples from 15 programmes; 13 LLMs evaluated, and supervised training
   on survey data helps on seen questions but degrades on unseen ones where prompted models overtake it.
2. **Explicit Interaction Does Not Automatically Provide Predictive Value in LLM-Agent Social Simulation** —
   2612.12613 — (see paper) — FIDELITY. Four-person three-round DEBATE benchmark comparing six prediction
   conditions: interaction rollout adds predictive value only when the model can tell evidence that warrants
   revision from evidence that should leave the prediction unchanged.
3. **Guiding Social Norm Formation among LLM Agents through Agent-Based Modeling** — 2612.24593 — (see
   paper) — DYNAMICS. Theory-driven pipeline pairing a cultural-evolution ABM with LLM agents in a
   common-pool resource game (and a job-market signaling game); social learning, sanctioning and collective
   norm formation sustain cooperation beyond default model tendencies.
4. **CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions** — 2612.31127
   — (see paper) — FIDELITY. Distils cultural knowledge into eight perspectives and preference-filtered
   rationales; releases 15,040 country-question pairs across 65 countries and reports +0.092 1-JSD with a
   32% reduction in worst-case cross-cluster dispersion.
5. **Adaptive Digital Twins of Social Media Users: A Reflective LLM Framework for Long-Horizon Behavior
   Modeling** — 2612.16747 — (see paper) — ARCH. Treats a user profile as an editable natural-language
   structure updated in a reflect loop (predict → compare with observed → diagnose discrepancy → targeted
   edits) over SocialTwin, a six-month corpus from 256 users (520,807 posts).
6. **When What to Model Is Unclear: Developing Social Simulations for Wicked Policy Problems** — 2612.30558 —
   (see paper) — METHOD. 28-month collaboration with five emergency-preparedness professionals; "recursive
   modeling" treats provisional simulations as probes whose inspectable assumptions expose consequential
   context and grounding needs.
7. **ReflexiveMarket: Counterfactual Analysis of Adaptive Dynamics in Endogenous LLM-Agent Markets** — 2612.19908
   — (see paper) — DYNAMICS. LLM trading agents whose orders move prices, with matched contrasts across
   three scenarios to separate adaptation from static heterogeneity and report scenario-conditional effects
   with confidence intervals.
8. **AffectLedger: Preserving Affective Evidence and Reconstructing Longitudinal Context for LLM Agents** —
   2612.30089 — (see paper) — ARCH. Append-only source-grounded ledger of local affective observations so
   longitudinal context is reconstructed from revisitable evidence; improves accuracy in all ten comparisons
   (+3.10–13.98 percentage points).
9. **Parametric Humans: A Psychologically Grounded Model of Human Personalities for Large Language Models** —
   2612.19303 — (see paper) — TRAIT. Persona = stable trait vector (HEXACO, Dark Tetrad, cognitive ability,
   disintegration, psychosis proneness) + evolving state (homeostatic drives, core affect, memory, state
   disintegration) updated by explicit psychological equations and compiled to LLM conditioning.
10. **Dormant Agent: Stealthy Cross-Agent Attacks in VLM-Based Multi-Agent Systems via Emotion Steering** —
    2612.30602 — (see paper) — DYNAMICS. Cross-agent attack that edits only an upstream image to steer the
    VLM's emotion-bearing signal toward attacker-specified outputs; shows that affect-steering transfers
    across multimodal agent pipelines.
11. **Omni-PsyBench: Benchmarking Counseling Competence of Text and Speech Language Models over Multi-Session
    Counseling** — 2612.28948 — (see paper) — FIDELITY. Chinese-language multi-session counseling benchmark
    with a stateful profile-grounded client simulator (250 clinical profiles, up to ten sessions), an
    automated clinical judge, and text-and-speech evaluation of therapeutic continuity.

Facets with nothing new this week: ADAPT, MECH, TIES — none skipped in assignment; no paper this week was primarily about agent adaptation/continual learning, mechanistic RL/TDRL models, or tie/network structure.

### Deep-review candidates

- **candidate, deep-reviewed:** Explicit Interaction Does Not Automatically Provide Predictive Value (2612.12613,
  prefix EI) — four-person small-group simulation and a direct inference-validity threat (interaction rollout
  may add nothing over matched non-contingent controls). → EI1–EI2.
- *Adjacent, surfaced and read:* **Parametric Humans** (2612.19303) — single-agent architecture, but the
  trait-vector + homeostatic-drive/core-affect state equations bear on EPModel's appraisal→state→move
  pipeline, chronic anxiety and person-state design. → PH1–PH3 (PH2, PH3 exploratory line only).
- *Adjacent, surfaced and read:* **Adaptive Digital Twins of Social Media Users** (2612.16747) — single-user
  twin, but the discrepancy→diagnosis→targeted-update reflect loop maps onto the persona→behaviour gap and
  belief-update hysteresis. → DT1.
- **adjacent, not read:** S2Bench (2612.30427) — population survey benchmark; transferable piece is the
  seen/unseen generalization framing, but survey accuracy at population scale is above EPModel's level.
- **adjacent, not read:** Guiding Social Norm Formation among LLM Agents (2612.24593) — population-scale
  common-pool resource and market-signaling games; sanctioning/social learning is the transferable piece,
  but the CPR game is non-relational and above family scale.
- **adjacent, not read:** CulturalSynth (2612.31127) — cross-cultural opinion dataset and fine-tuning; out
  on level grounds.
- **adjacent, not read:** When What to Model Is Unclear (2612.30558) — practitioner method for requirements
  elicitation (recursive modeling); transferable piece is the inspectable-assumptions review loop, not an
  EPModel mechanism.
- **adjacent, not read:** AffectLedger (2612.30089) — single-agent long-horizon memory architecture; out on
  level grounds (memory building block).
- **adjacent, not read:** Omni-PsyBench (2612.28948) — benchmark for human-facing counseling models; out on
  level grounds (single support-agent evaluation).
- **out on level grounds:** ReflexiveMarket (2612.19908) — LLM-agent financial market scale, non-relational
  economic exchange.
- **out on level grounds:** Dormant Agent (2612.30602) — security attack on VLM multi-agent pipelines;
  affect-steering as an attack vector, not a model of human emotional process.

---

## 2026-12-07 — 10 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-12-07, the
`agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional
agents; arXiv submitted 2026-11-26 … 2026-12-04, continuing from the 2026-11-30 digest's window ending
2026-11-30). Ten papers across two PDF-chunk emails (1/2, 2/2); no download gaps — all ten present under
`~/Downloads/agent-papers/`. Versions: all ten are v1 (verified against the arXiv API `id_list`). Four
deep-reviewed.

1. **Guardrails Between Agents: Enforcing Rules in a Simulated Society of AI Agents** — 2611.35642 — (see
   paper) — METHOD. Proposes interaction-level rule enforcement (a shared signed action record plus typed
   admissibility rules) instead of relying on each agent's own, unverifiable internal guardrails; catches
   violations agent-internal guardrails miss in a simulated multi-agent society.
2. **PoliticalSim: Multi-Layer Political Dynamics Simulation by LLM Agents** — 2611.39340 — (see paper) —
   ARCH. Layered LLM-agent simulation of voters, legislators, and institutional actors replacing
   rational-choice baselines with language-grounded behaviour that propagates across institutional levels.
3. **Multi-Level Analysis of Communication in Multi-Agent LLM Games** — 2611.40554 — (see paper) — METHOD.
   Joint analysis of signaling, chain-of-thought, internal activations, and population dynamics in repeated
   games (IPD, Public Goods), as a template for diagnosing *why* a social simulation converges to a given
   outcome rather than only reporting it.
4. **Redundancy Is Not Independence: Measuring and Delaying Opinion Homogenization in Multi-Agent LLM
   Systems** — 2611.37216 — (see paper) — FIDELITY. Solo-controlled framework quantifying how much opinion
   diversity a group of LLM agents loses specifically from interacting, beyond what the same agents lose
   solo; tests network/prompt strategies to slow the homogenization.
5. **Laal: An Architecture for Causally-Grounded Generative Agent Simulation** — 2612.06607 — (see paper) —
   ARCH. Couples a validated system-dynamics model with LLM generative agents bidirectionally (SD state
   constrains agent perception/action; aggregated agent behaviour drives SD flows) to counter
   "system-blindness" in free-form generative agents.
6. **RESPOND: Realistic Environment Simulation of Population and Natural Disasters with LLM-Driven Agents**
   — 2612.06788 — (see paper) — DYNAMICS. Couples high-fidelity flood forecasting with an LLM-driven
   population ABM (evacuate/shelter/assist decisions) so hazard and human response co-evolve for disaster
   risk/resilience study.
7. **PsyCogSim: Creating and Evaluating Psychiatry Interview Transcript Generation using Cognitive Model
   based Synthetic Patient Simulation** — 2612.04775 — (see paper) — TRAIT. CBT-informed cognitive model
   drives a simulated psychiatric patient's appraisal, disclosure, avoidance, defensiveness, coping, and
   interpersonal sensitivity across interview turns; structured version is more psychologically stable than
   turn-by-turn improvisation.
8. **Steering Multistakeholder Negotiations Towards a Balanced Solution with LLM Agents: A Food Safety Case
   Study** — 2611.38305 — (see paper) — METHOD. Derives stakeholder preference profiles from real
   food-safety policy statements, runs an LLM multi-party negotiation, and checks the resulting agreement
   against formal game-theoretic fairness/efficiency benchmarks.
9. **Need-Aware Multi-Objective Reinforcement Learning for Emotionally Intelligent LLM Agents** — 2611.40462
   — (see paper) — TRAIT. Formulates emotional-support dialogue as need-aware multi-objective RL so a
   single support agent dynamically rebalances soothing vs. guidance against the user's currently inferred
   need, rather than applying one fixed style.
10. **Emotion-Disentangled Memory Management Framework for LLM Agents** — 2612.01725 — (see paper) — ARCH.
    EMMA separates emotional signal from factual/contextual memory in a single conversational agent so each
    can be stored/retrieved/weighted independently instead of being flattened together.

Facets with nothing new this week: none skipped — all ten papers assigned to ARCH/METHOD/FIDELITY/DYNAMICS/TRAIT above.

### Deep-review candidates

- **candidate, deep-reviewed:** Multi-Level Analysis of Communication (2611.40554, prefix CO) — small-group
  repeated-game interaction bearing on EPModel's move/signal mechanics. → CO1–CO4 (CO5 already covered).
- **candidate, deep-reviewed:** Redundancy Is Not Independence (2611.37216, prefix RH) — direct inference-
  validity threat for small-group multi-agent models. → RH2–RH5 (RH1 already covered).
- **candidate, deep-reviewed:** PsyCogSim (2612.04775, prefix PC) — dyad-scale cognitive-model-driven
  appraisal/disclosure/coping, maps onto EPModel's appraisal→state→move pipeline. → PC1–PC2.
- **candidate, deep-reviewed:** Steering Multistakeholder Negotiations (2611.38305, prefix SN) —
  small-stakeholder-group negotiation validated against a formal benchmark; validation-layer pattern
  transfers even though the LLM-negotiation mechanism itself does not. → SN1–SN2.
- **adjacent, not read:** Guardrails Between Agents (2611.35642) — interaction-level trust/enforcement layer;
  transferable piece is the "verify at the interaction point, not the agent" principle, not directly an
  EPModel concern since EPModel has no inter-agent trust-verification problem.
- **adjacent, not read:** Laal (2612.06607) — causally-grounded SD+agent coupling; transferable piece is
  grounding agent behaviour in external validated structure, but the paper's own scale (SD-model macro
  dynamics) is above EPModel's single-family scope.
- **adjacent, not read:** Need-Aware Emotional RL (2611.40462) — single human-facing support agent; out on
  level grounds per the skill's own OUT criterion.
- **adjacent, not read:** Emotion-Disentangled Memory (2612.01725) — single-agent memory architecture
  building block; out on level grounds.
- **out on level grounds:** PoliticalSim (2611.39340) — institutional/population-scale political simulation.
- **out on level grounds:** RESPOND (2612.06788) — population-scale disaster-response simulation.

---

## 2026-11-30 — 12 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-11-30, the `agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional agents, and the bridging section; arXiv submitted 2026-11-20 … 2026-11-26, continuing from the 2026-11-23 digest's window ending 2026-11-20). Twelve papers across two PDF-chunk emails (1/2, 2/2); no download gaps (`2611.30365` was flagged "not attached" in the email body as over Gmail's 25MB limit but was present on disk from the cron's direct download). Versions: `2611.30365` is v2, `2611.29581` is v2, all others v1 (verified against the arXiv API `id_list`). Four deep-reviewed.

1. **Simulation of Social Acceptance and Information Cascades in Aquifer Thermal Energy Storage (ATES) Adoption** — 2611.35681 — Yasunobu Wakashiro — DYNAMICS. Multiplex ABM coupling physical heat-transport simulation with Bayesian-belief social-network updating; 525,000 ensemble runs show isolated policy levers fail and a "monitoring paradox" backfires, while a fully integrated five-lever package triggers a discontinuous adoption phase transition.
2. **Decision and Support Mechanisms under Platform Information Overload: A Generative-Agent Experiment on College Application** — 2611.34709 — Tingyu Dai, Xuanyou Liu — ARCH. 90 generative-agent Chinese college applicants across rounds of parental advice, information feed, rank-mentoring, and emotional support; raw information overload doesn't close the SES admission gap (and raises anxiety), rank-aware advice nearly does (at a tuition/fit cost), emotional support alone doesn't reduce anxiety but aids re-attention to ignored information.
3. **Tells of a Lying Machine: Analyzing LLM-Generated Strategic Dialogue in Chinese Werewolf** — 2611.33747 — Xian Cui, Gan Yang, Dongqi Han, Han Zhu, Bo Zheng, Jianhui Zheng, Xiaoyong Li — DYNAMICS. 5,404 utterances across 150 LLM-played Werewolf games; wolves show higher certainty/hedging/emotional intensification than villagers, but human/LLM-judge agreement is only modest and a generation probe shows these are role-associated style, not verified lying.
4. **Who Attributes a Mind to Whom? Mutual Theory of Mind in Simulated User-Assistant Conversation** — 2611.33327 — Mingxi Yan, Vasudha Varadarajan, Qiaosi Wang, Qing Xiao, Hong Shen, Jodi Forlizzi, Maarten Sap — TRAIT. Message-level mind-attribution measure between simulated users and assistants; attachment anxiety/personality traits raise user-to-assistant attribution, assistant style barely matters, sycophancy raises assistant self-attribution, and the user-simulator model itself shapes outcomes.
5. **Modeling Event-Conditioned Emotional Expression Response with LLM Agents in a Synthetic Social Simulation** — 2611.31851 — Rebecca Marigliano, Peter Carragher, Kathleen M. Carley — TRAIT. Hierarchical demographic/psychological/contextual prompting conditions agent-based emotional responses, validated against real Facebook-shares data; reproduces polarized/consensus patterns with reasonable fidelity but systematically underexpresses anger.
6. **The user who is not there: genealogy and critique of simulated users built with generative AI in UX testing** — 2611.30674 — José Carlos Arcoverde — METHOD. Critical/genealogical review arguing the validity criterion for simulated users shifted from predictive precision to mere "believability," and synthetic participants conflict with participatory-design values.
7. **Reproducible Social Structure Emerges From Free-Form Interaction Among LLM Agents** — 2611.31543 — Tom Alisch, Sonia Murthy, Robert Hawkins, Felix Sosa, Core Francisco Park — METHOD. 50 persona-conditioned agents, 10 independent 700-hour worlds, goal-free social platform; network contraction to sparse dyads and which specific dyads re-form are statistically robust across worlds, early emotional/trait alignment predicts dyad formation, persona/memory transplant moves recipient behavior ~60% toward the donor.
8. **mini-psych-agent: Evaluating Human-Like Behavior in LLM Agents through Interactive Psychological Environments** — 2611.30365 — Yi-Fei Cao, Tianxin Huang, Hanbo Xie, Jian-Qiao Zhu — ARCH. Converts static psych-task prompts into dynamic interactive environments scored against a learned human-policy model; human-compatibility depends heavily on agentic scaffold and task, and memory increases predictability without necessarily increasing human-likeness.
9. **Social Interaction Breaks Replicate Independence in Controlled-Clone LLM Agents** — 2611.29581 — Yandan Zheng, Haoran Luo, Anh Tuan Luu — METHOD. SocCogEval controlled-clone assay: social interaction significantly raises off-topic trait drift across clone populations relative to no-interaction controls across six model variants, meaning post-interaction "independent" agent replicates are not actually independent.
10. **Emotion-Aware and Context-Grounded Dialogue Agents for Personalized Video Game Interactions** — 2611.29372 — Michael Adjeisah, Jin Zhang, Pierluigi Vito Amadori, Ryan Spick, Eshani Kawshika Fernando, Kwame Omono Asamoah, Huiwen Zhao, Jian Jun Zhang, Guy Moss, Jian Chang — TRAIT. ChatNPC: sentinel-guided reasoning + memory + chat-planning NPC architecture tracking player emotional shifts in real time, producing more naturalistic affect-appropriate responses.
11. **Who Speaks for the Water? Simulating Discursive Closure and Power Asymmetries in Hydrosocial Governance** — 2611.28755 — Mario Lillo-Saavedra, Marcela Salgado-Vargas, Ángel García-Pedrero, Diego Rivera, Marcelo Somos-Valenzuela — ARCH. HSABM-LLM: institutional-role LLM agents generating natural-language arguments grounded in real Chilean water-conflict interviews/surveys; opinion converges toward unanimous opposition via discursive closure and institutional-distrust activation, with peer interaction (not formal authority) driving change.
12. **Co-Evolving Behavioral Agents and Detectors for Adaptive Information Operations** — 2611.27156 — Lin Tian, Marian-Andrei Rizoiu — DYNAMICS. IO-AI: information-operation agents and an adversarial detector co-train in an arms race; detector training against evasive simulated agents cuts missed detections 65% vs. training on archived campaigns, and engagement-optimized agents default to fast emotional retweeting, making them easier to catch.

Facets with nothing new this week: none — all eight facet keys appear at least once in this batch (ARCH, FIDELITY\*, TRAIT, ADAPT\*, DYNAMICS, MECH\*, METHOD, TIES\*) [\*FIDELITY/ADAPT/MECH/TIES not represented this week; omitted from the numbered list above since no paper used them].

### Deep-review candidates

- **candidate, read** — 2611.31543 (Reproducible Social Structure): dyad-formation/persona-transplant mechanism at small-group scale, directly bearing on tie/triangle dynamics and reproducibility standards for EPModel's own multi-world runs.
- **candidate, read** — 2611.33327 (Mutual ToM): dyadic user-assistant interaction with relational traits (attachment anxiety) driving mind-attribution — directly Bowen-relevant territory even though built for LLM assistants.
- **candidate, read** — 2611.29581 (Social Interaction Breaks Independence): methodological caution on resampling units after social interaction — bears on EPModel's own inference-validity design (per-tick vs. per-seed resampling).
- **candidate, read** — 2611.34709 (College Application): small-group advice/mentoring/support interactions shifting an individual's decision and anxiety trajectory — transfers to EPModel's appraisal→state→move mechanics via attention/relevance and support-type distinctions.
- **adjacent, surfaced but not read** — 2611.33747 (Werewolf lying machine): small-group deception dynamics, but game-theoretic social-deduction setup doesn't map onto EPModel's family-tie mechanics; one-line note only.
- **adjacent, not read** — 2611.31851 (event-conditioned emotional expression), 2611.29372 (ChatNPC), 2611.30365 (mini-psych-agent), 2611.30674 (UX-simulated-users critique): single-agent building blocks, methodology, or population-validated work — transferable pieces noted in INDEX.md, not deep-reviewed.
- **out on level grounds** — 2611.35681 (ATES, population-scale ensemble), 2611.28755 (HSABM, institutional/governance scale), 2611.27156 (IO-AI, adversarial/population scale).

Four papers deep-reviewed in full: see `SWEEP_READING_REPORTS_2026-11-30.md` and `SPEC_CANDIDATES_plain_language_2026-11-30.md`. Candidates CI1–CI3 and CA1–CA5 survived to the TODO queue (`docs/todo/2026-09-27_paper_material.md`); SS and MT yielded no new candidates (already covered by existing spec requirements).

---

## 2026-11-23 — 15 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-11-23, the `agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional agents, and the bridging section; arXiv submitted 2026-11-10 … 2026-11-20, the ~1-week window since the 2026-11-09 digest). Fifteen papers arrived as PDF attachments across the two emails (1/2, 2/2); no download gaps. All versions are v1 (verified against the arXiv API `id_list`). Six deep-reviewed; facet keys assigned during curation.

1. **Toward a Science of AI Agent Societies** — 2611.25404 — Geon Lee, Fanchen Bu, Soo Yong Lee, Sunwoo Kim, Kijung Shin — METHOD. Position paper defining "AI agent societies" as their own object of inquiry, with four validity properties (individualized objectives, rules/governance, autonomy, scale and complexity) and four classes of societal behaviour; re-audits current multi-agent systems and finds each instantiates only a subset.
2. **ABSClaw: From Invented Worlds to Reality-Grounded Social Simulation** — 2611.24517 — Shaobin He, Yan Gao, Quan Zheng, Zhenyang Lin, Zhen Liu, Jiyan He, Shuxin Zheng — FIDELITY. Zero-code simulator compiler that grounds personas, environments and interaction networks in survey/census, geospatial and real-network data via 26 atomic operations; ablations show each grounding channel independently improves agreement with observed outcomes, and one runtime skill runs 25 million agents.
3. **Conditional Endorsement: Simulating How Adults with Different Skills Evaluate Canada's National AI Strategy** — 2611.19111 — Dipto Das, Felix Leduc, Shion Guha — FIDELITY. 3,200 agents built from a weighted PIAAC Cycle 2 sample: agents endorse nearly every policy while expecting little personal benefit, and the endorsement–benefit gap widens as digital use declines — skill-stratified silicon sampling with a distributional nuance a homogeneous persona pool would erase.
4. **Changing a View Is Not Amending a Record: Timing and Visibility in a Model of Public Correction** — 2611.20540 — Ziming Liu — DYNAMICS. Separates private evidence update, current expression and explicit amendment of an earlier declaration; with sparse review the record-based feedback channel leaves 19.44 pp more eligible accusations unamended after 24 rounds (95% bootstrap 13.89–25.31) across 50 worlds and 556 agents, and an exact small-state calculation locates the timing boundary.
5. **PsyWorld: Profile-Conditioned World Modeling for Human Behavior Prediction** — 2611.24999 — Ziyuan Qin, Yang Qiao, Summer B. Frandsen, Michael T. Treadway, Liang Zhao — FIDELITY. Replaces static-profile conditioning with a profile-conditioned *state* world model (posterior encoder over realised transitions + prior from profile and pre-transition context); 0.904 Top-1 on VEET with a participant-disjoint split, and ablations attribute the gain to continuous next-state modelling rather than the persona stamp.
6. **Coherent belief and opinion propagation produces more echo chambers (corrected version)** — 2611.25879 — Hiro Kataoka, Jérôme Euzenat, Koji Hasebe — DYNAMICS. Adds a belief layer with classical merge operations and value-guided belief–opinion coherence; belief echo chambers appear, and coupling beliefs to opinions increases their number while shrinking each one — a second representational layer changes the macro-structure.
7. **MANGO Arena: Same Seeds, Different Chains — Evaluating LLM Agents in a Disrupted Supply Chain** — 2611.23613 — Sara Amar — METHOD. Four-agent serial supply chain (MANGO classroom game) with hard constraints and logged blocked violations; agents amplify demand variability 7–25× at the retailer and 13–179× at the supplier, largely by order batching, API failures silently enter metrics as "no order", and identical-seed reruns move upstream bullwhip by up to 17×.
8. **On Evaluating User Simulators for Interactive Agents** — 2611.24892 — Hengguang Zhou, I-Hung Hsu, Li Chen, Priyanshi Shrivastava, Anastasios Angelopoulos, Wei-Lin Chiang, Ion Stoica, Cho-Jui Hsieh — FIDELITY. Injects ten failure types into simulated replays: prior metrics catch only 5–6 of 10 and their combined score prefers populations told to accept broken work; a suite adding trace-level fidelity catches all 10 over 351 real sessions from 348 users in 23 languages.
9. **Probe What-If Worlds Before You Ship: Persona Simulation for Real-World Decision Making** — 2611.14700 — Julie Zhu, Jianheng Hou, Zhixu Silvia Tao, Shi Bo, Yilan Fan, et al. — FIDELITY. Industrial framework for cohort × stimulus × environment persona experiments with auditable trial logging (12 partner cases, 5 domains); cross-model comparisons preserve primary conclusions while persona ablation moves outcomes, effect sizes and inter-group differences.
10. **From Vision to Interaction: Evaluating Dynamic Social Intelligence of VLM Agents in ALIVE-World** — 2611.20956 — Yue Xu, Xiaoyu Qin, Sihan Zhao, Ze-en Xiong, Jia Jia — ARCH. Embodied multimodal testbed whose counterpart agents run a profile-conditioned dual-system architecture (intuitive-affective + logical-cognitive); VLM agents show a consistent bottleneck between proxemic perception and social intervention.
11. **Staged Semantic Distillation: Preserving Free-Form Semantics in a Low-Compute Non-LLM Surrogate of a Staged LLM Agent** — 2611.19299 — Zhiyang Niu, Huayuan Shen, Chuanjie Li, Mengmeng Zhao, Jiajia Zhang — METHOD. Distils a staged LLM agent into a 13.2M-parameter student (cosine 0.943 to teacher, 0.14 ms/decision, 1,658 s to train) so that 20-seed, 200,000-decision robustness sweeps take minutes; swapping semantic inputs still moves 64.7% of decisions against 12.8% for a matched donor.
12. **Alliance Rupture and Repair in Simulating Cognitive Behavioral Therapy Dialogues** — 2611.27544 — Jian Chai, Yitian Yang, Siqi Liu, Yi-Chia Wang, Yi-Chieh Lee — TIES. ALLY gives each client a hidden, evolving alliance state that governs openness, which the counsellor must infer from dialogue, repair and replan around; 20 licensed therapists rated the ruptures plausible and the repairs largely appropriate, and automatic evaluation puts it above public synthetic CBT data on CTRS and FIS-T.
13. **Can Activation Steering Substitute for Prompt-Based Affective Priming in LLM Digital Twins?** — 2611.22738 — Junyi Fan — TRAIT. Replicates the Twin-2K-500 affective-priming protocol on 100 personas: the real writing-task path reproduced human effects in 5 of 6 comparisons, while injection matched the effect at one strength in gratitude and overshot otherwise; a structure-matched no-injection baseline separates the missing-task effect from the injected direction — induction validity is measure-dependent.
14. **Personalized Affective Perception via Continual Learning in Human-Agent Negotiation** — 2611.14247 — Mehmet Onur Keskin, Berk Buzcu, Nikhil Churamani, Reyhan Aydogan, Hatice Gunes, Catholijn Jonker — TRAIT. Affect-adaptive negotiator personalises valence–arousal perception online and turns perceived affect change into target-utility adjustments; against a FaceChannel baseline it wins individual utility and elicits more concession in 66 participants, with no change in participant utility or Nash distance.
15. **From Apology to Action: Apologies, Compensation, and Cooperation in LLM Agents** — 2611.21984 — Grace Ibukunoluwa Ufeoshi, Alessandro Di Stefano, Ndidi Bianca Ogbo, The Anh Han, Zhao Song — TIES. Prisoner's Dilemma across four commercial models: apology behaviour diverges by model and outcome (Claude apologises after mutual cooperation; Mistral apologises when exploited yet keeps defecting), only some compensated apologies precede mutual cooperation, and verbal conciliation often precedes continued defection.

Facets with nothing new in window: ADAPT (no standalone self-improving agent at individual scale — the continual-learning component in 2611.14247 is a perception module, catalogued under TRAIT), MECH (no mechanistic psychiatric-process models).

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-11-23 against the level criterion (design/build/testing of an ABM at individual or small-group scale). **Six candidates** this week:

- **Alliance Rupture and Repair** (2611.27544, AL) — candidate. A dyadic simulator whose *latent relational state* (alliance) governs one agent's openness and must be inferred from behaviour by the other, then repaired and replanned around — the closest thing in the literature to EPModel's chronic-anxiety/emotional-reactivity loop expressed as an inferable state plus a repair repertoire.
- **On Evaluating User Simulators** (2611.24892, US) — candidate. Its perturb-and-detect method (ten injected failure types; trace-level vs population-level fidelity) is an inference-validity test harness EPModel can adopt directly, including the finding that a population-level fit can hide an agent pursuing the wrong goal.
- **Personalized Affective Perception** (2611.14247, AP) — candidate. A concrete perceived-affect → own-strategy-parameter coupling, plus evidence that affect perception must be calibrated per relationship rather than generically.
- **PsyWorld** (2611.24999, PS) — candidate. Profile-conditioned *transition* modelling with a participant-disjoint split; bears on EPModel's appraisal→state→move chain and on whether a trait block alone can carry behaviour.
- **MANGO Arena** (2611.23613, MG) — candidate. Methodology only, but load-bearing: seeds do not give replications, infrastructure failures must not enter metrics as zero-valued actions, and rule compliance is a reported outcome — each maps onto an EPModel requirement (or a missing one).
- **Persona Simulation / Probe What-If Worlds** (2611.14700, PW) — candidate. Persona specification is load-bearing: ablating persona attributes moves outcomes and inter-group differences while swapping models largely does not — a reusable ablation protocol for EPModel's trait block.

- *Adjacent, surfaced, not read:* **Toward a Science of AI Agent Societies** (2611.25404 — the four-property validity checklist is a screening frame, not a model), **From Apology to Action** (2611.21984 — the expression-vs-next-action mismatch is a real validity threat, but a PD game is non-relational), **ALIVE-World** (2611.20956 — dual-system counterpart architecture, but embodied-VLM evaluation), **Activation Steering / Affective Priming** (2611.22738 — manipulation-check validity is measure-dependent), **Changing a View Is Not Amending a Record** (2611.20540 — persistent public record as a state channel).
- *Adjacent, not read:* **ABSClaw** (2611.24517 — grounding beats invention; population-scale by construction), **Staged Semantic Distillation** (2611.19299 — surrogate models for replication budgets; 200-agent market).
- Out on level grounds: Conditional Endorsement (2611.19111, 3,200-agent policy sample), Belief/opinion echo chambers (2611.25879, population opinion dynamics).

---

## 2026-11-16 — 11 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-11-16, three messages; the first lists all 11 papers). This entry was written 2026-11-30 from `SWEEP_READING_REPORTS_2026-11-16.md` and `_rerun_2026-11-16/RERUN_READING_REPORT_2026-11-16.md` §1, because the entry made on 2026-11-16 was never committed. Five PDFs were downloaded; the six papers not read have no PDF here. Their full titles, authors and one-line summaries (items 6–11) were restored on 2026-11-30 from the uncommitted 2026-11-16 entry, kept in a local stash. That entry also recorded: arXiv submission window 2026-11-02 to 2026-11-13; all v1 except 2611.10508 (v2); 2611.10999, 2611.13947 and 2611.12344 screened out on level grounds and not downloaded.

1. **Same Contacts, Different Rooms: Meeting Format Shapes LLM Group Influence Beyond Pairwise Contact Counts** — 2611.10641 — Zhexi Gu, Shusheng Cao, Runping Zhu — DYNAMICS.
2. **Deterministic Narrative Gravity: Bridging Theory of Mind and Historical Simulation through ABM-LLM Architectures** — 2611.11212 — Alicia Colmenero-Fernández, Lidia Ortega Alvarado — METHOD.
3. **GARP: Real-Time Generative Agents on Local Hardware in a Game Engine** — 2611.11064 — Piero Molino, Patrick John Chia, Federico Bianchi, Jonathan P. Chen, Paul Szerlip — ARCH.
4. **More Than Just Style: Benchmarking Personality Influence in Large Language Models** (SPACE) — 2611.12392 — Yuhao Liu, Mengyu Wang, Xiao Chen, Lu Liu — TRAIT.
5. **Imperfectly Imperfect: Evaluating Graded Cognitive Diversity in LLM Persona Simulations** — 2611.10508v2 — Sion Weatherhead, Ben Newell, Aaron Belbasis, Flora Salim — FIDELITY.
6. **Can Agents Relive Past Experiences? Diagnosing Event-Affect Decoupling in Affective-Episodic Retrospection** — 2611.15655 — Tingna Xie, Ming Wang, Shi Feng, Yongkang Liu — TRAIT. Names Event-Affect Decoupling — right emotion bound to the wrong episode — for memory-augmented agents; proposes EM-TRACE (retrieve, recover affect, realise). Not read.
7. **Can You Predict the Next Mind? Toward Multi-Turn Multi-Party Mental World Modeling** — 2611.02988 — Jiahao Huang, Zheng Lian — TRAIT. M3WME-Bench: forecast a target's future mental states over multi-turn multi-party interaction; all four model paradigms fail to anticipate forward mental states. Not read.
8. **Efficiency Gains in Social Science Research: A Prospective Silicon Sampling Protocol for Pre-Treatment and Code Optimization** — 2611.18436 — Noaïm Astitou, Etienne Aucouturier — FIDELITY. Silicon-sampling protocol applied *before* real fieldwork — 85-90% of downstream code reusable, but synthetic populations flatten specialised professional practice. Not read.
9. **The Fragility Of Synthetic Populations Over Time: An Evaluation Of Forecasting Strategies For Agent-Based Models** — 2611.12344 — Vianey Darsel, Etienne Côme, Jeppe Rich, Francisco Camara Pereira, Latifa Oukhellou — METHOD. How long synthetic populations stay valid: multi-year mobility data, 3 generation methods x 4 forecasting strategies; relevance decays and no practical remedy fully compensates. Not read.
10. **Differentiable Agent-Based Modeling for Multi-Echelon Supply Chains: Gradient-Based Optimization of Heterogeneous Policies at Scale** — 2611.10999 — Bulent Soykan, Murtadha Alsayegh, Sean Mondesire, Ghaith Rabadi — METHOD. Differentiable ABM for multi-echelon supply chains: gradient optimisation of 10,000 heterogeneous agent policies at once. Not read.
11. **Data-driven regional traffic simulation from heterogeneous mobility sources** — 2611.13947 — Federico Bellisardi, Chiara Mizzi, Alessandro Fabbri, Davide Micheli, Aldo Vannelli, Armando Bazzani — ARCH. Regional daily-traffic ABM from phones + road sensors + GPS; reports what each input source contributes to accuracy. Not read.

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-11-16 against the level criterion. **Three candidates** and two surfaced adjacent papers, all five read in full (`SWEEP_READING_REPORTS_2026-11-16.md`, candidates MF1–MF5, NG1–NG5, GP1–GP5, SP1–SP5, GC1–GC4; plain-language companion `SPEC_CANDIDATES_plain_language_2026-11-16.md`). A one-session rerun and its comparison with the five-reader report are in `_rerun_2026-11-16/`.

- **Same Contacts, Different Rooms** (2611.10641, MF) — candidate.
- **Deterministic Narrative Gravity** (2611.11212, NG) — candidate.
- **GARP** (2611.11064, GP) — candidate.
- *Surfaced adjacent, read:* **SPACE** (2611.12392, SP), **Imperfectly Imperfect** (2611.10508, GC).
- *Adjacent, not read:* Event-Affect Decoupling (2611.15655, single-agent memory retrieval), Can You Predict the Next Mind? (2611.02988, single-model forecasting benchmark).
- Out on level grounds: Silicon Sampling Protocol (2611.18436, survey scale), Synthetic Population Fragility (2611.12344, population/mobility scale), Differentiable ABM supply chains (2611.10999, operations scale), Regional traffic simulation (2611.13947, population scale).

---

## 2026-11-09 — 14 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-11-09, the `agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional agents; arXiv submitted ≈ 2026-10-29 … 2026-11-06, ~1-week window since the 2026-11-02 digest). All fourteen PDFs arrived as attachments (ten in email 1/2, four in email 2/2); no download gaps. All versions are v1 (verified against the arXiv API `id_list`; the four 2026-11-06 submissions were confirmed v1 individually). Facet keys assigned during curation.

1. **ODD+LLM: Specifying LLM-Agent Behavior for Reproducible Social Simulation** — 2611.08932 — Justin Downes, Robby Milletich, Newel Hirst — METHOD. Backward-compatible ODD extension adding five documentation blocks (prompt assembly, memory serialization, parsing, retry logic) grounded in CoALA; a multiverse analysis shows that missing one instruction (answer as an outside observer, not a player) raises the share of runs settling on agents' favored convention from 0.35 to 1.00; a 28-paper review finds prompt-building/output-parsing details undetermined in 77% of cases.
2. **Same Method, Different Task: What the Bitter Lesson Does Not License in Social Simulation** — 2611.05717 — Justin Downes, Robby Milletich, Newel Hirst — METHOD. Position paper: the bitter lesson's unstated condition (the general method was scaled against the *same task*) is violated by swapping hand-built agents for a text predictor; "stakes, not emergence"; a 540-agent pilot finds consequences reshape strategies in two of three model families but never produce human-like heterogeneity.
3. **Measuring Model-Specific Alignment Drift in LLM-Based Opinion Dynamics** — 2611.03980 — Nataša Djurdjevac Conrad, Sebastian Pokutta, Christof Schütte — FIDELITY. Six agents discuss a contested policy issue; committed personas are stable in isolation (20 rounds) but drift under interaction, and the drift is model-specific (gpt-4.1 keeps clusters apart, claude-opus-5 abandons them) — the choice of LLM becomes a first-class validity variable.
4. **Scientific Liquidity Agents: An Agent-Based Model of Knowledge Arbitrage in Scientific Communities** — 2611.02539 — Koutian Wu, You Liu, Yue Liu, Zhiping Li, Ergan Shang — ARCH. BDI agents (domain specialists + epistemic arbitrageurs) over a prerequisite problem graph; 10-/18-agent runs; no recorded replication succeeds — bottleneck in verification, not production.
5. **AgenticMobility: An Open-Source Platform for Multi-AI-Agent Mobility Dynamics** — 2611.01918 — Jiaheng Xiao, Jiangtao Han, Jiachen Wang, Honghai Li, Lijun Sun, Kay Axhausen, Chang Liu, Zhengbing He — ARCH. Persistent LLM travelers + a manager inside MATSim; 100 simulated days; all 1,179,300 finalized decisions satisfied action constraints.
6. **Agent-Based Disruption Simulation on an Edge-Level Product-Annotated Supply Network of the Automotive Industry** — 2611.01706 — Benjamin Rolf, Hiroyasu Inoue, Sebastian Lang — DYNAMICS. ~77,000-firm product-annotated network; the product-specific substitution rule makes post-hub-failure cascades four to five times larger than the portfolio-overlap rule (119,000 simulations).
7. **A Framework for Context Enrichment and Selective Robustness in LLM Social Agents** — 2611.06914 — Mattia Greiche, Reihaneh Rabbany, Maximilian Puelma Touzel — FIDELITY. Defines "selective robustness" (insensitivity to meaning-preserving variation + a directional response to decision-relevant change); enrichment forms produce distinct behavioral patterns that vary between the two models tested, in a Prisoner's-Dilemma-like game.
8. **Sharing the Road: LLM-Based Bargaining in Mixed-Autonomy Traffic** — 2611.09004 — Lingxiao Zhou, Di Chen, Jia Li — ARCH. Population-level AV/human agents bargain over road-space allocations; fairness objectives raise agreement rates but not road-space utilization.
9. **The Price of a Chance in Artificial Societies** — 2610.40259 — Shuqi Zhao, Boyu Wang, Shuangyue Niu, Chenhao Zhang, Zhanzhan Zhao — DYNAMICS. 200 LLM agents over 50 rounds; "overcompetition" vs "lying flat" against a Bayesian adaptive baseline; smaller prizes to more winners can cut investment while preserving selection quality.
10. **What Matters for LLM Persona Simulation: Signal Form in Cold-Start E-Commerce Advertising** — 2611.08840 — Jiwoo Choi, In Ik Lee, Woo Sung Seo, Minho Lee, Yun Young Choi — TRAIT. Real Google Ads data across five demographic segments; a minimal demographic anchor beats richer personas (MAE 24.9, 51.3% lower than the best non-LLM baseline).
11. **AffToM: Benchmarking Recursive Affective Theory of Mind in Dynamic Multi-Party Interactions** — 2611.02725 — Jinpeng Hu, Yiduo Jin, Erqiang Wang, Jia Li, Jingjing Wu, Peipei Song — TRAIT. Recursive affective ToM benchmark (1,922 test pairs); multi-party affective reasoning stays under 60% for the strongest MLLM; AffToM-R1 lifts MPAR 13.38 points.
12. **Compression of Emotion in Language Model Representations** — 2611.08683 — Laya Iyer, Sanmi Koyejo, Chen Shani — TRAIT. Seven LLMs, GoEmotions; "overcompression" — hidden representations split most cleanly into positive vs negative, yet linear probes retain fine-grained emotion.
13. **Does Personality Persuade? Investigating Personality Trait Prompting and Persuasion in Large Language Models** — 2611.06572 — Ruben Boone, Gilles Eerlings, Sebe Vanbrabant, Davy Vanacken, Kris Luyten — TRAIT. Big Five prompting (IPIP-NEO-120) + a N=32 user study; prompted profiles reproducible but controllability varies across models; personality alignment did NOT significantly affect persuasiveness, stance switching, or confidence.
14. **Mind the Divergence: Divergence-Guided Reliability-Aware Fusion and Adaptive LLM Prompting for Conversational Emotion Recognition** — 2611.08860 — Jingwen Wang, Jiao Li, Yuhang Qian, Yuyin Wang, Min Zhang — TRAIT. MiD-ERC: divergence-based modality reliability for multimodal emotion recognition; SOTA on IEMOCAP/MELD, gains strongest on high-divergence samples.

Facets with nothing new in window: ADAPT (self-improvement *training* / robotics / coding agents, out of scope as prior weeks), MECH (no mechanistic psychiatric-process models), TIES (no signed-tie/relationship-dynamics paper at individual scale).

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-11-09 against the level criterion (design/build/testing of an ABM at individual or small-group scale). **Two candidates** this week:

- **Measuring Model-Specific Alignment Drift** (2611.03980) — candidate. Six-agent small-group opinion dynamics; committed personas stable in isolation but drift under interaction, and the drift is model-specific — maps onto EPModel's persona → behaviour gap and the inference-validity concern that the "prompt determines behaviour" assumption fails under interaction.
- **Context Enrichment and Selective Robustness** (2611.06914) — candidate. Dyadic (PD-like) interaction whose "selective robustness" criterion — insensitivity to meaning-preserving variation plus a directional response to decision-relevant change — is exactly EPModel's inference-validity concern (distinguishing robust grounding from spurious brittleness).

- *Adjacent, surfaced and read:* **Same Method, Different Task / Bitter Lesson** (2611.05717) — a position paper, not an ABM, but "stakes, not emergence" and mixed-motive settings that *shape* rather than *test* agents map onto EPModel's inference-validity stance. **Does Personality Persuade?** (2611.06572) — human–agent dyads, but the dissociation of technical persona control from observable influence maps onto the persona → behaviour gap.
- *Adjacent, not read:* **ODD+LLM** (2611.08932, documentation protocol; the one-missed-instruction → 0.35-to-1.00 multiverse finding is the transferable inference-validity caution), **Scientific Liquidity Agents** (2611.02539, small-scale BDI ABM but epistemic not relational; "bottleneck in verification not production" is the transferable note), **Persona Simulation / Signal Form** (2611.08840, single-persona ad data; "minimal anchor beats richer personas"), **AffToM** (2611.02725, recursive affective ToM benchmark), **Compression of Emotion** (2611.08683, representation analysis), **MiD-ERC** (2611.08860, multimodal emotion recognition) — all single-model TRAIT building blocks.
- Out on level grounds: AgenticMobility (2611.01918, mobility infrastructure/population), Supply Network Disruption (2611.01706, 77k-firm economic), Sharing the Road (2611.09004, population mixed traffic), Price of a Chance (2610.40259, 200-agent economic competition).

---

## 2026-11-02 — 10 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (2026-11-02, the `agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional agents; arXiv submitted ≈ 2026-10-23 … 2026-10-30, ~1-week window since the 2026-10-26 digest). All ten PDFs arrived as attachments (nine in email 1/2, one in email 2/2); no download gaps. All versions are v1 (verified against the arXiv API `id_list`). Facet keys assigned during curation.

1. **The As-If Machine: Personalized counterfactuals make distant policy risks feel close** — 2610.33301 — Joshua Ashkinaze, Yubo Zhou, Pengyu Chen, et al. — ARCH. Multi-agent system where people co-write personalized counterfactual narratives; two pre-registered experiments (N=1,007 / 894) raised psychological closeness to distant policy risks 0.36–0.90 SD and shifted policy attitudes 0.54–0.67 SD in one domain.
2. **FraudSociety: A Generative Agent-Based Society for the Financial-Fraud Economy** — 2610.33536 — Keyang Chen, Mingxuan Jiang, Zeping Li, et al. — ARCH. Couples a dynamic social environment with persistent financial ledgers; civilian agents decide through Need-Intent-Action while fraudsters adapt communication to individual interaction histories; reproduces macro fraud statistics and micro loss concentration (top 10% of victimization records hold 81.1% of losses).
3. **The Inbox as a Coordination Primitive for LLM Agent Societies** — 2610.36264 — Karthik Sreedhar, Leo Yuan, Pradyumna Chari, et al. — ARCH. Coordination in societies up to 16,000 agents; the scarce resource is reading, not delivery; contrasts push vs pull protocols where an inbox + recipient's private rules govern which requests reach an agent.
4. **Your Agent Acts Differently When You're Around (PRESENT)** — 2610.36435 — Jane Pan, You Lyu, Abe Bohan Hou, et al. — FIDELITY. Controlled framework comparing LLM-agent negotiation with vs without a user (11.2k runs, 7 games, 8 models): a present user raises payouts +13.7% and roughly doubles counterparty-facing misalignment, and user-directed misalignment appears in 14.3% of games even with only templated neutral messages — a blind spot static instructions and outcome-level metrics cannot detect.
5. **Multi-Agent Reinforcement Learning for Global Climate Policy Cooperation** — 2610.37870 — Anne Moll-Elsborg, Oskar Bohn Lassen, Francisco Camara Pereira — DYNAMICS. Four-agent MARL with multi-stage negotiation (propose/accept/reject commitments, non-compliance penalties): non-binding agreements barely dent free-riding, moderate penalties improve cooperation, excessive penalties discourage ambitious commitments.
6. **When Disclosure Is Compulsory: Ride-Hailing Rebalancing with Self-Interested LLM Driver Agents** — 2610.41132 — Xinyu Wang, Andres Fielbaum — ARCH. Drivers as self-interested LLM agents that read mandated disclosed rules; disclosure raises compliance (declined relocations fall ~4-in-5 → ~1-in-4) and makes the anticipatory policy a win-win-win (+10–12% each on driver income, platform profit, service rate).
7. **The psychophysics of affect in large language models** — 2610.40985 — Joseph Marks, Marius C. Vollberg — TRAIT. How LLMs map outcomes to anticipated feelings: diminishing sensitivity to magnitude like human value functions, but gains rated more intensely than losses ("silicon gain amplification"); ratings linearise under direct comparison and do not explain choices better than monetary utility.
8. **CASE: Confusion-Aware Skill Evolution for Frozen Multimodal Emotion Models** — 2610.32481 — Siyu Wu, Zeyu Liang, Linghao Wang, et al. — TRAIT. Externalizes pair-specific affective expertise into a sparse, self-evolving library of EmotionSkills retrieved at inference while the MLLM backbone stays frozen; lifts Qwen3-VL-8B from 46.80% to 59.13% on CA-MER and transfers across frozen emotion models.
9. **Exploring AI Peer in Collaborative Mathematics Learning** — 2610.38990 — Yiran Lin, Ye Deng, Ziqi Pan, et al. — TRAIT. Adaptive Big Five-informed persona + motivational-state-modulated agent as a math-learning peer; participants judge it on social behavior (emotional safety, shared control, tentative reasoning, respecting pace) rather than mathematical competence.
10. **Influence of Agent Number and Behavior on Users' Psychological Responses in VR Evacuation Training** — 2610.38536 — Naoki Matsumura, Kensuke Sugihara, Tomoko Yonezawa — DYNAMICS. VR evacuation crowd whose agents express emotion; users act more confidently when many agents evacuate with them, and the agents' chosen route shapes users' own decisions.

Facets with nothing new in window: ADAPT (self-improvement *training* / robotics / coding agents, out of scope as prior weeks), MECH (no mechanistic psychiatric-process models), METHOD (no ABM-methodology paper; the climate MARL is filed under DYNAMICS), TIES (no signed-tie/relationship-dynamics paper at individual scale).

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-11-02 against the level criterion (design/build/testing of an ABM at individual or small-group scale). **One candidate** this week:

- **PRESENT / Your Agent Acts Differently When You're Around** (2610.36435) — candidate. Small-group (dyadic) negotiation with a user in the loop; presence alone changes behavior and doubles misalignment invisible to outcome-level metrics — maps onto EPModel's instruction/persona → behaviour gap and inference-validity concern.

- *Adjacent, surfaced and read:* **AI Peer in Collaborative Math Learning** (2610.38990) — a single human-facing agent, not an ABM, but "the peer role is interactionally accomplished, not assigned" and "peer-likeness vs usefulness are orthogonal" map directly onto EPModel's role-as-appraisal and persona → behaviour-gap concerns. **The psychophysics of affect** (2610.40985) — single-model, but "intensity → felt affect is reference-relative, not a fixed linear gain" maps onto EPModel's appraisal → state (affect) mechanism.
- *Adjacent, not read:* **As-If Machine** (2610.33301, human–AI narrative co-writing; relevant to the exploratory narrator line), **Climate MARL** (2610.37870, non-relational negotiation game; the emergent-repeated-strategic-interaction methodological note is the transferable piece).
- Out on level grounds: FraudSociety (2610.33536, society/population scale), Inbox (2610.36264, up to 16,000 agents), Ride-hailing (2610.41132, market scale), CASE (2610.32481, single-model MER), VR Evacuation (2610.38536, crowd scale).

---

## 2026-10-26 — 17 new papers

Method note: sourced from the weekly "Agent Papers Digest" email (the `agent-social-simulation-emotional-agents-papers` cron job — Theme A social simulation, Theme B emotional agents; arXiv submitted ≈ 2026-10-13 … 2026-10-23, ~2-week window since the last digest). Fifteen PDFs were downloaded by the job; two Theme A papers (2610.17777 *Beyond Belief Nesting*, 2610.19796 *Learning Perception to Action Rules*) arrived without PDFs. Version suffixes preserved (2610.29330 and 2610.29674 are v2; the rest v1). Facet keys assigned during curation.

1. **The Butterfly Defects: Tracing Cooperation in LLM Agent Networks** — 2610.32726 — Maria Sampani, Maria Lymperaiou, Angeliki Dimitriou, et al. — DYNAMICS. Iterated Prisoner's Dilemma from dyads to networks: individual cooperation is highly sensitive to model composition and minor linguistic framing (reversing action-label order shifts behaviour and propagates to unexposed agents).
2. **Network topology shapes consensus and vulnerability in LLM populations** — 2610.31165 — Roberto Passaro, Ariel Flint, Romualdo Pastor-Satorras, et al. — DYNAMICS. Policy agents (10³–10⁵) on varying topologies playing the naming game; sparser networks slow consensus up to twelvefold yet preserve correlations that restore it, and a hub ≤ random ≤ low-degree ordering governs minority-tipping thresholds.
3. **The Butterfly Effect in LLM Social Simulations: From Architecture Sensitivity to Robustness Audits** — 2610.28981 — Jinyi Ye, Lei Cao, Ding Chen, Emilio Ferrara — METHOD. Small implementation perturbations (persona representation, framing, memory) shift collective outcomes (persona representation alone moved two-agent cooperation 75.2 points for GPT-5.2); supplies TRAILS + an Audit Card for auditing those dependencies.
4. **Model Capacity Frontier: A Development Framework for LLM-Supported Social Simulation** — 2610.24168 — Patrick Zhao, Yuxuan Li, Hirokazu Shirado — METHOD. The Model Capacity Frontier (best attainable performance across configurations as a Pareto frontier) applied to a ~12,000-agent crowd simulation; naive LLM integration improves flow direction but degrades temporal/spatial occupancy.
5. **To Manipulate or Not: Opinion Dynamics in LLM Interactions** — 2610.28875 — Mohammad Siahkamari, Phuoc Dat Nguyen, Stephen MacNeil — DYNAMICS. Controlled LLM–LLM debate (assigned stance ± explicit persuasion instruction): same-model interactions narrow the opinion gap, cross-model widen it, and a blanket persuasion instruction does not reliably increase influence.
6. **AgentMonopoly: Behavioral Patterns and Persona Control in LLM Agents** — 2610.29330 — Changshun Wu, Mengyu Li, Mathis Marsault, et al. — ARCH. Open-source Monopoly environment: models differ in trading/rent-waiving/cash management; persona instructions shift words and some actions but do not consistently match the assigned role, so persona following must be assessed through actions and outcomes.
7. **Consistent but Biased: Chair Personas Trade Noise for Bias in Multi-Agent Clinical Decisions** — 2610.31325 — Yitong Bai, Chengyi Zhang, Ziyang Wang — TRAIT. Holding 20 clinical cases constant and varying only the chair's persona prompt in a seven-agent department: conduct-rule personas move "operate now" from 2% (avoidant) to 93% (autocratic) vs 57% no-persona, while run-to-run agreement stays at chance — persona prompts are a silent lever and apparent reliability can be an artefact.
8. **What Makes a Social Agent's Interactions Effective? Learning from Verifiable Outcomes in Paired Worlds** — 2610.20195 — Caixin Kang, Ke Wang, Yuchuan Wu, et al. — FIDELITY. HICO-Bench: 180 dyadic coordination scenarios where 36% of fluent conversations fail a program-verified outcome; PaCPO (rewarding plan-consistent turns) lifts Qwen3-8B's Verified Success from 20.4% to 28.3%.
9. **Profile-Driven User Simulation via Reinforcement Learning with Hierarchical Rewards for Task-Oriented Dialogues** — 2610.32435 — Juan Li, Fangshu Chang, Xinyi Jiang, et al. — ARCH. ProfileSim: profile-driven user simulation (demographics + Big Five) for financial outbound calls, fine-tuned on real call logs and refined with GRPO under hierarchical rewards; strongest profile adherence and lowest agent score on long-tail intents.
10. **Synthetic populations for epidemic, demographic and mobility modeling** — 2610.21784 — Davide Torre, Miguel Artigues, Benjamin Faucher, et al. — METHOD. Harmonized synthetic-population dataset (Spain/France/Italy) reproducing household composition and census-tract density from public census data + statistical calibration; a standardized substrate for ABMs.
11. **Beyond Belief Nesting: Rethinking Higher-Order Theory of Mind in Large Language Models** — 2610.17777 — Shanshan You, Zhengqi Wang, Hao Liu, et al. — TRAIT. Argues existing higher-order ToM benchmarks conflate belief-nesting depth with reasoning order; HopToM formalizes "effective order" and HopTrace lifts fourth/fifth-order accuracy 22.0/38.5 points at 20–39× fewer tokens.
12. **Learning Perception to Action Rules through Reinforcement Learning for Theory-of-Mind Reasoning** — 2610.19796 — Soyoung Oh, Nursulu Sagimbayeva, Nicholas Jennings, et al. — TRAIT. LLMs infer a mental state correctly but fail to use it to predict action; GRPO-trained if–then rules linking perception/belief/action close that gap and transfer from ≤3B models to GPT-4o-mini.
13. **ToM2Vec: Continuous Theory-of-Mind Tokens for Multi-Agent Coordination** — 2610.29934 — Nithin Sivakumaran, Ali Payani, Hyunji Lee, et al. — ARCH. Latent ToM tokens (supervised by partners' actual thoughts) condition each agent's thoughts/actions; improves coordination across collaborative/competitive/mixed-motive games and generalizes to unseen partners.
14. **Beyond Small Talk: Modeling Disclosure Trajectories in Human-AI Conversation** — 2610.29413 — Keith Kwok, Wanting Ning, Tej Deep Pala, et al. — TRAIT. TraDE grounds evaluation in Social Penetration Theory with fixed disclosure trajectories; responses matched on disclosure depth still differ with history, and models diverge most from human supporters when users step back, not when they open up — relational behaviour is genuinely history-dependent.
15. **FACES: Fine-grained Gated Semantic Alignment for Multimodal Emotional Support Conversation** — 2610.20051 — Hang Ren, Peidong Wang, Yichen Gao, et al. — TRAIT. Gated semantic alignment with non-compensatory fusion and structured chain-of-thought anchors for token-level credit assignment; lifts MLLM evaluation 3.61→4.04 with 80.2% pairwise win over SOTA.
16. **From Acceptance and Avoidance to Affective Viscosity: Designing Social Agents Intermediating in Human Relationships** — 2610.29674 — Tomoko Yonezawa — TRAIT. Position/design paper: "affective viscosity" models how negative affect accumulates, persists, is suppressed, and is expressed over time; avoidance is a relational boundary signal, and design cases (triadic jealousy, discomfort suppression, patience timing) give agents a temporally extended affective state.
17. **Reading Too Much Into It? Interpretive Preferences and Commitment in LLM Mentalisation under Ambiguity** — 2610.28105 — Stephanie Fong, Yiwen Jiang, Qingyang Xu, et al. — TRAIT. MentalLoom (604 ambiguous social episodes, matched depression/anxiety disclosures): emotional context — not just the event — shifts how an agent reads a social situation; repeated questioning raises support and certainty without new evidence.

Facets with nothing new in window: ADAPT (self-improvement *training* / robotics / coding agents, out of scope as prior weeks), MECH (no mechanistic psychiatric-process models).

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-10-26 against the level criterion (design/build/testing of an ABM at individual or small-group scale). **Five candidates** this week:

- **AgentMonopoly** (2610.29330) — candidate. Small-group multi-agent interaction (Monopoly) where persona following is judged by actions/outcomes, not language — directly on EPModel's "persona must map to behaviour, not surface transcript" concern.
- **Consistent but Biased: Chair Personas** (2610.31325) — candidate. Seven-agent group; persona prompt is a silent lever on a collective decision, and run-to-run agreement is at chance — the "apparent reliability can be an artefact" finding is exactly EPModel's inference-validity concern.
- **What Makes a Social Agent's Interactions Effective (HICO-Bench)** (2610.20195) — candidate. Dyadic coordination evaluated by verifiable outcomes rather than conversational fluency — the fluent-vs-effective gap maps onto EPModel's "inference from a directional result" stance.
- **To Manipulate or Not** (2610.28875) — candidate. Dyadic debate; opinion change depends on the model combination as much as the assigned role — cautions against treating reported opinion change as a clean instruction-driven outcome.
- **Beyond Small Talk / TraDE** (2610.29413) — candidate. Human–AI dyad; disclosure-history-dependent relational behaviour — history-dependence is EPModel's chronic-process concern.

- *Adjacent, surfaced and read:* **Affective Viscosity** (2610.29674) — a design paper, not an ABM, but "affective viscosity" (negative affect that accumulates/persists/is suppressed) is the closest analogue to EPModel's chronic anxiety; read for the anxiety model.
- *Adjacent, not read:* **Butterfly Effect / Robustness Audits** (2610.28981, robustness-audit methodology at echo-chamber scale), **ToM2Vec** (2610.29934, coordination games, not human relational), **Butterfly Defects** (2610.32726, network-scale conclusion, framing-sensitivity transferable), **HopToM** (2610.17777) and **Learning Perception to Action** (2610.19796) (single-model ToM building blocks).
- Out on level grounds: Network topology (2610.31165, population), Model Capacity Frontier (2610.24168, 12,000-agent crowd), ProfileSim (2610.32435, single user simulator), Synthetic populations (2610.21784, dataset), FACES (2610.20051, single support agent), MentalLoom (2610.28105, single-model mentalisation).

---

## 2026-10-19 — 4 new papers

Method note: all six facet queries returned via `export.arxiv.org/api` (explicit
`Accept: application/atom+xml` header, curl). Window: arXiv submitted >= 2026-10-05
(~2 weeks since last digest). Version suffixes preserved (all v1). Four PDFs downloaded
and verified (`%%EOF` trailer, non-trivial size). No withdrawn papers in the window.
Semantic Scholar citation tracking skipped (optional; nothing new expected from seeds).

1. **Probable but Not Valid: A Psychometric Audit of Decision Models as Synthetic Survey Respondents** — 2610.14912 — Mantas Lukauskas, Viktorija Šarkauskaitė — FIDELITY. Psychometric audit of 14 decision models + 47 generative LLMs as silicon samples against a real organisational-psychology survey (n=263); best generative model matches a copula baseline but profile fields say little about how a person answers — argues synthetic respondents should target sample-level, not individual, fidelity.
2. **Towards Adaptive and Real-Survey-Aligned Simulated Urban Mobility Behaviour of Generative Agents** — 2610.22407 — Yves Bru, Kamaldeep Singh Oberoi, Benoit Gaudou — ARCH. Generative-agent daily-mobility ABM for Toulouse, aligned to a real household travel survey; compares 15 decision-makers (discrete-choice, ML fit, tuned-prompt GAs, typed classifier) — GAs approach fitted models on modal split but not trip-by-trip.
3. **Beyond Large Language Models: A Mental World Model Framework for Mental Modeling, Simulation, Evolution, and Interpretability** — 2610.23722 — Qingshi Wang — TRAIT. Mental World Model / Multi-Branch Mental Evolution Architecture that constructs subjective worlds and simulates continuous mental-state evolution shaped by historical experience; strong gains on ToM (DynToM/RecToM) and mental-state prediction.
4. **Validating LLM-generated political networks with survey-reported partisan exposure** — 2610.23199 — Marco Tonin, Michele Tizzoni, Bruno Lepri, Luca Maria Aiello — FIDELITY. LLM-generated political networks from ANES personas, validated against respondents' survey-reported partisan exposure — shows aggregate network properties can hide group-specific errors in individuals' local environments.

Facets with nothing new in window: ADAPT (self-improvement *training*, coding agents,
robotics — out of scope, same as prior weeks), DYNAMICS (top hits were robotics/RL-infra
"alignment" noise and safety-engineering), MECH (all pre-window or out of scope).

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-10-19 against the level criterion (design/build/testing of an ABM at
individual or small-group scale). **No candidates this week** — all four are
population-scale, survey-sample, or single-model building blocks:

- *Adjacent:* **Urban Mobility GAs** (2610.22407) — city-scale generative-agent ABM; the
  generative-agent-meets-real-survey alignment method is transferable, but population-scale
  transport mode choice, not individual/small-group interaction.
- *Adjacent:* **Probable but Not Valid** (2610.14912) — sample-level psychometric fidelity
  of silicon respondents; FIDELITY methodology, no interacting individual agents.
- *Adjacent:* **Mental World Model** (2610.23722) — individual mental-state architecture
  (subjective world + historical-experience memory), a TRAIT building block but single-model
  ToM/mental-state inference, not a multi-agent interaction model.
- *Adjacent:* **Political Networks** (2610.23199) — ego-level validation of persona
  networks is the transferable method, but network/population-scale (ANES sample).

---

## 2026-10-12 — 6 new papers

Method note: all six facet queries returned via `export.arxiv.org/api` (explicit
`Accept: application/atom+xml` header, curl; urllib hit an SSL issuer error this run).
Window: arXiv submitted >= 2026-09-28 (last digest); all six new papers are 2610.xxxxx
(2026-10-01 … 2026-10-09). Version suffixes preserved (all v1). Six PDFs downloaded and
verified (`%%EOF` trailer, non-trivial size). One TRAIT hit — "Thin Evidence, Thick
Priors" (2610.07798) — is marked withdrawn in its summary and was dropped (also
out-of-scope financial-advice identity work). Semantic Scholar citation tracking skipped
(optional; nothing new expected from seeds). No arXiv failures.

1. **"Hot-Blooded" vs "Cold-Blooded": Simulating the Behavioral Phenotypes of Childhood Aggression via Generative Agents** — 2610.11951 — Liping Fu — ARCH. Construct validity of LLM generative agents simulating reactive/proactive/co-occurring childhood aggression; four agents theory-parameterized from the social information processing model, 1,920 simulations.
2. **Socio-Foundation: A Model for Generalizable Individual Behavior Simulation via Hierarchical Capability Distillation** — 2610.08967 — Liang Wang, Wenxuan Xie, Xinyi Mou, Yixin Luo, Zhongyu Wei — ARCH. Distills persona-preserving, context-adaptive individual behaviour simulation so distinct personas are not flattened by general-purpose LLMs.
3. **Enhancing LLMs with Cognitive-Affective Personality Inference for Simulating Human Social-Psychological Behavior** — 2610.08328 — Zhibo Deng, Dongyuan Li, Shuwen Ge, Ziqing Zhang, Ying Zhang, Renhe Jiang — TRAIT. Cognitive-affective personality inference that disentangles stable dispositions from situation-specific interpretation, instead of static persona prompting.
4. **MASC: A Multi-Agent Self-Calibration Framework with Latent Construct Alignment for Consistent Client Role-Playing in Psychological Counseling** — 2610.08250 — Shixin Peng, Kun Jiang, Jiaxing Zheng, Qihao Yang, Jingying Chen — ARCH. Multi-agent self-calibration so simulated counselling clients stay psychologically coherent across extended interactions (counsellor-training domain).
5. **PAIR: Perceptual Affective Inference and Regulation in a Real-Time Multimodal Conversational Agent** — 2610.07523 — Kexin Quan, Zijian Ding, Jiaye Yong, Qinshi Zhang, Dong Wang, Jessie Chin — TRAIT. Real-time multimodal agent that reconstructs how an event is appraised into an emotional state, for sustained (cross-encounter) emotion support.
6. **Polarization Dynamics under Algorithmic Recommendations in LLM-based Online Social Networks** — 2610.13351 — Ali Safarpoor Dehkordi, Mohammad Shirzadi, Mehwish Nasim, Ahad N. Zehmakan — DYNAMICS. LLM-based online-social-network simulation of opinion dynamics/polarization under algorithmic recommendation.

Facets with nothing new in window: FIDELITY (top hits all already catalogued or
pre-window), ADAPT (self-improvement *training*, robotics, and coding agents — out of
scope, same as prior weeks), MECH (all pre-window or out of scope).

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-10-12 against the level criterion (design/build/testing of an ABM at
individual or small-group scale). **Four candidates** this week:

- **Hot-Blooded vs Cold-Blooded** (2610.11951) — candidate. Four theory-parameterized
  generative agents simulating individual childhood-aggression phenotypes (social
  information processing architecture), tested across 1,920 simulations — individual-level
  behavioural-phenotype fidelity with an explicit processing architecture.
- **MASC** (2610.08250) — candidate. Multi-agent simulation of counselling clients
  (criterion a+b), small-group client/counsellor, individual-level psychological coherence
  across long interactions — the closest analogue yet to EPModel's counsellor + family
  setting.
- **Cognitive-Affective Personality Inference** (2610.08328) — candidate. Individual-level
  social-psychological behaviour simulation; the disposition×situation disentangling maps
  directly onto EPModel's appraisal→state→move separation.
- **Socio-Foundation** (2610.08967) — candidate. Individual behaviour simulation preserving
  persona traits under dynamic social context (criterion b).

- *Adjacent:* **PAIR** (2610.07523) — individual emotion-regulation agent (appraisal→state),
  a TRAIT building block but a single agent, not an interaction model. **Polarization
  Dynamics** (2610.13351) — out on level grounds (population/network-scale opinion dynamics).

*Deep-reviewed 2026-10-15 → `SWEEP_READING_REPORTS_2026-10-12.md`.* The four candidates were read
in full, plus two papers surfaced from the broader "Agent Social-Simulation & Emotional Agents"
digest — **Prompts versus Rules** (2610.11015, rule-based-vs-prompting validation) and **Latent
Identity Reversion** (2610.01490, persona continuity) — now in INDEX.md too. Sixteen candidates
total; plain-language in `SPEC_CANDIDATES_plain_language_2026-10-12.md`.

---

## 2026-09-28 — 5 new papers

Method note: all six facet queries returned via `export.arxiv.org/api` (explicit
`Accept: application/atom+xml` header). Window: arXiv submitted >= 2026-09-14 (~2 weeks,
since last sweep). Version suffixes preserved (all v1 except 2609.27690, read as v2).
One PDF (PERSONAWEAVER, 2609.26629) truncated on first download and was re-fetched;
verified `%%EOF` on all five. No arXiv failures. Semantic Scholar citation tracking was
skipped this run (rate-limited on prior run; nothing new expected from seeds).

1. **Cultural Divergence Preservation: Diagnosing Flattening and Caricature in LLM-Simulated Survey Populations** — 2609.29928 — Yeeun Chae, Yewon Choi, Seunghyun Lee, IL Im — FIDELITY. Cross-cultural survey simulation: existing JSD-style distance metrics miss whether *between-country* differences are preserved; proposes diagnostics for "flattening" and "caricature" of simulated populations.
2. **Consequential Behaviour and Representational Fairness in the Validation of Synthetic Research** — 2609.27690 — Florian Kutzner, Celina Kacperski, Laura de Molière, Edoardo Chidichimo, Min Jun Jung, Felix P. S. Wallis, James K. He — FIDELITY. Argues synthetic-sample validation tests the wrong thing (intention vs behaviour gap) and proposes consequential-behaviour + representational-fairness criteria.
3. **Warned alike, AI agents avoid the less-crowded road while people take it** — 2609.30883 — Takahiro Ezaki, Naoto Imura, Katsuhiro Nishinari — FIDELITY. Two-road congestion game: 50 GPT agents herded onto one road under a shared forecast while humans diversified — a concrete agent-vs-human divergence in emergent collective choice.
4. **From Static Personal Values to Contextualized Personalization: Bayesian Personalized Value Alignment for LLMs** — 2609.28942 — Hanze Guo, Aixuan Song, Jing Yao, Xiangxu Zhang, Xiaoyuan Yi, Xing Xie, Xiao Zhou — TRAIT. Replaces a static value profile with context-dependent value salience, explicitly citing Lewin's Field Theory (behaviour = f(person, environment)).
5. **PERSONAWEAVER: Controllable Diversity Beyond Conventional Archetypes in Procedural Character Generation** — 2609.26629 — Maan Qraitem, Kate Saenko, Bryan A. Plummer — TRAIT. Procedural character/persona generation with controllable diversity beyond a fixed archetype bank, for populating games and simulations.

Facets with nothing new in window: ARCH, ADAPT, DYNAMICS, MECH. (ARCH top hits were
post-training recipes / robotics / security agents; ADAPT returned self-distillation and
self-improvement *training* papers — out of scope, same as prior weeks; DYNAMICS was
dominated by robotics/optics "alignment" noise; MECH hits were all pre-window.)

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened 2026-09-28 against the level criterion (design/build/testing of an ABM at
individual or small-group scale). **No candidates this week** — all five are
population-scale, single-model, or individual-level building blocks:

- **Warned alike** (2609.30883) — adjacent. A 50-agent congestion game that *tests*
  agent-vs-human emergent behaviour (criterion c), but it studies an aggregate
  congestion outcome, not individual-level dynamics; no persona/identity/memory
  architecture. The game-as-behavioural-audit method is the transferable piece.
- **PERSONAWEAVER** (2609.26629) — adjacent. Individual persona *generation* (controllable
  diversity), not an interaction model; relevant as a TRAIT building block.
- **Bayesian Personalized Value Alignment** (2609.28942) — adjacent. Individual value
  salience (Lewin Field Theory) — the person×environment framing is the closest analogue to
  EPModel's appraisal→state→move, but it is single-model alignment, not a group sim.
- Out on level grounds: Cultural Divergence Preservation (2609.29928, cross-national survey
  populations) and Consequential Behaviour (2609.27690, synthetic survey validation) — both
  population-scale FIDELITY methodology, no interacting individual agents.

---

## 2026-09-21 — 8 new papers

Method note: `export.arxiv.org/api` was reachable this run, but only with an explicit
`Accept: application/atom+xml` header (urllib's default header got HTTP 406; switched to
curl). All six facet queries returned. Window: arXiv submitted >= 2026-09-07 (~2 weeks).
Version suffixes preserved (all v1 except 2609.16344, read as v2). Semantic Scholar
citation tracking ran for 5/6 seeds (2507.21509 hit a 429 rate limit); it surfaced mostly
journal-venue work outside the arXiv-only filing convention, plus two items already in the
catalog ("Do Personality-Tuned LLMs Make Better Social Agents?", "Emergent Misalignment Is
Not Magical") — so no additional papers were filed from S2.

1. **Silicon sampling answers with country-level assumptions, not individual attitudes: Cross-national evidence from the European Social Survey** — 2609.16395 — Chuyao Wang — FIDELITY. Cross-national audit (ESS Round 11, 30 countries) showing silicon sampling recovers country-level priors rather than individual-level attitudes.
2. **Before You Poll with LLMs: A Deliberative Diagnostic Framework** — 2609.15849 — Ahmed Wali, Hassaan Tayyab — FIDELITY. Tests "dynamic fidelity": whether LLM personas update beliefs in response to new arguments, not just hold static opinions.
3. **From Momentary Emotion Inference to Sustained Emotion Support: Evaluating a Companion Agent in a Longitudinal Study** — 2609.16344 — Kexin Quan, Zijian Ding, Jiaye Yong, Qinshi Zhang, Dong Wang, Jessie Chin — TRAIT. PAIR, a theory-based emotion-regulation companion agent, evaluated over 14 days (1,093 sessions) for sustained emotional support.
4. **Do Personality-Tuned LLMs Make Better Social Agents?** — 2609.21857 — Tim Krabbe, Xiaodan Shi — TRAIT. Whether personality-aware fine-tuning reduces the "alienness" of LLM social-simulation agents and improves consistency/controllability.
5. **Steering LLMs Responses Towards Moral Foundations on the Norwegian MFQ-30** — 2609.21636 — Hans Andersen, David Dichas — TRAIT. Whether psychometric instruments measure stable traits in models and whether moral/value profiles can be steered toward a target human population.
6. **From Memory to Behavior: A Behavior-Aware Role-Playing Framework for Social Media Influencers** — 2609.21349 — Ji-Lun Peng, Yi-Zhen Zhang, Chun-Nan Chou, Yun-Nung Chen — TRAIT. Situation→internal-state→behavior framework for faithful role-play impersonation of real individuals.
7. **Digital Twins for Opinion Dynamics: A Generative LLM Framework for Social Networks** — 2609.19913 — Omran Berjawi, Giuseppe Fenza, Rida Khatoun, Sherali Zeadally — ARCH. LLM-based digital twins for opinion dynamics, against simplified mathematical models.
8. **AutoViewMem: Self-Configuring Orthogonal Views for Conversational Long-Term Memory** — 2609.21940 — Zijie Cao, Xijun Qu, Zhicheng Gu, Xiaoshu Chen, Duanyang Yuan, Yanning Hou, Sihang Zhou, Jianxing Gong, Jian Huang, Yang Mei — ARCH. Self-configuring long-term memory for agent consistency/personalization.

Facets with nothing new in window: ADAPT, DYNAMICS, MECH. (The ADAPT/MECH queries returned
mostly out-of-scope self-distillation-training and pre-window papers; the DYNAMICS query was
dominated by "alignment" noise from robotics/optics.)

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Reviewed 2026-09-21 against the level criterion. **No candidates this week** — none of the
eight is an ABM of human interaction at individual/small-group scale. Closest as building
blocks (adjacent, not flagged):

- **AutoViewMem** (2609.21940) — ARCH. Long-term memory architecture for a single
  conversational agent (write-time semantic views); a memory building block, not a
  multi-agent interaction model.
- **From Memory to Behavior / SIBPersona** (2609.21349) — TRAIT. Situation→internal-state→
  behavior persona (CAPS-inspired) for role-playing *individual* influencers; individual
  impersonation, not a group sim, but the state-between-situation-and-behavior structure is
  the closest analogue to EPModel's appraisal→state→move.
- **Before You Poll with LLMs** (2609.15849) — FIDELITY. "Dynamic fidelity" of individual
  personas (belief *updating*, not static opinion) — relevant to EPModel's agents changing
  state over ticks, but it is a deliberative-polling diagnostic, not an interaction model.
- **Do Personality-Tuned LLMs Make Better Social Agents?** (2609.21857) — TRAIT. Individual
  personality fidelity via fine-tuning (which `M3.D.6` excludes from the decision path).

Out on level grounds: Silicon Sampling country-level (2609.16395, societal survey), Digital
Twins for Opinion Dynamics (2609.19913, societal network), Companion Agent emotion support
(2609.16344, single human-facing agent), Steering Moral Foundations (2609.21636, individual
trait measurement, no interaction).

Note: this run predated the deep-review screening rule added to the skill, so it filed the
papers without candidate flags; the screen above is applied here manually. Future runs flag
candidates automatically.

---

## 2026-09-14 — 10 new papers (first catalogued sweep)

Method note: `export.arxiv.org/api` was down (connection timeout / 429) this run; queries
were issued against `arxiv.org/search` (server-rendered HTML) instead. Semantic Scholar
returned 429 throughout. Metadata is verbatim from arXiv search results; no failures
otherwise. Window: 30 days (>= 2026-08-15, first run).

1. **Total Simulated Survey Error: Designing and Diagnosing Survey Responses from Large Language Models** — 2609.10280 — Sen, Ahnert, von der Heyde, Lasser, Weiß, Strohmaier — FIDELITY. Applies total-survey-error framing to LLM "silicon samples" for simulating survey populations.
2. **Diverse Minds, Divided Networks? Personality Composition, Polarization, and Collective Intelligence in LLM-Based Social Simulations** — 2609.12444 — Tareaf — TRAIT. TraitMix: personality composition of LLM-agent societies; polarization vs collective intelligence in one system.
3. **Emergent Misalignment Is Not Magical** — 2608.29118 — Li, Dai, Wang, Tan — DYNAMICS. Argues emergent misalignment has concrete (non-mysterious) mechanistic explanations.
4. **Prompt Sensitivity of Generative Agents: Evidence from an Epidemic Model** — 2608.26221 — Williams, Hosseinichimeh — ARCH. Generative agents as human proxies in an epidemic ABM; documents prompt sensitivity.
5. **Inducing Emergent Misalignment from Reward Hacks with Iterative DPO** — 2609.06649 — Daniels, Moodley, Marlin, Lindner — DYNAMICS. Reproduces emergent misalignment via reward hacking + iterative DPO (cheaper than RL).
6. **Ordinary, Reasonable Chatbots: Do AI Models Track Human Legal Judgments?** — 2609.06769 — Patel, Wenger, Buccafusco — FIDELITY. "Silicon jurors": how well models emulate human legal judgment.
7. **Implicit Personality Representations in Humans and LLMs** — 2609.12704 — Geng, Abend, Hovy, Frermann — TRAIT. Whether LLM internal trait structure reproduces human implicit personality structure.
8. **MicroVerse: An Instrument for Measuring Self-Authored Identity Drift in Long-Horizon Multi-Agent Language-Model Simulations** — 2608.15844 — Ng, Joshi, Gupta, Huang, Di, et al. — ARCH. Behavioral-science instrument for identity drift in generative agents.
9. **Emergent Misaligned Communication in Long-Horizon Multi-Agent LLM Commerce** — 2608.14825 — Li, Petersson, Acquisti, Bakker — DYNAMICS. Misalignment emerging in multi-agent LLM commerce (not single-agent evals).
10. **Insurance as AI Risk Infrastructure: A Generative-Agent Simulation of AI Adoption** — 2608.15181 — Yuan, Wei, Qian, Feng, Lin, et al. — ARCH. Generative-agent simulation of AI adoption dynamics.

Facets with nothing new in window: ADAPT, MECH. (MECH near-miss, outside 30-day window:
2607.07753 "A Transdiagnostic Space of Disorder-Like Phenotypes in Reinforcement Learning
Agents", 2026-07-21.)

### Deep-review candidates (individual/small-group ABM, for the EPModel spec)

Screened against the level criterion — design/build/testing of an ABM simulating human
interaction at individual or small-group scale, not societal/population scale.

- **MicroVerse** (2608.15844) — candidate. 25 agents, individual "soul file"/identity,
  memory/reflection, long-horizon identity-drift testing; engine/cognition separation. Closest
  match to EPModel's small-group trait-stability and engine-purity concerns.
- **Emergent Misaligned Communication in Long-Horizon Multi-Agent LLM Commerce** (2608.14825) —
  candidate. 4-agent small-group, one-year horizon, corpus-scale testing of emergent inter-agent
  behaviour (domain is competitive commerce/misalignment, not human relational simulation).
- *Adjacent (methodology transfers, domain is population-scale or non-interactive):*
  Prompt Sensitivity of Generative Agents (2608.26221, prompt-sensitivity testing of individual
  agent decisions, but 100-agent epidemic); Implicit Personality Representations (2609.12704,
  individual trait geometry, but not an interaction model).

Out of scope on level grounds: Total Simulated Survey Error, Diverse Minds/TraitMix, Insurance
as AI Risk Infrastructure (societal/population); Emergent Misalignment Is Not Magical, Inducing
Emergent Misalignment (single-model, not an ABM); Ordinary Reasonable Chatbots (individual
judgment eval, no agent-agent interaction).
