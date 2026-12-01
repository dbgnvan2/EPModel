---
tags: [model-bt, explainer]
status: current
version: 2.0
date: 2026-11-01
---

# The model, part by part

**What this document is for.** Every object, field, move, gate, invariant, clock and test in the agent model, with three things stated for each: **what it is for**, **what it does**, and **which finding in the theory it implements**, citing the chapter.

**The goal is that you can understand the whole model without reading the corpus.** Where a part has no basis in the corpus, this document says so in the same breath — that is the point of it.

Companions: [`agent_model_proposal.html`](agent_model_proposal.html) is the architecture and the argument for it; [`theory/_LEDGER.md`](theory/_LEDGER.md) is the evidence — **six corpus sources**, plus a domain-expert block. Its structure differs by source: the 22 papers are entered finding-by-finding (149), the later sources as consolidated entries that stand in for a fuller per-segment extraction alongside it. This file is the bridge. It does not argue for the design and it does not quote the source at length; it tells you what each piece is and where it came from.

---

## How to read an entry

Every part is written the same way:

> **`field_name`** — *one-line purpose* **Does:** the mechanics. **Source:** `[grade]` chapter · ledger ID — what the chapter actually says.

### The grade is the most important thing on the page

The corpus contains **no instrument, no rater procedure, no comparison group, and no number ever assigned to a person**, in any of its 22 chapters. It supports directions, orderings and mechanisms. It supports almost no magnitudes. Every numeric constant in this model is therefore invented, and the grade tells you which parts of a claim are which.

**That is a statement about Bowen's papers, not about the field.** Instruments were built later by other researchers — the Differentiation of Self Inventory is the closest attempt, and it is still not a good instrument. It supplies exactly one figure this model may check itself against, and its own failures bear on §10.1's readout warnings. See [`theory/_EXTERNAL_MEASURES.md`](theory/_EXTERNAL_MEASURES.md).

| Grade | Meaning | What you may do with it |
|---|---|---|
| **`[T]`** | **Textual.** Bowen states this, verbatim or nearly. | Implement as stated. Cite it. |
| **`[M]`** | **Mechanism.** The corpus gives the shape of the process, not its rate. | Implement the shape. Invent the rate and label it. |
| **`[D]`** | **Direction or ordering.** The corpus gives the sign, or which is larger, not by how much. | Test as a comparison between two arms. Never as a threshold. |
| **`[#]`** | **A stated quantity.** Verbatim in the source — a duration, a count, a scale point. | Usable as a calibration *target*. Check the ledger entry first: two figures previously treated this way were manufactured. |
| **`[I]`** | **Invented.** No source. A modelling decision. | Free to tune. **Must never be presented as sourced.** |
| **`[X]`** | **Contested.** The corpus disagrees with itself. | Do not implement as an absolute. See §12. |

**Three attribution grades sit alongside these**, because half the corpus is no longer Bowen's own words. They say *who said it*, not how strong it is, and a claim carries one of each kind.

| Grade | Meaning | What you may do with it |
|---|---|---|
| **`[B]`** | **Bowen.** His own writing or speech. | Attribute to Bowen. |
| **`[K]`** | **Kerr.** Bowen theory as his successor states it. | Attribute to **Kerr**, never to Bowen, unless the text quotes Bowen. |
| **`[K-ext]`** | **Kerr's extension**, by his own account — "I like to think that I may have extended the theory some." | **MUST NOT** be attributed to Bowen. Treat as one authority's proposal. |

A part carrying **`[I]`** is not a defect — the model cannot run without invented constants. A part carrying `[I]` while *claiming* a source is a defect, and that is the failure this grading exists to prevent.

### Verdicts on this page are dated

An entry's *What the criteria show* gives the verdicts as they stood on the date it names, from ad hoc runs or the
record of the time; it explains why the part was built as it is and is not the current state. The current verdict of
every `M11.C` criterion, with its mutation evidence and sweep fraction, is on `docs/version_2_status.md`, generated from
the records.

### Reading the citations

There are six corpus sources and each has its own prefix. **The prefix tells you who is speaking and what may be quoted.**

| Prefix | Source | Date | Attribution | Verbatim quotation |
|---|---|---|---|---|
| `Ch16 · L16.2` | *Family Therapy in Clinical Practice* — the 22 papers | 1957–76 | `[B]` | yes |
| `Tape 5` | 1979 Basic Video Series | 1979 | `[B]` | **no** — ASR |
| `KB04 · K04.1` | Kerr–Bowen interviews, 15 | late period | cite the **interview**, not the man | **no** — ASR |
| `FE07 · FE07.2` | *Family Evaluation*, Chs 1–10 | 1988 | `[K]` | yes |
| `FE11 · FE11.2` | *Family Evaluation*, the Epilogue | 1988 | **`[B]`** — the latest primary Bowen text | yes |
| `KS11 · KS11.2` | *Bowen Theory's Secrets* | 2019 | `[K]`, some `[K-ext]` | yes |
| `U7` | the domain expert, and cross-source resolutions | — | **not a corpus finding** | n/a |

Chapter numbers in `ChNN` are the book's, and the book is **not** in chronological order — Ch19 is one of the earliest papers, Ch12 one of the latest. Where the date matters the entry says so.

**Two cautions that apply throughout.**

**Repetition is not replication.** Nine of the 22 chapters report the same 1954–59 residential project. When two chapters agree, that is often one study reported twice. Where an entry leans on agreement across chapters, it says how many *independent settings* are behind it.

**One place in the corpus does contain independent witnesses.** *Family Evaluation*'s two halves were written without sight of each other — Bowen: "**Dr. Kerr has written a major portion of the book, without my knowledge of its content. This has been purposeful.**" So an `FE0x`/`FE11` agreement is a genuine two-witness convergence. The limit: independence of *drafting*, not of *training* — Kerr had been in Bowen's programme for twenty years.

---

## 1. Orientation — what the model is

Twelve people in one three-generation family. Each is an agent that, on every fast tick, reads what reached it, appraises it, picks one move, and emits it as an event to named recipients and witnesses. Anxiety flows along **ties**, not along a grid. From spec revision 11 it is appraised as a tie's deviation from the person's felt contact optimum, in either direction, rising more steeply the lower the receiver's functional level (§19). Ties, triangles and the family each hold their own state. Nothing about a person is computed from a lattice position.

**What it is not.** It is not a measurement instrument and cannot make dated claims about real people. It is a consistency engine for one theory: *if Bowen's account is right, what follows for a family shaped like this?* Its trustworthy output is the **difference between two arms of a counterfactual**, run over ensembles, because most of what is uncertain is shared between the arms and cancels.

### 1.1 Is it a "virtual family", like a virtual cell?

*Added 2026-10-06. **This section is method, not corpus.** The comparison is `[I]`; the claims about cell models are from the two papers cited, read at abstract and summary level only.*

Two things are called a virtual cell. **Mechanistic whole-cell models** — Karr et al., *Cell* 2012, *M. genitalium* as 28 interconnected modules built from more than 900 sources and validated against a broad range of experimental data. **AI virtual cells** — Bunne et al., *Cell* 2024, large neural networks trained on omics data to predict a cell's response to stimuli. Both are judged by how well they predict **measured** behaviour.

**Where the comparison holds.**

- **Bottom-up construction.** Twelve agents with their own state; ties, triangles and the family each hold state; family-level patterns are meant to arise from those interactions, as cell-level behaviour arises from molecular modules.
- **Experiments run inside the model.** The trustworthy output is a two-arm difference (`M0.4`, §17.1), and switching a mechanism off to see whether it is needed is admitted as a test of the model's structure (`M11.4f`) — the analogue of an in-silico knockout.
- **Synthesis from literature.** Karr assembled hundreds of sources; this model assembles six corpus sources through `_LEDGER.md`.

**Where it does not.**

1. **No measurements to calibrate against.** The corpus has no instrument, no rater procedure, no comparison group and no number assigned to a person (spec §0.5). Every constant is `[I]`. The one external figure, the DSI–anxiety correlation, **may check** an ensemble and **must not set** a parameter (`M10.C.2a`).
2. **Direction, not magnitude.** Acceptance tests assert a direction of difference (`M0.4`). A virtual cell aims at quantitative prediction.
3. **No particular real family.** `M11.F.9` forbids presenting output as being about one. Fitting parameters to a known history yields a fit, not a comparison — 60–90 free parameters against a single realisation leave the counterfactual unidentified (`M11.F.9(c)`, §17.2). Imported families run as ranges and report an envelope (`M15.D`), because initial-condition error crosses turning points and flips the sign (§17.3).
4. **One theory, checked against itself.** The acceptance suite tests agreement with Bowen's stated mechanisms, not with observed families. A cell model encodes measured biochemistry; this model encodes a theory its author wanted kept open to test (`M11.F.1`), and Bowen's objection to general-systems artifacts applies to it (`M11.F.3`).

**The accurate description** is the one above: a **consistency engine** — it can show whether Bowen's mechanisms, taken together, produce the patterns the theory claims, and which mechanism each result depends on. It cannot show that real families behave that way. The nearer analogue in cell biology is a theoretical mechanism model, used to ask whether a proposed mechanism *can* produce a pattern, rather than a predictive virtual cell. **"Virtual family" MUST NOT be used of this model without `M11.F`'s framing beside it** (`M11.F.10`), because readers will take it in the predictive sense.

**What would move it toward a virtual family.** What makes Karr's model a virtual cell is a loop: its predictions directed experiments, and those experiments identified kinetic parameters and gene functions not seen before. Each item below supplies one half of that loop or connects the two, roughly in order of how much it blocks the rest.

1. **A measure of the state variables.** The binding constraint, and not an engineering one. Basic level has no adequate instrument: estimates are "false readings" because pseudo-self is lent and borrowed (Ch17 · L17.2), and the DSI is self-report whose most central subscale failed for five years (`_EXTERNAL_MEASURES.md`). Needed: a non-self-report measure, probably of observed functioning over time — the only route Bowen says recovers level.
2. **Many families, measured repeatedly, across generations.** 60–90 free parameters against one invented family (`M10.A.2`) cannot be estimated. Many independent families with repeated measurement would allow calibrating on some and testing on others.
3. **Calibration separated from test.** `M10.B.4` already freezes constants before the acceptance suite runs. The same rule applied to real data: fit on one set of families, predict held-out families before looking at their outcomes.
4. **Comparison groups for interventions** — families that underwent a change (coaching, a cutoff, a relocation) and matched families that did not, with outcomes measured. The only way to check a counterfactual; the corpus has none (spec §0.5).
5. **Measurement precise enough to place one family.** `M15.D.4` names five turning points where initial-condition error flips the sign. Running a particular family needs its initial state measured well enough to know which side of each it is on. Until then, `M15.D`'s envelope stands.
6. **Fewer parameters, and evidence they are identifiable** — an identifiability analysis of which parameters data could pin down, and `M17.E`'s sensitivity sweeps to show which outputs survive across the rest.
7. **Then, and only then, revisit the guard rules.** `M0.4`, `M11.F.9(c)` and `M15.D` exist because 1–5 are missing. They are correctness rules, and relaxing any before that data exists makes the output wrong, not more useful.

Items 1, 2 and 4 are outside this project; they would have to come from family research. What the project can do is build the engine, run Phase E's sweeps to find which directional predictions hold across all plausible constants (item 6), and keep `M15`'s import contract right so real data has somewhere to land. That makes it a theoretical model with stated, robust predictions — the prerequisite for a virtual family, not one.

Sources: Karr J.R. et al. (2012) *Cell* 150(2):389–401, [PMC3413483](https://pmc.ncbi.nlm.nih.gov/articles/3413483); Bunne C. et al. (2024) *Cell* 187(25):7045–7063, [arXiv 2409.11654](https://arxiv.org/abs/2409.11654).

---

## 2. Objects

### 2.1 `Person`

**For:** the agent. One human being, or one external professional.

**Does:** holds a slow-moving basic level and a fast-moving functional level, two anxieties, a symptom load in three channels, a move repertoire with propensities, an inbox, and a set of beliefs that may differ from the truth. Selects exactly one move per fast tick.

**Source:** `[T]` Ch17 · L17.2 — Bowen names **two** major variables, level of self and level of anxiety, and derives everything else from them. The object is built to that constraint: two state variables, and as much as possible computed rather than stored.

### 2.2 `Relationship` — the tie

**For:** the unit of analysis. Bowen's theory is about relationships, not people, and the old engine had no place to put one.

**Does:** connects two people and carries the state of *that specific* connection — how much traffic it takes, how much unresolved intensity is bound in it, who over-functions for whom, and in which areas of joint life. Conductance is undirected; functioning balance and investment are directed.

**Source:** `[M]` Ch02, Ch03, Ch07, Ch12 — the reciprocity findings only make sense as properties of a pair. `[T]` Ch16 · L16.2 — "In any exchange, one gives up a little self to the other, who gains an equal amount." A per-person array cannot express an exchange.

### 2.3 `Triangle`

**For:** the smallest stable relationship system. Three ties with an inside pair and an outside member, and the positions shift under load.

**Does:** binds anxiety that the three ties cannot hold on their own. Holds which pair is currently inside, who is outside, how much is bound, and whether it is currently active at all.

**Source:** `[M]` Ch09 · L09.3 — tension above a threshold recruits a third; the **value of a position inverts with load** (outside is unfavoured when calm, favoured under tension); tension reroutes onto "old preestablished circuits", so a triangle needs persistent identity and activation memory. `[T]` Ch17 · L17.1 — **triangles are latent when calm**: "the system is calm and the triangles inoperative". Persistent topology is therefore stored separately from the currently-active set. *Revision 11 (§19):* the inversion, the reuse of old circuits and the quiet when calm are now **results** of two-sided appraisal and learning, asserted by spec `M11.C.42`, `M11.C.44` and `M11.C.45`; none is written as a rule. The textual claims are unchanged.

> **Scope warning.** The earliest chapters license **one distinguished primary triad** with *fixed* membership and no recruitable third, on exclusivity grounds — closeness to the child is a rivalrous good (`[M]` Ch02 · L02.6). The general, mobile, recruitable triangle arrives later. Do not read the general primitive back into the early evidence. And note Bowen calls "triangle" his "most unfortunate term" and offers no replacement (`[T]` Ch17 · L17.4).

### 2.4 `Family`

**For:** the system. Holds what belongs to no single person or tie.

**Does:** carries the undifferentiation budget and its sink allocations, the ambient societal anxiety, the access vector, the nodal-event calendar, the leadership office, the family's shared beliefs, and the multigenerational ledger.

**Source:** `[T]` Ch16 · L16.2 — "a quantitative amount of undifferentiation to be absorbed in the nuclear family". `[T]` Ch09 · L09.2 — "The system operates as if there is a certain amount of 'immaturity' to be absorbed."

> **The family is not the boundary of the system.** See §6.2 — membership is a function of anxiety, and cutoff with the families of origin is an *input*. A model closed at the household cannot compute its own driving term.

### 2.5 External agents

**For:** the counsellor, doctor, teacher, employer, close friend.

**Does:** `Person` with `role = external`, a restricted repertoire, and real ties. Occupies a real position in whatever triangle it is pulled into. It is not a service the family consumes.

**Source:** `[T]` Ch08 · L08.6 — psychiatrist, hospital, school, courts and merchants run the same projection process the mother runs; the school "had long followed the usual steps of thinking about, diagnosing, and treating the son as sick". `[T]` Ch17 · L17.3 — the observer **changes the configuration**: "the groupings were different when the therapist was not a part of the emotional responsiveness". A costless external coach models something Bowen says does not exist.

### 2.6 `Event` — the interaction record

**For:** everything that happens. Agents do not talk; they exchange typed records.

**Does:** carries sender, target(s), witnesses, move type, intensity, timestamp, **route**, **fidelity**, duration, and an `exogenous` flag. Popped in time order into inboxes; simultaneous events batch so that order within a tick cannot silently decide the outcome.

**Source:** see §8. Route, source position and per-hop fidelity are three separate findings that the original event record did not carry.

---

## 3. `Person` fields

### 3.1 `basic_level` — basic level

**For:** the slow, stable level of self. The primary modulator of everything.

**Does:** divides incoming anxiety on arrival, sets the ratio in the life-energy budget, gates which stabilising mechanisms are available, and caps the achievable range of functioning.

**Source:**
- `[#]` Ch16 · L16.1 — **0 to 100.** 0 is the lowest possible human functioning; 100 a hypothetical perfection. **The top quartile (75–100) is explicitly withdrawn as "more hypothetical than real."**
- `[#]` Ch17 · L17.2 — **~90% of people sit in the lower half**; ≤10% reach the third segment. The top profile is stated to be extrapolation, not observation.
- `[T]` Ch16 · L16.1 — the **licence, not suppression**: the emotional system *permits* the intellect its corner "as long as it does not interfere in joint decisions that affect the total life course." ⚠ **Corrected 2026-08-28 — this is a slope, not a step.** The model previously implemented "one behavioural transition, at 50". Ch16's own wording is graded: above 50 the intellect "**begins** making **a few** decisions of its own". **The licence varies continuously with level**, with the joint-decision domain lagging every other domain at every point — that ordering is the mechanism, and 50 is a label for where the description changes character. `M1.A.3`
- `[X]` The band scheme is **present in 1966, absent in 1972, present again in 1976**, and Ch21 has no regime change at 50 at all — its lower/upper transition is explicitly gradual (L21.1). **The bands are not a constant of the theory.** Ch16 is the only source for the numbers, and the scale gets *less* specified over time. Kerr 1988 gives different edges again — 0–10, >60, >70 (`FE03.5`). **This is why no band edge may be a branch point anywhere in the model** (`M1.A.3d`): the edges are descriptive labels, and two authors do not agree on them.
- **What removing the step must not do is flatten the model.** The corpus asserts real structure over the range, and it is **not monotone**: overt emotionality *peaks in the middle* (L16.4), and the upper part of 25–50 looks differentiated and is not (L10.12). The structure lives in the **shape of the functions**, never in a jump at a coordinate. `M1.A.3c`
- `[I]` The engine's old `C ∈ [10, 80]` with a linear clip has **no source**. It has no threshold, and 10 and 80 appear nowhere.

**Does not:** ⚠ **`basic_level` is not written by anything.** There is no ratchet and no per-exchange increment. It is **derived** — an estimator over `functional_level` history (§3.2a) — which is why no move, however successful, moves it directly. `M1.A.4`, `M1.A.4a`

**Two more constraints on the number, from the 2019 book:**
- `[#]` `KS05.3` — the scale **was never an instrument**: "*Many people interpreted the word scale to mean a psychological instrument… this is not the case… It is not a measurement tool. **Bowen subsequently dropped the term scale**.*" And Bowen revised the top **twice** — 90–95 in 1966, then "no higher than 60", then ~75 in 1976. A constructed family with members above 75 is outside anything the corpus describes.
- `[#]` `KS05.4` — the distribution is a **left-shifted bell**: the 50–75 band is ~**10%** of the population, ~**90%** sit below 50, and the ≤25 group is ~**20%**. Hedged in the source ("it appears as if", "estimated"); usable for construction, **never** as a calibration target.
- `[T]` `KS05.2` — a **second threshold, at 25**, of a different kind from the one at 50. Below it `basic_level` **cannot rise at all** — "*they lack the flexibility to make basic change*" — while `functional_level` still moves freely. A capacity bound on change, not a licence over decisions. `M1.A.4d`. *Corrected at spec revision 12:* the spec has no floor at a coordinate. `M1.A.4d` (revision 7) makes the capacity to raise `basic_level` **fall continuously** toward zero at the low end, and `M1.A.3` has no transition at 50. KS05.2 is read as the shape, not a threshold.

> **Two caveats that must travel with any use of this number.** Bowen *slowed* development of a clinical scale because readers wanted the scale without the concept (Ch16), then *stopped* that research entirely to prevent misuse (Ch17) — for misuse, not for invalidity. No external validation is offered anywhere in the book, and `KS11.3` confirms from 2019 that "*a computer program or questionnaire does not yet exist that can estimate a person's basic level with sufficient accuracy.*"

### 3.2 `functional_level` — functional differentiation

**For:** what the person is actually running at right now, as opposed to their basic level.

**Does:** superimposed on `basic_level`, fluctuates widely, and is **the divisor in every appraisal**. Its *variance* is itself a function of the basic level — high-`basic_level` people barely move.

**Source:**
- `[#]` Ch09 · L09.1 — the corpus's only real arithmetic: a husband functioning at **55** on strength drawn from a wife at **15**, both with a basic level of about **35**. Transfer magnitude scales **inversely** with basic level.
- `[T]` Ch09 · L09.1 — **symptoms are a threshold on the functional level, not the basic one.**
- `[T]` Ch17 · L17.2 — functional level "fluctuates widely" and its variance is set by the basic level.
- `[M]` Ch01 · L01.9 — the distinction predates the vocabulary: "mother was *really more impaired* than the daughter" while holding the adequate role.
- `[T]` `KS05.11` — "*The higher their basic level… the more consistent are people's emotional functioning… **As basic levels drop, functional levels of differentiation can rise and fall, sometimes dramatically**.*"

### 3.2a The operational decomposition — and how `basic_level` is actually obtained

**`functional_level` *is* the operational level of differentiation**, and it decomposes:

> **operational (`functional_level`) = `basic_level` (slow floor) + swing (fast)**

The **self-directed channel** (§5.2) writes the **swing** directly — a person can decide to stop or start doing something and functioning shifts at once. `basic_level` does not move. `M1.A.5a`

**`basic_level` is then an estimator over that swing's history**: an elevated mean, held at low variance, **sustained over years**, and demonstrated **across many distinct situations**. `M1.A.4a`

- This is `M1.A.5`'s stated relationship **run backwards**. High basic level ⇒ low functional variance; therefore sustained low variance at an elevated mean **is** the evidence. One relationship, not two mechanisms.
- `[T]` **The situations must be loaded, and must include nodal events.** A benign decade produces a stable elevated functional level and demonstrates nothing — without load-conditioning, **an easy life reads as differentiation**. `M1.A.4b`
- This is what separates a binder from the real thing without a special rule: `CUTOFF` produces a durable-looking calm that holds until the next nodal event, so it fails on breadth.
- `[#]` `KS05.10`, `KS11.7` — the observables and their **asymmetric** reading rules: occupation is uninformative when high but informative when **low despite opportunity**; health is read through the **adaptation**, not the diagnosis; longevity is **not** a proxy, but a long-lived generation above a dysfunctional one is *evidence of projection*; **both** tails of courtship length are informative. `M1.A.4e`
- `[T]` `KS06.8` — contexts are **not** comparable: "*In terms of solid self, one's personal life is where the rubber meets the road*", and occupational success "*is not a reliable measure*."

**As built (Phase D B6, 2026-10-11; spec `M1.A.4k`; every form `[I]`).** Once a year the slow tick reads each person's
last three years of weeks:
- **What it reads:**
  - the load-weighted mean and spread of `functional_level`;
  - how many **kinds** of nodal event reached them (a recurring stressor is one situation);
  - the load-weighted share of weeks they acted **self-directed or withheld**, which is `M1.A.4h`'s channel signal.
- **When it rises.** `basic_level` rises only if all of these hold:
  - the mean, less one spread, is above the current level;
  - at least three kinds of nodal event reached them;
  - they are not financially dependent.
- **How far:** half the gap a year, scaled by the self-directed share and by `basic_level / 100` (the falloff toward the
  bottom, `M1.A.4d`).
- **A benign window carries no load, so no evidence.** `basic_level` does not fall in D-I; falls belong with the
  child's estimator in D-II.
- **What the criteria show (2026-10-12, revision 23; ad hoc runs over 150 seeds, not yet a record):** each with three
  kinds of nodal event.
  - `M11.C.18` and `M11.C.20` pass, and each fails when the mechanism behind it is removed: the stress response, and
    the estimator reading borrowed functioning. C.20 also reports how much of its borrowed arm's scripted support a
    held position blocked (about 10%). `M11.C.33` passes; its own mutation, the slow-clock dependence gate, was not
    rerun at revision 23.
  - `M11.C.17` passed, and was proved by mutation then: removing the coach's landed contact turned it red. Coached
    people rose by +0.021 ± 0.009 points of basic level in ten years, the whole family by +0.006 ± 0.003. The effect
    is small. At revision 39 it passes in the Phase D record (`coached_rise` +0.0391 ± 0.03), but that mutant,
    `landed-contact-changes-nothing`, survives, so the pass is not proved by mutation (T-143; `docs/version_2_status.md`).
    Its passes at revisions 19 and 20 were carried by a defect, the system's adjustment stacking; at revisions 21 and 22
    it did not pass in a way that counted. At revision 44 the pull-up of a resolved I-position no longer applies when
    the coach is the mover (T-165, the owner's D5), and the row fails (`coached_rise` −0.00003 ± 0.00017, p 0.43, 150
    seeds): in 136 of the 150 seeds the two arms' coached rise is the same, so the pull-up was what carried the pass.

  Flattening the load weighting leaves C.18 and C.20 passing, so at revision 20 their mutation clauses were restated
  to the mechanisms above (owner decision, 2026-10-11; `docs/archive/implementation_plan_phase_d.md`, step 6).
- **What counts as a nodal event (revision 17).** Any major event on a person: the owner lists deaths, births,
  marriages, serious illnesses, big moves, big job changes, a child moving out or back in, and divorces. The engine's
  kinds are listed in `config/bowen/nodal_events.md`. An event counts for whom it happens to and for everyone it
  reaches.
- **A coach helps and is not required (revision 17, `M11.C.17` rewritten).** A person can rise without a coach, as
  long as their own behaviour under load shows it.
- **Stress moves functioning (revisions 18 and 19, `M1.A.5e`).** Under load, coping raises functioning and soothing
  lowers it, each scaled by basic level. Coping is a self-directed act or holding back. Soothing is distancing, cutting
  off, triangling or giving way. Functioning cannot be pushed more than 15 below basic level. A stressor weighs for its
  declared duration.
  - **Calm is relative to the person (revision 22).** Each person keeps a usual level: the mean of their excess
    anxiety over the weeks so far for the first year, then a running average over about a year. Loaded means above
    it, and the response scales with how far above; at or below it they are calm and what stress moved settles back.
    Before this, against a fixed band of 5, the Phase C family's coached pair, running 30–35 points above chronic on
    the family's own traffic, were never calm. The policy's bands and the estimator's weighting are unchanged.
  - **Displaced coping (revision 39, `M1.A.5f`).** A loaded person who takes charge of another (`OVERFUNCTION`) meets
    the load through them: the amount coping would have given the sender moves from the receiver's functioning to the
    sender's, on both stress swings, and settles back when each is calm. A receiver holding a position gives nothing,
    and the receiver's floor bounds it. A target who would refuse the act (rejection of the sender above the refusal
    threshold when the act is selected, `M1.B.3c`) is not a receiver and gives nothing (revision 41, T-146, `[I]`). What moved is also kept on
    each person's `displaced_swing`, which a child's development leaves out of the parents' term (revision 41, T-131,
    `[I]`). `[K]` `KS04.7`, `FE01.1` for the direction ("a calmer mother"; the caretaking
    and patient positions); the size, the list and the conservation are `[I]`.
  - **What the floor holds is on a ledger (revision 39, F1).** When the floor stops functioning from falling while the
    swings decay, the amount it held goes to `floor_held`, which the estimator leaves out; when calm it is shed by the
    swings' share. Without it the estimator credited floor-held functioning as the person's own. `[I]`.
- **Systems perspective is self-discovered (revisions 18 and 19, `M1.E.7`, `M4.D.1a`).**
  - **How it grows:** coaching raises it in steps. A person's own self-directed act raises it slowly, and only if it
    worked: they held their position and the tie calmed.
  - **What it does:** it opens the self-directed channel, steers away from triangling and blaming, and toward
    detriangling.
  - **The system adjusts:** when a held stance works, the other functions up. That gain is kept apart
    (`adjust_swing`) and settles back when the other is calm, as the stress-moved part does (revision 20). While they
    are loaded it holds. It is a level of at most `system_adjust_gain`, renewed while the stance keeps working, never
    stacked. The estimator leaves it out, as it leaves out borrowed functioning (owner decisions).
  - **The soothing review:** now and then a person asks whether soothing helped, and if not, it loses its appeal.
- **The estimator reads functioning without what over-functioning borrowed (revision 19).** The owner:
  "Overfunctioning is a dysfunctional behaviour — pseudo-self looks better."
  - **And with what was given way added back (revision 23).** Pseudo-self is read with its sign: the exchange shifts
    functional level in both people and leaves basic level alone, so neither the gain borrowed nor the loss lent is the
    person's own. Leaving out only the gain read the coached people about 9 points below basic level whatever they did.
  - **Nor what the floor held (revision 39).** The weekly reading is functional level less pseudo-self, less a positive
    `adjust_swing`, less `floor_held`.
- **The earlier limit is closed (revision 18).** Anxiety now moves `functional_level` through the stress response.
  A borrowed gain met with soothing fades, and the estimator no longer reads borrowed functioning.

### 3.2b Which channel raised it — and why the sign of pseudo-self flips

The **same** rise in `functional_level` means opposite things depending on what produced it. `M1.A.5c`

| Rise produced by | `functional_level` | pseudo-self | `basic_level` |
|---|---|---|---|
| **Automatic channel** — borrowing from a partner, a group, a tribe | ↑ | **↑** (borrower) / ↓ (lender) | unchanged |
| **Self-directed channel** — differentiating effort | ↑ | **↓**, converting toward solid | rises if sustained and broad |

- `[T]` `KS05.1` — "*Pseudo-self can be the basis of increasing a person's functional level of differentiation*": the aimless young man who finishes college after falling in love "*has borrowed pseudo-self from his romantic partner*"; cult members "*experience similar improvements*."
- `[T]` `KS05.1` — and it is **not pathological**: "*Everyone borrows and lends self to some degree… This is not a bad thing.*" What distinguishes it is only that **it does not survive withdrawal of the source**.
- `[I]` How the self-directed row is built (spec revision 61): in a loaded week a self-directed act's rise lowers the person's borrowed pseudo-self by the rise, at most what is borrowed, and that part becomes their own. Holding back (`WITHHOLD`) and lent pseudo-self convert nothing. The fall is logged as `pseudo_self_conversion`, the one change to total pseudo-self `M6.I.4`'s check admits. Since spec revision 62 (T-247) the people who lent it see their lent pseudo-self fall by the same amount, split in proportion to what each holds lent, in the borrower's record (one per borrower), and their functional level does not move: what they lent and did not get back becomes their own level, so the estimator no longer credits them with a loan that can never return. The check admits a conversion record's rises only as far as its falls. `M1.A.5c`
- Because the two channels leave opposite signatures, the event record has to carry **which channel selected the move** (§2.6) — otherwise neither this nor "going toward a goal versus running away from a problem" is recoverable. `M1.F.1a`

### 3.3 Chronic anxiety — **two quantities, not one**

⚠ Corrected. What was one field is now a **disposition** and a **state**.

**`programmed_reactivity`** — the disposition. Fixed in childhood from the child's own **witnessed event history**, never from a family average. `M1.A.7`. Built as `chronic_anxiety` fixed at the fixation age (`M7.B.1a`), whose parents' mean is the field term; the unwritten field of this name was removed at spec revision 61.

**`chronic_anxiety`** — the state, **derived** each slow tick from three terms: that reactivity, **the field** (the system's differentiation and current load), and **the person's functioning position**, which changes. It acts as the floor acute anxiety decays toward but never below. `M1.A.7a`

**Superseded at revision 14 for everyone past the fixation age** (owner, P5: "chronic anxiety stays fixed unless level
of differentiation goes up"; `M7.B.1`).
- **As built (Phase D B5):** chronic anxiety changes only when `basic_level` rises. It keeps its share of the distance
  to 100: `chronic × (100 − new) / (100 − old)`. It never drifts and never rises.
- **It wears on ties.** Each slow tick, a tie's conductance falls by `tie_wear_rate × mean chronic / 100` of itself, and
  each `STAY-IN-CONTACT` on the tie that year offsets a tenth of that (`M7.E.4`). Bond energy is untouched.
- Only a `STAY-IN-CONTACT` that reached the other offsets wear; one refused under `M1.B.3c` does not.

**Why the split matters:** `[T]` `KS10.2` — "*chronic anxiety is a consequence of various types of social interaction and, consequently, is **most usefully conceptualized as a property of the emotional field***", set by two processes "*not under individual control*" — the system's differentiation, and "*the person's functioning position in the system*." A model with only the fixed childhood term cannot produce a removal that helps some members and harms others, nor a reciprocity inversion, because **both act through position**.

**Source:** `[M]` Ch06 · L06.1 — the load variable is **directed parental attention**, and pointedly not parenting *content*: the problem is created "just as surely by a project that was psychologically correct as by one that was psychopathological." `[M]` Ch18 · L18.2 — symptom onset depends on **chronicity, not instantaneous level**: "Any unit can recover from periodic panic or overloads, but when the panic becomes chronic one or more of the individual units can collapse." That requires an **integrator, not a threshold test**. `[I]` Fixing it at age 10 specifically is a modelling decision; the corpus says childhood.

### 3.4 `A` — acute anxiety

**For:** the fast state. What moves on the weekly clock.

**Does:** raised by each incoming event by `intensity × conductance / `functional_level``; decays toward the chronic floor; also takes a **standing load** from every tie each tick whether or not anything happened (§7.2). *Revision 11 (§19):* the event term is now the change in the tie's deviation from the person's felt contact optimum, on either side (spec `M4.C.1`–`M4.C.1b`), and the standing load is the "too little" side of the same function (`M4.C.1c`). The form above is revision 10's and is what Phase B built. When the chronic floor has risen above the acute level, consolidation lifts the acute level to it; since spec revision 59 that lift is logged as its own source, `acute_floor`, not as decay (`M6.4`, T-219 (1)).

**Source:** `[T]` Ch18 · L18.2 — all patterns intensify with anxiety and **vanish when calm**. `[M]` Ch01 · L01.1 — transfer is "almost quantitative": the source's anxiety measurably falls as the recipient's symptom rises.

> **Anxiety gates information.** Above threshold, content is not heard, only defended against (`[M]` Ch18 · L18.2). Appraisal needs a gain function, not just a summation.

### 3.5 Reactivity — **derived, not stored**

**For:** how sharply this person responds. It is *not* a field.

**Does:** computed from level of self and level of anxiety at the point of use.

**Source:** `[T]` Ch17 · L17.2 — Bowen names **two** major variables and derives reactivity from them: "the lower the level of self, the more reactive." The old engine's `TX` column is a third stored state the theory does not have.

### 3.6 `outside_ness` — the efficacy gate

**For:** the hidden state that decides whether a differentiating move lands or backfires. Distinct from basic level.

**Does:** multiplies the effect of `I-POSITION` and `STAY-IN-CONTACT`. Below threshold, an identical technique is received as either empty words or an attack.

**Does not:** it is not raised by doing the move. It has three inputs at three time scales:
1. **Private rehearsal** of one's own charged material until anger is impossible — fast, move-scoped.
2. **The observation/control ratchet** — "Observation is not possible until one can control one's reactions sufficiently to be able to observe… which in turn, in a series of slow steps, allows for better observation." Slow, self-reinforcing.
3. **Practice on a peripheral emotional system** — a work system, an extended family. Medium.

**Source:** `[T]` Ch21 · L21.2 — "either hollow meaningless words or a hostile assault on the system, **and an emotional system knows the difference**."

**Does not:** ⚠ **it is not a scalar.** `outside_ness` is **two-dimensional** — **outward impingement** (acting on the other) and **inward impingement** (being acted on by the other) — and the differentiated position is **both low**. `M1.A.9a`

The definition is a **conjunction of two negatives**:

> *Be for self without being **selfish**. Be for other without being **selfless**.* — Kerr, *Family Evaluation* (1988); `[K]` `FE03.1`

**On this citation.** Until 2026-08-26 the project held this formulation only at second hand, through Kerr in 2019 quoting himself citing Kerr & Bowen 1988 (`KS24.4`). The primary is now read, and it is stronger than the paraphrase — it **names and pairs both counterfeits**:

> "**Both 'rugged individualism' and obligatory conformity are strongly influenced by the togetherness force. The 'rugged individualist' operates as much in reaction to others as the compliant person.** … **He has trouble being an 'individual' without permanently disrupting his relationships with others. The compliant person has difficulty maintaining his relationships with others without giving up his 'individuality.' Rugged individualism and compliance, therefore, are two sides of the same coin.**" `[K]` `FE03.1`

That is the fixture test 15 needs: two counterfeits at **equal magnitude of the same force**, separated only by direction. And the failures are defined by what each **cannot do** — the declarer cannot hold a position without rupturing the tie; the accommodator cannot hold the tie without dropping the position — which makes the detector a 2×2 over *(position held?, tie intact?)* rather than a threshold on a hidden state.

| Axis | Kerr's term | How it looks |
|---|---|---|
| Outward impingement | "**selfish**" | forceful, dogmatic, encroaching — the grotesque form that overrides others by force |
| Inward impingement | "**unselfish**" | pleasing, placating, accommodating; hears the other as critical |

- `[T]` `KB12` · K12.3 — in the KB12 interview, a highly differentiated person takes an I-position without going on the attack or on the defensive toward the other, so the manner in which an I-position is taken gives a fairly good indication of how well the person taking it functions.
- `[T]` `KS07.3` — **both are the same failure**, and Kerr warns why a single score is dangerous rather than merely imprecise: "*If the selfish and unselfish terms are thought of as character traits rather than as polar opposite positions produced by a reciprocal process, **it is almost impossible not to view the 'unselfish' partner as a victim and the 'selfish' partner as the culprit**.*"
- The **inward** axis has a **perception-side** readout available *before any move is emitted*: hearing the other as critical is itself the evidence. Cheaper and harder to game than anything read off the emitted act. `M4.C.5`
- The counterfeit detector **must report which axis failed** — the forceful declarer and the compliant accommodator need **opposite** corrections. `M5.F.2b`

> This field is the model's implementation of **C10**, the corpus's cleanest cross-chapter convergence: *an act's identity depends on the actor's hidden state, not on the act.* Five chapters, four independent settings. See §5.6.

### 3.6a `systems_perspective` — the mode of thinking

**For:** whether the differentiating move is **comprehensible to the agent at all**. Graded, `[M]` — mechanism sourced, magnitudes invented. `M1.A.18`

**Does:** gates the **differentiating path only** — move quality (§5.6), engagement with a loaded tie, and therefore the estimator's capacity to rise.

**Does not:** ⚠ **it does not gate `functional_level`.** An agent with none can function well across a whole life, and **most agents in any population have essentially none**. Systems thinking is *rare*; functioning is *common*; the model reproduces both. `M1.A.18c`

**Why it exists.** The KB10 interview names **three** main variables for societal process: first, how people think (what one sees varies with the mind doing the observing, and systems thinking gives the wider view); second, differentiation of self; third, how intense anxiety runs, with more anxiety bringing more societal problems and regression (`KB10` · K10.1). The three societal dials are drivers of the **third** only. This is the individual-level representation of the **first**.

**How it moves:**
- **Rises** only on a *landed* external contact, conditioned on the agent's binders failing. Never spontaneously, never as a reinforcement target. Four forms of landed contact — specifics, category, **non-participation**, and **delayed self-observation**. `M1.E.7`, `M1.E.7c`
- **Falls** with acute anxiety. Polarity capture is a **loss** in someone who had it. `M4.C.4`
- **Rate of change** coupled to `basic_level` — the KB07 interview loosely likens undifferentiation to a setting agent that keeps a person's thinking fixed; if that can be broken up, the thinking can change faster (`KB07` · K07.3). `M1.A.18b` (a rate since revision 9; this line said ceiling until revision 12)
- **Per-person, attenuated per tie.** Not a per-tie variable: one capacity that **fails at the highest load**. Kerr taught the reciprocity idea for twenty-five years before seeing it in his own marriage. `M1.A.18d`. `[M]` Since spec revision 61, the loaded-tie gate (`M4.D.3b`) and how much of an `I-POSITION` comes out as a demand (`M5.F.4`) read the perspective as it holds on the target's tie, not the held value.

**Readout:** blame — and it is two-sided **twice over**: blame *or* praise, and blame of **others** *or* of **self**. "*Blaming others and blaming oneself are the enemies of gaining a systems perspective.*" `M1.A.18a`, `KS00.2`

**Not additive with cause-and-effect thinking.** Partial acquisition is a liability, not a partial benefit — "*the people who make the most progress are those who **stop mixing theories**… flip-flopping in highly anxious situations.*" `KS18.6`

### 3.7 `life_energy` — the per-person budget

**For:** the second conservation law. The cost side of the differentiating move.

**Does:** a zero-sum allocation between **relationship-seeking** and **goal-directed** activity. The ratio is set by scale level. At the bottom of the scale the budget is empty. Taking a differentiating step **debits the tie** — the step "detracts from the former energy devoted to the system, especially to the important other."

**Source:** `[T]` Ch10 · L10.11 — stated four times in one chapter.

> **This is the mechanism of the change-back reaction.** The reaction ladder (§5.5) is the surface; the withdrawal of energy the other was receiving is the cause. It also explains why symptom relief opposes progress without needing a separate mechanism for it. It was the largest single omission of the first reading of the corpus.

### 3.8 `involvement_weight` — recomputed every tick

**For:** deciding who is currently *in* the emotional system. Not a roster.

**Does:** a continuous per-agent weight, recomputed each tick from load and involvement. Membership is a **thresholded readout** of it, never a set operation.

**Source:** `[T]` Ch07 · L07.1 — calm, the mass includes only a few most-involved members; under stress the fusion extends to multiple extended-family members "and even nonrelatives", and "**live-in servants can be more emotionally fused into the family emotional system than certain blood relatives**." `[M]` Ch17 · L17.1 — the full cascade: twosome → triangle → interlocking triangles, with the displaced member becoming *emotionally inactive* → neighbours, schools, agencies, courts → **reversion to the original triangle on subsidence.**

### 3.9 `symptom_load[3]` — physical, **mental**, social

**For:** the model's dependent variable. The interesting prediction is not *whether* but **in whom**.

**Does:** accumulates from the load routed to this person; crossing threshold emits an endogenous event. The three channels are **substitutable** — the same deficit presents interchangeably as physical illness, mental illness, or social dysfunction.

**On the name.** The third channel was *emotional*; it is **mental** on the author's own proposal — "*the symptoms manifest in aberrant cerebral cortical processes, but the core of the symptom-generating force is the subcortical emotional system*" (`[K-ext]` `KS23.11`). Under `M1.A.0` **everything** in this model is emotional, so *emotional* as a channel name was a collision. ⚠ **The source is graded `[K-ext]`** — it comes from the 2019 book's *unidisease* chapter, which its author states he cannot prove — so the **rename** is adopted on the argument, which stands on its own, and **nothing else from that chapter is.**

**A second axis crosses the three:** physical and mental **internalise**; social **externalises**. That is what makes "curing the symptom raises conflict" and its inverse — depression lifting as a couple starts fighting — the same mechanism rather than two. `M1.A.11a`, `KS10.5`

**The three channels also protect one another.** They are not just substitutable at the point of onset: **occupancy of one lowers the hazard on the other two** — reciprocal functioning inside a single person, the same shape §4 gives a dyad. So a person already carrying one symptom is protected against a second, which is why channel-switching shows up as an *event* rather than as accumulation. `[T]` `FE01.6`, `FE05.8`; `M7.D.2c`

**Which channel is exogenous.** ✅ **Settled 2026-08-27; this paragraph was provisional and is now decided.** Constitution sets the **channel prior**; level sets the **amplitude and sign** — "*genes would be seen as perhaps having a role in **whether** the chronic anxiety plays out as schizophrenia rather than some other clinical dysfunction*", and "*certain predispositions can become **assets or liabilities**, depending on the degree of family anxiety*." `M1.A.11b`

**But the prior moves, and Kerr 1988 says so plainly.** "*Genes are an important influence on the type of symptom that develops, but **learning based on childhood experience appears to be the most important influence on the category of clinical dysfunction (physical, emotional, social) that develops**.*" `[K]` `FE08.3`. He names the relational determinant too: the category tracks "*what others in the system focus on in that individual when they get anxious*" — which is a **belief** quantity, and therefore §9.5's layer (`M9`).

**Three terms, in this order.** The constitutional assignment is the **prior**; a **family-focus term** can shift the expressed channel away from it; and a **constitutional-strength term** can override the shift — the override is Kerr's own: "*Genetic predisposition to a disease… can be **strong enough to override relationship programming**.*" A model in which the channel is purely constitutional, or purely relational, is wrong in both directions. `M1.A.11c`

**And the limit on it.** `FE09.1` decomposes the whole thing — **constellation → ripeness; learning → category; constitution → specific symptom**. So only the **category** moves. The *specific symptom within a channel* stays constitutional and the relational term does not touch it: the family's focus can make a person a physical carrier, but not give them one disease rather than another. *Corrected at spec revision 12:* spec revision 9 withdrew this exclusivity (`M1.A.11c`): learning can reach both levels. The paragraph above records the earlier reading.

**Source:** `[T]` Ch07 · L07.2 — the habitual giver-in reaches "no-self" and is incapacitated by one of the three; the chronic illness "seems to absorb the ego deficit between them". `[T]` Ch08 · L08.3 — the three present interchangeably.

> **The symptom feeds back negatively onto family tension.** The marriage stays harmonious "as long as the disabled spouse does not recover" (`[T]` Ch07 · L07.2). So curing a symptom without changing the deficit must **raise** tension. See test 12 (§11).

> ⚠ **And the system locks in around it.** Once a member carries the load, **family anxiety falls**, producing a stable configuration that **resists the symptom's removal**: "*a family can stabilize somewhat around the presence of a symptom, **which fosters it becoming chronic**.*" `M7.D.2a`, `KS23.1`
>
> **That one requirement produces three observed behaviours as consequences** — chronicity with no pathology anywhere; relapse when a symptom is cured without changing the deficit; and family **relief** when the symptomatic member is removed. Removal therefore has **opposite-signed** effects on different members, keyed to position: when Gary Gilmore went to reform school family tension dropped and **only his mother** wanted him back. `M7.D.2b`
>
> ⚠ **The lock-in curve turns over, and this amends the above.** As stated, the stabilising effect grows without limit, so a severe enough symptom would be maximally stabilising. Three independent statements say otherwise: past a severity threshold the symptom **destabilises** the very configuration it was holding up, and removal then brings relief rather than resistance. **That is what reconciles resistance-to-removal with relief-on-removal** — they are the same curve on either side of the turn, not two mechanisms. `[T]` `FE03.9`, `FE07.15`; `M7.D.2d`. Test 22 must assert **both limbs**; a test written only on the rising limb passes a monotone implementation.

**How it is built (Phase D B7, spec revision 24, 2026-10-12; Claude's recommendation, approved by the owner 2026-10-16).**
- **What feeds a symptom** `[I]`: the excess above the person's own usual level, not above the chronic floor
  (`M4.C.3a`, amended). Measured above the floor, the family's own traffic held everyone 15–35 points up, so every
  person carried an active symptom from the first weeks of every run. It is still time above a floor, not peak.
- **Which channel** `[I]`: the prior, unless what the family focuses on in the person outweighs it
  (`constitution_strength`, 0.5 by default; 1 overrides any focus). What writes the focus from the family's attention
  is a belief, built with `M9.6` (B8); until then a scenario sets it. `M1.A.11c`
- **Protection** `[I]`: load in the other channels divides what enters this one. `M7.D.2c`
- **Lock-in and its turn** `[I]`: while a symptom is active and below its turn, each partner gives part of their excess
  above usual to the symptom's hold (`symptom_bound`). Past the turn the hold goes back, and the bearer's own excess
  spills to the partners too. When the symptom ends, or is remitted, the whole hold goes back. Removal stops it either
  way. No rule writes resistance to removal or relief on it; they follow from the curve. `M7.D.2a`, `M7.D.2d`
  What goes back is split by the bond energy of the bearer's interactive ties to living family members, so a parent
  takes more than a sibling and the coach nothing (G2, 2026-10-22, `[I]`; §11.5). An onset is also an illness: the
  bearer and the family take the scale's loads for it (`M7.D.1a`, §11.5).
- **Lock-in lengthens the symptom** (revision 65, T-057, `M7.D.2e`): while the hold is positive, the bearer's active
  channels leak more slowly, by `(1 − s)`. Nothing is added to the load, so the load cannot climb past what the
  integrand supplies; feeding the hold into the integrator instead made every bearer climb to the turn. `[K]` `[D]`
  (`KS23.1`: a family that stabilises around a symptom fosters it becoming chronic); form `[I]`.
- **Removal by tolerance** `[I]`: a member whose excess above usual passes their declared tolerance removes the member
  carrying the most active symptom load. It reads the others, not the bearer's severity, and is suppressed while
  decision ownership is held outside the family. `M7.D.4`
- **What the criteria show** (ad hoc, not yet a record): `M11.C.30`, `M11.C.22` (both limbs, against removing the
  same member with no symptom), `M11.C.31` and `M11.C.11` pass; about half of C.11's direction is the removed member's symptom hold, released on their return. `M11.C.12` fails: released anxiety raises the other
  spouse's excess, but in this engine more anxiety does not select conflict in particular
  (`docs/archive/implementation_plan_phase_d.md`, step 7).

### 3.10 `structural_importance`

**For:** how much the system is disturbed if this person is lost. Separate from how well they are functioning, and separate from how much they are grieved.

**Does:** scales the shock wave on a death or removal. Three tiers only.

**Source:** `[D]` Ch15 · L15.3 — Bowen gives **three tiers** (shock-wave-likely / neutral / relief) with an **unranked** list inside the top tier, plus two pairwise relations: central > shadow grandmother, and dysfunction that was *load-bearing* produces a wave where ordinary dysfunction does not. A burdensome, non-critical member's death is followed by **improved** family functioning; suicide produces prolonged grief but a **minor** wave.

> **The seven-rung severity ladder is not Bowen's.** It was assembled on the first reading, and the grandmother pair was silently reordered so it would descend. Three tiers is what can be calibrated; anything finer is invention. **Grief magnitude and system-disturbance magnitude are separate output channels.**

### 3.11 `sibling_position` — static data, **derived position**

**For:** static **birth-order** data. One of Bowen's named concepts.

**Does:** ⚠ **nothing directly.** The propensity vector reads a **derived `functional_sibling_position`**, computed from observed functioning — because the projection process can make a younger son "*a **functional oldest**.*" `M1.A.14`, `M1.A.14a`

> **The general rule, of which this is the second instance** (`structural_importance` was the first): **no positional attribute the model acts on is read from a role label or from birth order. Every one is derived from observed function.** Labels are static data; positions are computed. `M1.A.14b`

**Does not:** it is **not an additive offset**. Each position carries **both** an adaptive and a maladaptive expression, and `basic_level` selects which — "*An **immature** older brother of brothers is likely to be overly controlling and dogmatic… A **mature** older brother of brothers can be a very effective and responsible leader.*" A **gating** relationship, not additive. `M1.A.14c`

**Source:** `[T]` Ch21 · L21.5 — fifth of the six named concepts. `[T]` `KS12.1` — ⚠ **the effect is not constant across the scale.** Bowen "*qualified his thoughts about Toman's profiles by saying that they accurately describe people **at the midrange***", and "*a poorly differentiated oldest brother may exhibit **very few** characteristics of an oldest profile.*" It peaks mid-scale and attenuates at both ends: the low end is stated `[T]`; the high end is `[D]`, read from `KS12.5` (maturity selects a position's assets), not stated. **This repaired the acceptance test that had been flagged as near-unfalsifiable** — it is now a three-arm mid-peak comparison needing no invented effect size. `[#]` `KS12.10` — Toman estimated 10–25% of personality; **Bowen theory explicitly declines the figure**, so it must not enter the model.

**Suppressed, not erased, at the low end:** six patients on a locked ward who responded to a fire "*were the oldest children in their families*". Position effects are suppressed by anxiety in the **relational** domain and re-emerge on an unambiguous **task** demand. `[D]`, n≈6, no control. `M1.A.14d`

### 3.12 `financially_dependent` — a gate, not a stock

**For:** the one place a material variable earns its keep.

**Does:** a hard precondition on the differentiating move. When set, the move fails.

**Source:** `[T]` Ch10 · L10.11a — the chapter's **only absolute**: a differentiating move by a financially dependent person "has never been successful".

> **There is no `M` column.** No per-person material stock exists anywhere in 22 chapters, and the one workplace chapter sets tie weight by emotional importance **explicitly not by economic relation** (Ch20 · L20). What the corpus supports is resources as **preconditions and capacities** — this gate, Ch13's family-level "ability to provide material demands", Ch15's poverty gating the *form* of contact, Ch18's four hits. Never a stock whose depletion causes death.

### 3.13 `beliefs`

**For:** what this person holds to be true, which the model must allow to differ from what is true.

**Does:** see §9.

---

## 4. `Relationship` fields

### 4.1 `conductance` (`g`)

**For:** how much of a sender's anxiety arrives. The `friction` term, made a property of the specific tie.

**Does:** multiplies intensity on delivery. Undirected.

**Source:** `[M]` Ch01 · L01.1 — transfer is a quantity with a location. `[I]` The values are invented.

> **Conductance must not decay with distance or contact frequency.** See §4.3.

### 4.2 `bond_energy`

**For:** the unresolved intensity still bound in the tie. **Not** the same as contact — this is the field that tells a rupture from a resolved distance, which is the most consequential discrimination in this part of the theory.

**Does:** four states the model must keep distinguishable:

| Tie state | Events | Bond energy |
|---|---|---|
| Cut off | none | high |
| Distant | few | moderate |
| Genuinely resolved, low contact | few | **low** |
| Open conflict | many | high |

Feeds the standing load (§7.2) every tick whether or not anything happened.

**Source:** `[T]` Ch02 · L02.7 — the earliest and most direct: "**The surface distance controls a deeper interdependence on each other.**" Distance is a *regulator over an undiminished coupling*, not an attenuation of it. `[T]` Ch10 · L10.5 — silence, withdrawal and cutoff are moves **inside** the system, never exits; the runaway fuses into a new family and reproduces the pattern.

### 4.3 Why coupling does not decay — and the correction to how it persists

**Source:** `[T]` Ch08 · L08.2 — "If the threesome is reunited, the old emotional fusion of the triad is immediately operative again", with the member institutionalised as a permanent ward of the state.

> **The mechanism is not a slow-decaying edge on an isolated node.** It is **substitution on both sides**: the separated one lives away "in dependent attachments that do not involve the parents", the parents "borrow self from outside themselves and project their inadequacies to others", and "any long-term separation from parents is accomplished only by finding a new family ego mass to which they can append themselves." **Nobody is uncoupled.** Separation is **edge-rewiring with the old edge dormant**.
>
> What this licenses is a **zero re-activation latency on reunion** — a different parameter from a decay rate. It is also hedged ("it *appears* impossible"), gives no separation duration, and is scoped to *severe* cases; the next paragraph says differentiation "does occur" in less severe families.

**What is forbidden:** any distance- or contact-frequency-based conductance term. **Access gates which moves are available; it does not attenuate coupling strength.**

### 4.4 `functioning_balance` — directed, bistable, held per area

**For:** who is over-functioning for whom. One anti-symmetric coupling with no stable midpoint.

**Does:**
- Both parties are equally immature; whoever **decides** becomes the overadequate one and the other helpless. `[T]` Ch03, Ch04 · L03.1, L04.3 — explicitly "functioning states and not fixed states".
- **Either party can occupy either pole.** The same woman held opposite poles in two marriages.
- **Neither can find the middle.** Deciding reads as dominating, yielding as submitting — which is why these families avoid all decisions. `[T]` Ch05 · L05.3.
- **The flip is relative and immediate.** The pole flips when the inadequate one's self-assertion is "**greater than**" the other's aggression and domination — a comparison, not a threshold — and it holds only if the mover sustains it through the counter-reaction. `[T]` Ch03 · L03.1.
- **It is held per area of joint activity**, and "reducing the areas of joint activity" (father to business, mother to home) operates on the **same variable** — lowering anxiety while leaving the reciprocity untouched.
- **The assignment hardens with time in configuration.** `[M]` Ch05, Ch12 · L05.3, L12.1.
- **Reversal is direction-asymmetric:** far easier to tone down a "marked" overfunctioner than to raise a "marked" dysfunctioner. `[D]` Ch12 · L12.1 — and note Bowen explicitly withholds the reason. The organ analogy grounds the *duration* hysteresis, not this.

**Revision 27 (2026-10-12; Claude's recommendation, approved by the owner 2026-10-16): a borrowed rise settles back.** When a pair
who have over- and under-functioned for each other stop for eight weeks, what the one taking charge borrowed moves
back to the other a little each week, conserved `[I]`. Pseudo-self does not move between people who never exchanged; since revision 65 what moves back is a share of what the tie's loan ledger says is owed, so a starting swing is no loan (T-251). Dissolve a discrepant pair and the discrepancy reverses (`M11.C.24`, the whisper of
nature, passes ad hoc).

**Revision 31 (2026-10-16; the owner's form): a collapsed over-functioner takes less.** What the one taking charge takes
in an exchange is scaled by their own room above the stress floor: all of it at or above their basic level, a third at
10 points below, nothing at the floor `[I]` (`M6.I.4`). It mirrors the floor that already stops the one giving way
from going below it. It was added so that a collapse of the over-functioners reaches the exchange (`M11.C.21`, which
still failed: the child in that arm had already lent down to its own floor, so there was nothing more for it to keep; the
owner reclassified it as a composite on 2026-10-17 and accepted its failure as a finding. It passes at revision 41,
when `M6.I.4a`'s return first sees the collapse; see below).
What the rule did change: it turned the twelve-person family's `M11.C.2` from fail to pass (the child the parents focus
on carries more symptom load; the two children it compares differ in birth order and starting state too, so the pass is not separated
from that difference, spec revision 51, T-195; with which child is picked held, no direction is detected over the three children, and
between the two younger ones one remains at the edge of detection, T-197, spec revision 52), and it turned `M11.C.22`'s mild-removal limb and `M11.C.17`'s weak coached rise from
pass to fail. With the rule removed, each run gives its earlier number exactly. The owner kept it on 2026-10-17 and
accepted `M11.C.22`'s failure for now.

- **Lent functioning returns when the taker's capacity falls (revision 39, `M6.I.4a`).** The share of borrowed
  pseudo-self equal to the share of room above the floor lost goes back to the lenders, conserved. `[I]`, the owner's
  D19. What a cap stops, or what has no lender to go to, stays with the taker and is logged as
  `pseudo_self_unreturned` (revision 64, T-134). The lenders are read from each tie's loan ledger (`lent`), written by
  `M6.I.4`'s exchange, so a starting swing is no loan and neither returns nor is converted as one (revision 65,
  T-251, `[I]`). The week's start is the person's level at the end of the previous week, so a fall made between two weeks, as
  `M11.C.21`'s scripted collapse is, counts in the next week (revision 41, T-145, `[I]`). `M11.C.21` reads the rise
  from the end of the week before the collapse, so the return counts; regenerated at revision 41 it passes (the
  child's rise +0.271 ± 0.32, p 0.0139, 100 seeds), where at revision 40 it failed (−0.04 ± 0.44): before T-145 no week
  held the collapse, so nothing returned. That pass rested on the arm's design: the parents' scripted over-functioning
  toward the child went on after their collapse. At revision 44 the scripted acts end at the collapse in both arms
  (T-161 (b), the owner's D4), so what the parents do after it is their own policy's, and the row fails (−0.72 ± 1.09,
  p 0.94, 100 seeds).

> Implement as a **switch with hysteresis, indexed per area** — not a linear scalar and not a personal trait. The old engine's `functioning_balance` is close in name and wrong in shape.
>
> **Six chapters carry this, across about four independent settings** — the corpus's second-strongest convergence. Ch07 is *not* one of them: sixteen of its propositions rewrite Ch06's near-verbatim.

### 4.5 `investment` — directed, and **valence-blind**

**For:** share of thought occupied by the target. The quantity the parental seesaw runs on.

**Does:** traded across targets, zero-sum across a person's ties, with the marital tie load-bearing rather than one tie among equals.

**Source:** `[T]` Ch04 · L04.7 — defined in text: "the thoughts of both, **whether positive or negative**, are largely invested in each other."

> **Conflict-laden preoccupation is HIGH investment.** Any implementation deriving investment from warmth or agreement **inverts the sign on exactly the families this model is about.** It is also an inference by observers — not self-report, not time spent, no instrument.

**The seesaw is a conjunction, not a difference.** `[T]` Ch04 · L04.1 — "more invested in each other than **either** was in the patient" / "when **either** parent became more invested…". It is a **min over both parents**, and **one parent alone drives the regression**. A difference form lets a strong marriage mask a defecting parent.

### 4.6 `taboo_set` — growing **by default**, but reversible

**For:** the mechanism behind scope reduction.

**Does:** subjects are withdrawn from a tie, and growth is the **default** — each party learns what makes the other anxious and stops raising it, which is how communication between spouses starts to shut down (1979 Tape 6).

**Does not:** ⚠ **it is not monotone.** Growth is a default, not a law. **In Tape 6 Bowen says that raising a taboo subject on purpose, provided one can keep one's own anxious reaction to the other in check, can desensitize the reflex as a whole**, and wishes people knew it; he adds that the response works like any other reflex, and that by the time a couple seeks help, repairing it is beyond what they can do alone. It is the differentiating move applied to a single topic, carrying the same gates as any other. `M1.B.10a`

**The opposite pole is defined too.** An "open relationship" is one with an **empty** taboo set — "*both parties are able to communicate their innermost thoughts and feelings without fear of hurting the other person*" — and it is **health-promoting for both**, not merely neutral. Bowen names only four contexts where it naturally occurs: the early mother–infant relationship, courtship, a psychoanalytic relationship, and a fantasied relationship. Three of the four are transient or artificial, which is why growth is the default. `KS04.10`

**Source:** `[T]` Ch10 · L10.8. `[T]` 1979 Tape 6 — the reversal, and the self-control condition on it.

### 4.7 `latency` — transfer delay, per edge

**For:** the corpus's clearest statement that events do not all arrive at once.

**Does:** delays delivery on this specific tie.

**Source:** `[#]` Ch01 · L01.1 — stated latencies differ by edge: mother→patient "very soon", mother→younger son "**within hours**", patient's gains→mother's physical illness over **months**.

> Neither the old engine nor the first draft of the proposal had this — every event arrived within one tick.

### 4.8 `cutoff_flag`

**For:** marking the tie as cut off.

**Does:** stops interaction; leaves bond energy high; raises system tension.

**As built from Phase D (B4, spec `M1.B.3c`, owner decision P1, 2026-10-10):** a cutoff is **rejection, not
severing**. The tie stays open. Each member holds a `rejection` in [0, 1]; the tie is cut while either holds any, and stays cut after both have let
it go, until a positive contact reopens it (`M1.B.3c` as amended at revision 36).
- A `CUTOFF` raises the sender's rejection and clears their own felt impingement at once.
- While a person rejects the other, what the other sends them is **refused**:
  - it does not reach them;
  - their rejection rises;
  - the sender bears the cost as acute anxiety.
- `REDUCE_CUTOFF` is the one move the cutter accepts. It lowers both members' rejection. The tie leaves `CUT_OFF` only on
  a positive contact with no rejection held, and returns to the state it had before the cut (`M1.B.3c`, `M1.D.2b`).
- **Graded (spec revision 16, owner 2026-10-11):**
  - refusal holds only while rejection is above 0.3;
  - rejection fades by 0.05 a week;
  - so one cutoff refuses for about four weeks, unless the other keeps approaching and renews it.
- Absence of interaction is distance, not cutoff (owner, 2026-10-10).
- **What reads as cutoff is behaviour (revision 17).** The owner: a `CUTOFF` act is "just words that need behaviour to
  back it up". The cutoff pattern needs both of these:
  - the other's approaches refused, at least 3 times in 4 weeks;
  - no approach of one's own.

  A `CUTOFF` act alone reads as nothing (`docs/readouts_phase_c.md`).
- Every rate is `[I]`.
- **The cut-off tie's held anxiety weighs, is capped, decays and is bridged by contact** (`M1.D.2b`, `M1.D.2c`,
  version 2 group G1, 2026-10-22): §11.5. Rejection held means `CUT_OFF`; a faded cutoff waits for a positive contact
  to reopen the tie, and reopens it into the state it had before the cut.

**Source:** `[T]` Ch10 · L10.3 — cutting off raises system tension, enlarging the system lowers it, because anxiety dilutes over nodes. `[M]` Ch16 · L16.3 — the corpus's clearest positive feedback loop: the more intense the cutoff, the more exaggerated the parental problem in one's own marriage, and the more intense the next generation's cutoff.

### 4.9 `dyad_age`

**For:** the stickiness term.

**Does:** raises the cost of flipping the functioning balance as time in configuration grows.

**Source:** `[T]` Ch05 · L05.3 — "over years the assignment becomes fixed." `[I]` The curve is invented.

---

## 5. Moves and the policy

Every fast tick, each person selects **exactly one** move. The repertoire is deliberately small and is Bowen's own vocabulary.

### 5.1 The nine

| Move | What it does | Source |
|---|---|---|
| `PURSUE` | Seek contact, close distance, ask for reassurance | `[M]` Ch12 · L12.4 — the pursuit/isolation band |
| `DISTANCE` | Withdraw, go quiet, reduce contact without ending it | `[T]` Ch03 · L03.1 — reducing areas of joint activity |
| `CONFLICT` | Criticise, blame, press a position | `[T]` Ch16 · L16.2 — one of the three sinks |
| `OVERFUNCTION` | Do for, advise, take over the other's responsibility | `[T]` Ch03, Ch05 · L03.1, L05.3 |
| `UNDERFUNCTION` | Defer, collapse, hand responsibility over | `[T]` Ch03, Ch05 · same |
| `TRIANGLE` | Route it through a third — recruit an ally, talk about, focus on a child | `[T]` Ch09 · L09.3 |
| `CUTOFF` | Reject the other: the tie stays open and what they send is refused (from Phase D, `M1.B.3c`; before, end contact) | `[T]` Ch10 · L10.5 |
| `I-POSITION` | State a self without attacking or accommodating | `[T]` Ch13, Ch21 · L13.3, L21.4 |
| `STAY-IN-CONTACT` | Remain present under tension without acting | `[T]` Ch22 · L22.1 |

**And a tenth outcome that is not a move.** `WITHHOLD` — the automatic move **computed, detected, and not emitted**. It is distinct from every move above and from the fused default, and ⚠ **a withheld move still changes tie state**; an implementation in which not acting is a no-op cannot represent the two canonical instances in the corpus. `M4.D.1b`

> Kerr, on the staircase: "*I even started to move slightly, but **I caught myself and stopped**… **I did not take any obvious I-position with Mother; I just did not anxiously hover over her.**" (`KS08.1`) And on the couch, leaving his distressed wife to go upstairs: "*My legs felt like they weighed a hundred pounds each.*" (`KS16.2`)

**But `WITHHOLD` alone is insufficient**, and this is easy to get wrong. It is **not** a weak `I-POSITION`. Kerr's three-year trajectory ran **counter-argument** ("accomplished nothing") → **non-reaction** ("*an insufficient response to her*") → **position** (lands, draws the reaction, resolves). Phase 2 is a necessary stage that must be **passed through and exceeded**. `M4.D.1c`, `KS16.1`

### 5.2 The policy — **two channels, not one**

**Does:** selection runs over **two channels with different objectives**, and the mixing weight between them is a function of differentiation. `M4.D.1a`

| | **Automatic** | **Self-directed** |
|---|---|---|
| Driven by | the relationship system | the person |
| Objective | discharge anxiety **now** | hold a position **through** discomfort |
| Carries | the seven reactive moves | `I-POSITION`, `STAY-IN-CONTACT` |
| Learns? | **yes** — this is family style | **no** |

At low level a person is nearly all automatic; as level rises a real self-directed channel opens. **Agency is not absent — it is graded**, and it is already in the model as the **solid-self fraction**: pseudo-self is what the system can move, solid self is what it cannot. No new variable. `M10.A.1a`

- `[T]` `KS00.3` — "*Cortical components of differentiation **guide** actions; subcortical components **motivate** actions.*" The self-directed channel does not supply its own motive force; it **redirects** what the emotional system supplies.
- `[T]` `KS02.1` — "*better differentiated people have more control than do less differentiated people*" — but never full autonomy at any level.
- **Consequence** *(regraded `[I]` 2026-08-28)*: differentiation is **not reachable by lengthening a reinforcement horizon**, because the two channels optimise different things. **This is a design decision, not a corpus finding.** The passage it had rested on is the KB10 interview on band-aid *legislation* — societal scale — and the corpus arguably cuts the other way: the actions that can make a system more flexible "are based on a **broad and long-range assessment** of the situation" (`family_evaluation/fe03.md` · FE03.21, Kerr's chapter, `[K]`). What that passage supports is *relieving now worsens later*, not that a longer horizon cannot reach the target. Anxiety-relieving action genuinely relieves anxiety, so an agent choosing a binder is not making an error a longer horizon would correct.

**The ordering within the automatic channel.** Rising anxiety does not simply "raise the reactive weights" — it **slides selection down a complexity ordering**: **cooperation** (requires both systems as a working team) → **conflict** → **dominant-adaptive** ("older evolutionarily, more primitive") → **distance**, the oldest of all. `TRIANGLE` is placed with distance (revision 39, `[I]`). `M4.D.3a`, `KS06.1`

**Conflict consumes capacity; it does not need it** *(revision 66, the owner 2026-11-19)*. `CONFLICT` is placed with distance too, so a person at any level can fight; each conflict instead takes `conflict_capacity_cost` of functioning from its sender, on the stress ledger. Kerr's ordering is kept as evolutionary age and as which pattern dominates in deep regression. `[D]` Ch09 · L09: the lower the level, the more extreme the mechanisms, conflict and violence among them. `[I]` the cost and the placement. The cost falls when the conflict is chosen, landed or not *(revision 68, approved by the owner 2026-11-24)*: `[B,T]` *FTCP* Ch. 10 ¶46 and Ch. 16 ¶90, the energy conflictual spouses invest is the self's, focused on the other; `[K,D]` Kerr 1981 ¶204, each is preoccupied with the other while apart. Which acts consume is `config/bowen/act_classes.md`'s `capacity_consuming` class. `M4.D.3a`, `M4.D.3d`

**Anxiety sets how much a person acts, as well as what** *(revision 66, the owner 2026-11-19)*. A family member with excess anxiety `a` makes, besides the week's one selection, on average `reactive_extra_max × a ÷ (a + reactive_half_anxiety)` extra automatic acts, each toward someone not yet acted toward that week and chosen by the learned values, so which act is still learned from relief. When nobody is left to act toward, fewer are made than drawn, and the week's own selection record says how many (revision 68). Patterns on different ties run in the same week: conflict between the parents and focus on a child are not either/or (Bowen 1978, ch. 12: "Most use a combination of all three patterns"). `[D]` the direction; `[I]` the form and constants. `M4.D.3c`

**Engagement is gated by perspective, not by anxiety.** Nothing else in the model makes an agent approach its hardest tie — every reactive move reduces engagement. "*Of course it is difficult if you lack a theory to guide you.*" Without mindware the loaded tie is **correctly** avoided; with it, the same tie becomes approachable. `M4.D.3b`, `KS15.11`

**Ambivalence is itself anxiogenic.** Both parties hold **simultaneous** approach and withdraw urges, and "*the conflicting urges raise each person's anxiety*" — independently of whichever move resolves. An entropy term over the propensity distribution produces the vicious circle for free. `M4.D.1d`, `KS06.4`

**Source:** `[D]` Ch18 · L18.2 — all patterns intensify with anxiety and vanish when calm. `[I]` The functional form and every coefficient are invented.

> **The default state is not "no move".** `[T]` Ch07 · L07.5 — the fused default is each altering self to manage the other's functioning while demanding the other change, "neither responsible for self". That is the **term-for-term inverse of the differentiating move**, and it belongs in the policy as a baseline rather than as an absence.

> **Propensity for the differentiating move is NOT monotonic in functioning.** `[D]` Ch02 · L02.5. The old engine raises `I-POSITION` propensity with `basic_level`, which predicts the *over*-functioning member moves first. No reading of the corpus supports that. See §12.1 for what the corpus does say.

### 5.3 Move gates — preconditions that must hold

| Gate | Effect | Source |
|---|---|---|
| **`outside_ness` below threshold** | `I-POSITION` is received as empty words or an assault | `[T]` Ch21 · L21.2 |
| **`financially_dependent`** | `I-POSITION` fails outright | `[T]` Ch10 · L10.11a |
| **No live issue** | `I-POSITION` is **delayed**, not blocked | `[T]` Ch22 · L22.2 |
| **Mover's own engagement too high** | `I-POSITION` backfires, with a recovery cost of "months, or even a year or two" | `[T]` Ch22 · L22.2 |
| **System calm** | Triangles are inoperative; projection does not fire — from revision 11 a result of learning, not a rule (§19) | `[T]` Ch17, Ch01 · L17.1, L01.6 |
| **Marital distance high** | *Any* intervention aimed at the symptom-bearer produces no improvement | `[T]` Ch04 · L04.2 |
| **Decision ownership held by staff** | Removal does not fire even at tolerance | `[T]` Ch08 · L08.1 |

> **The non-monotonicity is on the mover's axis, not the family's.** This was a design error caught on the second reading and it matters. Bowen names **serious illness and death — the highest-anxiety events in the chapter — as *enabling*.** What backfires is the mover's own "emotional confrontation", set explicitly against "introduce small emotional issues from the past, without getting into emotional confrontation." **A model gating `I-POSITION` on mid-band family anxiety would suppress the move at exactly the events Bowen sends the trainee toward.**

### 5.4 `I-POSITION` is a state machine, not a move

**Does:**

1. **Define self.**
2. **Immediate opposition** — "selfish and mean and does not love the others."
3. **Abort branches — defend, counterattack, go silent.** These sit at the *first* opposition and are the **usual** response, not the exception. Each returns the mover to the prior balance.
4. **Hold course.** ⚠ **Corrected 2026-08-27 — this step was stated backwards here and in the spec.** The gate is the mover's **freedom from** anger: "when he is finally able to maintain his course **without getting angry** at the opposition… the opposition does a final intense emotional attack." An angry mover **does not reach the peak at all** — the sequence stalls quietly rather than aborting loudly, which is a different failure from step 3's. Ch13 mentions anger exactly once and it is the mover's; Kerr 1988 (`FE04.4`) and Bowen 1988 (`FE11.19`) say the same about the same person's anger. **Anger is negative evidence for a differentiated move, never a gate admitting one.** → spec `M5.D.4`, `M5.D.4a`
5. **The peak** — a final intense emotional attack.
6. **If the mover stays calm:** "the opposition becomes calm and **pulls up to his level** of individuality," and then "another, and another will do the same." In the model the pull-up does not apply when the mover is the coach (`M5.D.5`, revision 44, T-165). That is a modelling choice, the owner's D5 (`[I]`): the reason that both parties rise does not hold for a mover outside the family. Two sources are context, not its ground: a family member can go beyond the coach's level, so the coach's level is no ceiling (`[K]` `FE06.10`), which the pull-up never was, since it only raises those below the mover; and the family changes when its leader emerges from within it (`[B]` `FE11.6`).
7. **Mandatory follow-up the next day** — "this is the point where the feeling system dictates withdrawal, which will result in the system 'tightening up' again." **Skipping it reverts the gain.** A mover who dies in `RESOLVE` cannot follow up, so the target's pull-up is reverted the same way, and logged (spec revision 59, `M5.D.6`, T-215).

**Source:** `[M]` Ch13 · L13.3 for the sequence; `[T]` Ch21 · L21.4 for the follow-up and the timings; `[T]` `FE11.9` for the `PREPARE` phase that now precedes step 1 — Bowen's own February 1967 trip ran **months of planning** and **one private letter per important triangle**, timed "**to cause the triangles to come to me**". **Success usually follows several failures.**

> **What anger is, in this model.** Not a state — §3 forbids feeling-states as fields. It is an **intensity on the negative side of the appraisal**, and what the person *does* with it is the differentiation readout: noticed, managed and learned from, or discharged reactively. Step 3's abort branches are what discharging it looks like. *(Project owner, 2026-08-27; folded into `M5.D.4a`.)*

### 5.5 The reaction ladder

**Does:** the system's response runs a fixed escalation, and it **decays unless fed** by the mover defending or counterattacking.

> **"You are wrong" → "Change back" → "If you do not, these are the consequences"**

**The diagnostic rule: absence of reaction means the move did not land.**

**Source:** `[T]` Ch21 · L21.4 — verbatim, and confirmed verbatim on the second reading.

**Two older variants the ladder must accommodate:**
- `[T]` Ch01 · L01.8 — present in **1957**, two rungs, and the success condition is an **inequality**: "his strength seemed greater than the mother's attack."
- `[T]` Ch08 · L08.7 — five rungs at ~1962, and **the opening move is a symptom, not a verbal challenge**: helplessness → self-labelling → demand for caretaking → attack on the tie → a week of withdrawal → capitulation. The severe-end version is the "**petition for sickness**", which **succeeds** instead of failing.

**And the cause underneath it:** the life-energy debit of §3.7. The ladder is the surface.

### 5.6 Counterfeit moves — the same act, opposite effect

**For:** the model's hardest constraint on move resolution.

**Does:** a move's effect **cannot** be a function of the move type and the tie alone. It is multiplied by a hidden state of the actor that the *receivers* can read and the actor may not.

**Source:** `[T]`, five chapters, ~four independent settings — the corpus's convergence **C10**:
- Ch13 · L13.5 — at a low level, "to 'stand up to' means to attack and shock the other with language and behavior, and to get away with breaking rules."
- Ch20 · L20.4 — accepting **blame** versus taking **responsibility for the part self plays**: "a fine line", discriminated by "the inner orientation of self".
- Ch21 · L21.2 — the outside-ness gate.
- Ch10 · L10.12 — **the fifth scale band.** "The upper part of the 25-to-50 segment": dogmatic authoritativeness, the compliance of a disciple, or the opposition of a rebel — *that* is stated of the band. ⚠ **The phrase "intellect in the service of the relationship system" is not**: the source restricts it to "**Some of those in this group**", and this document had attached it to the whole band *(corrected 2026-08-28)*. These agents *look* differentiated and are not.
- Ch19 · L19.5 — "**token concurrence**": the family scores concession on a **continuous scale** against ordinary competent acts. The one place in the corpus Bowen grades anything continuously, and it grades an act's value **as read by the receiver**.

At a lower level an I-position comes out more as a demand (`M5.F.4`, revision 39); the assertion form is the all-demand end.

### 5.7 Moves the nine do not cover

| Move | What it does | Source |
|---|---|---|
| `DETRIANGLE` | Actively push an ally back out of the position they took | `[T]` Ch21 · L21.2 — "detriangle any ally who tried to come over to my side" |
| `REDUCE_CUTOFF` | Increase contact on a cut-off tie (from Phase D: lower rejection, `M1.B.3c`) | `[T]` Ch22 · L22.1, L22.6 — visits "as frequently as possible"; **no optimum rate** |
| `SPLIT` | Consult an external agent without telling the others; withhold history so the opinion is uncheckable | `[T]` Ch19 · L19.3 |
| `FRAME_AMBIGUITY` | Speak symptoms as social talk, in the professional's presence, so "his response **or lack of it**" carries professional weight | `[T]` Ch19 · L19.3 — **silence is captured; abstention is not an exit** |
| `DISPLACE` | Take over another member's contact with an external agent; mildest form is "simply invite himself to be also present" | `[T]` Ch19 · L19.3 |
| `PROVOKE` | The deliberate low-stakes provocation — "tempest in a teapot" | `[T]` Ch21 · L21.6, L21.9 — **message intensity is a dial separate from content** |

> **The ally mechanism is displacement, not cancellation.** An ally **opens a new peripheral triangle**, and that is what Bowen calls "my undoing." He never says support from a family member *cancels* the move. The first reading reported cancellation as the corpus's most counter-intuitive finding; it is not in the text and must never be cited as a quotation.

> **Deliberate perturbation is hard.** Automatic disturbances are easy; purposeful ones are not (`[T]` Ch21 · L21.9). A policy in which any agent can provoke at will is too permissive.

### 5.8 The external agent's repertoire

**Does:** a subset. A counsellor can `STAY-IN-CONTACT` and hold an `I-POSITION`; can `OVERFUNCTION` — the doctor who takes over what the family should carry; and can `TRIANGLE` — the counsellor who sides with one partner. A discharge or dropped referral is a `CUTOFF`.

**Two capabilities §5.1 of the proposal did not give them, and the corpus requires:**
- **Absorb responsibility.** `[T]` Ch08 · L08.6 — responsibility is a conserved transferable quantity the family **cannot hold while staff holds it**. Strongest form: "if the medical structure did not exist, the families could find other means to make the environment responsible."
- **Certify a defect.** `[T]` Ch10 · L10.9 — hospitalization, a prescription, an insurance form write to a family-level who-is-sick belief that **verbal denial cannot reverse**.

**And a burden-transfer term.** `[T]` Ch05 · L05.2 — the leader-mother became "a helpless complaining person" the moment the therapist tried to help her deal with her family. Seven in-residence families "with hospital staff nearby, were never able to deal with their helplessness"; outpatient families at equivalent impairment did much better. **Proximity of help is a load-bearing input with a negative sign.**

---

## 6. `Triangle` and `Family` fields

### 6.1 Triangle

| Field | For | Source |
|---|---|---|
| `members[3]` | the three people | `[T]` Ch09 · L09.3 |
| `inside_pair`, `outside_member` | who is currently where | `[T]` Ch09 · L09.3 — **position value inverts with load**: outside is unfavoured when calm and **favoured under tension** |
| `bound_anxiety` | how much the structure is currently holding | `[M]` Ch17 · L17.1 — anxiety dilutes across three edges |
| `active` | whether it is operative at all | `[T]` Ch17 · L17.1 — "the system is calm and the triangles inoperative". **Persistent topology is stored separately from the active set.** From revision 11, `active` is a readout of recent `TRIANGLE` acts, not a threshold on tension (§19). From revision 33 it is decided by presence: a triangle that holds a sided coach stays active (§11.4). |
| `routing_capacity` | how much anxiety it can carry | `[M]` for the triangle: Tape 5 speaks of symptoms and relationship patterns, not triangles, so applying it to a triangle's capacity is the project's inference (`KB04` · K04.15; T-010, 2026-11-17). `[T]` 1979 Tape 5 — Bowen says how intense the symptoms and relationship patterns become depends on differentiation and, most of all, on anxiety. **A function of the members' `functional_level`, not of the triangle.** Well differentiated: patterns are mild, appear under anxiety, and go away. Poorly differentiated: more intense and fixed. |
| `activation_memory` | which circuits it has used before; a readout only — reuse reads the learner's triad value (spec revision 60) | `[T]` Ch09 · L09.3 — tension reroutes onto "old preestablished circuits" |
| `intensity_floor` | a permanent decrement | `[T]` Ch09 · L09.3 — an "I" position held "for even a few days" produces a **permanent** decrease in that triangle's intensity. **The state does not fully revert.** This is the counterweight to the change-back reaction. |

> **The coach never works the triangles.** Triangle activity is a *consequence* of anxiety and differentiation, so the levers are those two — get the anxiety down, then work toward differentiation — and the triangle activity follows. This is how to read the late remark in the KB04 interview (`KB04` · K04.15): triangles now get little attention in the work, their number makes no real difference, this is described as a recent change, and the method, in an outline the interview admits is too simple to be the whole story, comes down to two steps — lower the anxiety, then pursue differentiation of self. It is a claim about **coaching technique**, not about whether triangles operate. The object stays, because it is the structure anxiety routes *through*; what differentiation changes is how much it carries.
>
> And *detriangle* names two different operations. **Detriangling self** — withdrawing one's own emotional participation while staying in contact — is the mechanism of change. **Detriangling another** — returning an aligned third party to neutral — is a countermeasure during a move. The model must keep them apart.

> **Sibling conflict is not dyadic.** `[T]` Ch21 · L21.8 — "Conflict between siblings consists **almost universally** of a triangle between mother and two children in which mother has a positive relationship to each child and the conflict is fought out between the children." **A peer-conflict event must instantiate the parent-level triangle, and intervening on the peer pair alone must fail.**

### 6.2 Family

| Field | For | Source |
|---|---|---|
| `undifferentiation_budget` | the quantity to be absorbed | `[T]` Ch16, Ch09 · L16.2, L09.2 |
| `sinks[3]` | marital conflict / spouse dysfunction / child projection | `[T]` — see §7.1 |
| `distance_baseline` | always-on, **outside** the budget | `[T]` — see §7.1 |
| `overflow` | "still free-floating immaturity"; destination is **conflict with families of origin**, not distance | `[T]` Ch09 · L09.2 |
| `ambient_anxiety` | L, X, E — the societal dials | `[T]` Ch13 · L13.1 |
| `access_vector` | which external ties are reachable | see §6.3 |
| `nodal_calendar` | deaths, births, launches, marriages, illnesses, job loss | `[M]` Ch22 · L22.2 — natural issues supply the working material |
| `leadership_office` | occupant + **sphere of responsibility** | see below |
| `beliefs` | the family's shared account of itself | §9 |
| `tolerance[person]` | per-agent tolerance for disturbing behaviour | `[T]` Ch08 · L08.1 |

**`leadership_office`.** `[T]` Ch03 · L03.6 — the family stalled for two months when the mother did not resume the lead after a vacation, and resumed "immediately" when the therapist recognised her position. **The mechanism is vacancy**, and the stall is released by *external recognition* rather than by the occupant. `[T]` Ch20 · L20.1 — the office generalises to work systems, stated bidirectionally, and carries a **sphere**: "the person who works toward the differentiation of self does not have to be the boss… His effort can be effective in the area in which he has administrative responsibility."

> **Sphere is a move *permission scope*, not a propagation boundary.** The sentence relaxes an authority precondition and says nothing about effects stopping at a boundary — while the headline claim asserts resolution of "the problem in **the organization**". The old engine's global `family_leader_mask` is wrong in the other direction. And note the headline claim is stated three times and **weakened four ways at the chapter's close** — it needs an explicit propagation rule and a test that it actually fires.

### 6.3 `access_vector` — a standing input, not a gate

**For:** what the societal dials concretely mean. Which external ties are available at all — healthcare, counselling, stable employment, a school that notices.

**Does:** contributes its effect **whether or not any move uses it.**

**Source:** `[T]` Ch11 · L11.5 — "What was important was that the system was open and they could attend if they wished", stated **after attendance had collapsed.** `[T]` Ch18 · L18.3 — "It was important for him to know there was **new land for him, even if he never went to it.**"

> **Two chapters, two settings, one mechanism: availability itself carries the effect, independent of use.** This is a belief about what is available — **not a stock**, and **not a gate on moves**. The first reading modelled physical distance as a depletable relief reservoir (frontiers → colonies → mobile jobs → nothing). There is no per-move draw-down anywhere in the text.

### 6.4 The societal dials

**Does:** three scalar dials shift the family's ambient anxiety and stressor schedule. Society is a **dial on the symptom threshold**, not a separately simulated layer.

> **The three dials, and where they actually come from.** They arrive from the grid engine as `L`, `X` and `E`, and until this revision their meanings appeared nowhere in any design document — only as Pygame log strings in `src/main.py`: Leadership, Social Media, Climate. (The grid engine and `src/main.py` were retired at revision 33 and are kept at the tag `version-1`.) Renamed `societal_leadership`, `media_amplification` and `resource_pressure`.
>
> **`resource_pressure` is `[T]`, and it is Ch18's own thesis** — not an inheritance. "A spectrum of problems associated with **population explosion play a major role in man's deeper anxieties**", with "the rapid depletion of world's natural resources" and "certain natural resources are nearing exhaustion". The chapter's central claim is that society "appears to be functioning on a less differentiated emotional level than twenty-five years ago, that this **may be related to the disappearance of land frontiers**" (all four from FTCP Ch. 18 ¶63, p. 487). It acts through **awareness of diminishing availability**, not consumption — "It was important for him to know there was new land for him, even if he never went to it" — which makes it the societal-scale instance of §6.3's availability mechanism, and **not** the grid engine's metabolic drain.
>
> **`media_amplification` is a societal input the family modulates.** Its effect is scaled by the receiving family's differentiation rather than applied uniformly — §6.4's decoupling guard at the level of one dial — and it is the clearest case of a stressor that **converts from exogenous to endogenous**: it arrives from outside and then sustains itself through the chronicity integrator (§3.3) once internalised. Ch18's population-density channel is the corpus's nearest named analogue.
>
> **`societal_leadership` stays `[I]` in its functional form.** Ch18's six named downward channels do not include leadership quality, though Ch13's only stated reversal mechanism at societal scale does require a single principled leader.


**Source:** `[T]` Ch13 · L13.1 — "Changing societal attitudes creates an environment that encourages behavior problems that would not have previously been symptomatic." The same family at unchanged differentiation produces symptoms in a regressed era it would not otherwise.

**Calibration:** `[#]` Ch13 — **ten scale points of societal regression in twenty-five years**, against a population spread of about **fifty points**.

> **No annual rate is stated and none can be derived.** Bowen's own curve is non-monotone with an *upward* final segment, so dividing the two figures contradicts his chart. A "~0.4 points per year" constant was manufactured on the first reading and is withdrawn.

**Named downward channels** `[T]` Ch18 · L18.4: labelling/diagnosis propensity (fixes the problem in the patient, absolves the family), overleniency of officials and laws, helping-programme intensity (**impairs recipients**), school structure at junior high, population density, era-dependent symptom form.

**The decoupling guard** `[T]` Ch18 · L18.5: well-differentiated families "come to function far better than the societal level." **If turning the dial moves every family proportionally, the implementation is wrong.**

**The togetherness ratchet, conditionally** `[T]` Ch13 · L13.2: each won togetherness contest establishes a persistent new norm, so regression is stepwise and path-dependent — **but only while anxiety continues.** "In calmer periods the shift can go back and forth, with neither overriding for long periods." Acute anxiety produces regression that reverses on its own; only *chronic* anxiety ratchets, and the trigger is specifically **decisions taken to allay the anxiety of the moment**, not anxiety itself. The **individuality side is hard-capped and that cap is unconditional**: "There is never a threat of too much individuality."

---

## 7. Invariants

These are asserted every tick. They are what makes the engine a model of *this* theory rather than a plausible-looking simulation. A tick whose invariants fail emits its records and a record of the failure before it raises, so the log holds the failing tick (spec revision 59, `M16.A.4`). `M6.I.8`, the standing load on every tie before delivery, counts a tie as loaded only when a living member took its term and compares against the ties with a living member at the tick's start; I2 below is asserted as a structural check that cannot fail while there are three sinks (revision 59, T-219 (9)).

### I1 — The family undifferentiation budget has **three** sinks

**Does:** marital conflict, dysfunction in one spouse, and projection onto a child draw on one quantity. What fuses with a child is set by the family's total undifferentiation "**and by the amount absorbed elsewhere**."

**Source:** `[T]` Ch16 · L16.2, Ch09 · L09.2, Ch18 · L18.1.

**Two falsifiers Bowen supplies himself** `[T]` Ch09 · L09.2: marital conflict alone does **not** impair children; children **are** impaired in calm marriages. A chronically ill parent binding load **protects** the children.

### I2 — Emotional distance runs **outside** the budget

**Does:** always-on, universal, and not a competitor for the budget.

**Source:** `[T]` Ch16 — "**Other than the emotional distance**, there are three major areas…". Ch12 calls it "almost universal" and excludes it from its own count of four patterns. Ch09 has it a paragraph earlier and uncounted. Ch18 enumerates twice and disagrees with itself, listing distance as (a) and then giving "three important patterns" forty lines later.

> **Four chapters agree. There was never a three→four sink transition** — that was manufactured by inserting the word *absorbing* into Ch16's sentence. **Implemented as a fourth sink, a family discharges its whole load into distance and reads as untroubled**, which is the opposite of the claim.

### I3 — The per-person life-energy budget

**Does:** relationship-seeking and goal-directed activity are zero-sum per person. §3.7.

**Source:** `[T]` Ch10 · L10.11.

### I4 — Dyadic exchange conserves **pseudo-self**

**Does:** "In any exchange, one gives up a little self to the other, who gains an equal amount." One spouse's functional gain equals the other's loss.

**Source:** `[T]` Ch16 · L16.2, Ch21 · L21.1, Ch07 · L07.2, Ch12 · L12.1.

### I5 — Solid self is **exempt** from fusion

**Does:** the conserved quantity in I4 is pseudo-self only. Solid self does not participate.

**Source:** `[T]` Ch16 · L16.2.

> This is sharper than the old engine's undifferentiated `functioning_balance`, which conserves everything.

### I6 — Anxiety is conserved and redirected, never destroyed

**Does:** when a symptom-bearer is removed, a tie is cut, or a triangle discharges, the bound anxiety must be accounted for — relief in one member, re-focus onto another, or a standing residual. **Blocking one channel raises flow on the rest.**

**Source:** `[M]` Ch08 · L08.3, Ch11 · L11.1, Ch09 · L09.2. Five chapters, about three independent settings.

> **Two things the first reading got wrong here, both now corrected.** **Nothing in Ch08 was measured.** The chapter contains no counts at all. Phase one measures *incidents* ("the frequency of incidents remained the same"); phase two measures *complaints* — and complaints were the intervention's stated goal, so **the outcome variable switches mid-sequence**. "Frequency dropped to zero" is not in the text. **Relocation carries a sign.** Acting out moving from the community back into the family is "**a hopeful sign**." So the adversarial test cannot score incident count alone — it must score **count and location**. **Ch11 asserts no conservation of its own**; it supplies the displacement *sequence*, which is weaker.

### I7 — There is no exit from the field

**Does:** silence, withdrawal and cutoff are moves *inside* the system. The runaway fuses into a new family and reproduces the pattern.

**Source:** `[T]` Ch10 · L10.5. Corroborated from the professional side: `[T]` Ch19 · L19.3 — the doctor's silence is captured too.

### 7.2 The standing load

**For:** the term that stops an event-driven loop from getting cut-off backwards.

**Does:** every tick, before any event is delivered, each person takes a load from **every** tie as a function of its bond energy, divided by their `functional_level`. Runs whether or not anything happened. *Revision 11 (§19):* this is the "too little" side of the two-sided appraisal function, building over time since contact (spec `M4.C.1c`). The form above is revision 10's and is what Phase B built.

**Why:** a pure event loop reads *fewer events* as *less arriving anxiety*, so severing a tie looks like pure relief. In the quiet years between nodal events that shows a cut-off family as calm — when the whole claim is that the intensity has gone underground rather than away.

**Source:** `[T]` Ch02 · L02.7, Ch08 · L08.2, Ch10 · L10.3.

**Three consequences, each testable:** a `TRIGGER` event (a holiday, a mention, someone else's news) spikes the standing term with **no contact at all**; a `RECONCILIATION` event converts standing load back into interaction-driven load; and the same primitive covers institutionalization — a removed member becomes non-interactive while keeping a worry edge to everyone.

---

## 8. Clocks, latencies and windows

| Clock | Period | Carries | Source |
|---|---|---|---|
| **Fast tick** | 1 week | events, appraisal, acute anxiety, tie tension, triangle position shifts, symptom accumulation | `[I]` the week is a modelling choice; `[M]` Ch18, Ch01 require a fast scale |
| **Slow tick** | 1 year | differentiation drift, chronic anxiety, life stage, mortality, nodal calendar | `[I]` the year is a modelling choice; `[M]` Ch16 · L16.3 (generational change) and Ch11 · L11.3 ("a certain amount of time **on the calendar**") require a slow scale |
| **Edge latency** | hours to months | per-tie delivery delay | `[#]` Ch01 · L01.1 |
| **Follow-up window** | next day, relative to **the meeting** — in the model, the next weekly tick (spec `M5.D.6`, revision 12) | revert-on-timeout after `I-POSITION` | `[T]` Ch21 · L21.4 |
| **Reaction decay** | unfed | the change-back reaction fades unless the mover feeds it | `[T]` Ch01 · L01.8, Ch21 · L21.4 |

**Durations the corpus actually states** — usable as calibration targets, each verified verbatim. *Spec revision 12:* durations under one week ("3 days", "within days", "2 hours", latencies "within hours") are **not** calibration targets on a weekly clock; they are kept as the record of what the corpus says.

| Quantity | Value | Source |
|---|---|---|
| One unilateral stand → psychotic symptoms gone | **3 days** | `[#]` Ch05 · L05.1 |
| …then collapsed, marital tie unchanged | **1 month** | `[#]` Ch05 · L05.1 |
| Overadequate parent destabilises after the inadequate one asserts | **within days** | `[#]` Ch03 · L03.3 |
| …settles calm and firm | **within two weeks** | `[#]` Ch03 · L03.3 |
| …whole configuration reverts | **after a month** | `[#]` Ch03 · L03.3 |
| Child symptoms fall once parents hold focus on themselves | **a few weeks** | `[#]` Ch06 · L06.1 |
| The anxiety wave: death → sister symptomatic → stock conflict → brother immobilised | **~2 / ~2 / ~3 weeks** | `[#]` Ch21 · L21.4 |
| Planning before a differentiating trip | **8 weeks** | `[#]` Ch21 · L21.4 |
| Letter mailed / reading call | **T−14 / T−7** | `[#]` Ch21 · L21.4 |
| The meeting; "lost its emotional punch" | **2 hours; about two-thirds through** | `[#]` Ch21 · L21.4 |
| Best adaptation after | **~3 years** | `[#]` Ch21 · L21.4 |
| Family group therapy plateau | **12–20 sessions** | `[#]` Ch10 · L10.1 |
| Average motivated family | **about 4 years** (scoped to "upper middle class families") | `[#]` Ch11 · L11.3 |
| Coaching dose that works | **15–30 min every month or two**; **1–2 a year fails** | `[#]` Ch22 · L22.4 |

**Withdrawn as a target:** eight to ten generations to schizophrenia (Ch16 · L16.3). The `KB11` interview shows the
figure was rhetorical, and `decisions_for_approval.md` A1 (approved) withdrew it. The range survives only as a shape
constraint on `M11.C.6` (`KS11.1`; `_LEDGER.md` KS-B.1), not as a duration.

> **Reversion is part of the course, not failure.** `[T]` Ch03 · L03.3 — after reversion "it is easier for the father to pull up and less threatening for the mother to let go." **A model that treats relapse as a failed run is wrong.**

> **More contact does not produce more change.** `[T]` Ch11 · L11.3 — monthly families made as much progress "and possibly even more" than weekly. "It takes a certain amount of time on the calendar… not decreased by increasing the frequency of appointments." Note this is introduced as **"my conviction"** that the result "fits with", not as a finding.

> **No per-generation decline rate exists.** `[T]` Ch16 · L16.3 — the rate is **stochastic**: fast for a few generations, static for one or two, then fast again, and reversible at both extremes. A "≈15 points per generation" constant was manufactured from a schematic whose steps are −15, −15, −10, −5, dropping Bowen's own cap sentence ("in the average situation the immaturity would progress at a much slower rate").

### 8.1 The life course *(spec revision 28, built 2026-10-13: the owner's decisions of 2026-10-13, P13–P15; the forms are Claude's recommendation, approved by the owner 2026-10-16)*

**What it is for.** Generational criteria (`M11.C.6`, `.10`, `.15`, `.37`) need people to be born, grow up, leave,
pair and die inside a run. Everything below runs on the slow tick (`src/bowen/engine/life_course.py`), and only for a
family that declares a life course; every earlier run is unchanged. Every value is `[I]`: the owner's decisions are
project decisions, not corpus findings, and must never be cited as Bowen's.

- **Ages and acting.** Starting ages are three settings (youngest grandchild 1, parents 30, grandparents 55; spec
  `M2.A.0j`). A person selects acts from 10 until death (`M7.C.1f`); a younger child still witnesses, carries anxiety
  and accumulates symptom load. `[I]` (owner)
- **A child's chronic anxiety** before 12 is their parents' mean plus half the mean, over every year of childhood the
  run has seen, of their own mean load less their living parents' over the same year (`M7.B.1a`; revision 29, the
  owner: "chronic Anxiety builds overchildhood"; signed since revision 65, T-044), then fixed. It is the one place a
  family's anxiety enters a child's floor. A child who carries more than its parents ends above their mean and one who
  carries less ends below it, so a line's chronic anxiety can fall as well as rise (`M7.E.1`'s child outside the
  process, `[D]`); before revision 65 the term could only add, so it ratcheted. The magnitude is `[I]`.
- **A parent's pull toward a child eases as the child grows** (revision 65, T-204, `M7.E.1g`). At the life course's start and each slow tick a
  parent's felt contact optimum toward each child is multiplied by `exp(−parent_pull_rate × age × (1 − chronic/100))`:
  it falls continuously with the child's age, with no stages, and more slowly the more chronically anxious the parent.
  The child's dependency is not written; it follows from the parents' side. `[K]` `[D]` (`KS09.6`: the parents' toning
  down of togetherness drives separation, and failure to do so prolongs dependency; `K14.5` agrees); form and rate `[I]`.
- **A child's basic level** is held at their parents' mean until 5, anchored there, and from 5 to 20 moved each year
  by half the parents' and half the child's own functioning above basic, each read as the estimator reads it, so the
  exchange and the floor do not reach it and the stress swing does (revision 39), and what a parent gained or lost by
  displaced coping does not count in the parents' half (revision 41, `[I]`), within ±2% of the anchor (`M7.E.1f`;
  the owner: "level × .02"). Nothing names which child falls: the child whose own functioning the family pushes down
  ends lower. **Consequence:** ten generations could fall at most about 18 points from the top under ±2%. *Revision 31
  (the owner, 2026-10-16):* the band opens with the parents' acts toward the child — ±2% with none, room to rise to +5%
  with supportive acts, room to fall to −10% with projection (built in revision 31 part B: the room is set by the
  shares of the parents' acts to the child since 5 that were projection-type and supportive, `[I]`; the acts set how
  far the level may go, and the parents' and child's functioning still decides where it goes). Ten generations can then fall
  at most from 100 to about 35, so `M11.C.6`'s "eight to ten generations" (`KS11.1`, `FE08.2`) is restated and
  `[X]` contested; a quantum jump of ~10 points a generation (`FE08.1`) is reachable only near the top of the scale, and
  a 5–10-point step (`FE07.7`) only for parents at level 50 or above.
- **Launch, partners, births.** A child leaves home at 20, supporting themselves (`M7.C.1g`, `[I]`); each addition
  also carries a lasting load sized from the Holmes–Rahe scale (`M7.C.1l`, `[I]`, §11.5). Partners come
  from a settings file, never from the engine (`config/bowen/partners_phase_d.md`; `M7.C.1h`): their level is drawn
  within ±1 of the member's (`M2.A.0e`), the couple forms a household and a family with its own budget, and the new
  tie takes a share of each spouse's existing investment (`M7.C.1a`, `[T]` KS22.2). Children are born at the years
  the settings declare; the five situations of `M7.E.1c` add a parent's focus, and none names a target.
- **Death.** Each person's age at death is drawn once, at entry, from a rising (Gompertz) hazard with a median near
  80 (`M7.C.1j`, `[I]`; the owner stated no rule). At the death (`M6.3`): the dead person's anxiety goes to the
  living family members in proportion to their ties (the owner: "like chemical bond energy — it gets
  redistributed"); what their ties, triangles and symptom held goes to the living; each living person's investment
  in them moves to their other ties; borrowed pseudo-self settles back; each tied family member grieves for one to
  three years, more on a stronger tie; and if the dead person earned, the household carries a lost income that lasts
  until a member finds work, and then at 20% (the owner: "Trying equals finding, but at 20% less income"). Who looks
  for work, and when, follows from the pressure on each member, not a schedule (`M7.C.1k`).
- **The coach** (Dr Halim, female, 35) is tied to the person coached only, and retires at 68; a successor starts over
  with the coachee, who keeps what they learned (`M2.A.0k`).

**What is not built:** pairs that fail to form (`M2.A.0f`), divorce, a child moving back home, the redistribution
moving `expectations` against `investment` (`M7.C.1b`), and the projection line in `M11.G`'s readout.


**Divorce** *(revision 66, the owner 2026-11-19)* is scheduled by a scenario, not drawn by the life course: a `SEPARATION` moves the leaving spouse to a household of their own and keeps every tie, bond energy and interactivity unchanged (coupling does not decay with distance, convergence C7), and a `DIVORCE` stressor of 73 LCU (Holmes and Rahe) lands on each spouse and, by tie, on each child. The family's marital tie still names the former couple, so their conflict is still marital conflict to the sinks. A scenario may size the divorce up by level or chronic anxiety, never by observed conflict. `[I]` the event's form, weeks and the children's reach. Building one fails if a spouse is dead or a parent–child tie does not join one spouse to a child (revision 68). A divorce is built in its own week from the run's state then (`DivorceSource`), so a death or a birth before that week is seen; one whose spouse has died by then is dropped and recorded, "N of M" (revision 69, approved by the owner 2026-11-24); the Phase B runner given a divorce wraps its source so each drop also reaches the run's log (revision 71, T-297). `M7.C.1m`
### 8.2 Cutoff and focus *(spec revision 29, built 2026-10-14: the owner's decisions of 2026-10-13; the forms are Claude's recommendation, approved by the owner 2026-10-16)*

**What it is for.** The diagnosis of 2026-10-13 (plan §4.7) found that `M11.C.10`'s chain had no link from a parent's
cutoff to a child's, and that the parents spread their projection-type acts evenly over the children. Every value
below is `[I]`; none is a corpus magnitude.

- **Two kinds of cutoff** (`M1.B.3d`). A **reactive** cutoff, which is every cutoff the policy selects, costs the
  person who holds it a little anxiety each week, more the less differentiated they are. A **principled** cutoff, for
  safety (the owner's example: an abusive relationship), is declared in the family config for the one person who
  cut off. That person pays nothing and does not feel the tie's absence. The other person still does. The kind belongs
  to the declared rejection: once it fades to zero, or the holder's own policy cuts off on the tie, what they hold is
  reactive. The engine has no concept of abuse and never infers one. The reference family declares none.
- **Learning from a witnessed cutoff** (`M4.D.6f`). A person who witnesses a cutoff notes how well the family they are
  tied to is functioning, and reads it again 13 weeks later. If the family, weighted by how close each tie is,
  functions better, cutting off becomes more likely for them; if worse, less. The owner: "It depends on what the
  witness sees happen to the cutoff person and others." The kind of cutoff is not read, so a principled cutoff that
  lets the cutter function up teaches that cutoff is good. *Measured (ad hoc, 10 seeds, 5 years, after the review
  fixes):* under a held reactive cutoff the children learned against cutoff (mean learned value −0.39, against −0.16
  with this learning off and −0.09 with the reactive cost off).
- **A parent's focus on a child's weakness** (`M1.B.8a`). An anxious parent's attention grows toward a dependent
  child who functions below their siblings, or who has a declared weakness. A calm parent's focus does not move for
  either. No child is named: focus can settle on
  one child because a focused child carries more and functions lower. The owner: "no child named, it just evolves."
- **Focus steers projection-type acts** (`M4.D.1g`). A parent's `OVERFUNCTION`, `PURSUE` and `TRIANGLE` land more
  often on the tie holding more of their attention, and less often on the others: focus changes whom, not how often.
  Withdrawing acts are not steered. It applies to everyone, in every run. *Measured (ad hoc, Phase C family, 20 seeds,
  104 weeks):* as first built, focus also raised the total weight of these acts, and the more-projected child's share
  rose from 0.580 to 0.626. After the review made it a pure redistribution, the share is 0.578 against 0.580 with
  steering off: no measurable effect on this family over two years.


### 8.3 Origin cutoff, danger, force and focus that locks in *(spec revision 30, 2026-10-14: the owner's decisions of 2026-10-14; the forms are Claude's recommendation, approved by the owner 2026-10-16)*

**What it is for.** After revision 29, `M11.C.10` still failed. The diagnosis (plan §4.9) found that nothing let a
parent's cutoff make a child more likely to cut off. The owner then asked for danger and a cutoff chosen for safety,
and for focus that "can get stuck onto mainly one child". Every value below is `[I]`.

- **The cutoff a child grows up with** (`M1.D.8a`). Each week until 20, a child adds the largest rejection either
  living parent holds on any tie. At 20 the mean becomes their *origin cutoff* for life: chronic anxiety rises by
  10 points at an origin cutoff of 1 (intensity), and they want more contact on every tie, up to 50% more (fusion).
  The owner: a parent's cutoff "represents a lower level of differentiation and a higher level of intensity", and it
  should "lower their level of functioning and increase their tendency to fuse (pursuit a lot)". Lower functioning
  follows from the load, and pursuit from the larger "too little" gap. Neither is written.
- **An anxious act lands harder** (`M4.D.1h`). An automatic act's force rises with the actor's excess anxiety, up to
  three times at the current gain. *Measured (ad hoc):* without it, a person at level 15 stressed every 2 weeks
  intruded no more than a calm person at level 50, so danger could never emerge. With force unbounded, two people's
  anxiety fed each other and a run diverged within 23 weeks; so it saturates.
- **Danger, and the cutoff chosen for safety** (`M1.B.3e`). Each person keeps a 26-week average of the intrusion they
  receive from each other person. Above a threshold set over ordinary family life, they feel that person as dangerous,
  from 0 to 1. Contact from a dangerous person costs anxiety; cutting them off stops the cost at once; and the cutoff is
  principled in proportion to the danger felt: no reactive cost and no sense of loss at 1. While the cutoff is held the
  danger felt does not fade, though nothing more is received (the owner, 2026-10-14), so it stays principled. A person can also be
  declared dangerous (a criminal, an addiction). Nobody is named an abuser: the owner, "Agents, like people, can become
  demanding to the point of being abusive, either because of tremendous stress or low level of differentiation."
  *Measured (ad hoc, the danger fixture, 10 seeds, 5 years):* felt danger 0.003 for a calm couple at level 50, 0.125
  for a couple at level 15 under a stressor every 2 weeks. `M11.C.47` tests that direction with one spouse at level 15
  and stressed; *measured (ad hoc, 8 seeds)*, most of the danger felt from them is their child's, not their partner's.
- **Focus that locks in** (`M1.B.8b`). While a parent is anxious, their attention among the children moves toward
  the child who already has more of it: that child gains what the others lose, so focus grows where it already is
  without the parent's total attention growing. A projecting act also adds to the sender's attention on that tie.
  *Measured (ad hoc, the four-person fixture with its children alike, 20 seeds, 10 years):* the top child's share of a
  parent's attention was 0.87 in year 1, 0.84 in year 3, 0.70 in year 5 and 0.69 in year 10; about 0.61 without it.
  An earlier form that grew the investment itself ran without limit, and a ceiling on it removed the lock-in. The acts
  follow only weakly at the current steering (`M4.D.1g`), which the owner may size.


---

## 9. Events, routing and the belief layer

### 9.1 The record

`year · week · target · kind · magnitude · duration · exogenous · route · fidelity · witnesses`

**`duration`** — `[M]` Ch18, and the old engine's counter-example: statistical input must generate **spells with a start and a duration**, never per-tick coin flips. Duration is the entire reason job loss stresses a family.

**`exogenous`** — keeps endogenous cases countable at readout. Without the flag the two are indistinguishable and the incidence calibration is impossible.

### 9.2 Illness is an output before it is an input

**For:** the trap that would make the model unfalsifiable.

**Does:** the dependent variable is the symptom and **which member carries it**. If illness is drawn from a national incidence table, the most interesting thing the model has to say becomes one of its inputs.

| Origin | Examples | How it enters |
|---|---|---|
| **Exogenous** | plant closure, recession, road accident, pandemic, out-of-family death | sampled or scheduled; arrives **undamped** — differentiation governs the response, not the event |
| **Endogenous** | stress-linked illness, emotional symptoms, job loss through deteriorating functioning | generated by accumulated load; **never sampled** |
| **Mixed** | most real illness, much real job loss | both fire; the flag keeps them countable separately |

> **The wave applies gain; it does not create pathology.** `[T]` Ch21 · L21.4 — Bowen states the mechanism in advance: the anxiety "**amplifies minor problems into major ones at vulnerable points**." The nodes are already named by the family's absorption profile. And in that case the wave **entered from outside the family** — through a marital link, from a family of origin that is not the one being modelled.

### 9.3 Routing, source and fidelity

Three separate findings that all constrain how an event resolves:

- **Source position.** `[T]` Ch04 · L04.4 — identical content lands oppositely by speaker. A therapist or outside figure naming the mother's projection → mother, father *and* patient attack or withdraw. The same thing said by the patient or the father → "a significant beneficial emotional reaction." The verbs are asymmetric too: an outsider "suggests", an insider "confronts" — **the milder outside act is worse than the stronger inside act.** Corroborated by provenance: self-initiated versus "the doctor told me to" (`[T]` Ch05 · L05.6).
- **Route.** `[T]` Ch10 · L10.14, Ch14 · L14.1 — **direct dyad amplifies, routed through a neutral third damps**: "Even when the emotional climate is calm, direct communication can increase the emotional tension."
- **Per-hop fidelity.** `[T]` Ch01 · L01.5 — distortion compounded across each private relay between staff.

**Together these make "who talks to whom in whose presence" mechanically consequential** — which is what Ch01's working rule turns on: nobody discusses an issue until all parties are in the same room.

### 9.4 The witness path

**Does:** a person who overhears an event not addressed to them still appraises it. Accumulated witnessing is what sets chronic anxiety in childhood and makes someone the projection target.

**Source:** `[M]` Ch06 · L06.1. The projection target stops being assigned at birth by a threshold and becomes an **outcome**: the child who received the most projection-type events.

### 9.5 The belief layer

**For:** what the family holds to be true, separate from what is true.

**Does:** a family-level and per-person account of its own history, actively distorted, that the agents act on. Institutional acts (hospitalization, a prescription, an insurance form) write to it **with hysteresis** — verbal denial cannot reverse them.

**Source:** `[T]` Ch09 · L09.4 — "The family emotional system operates always to obscure and misremember and to treat such events as coincidental." `[T]` Ch10 · L10.9 — the hysteresis.

**Two hard constraints on how it is built:**
- `[T]` Ch19 · L19.6 — **truth value and emotional function are orthogonal.** "The estimate might be accurate or not and yet be largely in the service of a denial." **A belief layer must not be implemented as "the emotionally driven claim is the false one."**
- `[T]` Ch15 · L15.2 — the shock wave reaching an unattached grandchild does **not** need a second edge type. The dependence is **denied — invisible to the family** — and the path is the ordinary two-hop one Bowen supplies: grandmother → daughter → son. **Belief layer plus multi-hop propagation, not new topology.**

> A research instrument that reads out what *happened* while the family acts on what it *believes* is missing the mechanism.

**How it is built (Phase D B8, spec revision 25, 2026-10-12; Claude's recommendation, approved by the owner 2026-10-16).**
- **Where the difficulty lies** `[I]`: each person holds a weight per family member, written from the moves they
  sent, received or watched. Each act places it somewhere by its kind (`config/bowen/attribution.md`): a conflict with
  the other side, taking over with the one taken care of, giving way with the one who gives way. "Each says the
  other", "both say the same one" and "both say the children" are not written; they follow from what the family does.
  `M9.6`
- **A readout recovers the sink from belief alone**, and the belief pattern from the sink allocation (`M11.C.26`
  passes, ad hoc).
- **Belief drives appraisal** `[I]`: a person watching two others reacts more when they believe that tie is tense,
  whatever its true state. `M9.7`, `M11.C.36` (passes, ad hoc).
- **What the family focuses on moves the symptom channel** `[I]`: anxious caretaking focuses the body, worry the mind,
  blame conduct. `M1.A.11c`
- **Marital distance blocks improvement** `[I]`: while both spouses' felt contact on their tie is below a quarter of
  what they want, nothing addressed to a symptomatic child of theirs lowers the child's anxiety. `M5.C.1`. Every
  couple gates its own children, including the families partnering makes (spec revision 59, T-219 (2)).
  `M11.C.14`'s null failed: firmness keeps impinging, and talking it out calms once the symptom ends. The owner
  restated it at revision 31 (2026-10-16): no technique may *lower* the child's load against a no-technique arm; the
  difference between techniques is reported. The gate blocks help, not harm. Built in revision 31 part B, with a
  catch: a scripted act is the parent's whole week, so a technique also crowds out the parents' own acts, including
  their conflict with each other that the child watches. The no-technique arm therefore has the parents hold back on
  the same weeks. Both techniques then pass, but they pass with the gate removed too: in this family the gate has
  almost nothing to block, so the pass shows that no technique helps, not that the gate is the reason.


### 9.6 Social cues and signal channels *(spec revision 55, built 2026-11-08: T-202, the owner's decisions Q1–Q11 of 2026-11-07, the plan's D1–D6 and the draft approved 2026-11-08; off by default)*

**For:** what a person reads in a move besides its kind: whether the other is attending, approves, expects something,
is upset; and how anxiety leaks into a move the sender did not choose to send.

**Does:** when `social_cues_enabled` is on (`M4.C.1f`; it is **off** by default, and with it off a run is the run of
the engine before this revision, record for record), every move carries four **signal channels** — words, tone, face,
posture — each a vector over four **cues**: attention, approval, expectations, distress, each in [−1, 1], the threat
pole negative (`M1.F.1c`, `M4.C.1e`). The engine sets them at act; no policy chooses them.

- **Words carry no cue.** The move kind's two components already are what the words say, so the word channel is the
  baseline and only a departure from it on another channel adds a felt change (the deviation form, plan D1). With the
  three nonverbal channels empty, a move feels exactly as it did before the revision (`M4.C.1f`). `[I]` in form.
- **Leak** (`M4.C.13`). A sender's acute anxiety above its defence threshold leaks onto tone, face and posture as
  expectation and distress at the threat pole, in proportion to the excess. `[K]` `[D]` (`KS08.4`, the expectation in
  the mother's voice); sizes `[I]`.
- **Attention is finite** (`M4.C.15`). A sender carrying a lasting stressor sends a lower attention cue. A proxy for
  `life_energy` (`M1.A.10`, `M6.I.3`, not built), stated as one (plan D3). `[K]` `[D]` (`KS07.6`); sizes `[I]`.
- **Reading** (`M4.C.11`, `M4.C.12`, `M4.C.14`). The receiver weighs the nonverbal channels against the words, more
  heavily the more acutely anxious it is (`M4.C.11`, `[I]`, a premise kept by the owner, Q4). Each nonverbal channel
  is detected or missed by a keyed draw (the `cue_perception` class, `M3.D.4b`); a lower level detects a small leak
  more often (sensitivity). The meaning read carries an error: a bias toward threat that grows as level falls, as
  acute anxiety rises, and as the receiver already believes the sender threatening, plus a spread. **The error is on
  meaning, never on presence:** a channel that carries nothing is never read as carrying something (`M4.C.12`,
  `KS01.7`'s "real or imagined cues", `[K]` `[T]`). No term reaches zero at the top level (`M4.C.14`).
- **Uncertainty intensifies the reaction** (revision 65, T-203, `M4.C.16`). A target's appraisal of the cue parts of a
  move is scaled by `1 + cue_uncertainty_gain × v`, where `v` is the variance of the cues the sender sent it over the
  last `cue_uncertainty_window` weeks: the same mean cue with more spread is felt more. `[K]` `[D]` (`KS10.1`, one
  sentence); form and constants `[I]`. `KS09.8`'s intermittency reading is the extraction's and is not built on.
- **The cues move the two drives and are not drives** (`M4.C.1e`). Each cue moves felt contact and felt impingement by
  two config weights: attention moves contact; approval moves both, impingement more; expectations and distress move
  impingement (the side of distress is `[X]`: the corpus does not say, Q3). A received attention or approval cue
  below what the receiver believes about that partner reads as too little (an unmet expectation).
- **Expectations are beliefs** (`M9.9`). Each person holds a cue belief about each partner, smoothed from what it
  reads as a target. A parent's believed distress about a child leaks back onto the parent's own moves toward that
  child, so a false belief can start a projection with no signal from the child (`M7.E.1d`, `KS09.3`); what follows
  is learned, not written.
- **Self-attribution by channel** (`M4.C.6`). With the cues on, an agent with `systems_perspective` discounts the
  nonverbal part of a received move in proportion to its own recent leak on that tie: what looked like the other's
  tense face was partly a reflection of its own (`KS17.3`, `[K]` `[T]` `[M]`).
- **A private hop carries words only** (`M1.F.4`, Q9); a witness reads all four channels from its own position
  (`M4.C.9`).
- **No roles** (`M1.A.14b`, `M11.G.5`). No config key or `Person` field names a role (`config/lint/role_labels.md`,
  scanned by a test). Who supplied attention, approval and help to whom is a readout computed after a run
  (`src/bowen/readouts/roles.py`, the kinds in `config/lint/supply_kinds.md`), and nothing the engine or policy reads.

**Every constant is `[I]`.** The corpus names the cues and their directions and gives no magnitude; the 31 keys are in
`config/bowen/constants.md` and `constants_changes.md` (revision 55). The unit gates and their mutants are in
`docs/review/social_cues_unit_mutation_gate.md` (20 of 20 proved).

**Tested by:** `tests/bowen/test_social_cues.py` (the mechanics, `SC-1`–`SC-10`), `tests/test_repo_layout.py::test_m1a14b_sc11_no_role_field`,
`tests/bowen/test_roles_readout.py`, and the six composite criteria `M11.C.50`–`M11.C.55`
(`src/bowen/ensemble/criteria_sc.py`, and `criteria_d2.py` for `M11.C.55`), each run with the cues on in both arms.
Their verdicts are in the ensemble and mutation records, not here. At the 40-seed probe before the regeneration, with
the constants as declared, only `M11.C.53` (a preoccupied spouse is felt as less attentive) showed a direction that
its mutant removed; the owner chose to record all six as found, with no tuning (2026-11-08).

**Two of the passes were probed, and one criterion was changed.** `M11.C.52`'s and `M11.C.55`'s passes were measured apart from the records (T-208, T-206; `docs/review/2026-11-09_sc_pass_probes.md`), and neither is a finding about what its criterion names. For `M11.C.55` the owner decided two changes, built at revision 57 (T-206): the child's learned value on the supplying kinds is compared with the child who supplied that parent most before the window and with chance (the parents supplied ÷ the children), both of which have to hold, rather than with the first-born, who predicts the window below chance on this family; and the value is read `relief_lead_weeks` (52) weeks before the window instead of at its start, so it is not the value the policy selects by over the window. Birth order is reported beside the arms. The criterion still cannot show that the supplier is learned rather than given: the predictor is the policy's own selection input, and with learning off it names no one (`M11.5`). For `M11.C.52`, revision 70 adds `M11.C.52[by channel]` (T-209): both arms give the member the perspective, and the baseline switches off only the by-channel discount (`nonverbal_reattribution_enabled`), so the other paths act in both arms and a pass is carried by the discount alone (pending owner review).

---

## 10. Readouts — including the three that lie

**Two outcome axes, minimum.** `[T]` Ch10 · L10.1 — family group therapy reliably relieves symptoms and "does not provide the structure for a higher level of differentiation of self." **A single wellbeing scalar cannot represent this chapter at all.**

**What to report:**

| Readout | Source |
|---|---|
| Which generation carries the symptom, as a probability across three | `[M]` Ch16 · L16.3 |
| Which specific person is most often the symptom-bearer, and how concentrated | `[T]` Ch09 · L09.2 |
| Which tie ruptures first, and when | `[M]` Ch10 · L10.5 |
| Mean differentiation trajectory over 40 years, with a band | `[M]` Ch16 · L16.3 |
| Share of anxiety bound by each of the **three** mechanisms, with the distance baseline reported **separately** | `[T]` §7.1–7.2 |
| Rate of "the language of the triangles" — emotional issues between people, withdrawal, silence, cliques, alliances, gossip about an absent member | `[T]` Ch20 · L20.3 |
| The coach's own reactive state | `[T]` Ch20 · L20.2, Ch10 · L10.10, Ch19 · L19.1 |

**Never a single run.** With twelve agents there is no law of large numbers to lean on. A single trajectory is a sample, not a result.

### 10.1 Three readouts that will lie to you

**1. Overt emotionality is not monotonic in level.** `[T]` Ch16 · L16.4 — "People in the moderate range of differentiation have the most intense versions of overt feeling." **It peaks in the middle.** Any readout using visible emotionality as a proxy for differentiation is wrong **in exactly the band where most agents sit.**

**2. Position-taking behaviour does not mean differentiation.** `[T]` Ch10 · L10.12 — the fifth band, upper 25–50: dogmatic, compliant or rebellious. ⚠ *Scope corrected 2026-08-28:* "intellect in the service of the relationship system" is said of "**Some of those in this group**", not the band. **And the readout is not thereby non-monotone** — that was an inference this document made and the spec has withdrawn (`M1.A.3c`): a monotone curve whose mid-band positions are counterfeit fits the source equally well, and separating appearance from substance is §5.6's job, not the shape function's. These agents score high for the wrong reason.

**3. Any estimate of differentiation is biased by construction — and the measurement literature bears this out.** `[T]` Ch17 · L17.2 — pseudo-self is lent, borrowed and traded between people, which "**results in false readings when one attempts to estimate levels of differentiation.**" Recoverable only over a life course. **A coach-side or readout-side estimate must be modelled as biased and noisy**, not as a clean read of the true value.

> This is the one place the model has external corroboration. The DSI's Fusion With Others subscale — the construct most directly about self borrowed from others — produced reliabilities of .57–.74 and **no significant relationship to psychological adjustment, problem-solving or relationship satisfaction**, while the instrument's other three subscales worked at α ≥ .80. It took a five-year rebuild. Suggestive, not proof; but it is what Bowen's claim predicts would happen, and it means agreement between this model and a DSI score is weak evidence for both.

> **Gossip is a readout of the communication layer, and it moves inversely.** `[T]` Ch21 · L21.9 — gossip volume **rises as direct contact falls.** The only instance in the corpus of rerouting at the communication layer.

### 10.2 The coach's own state is a detector

**Does:** Bowen's earliest reliable indicator of rising system anxiety is not the group's behaviour but **his own urge to become critical** of the faculty for being overcritical of trainees. Prescribed sequence: restrain the urge → assume he is playing a part → work on himself → identify which of three named lapses applies (**lost contact / failed to state position / failed to detriangle**) → modify it.

**Source:** `[T]` Ch20 · L20.2 — with three qualifications: "I **often** noticed this first" (not always); the triangles readout is "**another** way of detecting", so self-state is one of two routes; and the three lapses are *recalled*, not diagnosed in the moment. `[T]` Ch10 · L10.10 gives three more readouts of coach fusion: atypical patterns, slowed progress, family passivity.

> **A stateless external coach loses one of the two detection channels entirely.**

---

## 11. The acceptance tests

Eleven property tests over ensembles, written before tuning. Two properties matter more than their content: each **asserts a direction of difference between two arms**, not an absolute threshold, so it survives recalibration; and each must be **proved failing by mutation** — delete the mechanism it names, confirm red, restore — because a test over a stochastic ensemble is exactly the kind that passes for the wrong reason.

| # | Test | Implements | Grade |
|---|---|---|---|
| 1 | **Differentiation protects.** Two families identical but for `basic_level`, same stressor schedule: the lower-`basic_level` family reaches symptom threshold sooner in a significant majority of seeds. | Ch09 · L09.1 — symptoms are a threshold on the functional level, and transfer scales inversely with the basic level | `[D]` |
| 2 | **Symptoms concentrate.** Load lands disproportionately on the member who received the most projection-type events, not uniformly across children. | Ch09 · L09.2 — the two falsifiers Bowen supplies; Ch16 · L16.3 — the primary projection object emerges *lower*, minimally involved siblings about the same, those outside the process *better* | `[D]` |
| 3 | **Triangling relieves the seeker and costs the third.** After a `TRIANGLE` move the seeker's anxiety falls, as far as the recruited third helps (less if the third is anxious or closer to the partner), and the third's rises within the same tick. The partner is not relieved by it (owner decision 2026-10-09; before, "relieves the pair"). | Ch09 · L09.3; Ch08 · L08.5 — parental conflict subsided precisely as the parents rejoined forces and resumed projecting | `[D]` |
| 4 | **Cut-off trades now against later.** `CUTOFF` drops the actor's acute anxiety immediately and raises the family's total anxiety at the next nodal event, against a matched no-cutoff arm. | Ch10 · L10.3; Ch08 · L08.2 — zero re-activation latency on reunion | `[D]` |
| 5 | **The system pushes back — and it is a debit, not a script.** After `I-POSITION`: tension rises for a bounded window, the push-back appears as **symptom in a named third person**, the trajectory is a **damped oscillation with hysteresis**, the reaction **decays unless fed**, and skipping the next-day follow-up **reverts** the gain. Absence of any reaction means the move did not land. | Ch02 · L02.3 and Ch03 · L03.3 for the observation; Ch21 · L21.4 for the ladder, the follow-up and the diagnostic rule; Ch10 · L10.11 for the mechanism | `[M]` `[T]` |
| 6 | **Transmission is multigenerational.** Over three generations with no external stressor change, mean `basic_level` in the projection line declines while the non-target line does not. | Ch16 · L16.3 — and the clean controlled comparison it supplies: two families at identical levels, one keeping contact (symptom-free for life, level preserved next generation), one cutting off (symptoms, dysfunction, lower level next generation) | `[D]` |
| 7 | **Position, not skill, makes a professional useful.** Hold the coach's parameters fixed and vary **who talks to whom in whose presence**. The topology arms must differ. | Ch01 · L01.4 — multi-channel contact distorted within minutes while staff held excellent intellectual understanding; Ch10 · L10.4 — "any third person… no matter what the subject matter"; Ch19 · L19.3 — silence is captured; Ch17 · L17.3 — the observer changes the configuration | `[M]` |
| 8 | **Endogenous incidence lands near the national rate.** Aggregated over a large ensemble, model-generated illness and job-loss incidence by age falls in a stated band of published rates — **counting endogenous events only**. | §9.2 — statistics as a calibration target, never an event generator | `[I]` bands |
| 9 | **Sibling position shapes functioning, most at mid-scale.** Three arms across `basic_level` at the same sibling position: the mid arm shows the largest position-typical behaviour (spec `M11.C.9`; §3.11). The earlier form held differentiation constant. | `KS12.1`, `KS12.5` `[K]`; Ch21 · L21.5 names the concept only | `[D]` |
| 10 | **Cut-off begets cut-off.** A generation containing a cut-off produces more in the next than a matched arm without one. | Ch16 · L16.3 — the positive feedback loop; Ch18 · L18.1 — cutoff is an *input* to intensity | `[M]` |
| 11 | **Removal produces three phases, not a step down.** The institutionalization arm reproduces rise → partial relief with redirected focus → sustained residual; hospitalize-and-release reproduces a temporary dip and re-escalation on return. Total system anxiety is conserved across the removal to a stated tolerance. | Ch08 · L08.1 — removal fires off the **remaining members' tolerance**, not the patient's severity; §7 I6 | `[M]` |

### 11.1 Four tests the corpus asks for that the eleven do not cover

| # | Test | Source |
|---|---|---|
| 12 | **Curing a symptom without changing the deficit raises tension.** Remit a spouse's dysfunction while leaving the functioning balance intact: marital conflict must **rise**. | `[T]` Ch12 · L12.2 — the wife's drinking remitted and her regaining self was followed by "a period of fairly intense marital conflict"; `[T]` Ch07 · L07.2 — harmony holds "as long as the disabled spouse does not recover". The general rule is Ch21 · L21.9: **a chronic adapter who stops.** *The chapter's sharpest falsifiable prediction.* |
| 13 | **Help relocates incidents; it does not reduce them.** A coach that supplies help and instruction produces **the same incident count in different locations**. Score count **and location** — relocation from the community back into the family is "a hopeful sign", so count alone gets the sign wrong. | `[M]` Ch08 · L08.3 |
| 14 | **Management technique has zero independent effect while marital distance is high.** Any intervention aimed at the symptom-bearer must produce **no improvement** in that condition. When the parents are close, "they could do no wrong" — firmness, permissiveness, punishment and talking it out all work. | `[T]` Ch04 · L04.2 |
| 15 | **Death destabilises exactly as recovery does.** A stabilising arrangement built on one member's impairment must break on that member's **death** as well as on their recovery — the stabilisation holds "as long as the incapacitated one **lives**". | `[T]` Ch07 · L07.3 |

### 11.2 Differentiation and stress order the conditions  *(spec revision 10, approved 2026-10-06)*

**Lower differentiation and higher stress each exacerbate the pattern** (spec `M11.C.41`) — *the general
shape most mechanisms in the model share.* **Does:** four arms cross a lower and a higher `basic_level` with
a lighter and a heavier stress load. At either level, more stress means more acute anxiety and a larger share
of reactive moves; at either stress load, lower level means the same. The two mixed arms — low level under
light stress, high level under heavy stress — are not compared with each other, because which is worse
depends on magnitudes the corpus does not give. **Source:** `[D]` the project owner, as domain expert
(2026-09-22): most mechanisms are proportional to level of differentiation of self and to the stress being
experienced, and lower differentiation with higher stress means more anxiety and more exaggerated patterns
of functioning, such as more reactivity. It agrees with test 1 above and with §6.1's routing capacity, which
1979 Tape 5 ties to differentiation and principally anxiety. **Not** a readout of overt emotionality, which
peaks mid-scale (§3.1).

### 11.3 What revision 32 changed, to finish version 1  *(2026-10-17; Claude's recommendations, decided by the owner the same day)*

Every item below was first decided under the owner's instruction "proceed using your own recommendations" and then
reviewed by the owner one at a time on 2026-10-17 (`docs/archive/implementation_plan_phase_d.md` §4.12). Where each criterion stands is generated in
`docs/version_1_status.md`.

- **Test 7, the coach's position, is built.** A coach takes a member's side when that member consults him without
  telling the others (`SPLIT`, Ch19 · L19.3), and stays on it for `coach_side_window` weeks (4, `[I]`, its own constant since revision 64, T-021, so tuning how long a triangle act stays active leaves test 7 alone). While on a
  side he holds no live position (§13.1's `positions_live`), and his contact lands nothing. Instead, to the member he
  sides with, it lends pseudo-self (revision 70, T-019): the over-functioning transfer with the coach as the giver,
  which raises her functional level and not her basic level, and goes back once the side lapses, not before (his own
  over-functioning move toward her shifts nothing then, or it would undo the loan) (`[K]` KS18.5 names
  the failure; the sizing and the return are `[I]`, pending owner review). Since revision 71 (T-297) only a contact
  move lends (`coach_lending`: `STAY-IN-CONTACT`, `I-POSITION`, `OVERFUNCTION`, `TRIANGLE`); his `CUTOFF` withdraws
  contact and lends nothing, because borrowed self is negotiated in the relationship (*FTCP* Ch. 16 ¶64 `[B]`) and
  comes from being seen as on her side (KS18.5 `[K]`); the class is `[I]`; the owner chose it on 2026-11-27 ("all but cutoff", Claude's recommendation).
  A move still in flight when he retires (`M2.A.0k`) neither lends nor lands, nor (since revision 72, T-301) shifts
  anything for a member he is not sided with. `[I]` in form; the rule
  that a sided coach "does not count" is §13.1's `[T]`. P9 described the sided coach as drawn in by a `TRIANGLE`, but
  a family member's moves toward a professional are `SPLIT`, `FRAME_AMBIGUITY` and `DISPLACE` (§5.7), so `SPLIT` is
  the reading. He has no move that declines, so he always goes along: a declared premise of test 7's sided arm, not a
  result (`M11.C.7`, the owner, 2026-10-24, D29). The landed contacts follow the gate; whether the couple's reactivity falls more with a joint coach is
  left to emerge. Before the nodal-event spike it barely moved in any arm; with the spike, coaching both spouses lowers
  it more than coaching one or a sided coach, at the edge of significance, and one spouse does no better than sided. **The gate acts in every run with a coach**, not only
  in test 7's: under the policy the spouses `SPLIT` toward Dr Halim on their own (57 times in ten years on one seed),
  and each time he holds no position for the following weeks. In `M11.C.17`'s coached arm this cut landed contacts from
  8.2 to 5.5 over 12 seeds (ad hoc). Test 7's arms withhold the spouses' own `SPLIT`s toward him, so the only side
  taken there is the scripted one.
- **Test 4's arms.** The no-cutoff arm now holds the tie open for the whole run. Before, the policy cut the tie by
  itself in every baseline seed, so both arms held a cutoff when the nodal event came. The later cost the test reads
  builds while the cutoff holds (the "too little" side, refused approaches, a reactive cutoff's cost). **A nodal event
  now also spikes it** (the owner's form, "cut ties, as TRIGGER"): each cut-off tie (rejection held) of a person a
  nodal event reaches takes a `TRIGGER`-sized spike for that week. A tie that is only not interactive (a retired
  coach's, a removed member's while away) is not a cutoff and is not spiked. Before, only a `TRIGGER` did, though `M4.C.1c` required it. `[I]` in size; the
  requirement is `M4.C.1c`'s.
- **Test 3's helper.** `M11.C.46` reads the seeker's relief with a third closer to the seeker against one closer to the
  partner. An anxious third was tried first and did not lower the relief, because the stress that made the third
  anxious reached the seeker too, and the calm term (`1 − excess / 100`) moves little at the triad's resting anxiety.
- **The `I-POSITION` criteria and the mover's level.** Since cutoff became rejection (revision 16), a mover at level
  40 is too anxious to hold past the first opposition, so no sequence completes. `M11.C.32` now declares a mover at
  60. `M11.C.29`'s budget limb is proved by a unit test instead, and its time-course limb is reported as composite.
  Whether `hold_gain` and `defence_threshold` (`[I]`) should be resized for the post-revision-16 model is the
  owner's. *Revision 39 (the owner's D21, 2026-10-24):* `M11.C.29`'s mover is at level 60 in both arms, as in
  `M11.C.32`, F's spell is paused over the act's window, and completions are reported; the row fails if no genuine
  `I-POSITION` completes (mixed: the budget limb premise, the time course composite). In its first run after the
  change (2026-10-26, `docs/review/stage_3_step_8_criteria.md`) the genuine arm completed in 1 of 100 seeds and the row
  failed on the time course; in 30 seeds read ad hoc, most sequences failed `PREPARE` (T-138). A new criterion, `M11.C.49` (mixed, the owner's D20), compares a
  genuine `I-POSITION` said by a mover at level 35 and at 60, each against its own control on the same seed, F's own
  `I-POSITION` withheld otherwise: the family's excess and the `CONFLICT` share on the tie should rise more at 35
  (composite limbs); the target's felt impingement is reported (the premise limb, which `M5.F.4` sets higher at 35;
  never a finding). In its first run neither composite limb resolved (T-137; the same page).
- **Test 9 is proposed out of version 1.** No rule reads sibling position (§3.11), so it needs a mechanism, not a
  gate.

### 11.4 What revision 33 changed, to begin version 2  *(2026-10-19; version 2 stage 1, decided by the owner the same day)*

Version 1 is frozen at spec revision 32 and the tag `version-1`; version 2 begins at revision 33. Stage 1 is one
engineering batch (`docs/implementation_plan_version_2.md` §1). It adds no rule. Its decisions, D1–D7, are the
owner's, taken as recommended on 2026-10-19. Which verdicts it moved is measured, not predicted, in
`docs/archive/version_2_stage_1_changes.md`.

- **The grid engine is retired** (`M13.2`, D1). `src/engine.py`, `src/main.py`, `monte_carlo.py`, their 37 tests and
  `docs/model_config.md` are removed from the tree and kept at the tag `version-1`. A test fails if any of them comes
  back or is imported. The rule that the frozen engine stays green no longer applies.
- **Whether a triangle is active is decided by presence** (`M8.5`, D3 (b)). The code already did this; revision 33
  makes the spec say so. A triangle with a recent `TRIANGLE` act is active whoever holds its positions. A coach who
  has taken a side is present, so the triangle stays active while §13.1's `positions_live` gives the coach no live
  position and the coach's contact lands nothing. No family member is fused in any run, because no caller passes a
  fusion map. Whether a fused occupant should make its triangle inactive is a theory question with a case each way
  (a sided coach is inside a triangle, which is what being triangled means; a fused position leaves two live
  positions, which `M8` reads as a group that cannot move its tension around). Stage 3 left it unbuilt: `M8.1` is
  *partial* and fusion is a version 3 candidate (the owner, 2026-10-24, D28). `[I]` either way.
- **Every float total is exact** (D2 (b)). Python 3.12 changed how the builtin `sum` adds floats, so a run could
  differ in its last bits between 3.11 and 3.12. Every float total in `src/bowen`, the renderer's included, is now a
  `math.fsum`, and every integer total goes through a helper that refuses a float. The C maths library still differs
  between macOS and Linux, so the golden fingerprints keep their rounding to 8 significant digits; neither moved.
- **The act classes come from config** (rule 9). Which act draws an external agent onto a member's side (`SPLIT`,
  `M8.3`), which acts a family member makes only toward an external agent (`M5.B.4`) and which acts an external agent
  makes (`M5.B.5`) are read from `config/bowen/act_classes.md`. A misspelt act fails at load, as do a class with no
  acts and a side-taking act that is not a move toward an external agent. Kinds built without the classes carry none,
  so the code that reads one fails instead of finding every act in no class. Since spec revision 59 (T-219 (11),
  (12)) the file also holds the reactive acts two readouts count, `M5.D.3`'s three abort branches (read in the order
  written, since the abort draw indexes them) and the outside and inside position acts; all four are `[I]`.
- **Two runs are compared on all of their state** (`M16.T.3`). `canonical_state`, the string by which two runs'
  final states are compared, now includes the stressors still weighing on the family, the deliveries still to land,
  the self-directed acts and witnessed cutoffs awaiting judgement, who last adjusted to whom, the last held stances and
  the estimator's history. Before, two runs that differed only there compared equal. A test walks every field of the
  run's state; the two left out, the event kinds and the draw service, are named with the reason.
- **What a symptom gives back has its own trace row** (`M16.T.1`, D6 (a)). The weekly hold stays summarised (one
  bearer gave 121 rows a year). The release when a symptom ends, and the spill to the partners past the turn, are each
  shown with who received them; week 74 of the seed-7 trace held a spill of 222.4 that the trace did not show.

### 11.5 What revision 36 changed: version 2's group G and the event sizes  *(2026-10-22; built overnight under the owner's instruction of 2026-10-22, each choice decided as recommended and approved by the owner 2026-10-24 in T-125)*

Three decided proposals built as one batch: `docs/archive/proposal_cutoff_anxiety_bridging_and_repair.md` (G1, the
owner's Q1–Q11 of 2026-10-19), `docs/archive/proposal_release_by_tie_g2.md`, and `docs/PROPOSAL — EVENT SIZES FROM THE
HOLMES–RAHE SCALE.md` (the owner's Q1–Q8 of 2026-10-19). The corpus gives the directions; every size below is `[I]`
or the owner's. Each rule changes what an act does or what a tie holds; none writes a pattern outcome (§19): a cutoff
is still learned from felt relief, and what it then costs is the physics below.

- **A cut-off tie's held anxiety weighs on both members** (`M1.D.2b`, `cutoff_threat`). The tie's bound anxiety `s`
  delivers `cutoff_threat_weight × s × bond_energy ÷ 100` to each member every week it is cut, through the stressor
  path. `[D]` Ch10 · L10.3 — cutting off raises system tension; `[I]` the weight, 0.00312, sized so a stock at the
  cap at bond 100 over five years totals about one divorce's load (504 units).
- **The stock is capped, keeps its peak, and decays to a floor** (`M1.D.2b`). On entering the cut the stock is capped at
  `cutoff_stock_cap` (1583, `[I]`: the largest stock measured at a cut before this revision, `docs/review/group_g_readout.md`);
  the excess dissipates, and a `DISTANCE` into a full stock leaves the distancer the remainder. The tie records its
  peak. Each week the tie is cut off, a week with contact included, the stock decays geometrically to a tenth of the
  peak over five years (`[I]`, the owner's numbers, G1 Q3–Q4; the owner kept the decay in contact weeks, 2026-10-24,
  revision 38). The peak, the decay and the floor apply to the cut-off tie only (the owner, D8).
- **Contact bridges the cut** (`M1.D.2b`; `config/bowen/contact_classes.md`). A negative contact across the tie (a
  `CONFLICT` or `CUTOFF` delivered, or any move refused) renews the stock to its peak; a positive contact (`REDUCE_CUTOFF`
  or `STAY-IN-CONTACT` delivered) lets 80% of it go, and, when neither member holds rejection, returns the tie to the
  state it had before the cut; a week with both counts as negative. `[I]` the shares (the owner, G1 Q5–Q6). A faded
  rejection no longer reopens the tie by itself: the tie waits for a positive contact.
- **Distant and conflicted ties are repaired by thirds** (`M1.D.2c`). A tie entering `DISTANT` or `OPEN_CONFLICT`
  (three `DISTANCE`s or three `CONFLICT`s in a row, `M4.G.1`), a cut tie reopening into one, or a tie the family
  declares in one at the start, records its stock as a reference level, so
  the level falls when a tie reopens holding less (the owner, 2026-10-24, revision 38); each positive contact removes a third
  of that level, each negative one adds a third back, never above it; at zero the tie is ordinary. Binding past the
  level raises it. `[I]` the owner's rule (G1 Q7).
- **`CONFLICT` binds** (`M1.D.2a`, `conflict_binding_rate` 0.15, `[I]`, less than `DISTANCE`'s 0.3; the owner, G1 Q11).
  `[M]` KS04.1 — distance binds; the owner extends the mechanism to conflict, `[I]`.
- **`REDUCE_CUTOFF` moves no stock to a third party** (`M5.B.3`, the owner's D7). The third party's cost is the lost
  outlet, `[M]` Ch22 · L22.6, with no stock transferred. **Not shown:** the two-arm test of that cost (G1's A6) found no
  rise in the children's anxiety after a scripted bridging over 8 seeds; no cost was written, and the test stands as
  a strict expected failure (`test_m5b3_third_party_cost_is_the_lost_outlet`) for the owner.
- **A symptom's release is split by tie** (G2, `M7.D.2a`). What the symptom held goes back to the bearer's partners
  on interactive ties to living family members, by bond energy; ties all at zero split equally; the coach takes none
  (`[M]` KS18.5, `M1.E.7e`: the coach tie stays thin); with no receiver the hold stays with the bearer. The spill past
  the turn uses the same shares. `[I]` the split.
- **Every stressor the engine raises is sized from the Holmes–Rahe scale** (`M1.F.6a`, `config/bowen/event_sizes.md`).
  Each kind has a life-change-unit value from Holmes & Rahe (1967), checked against the paper's Table 3 (p. 216),
  where all thirteen agree (T-130), outside the corpus, so each size is `[I]` with its
  source named: `total = lcu_scale × LCU × reach`, `lcu_scale` 6.9 units per LCU (`[I]`, anchored so a job loss, 47 LCU,
  totals the 324 units it delivered before), `reach` 1 for the person it happens to and `bond_energy ÷ 100` through a
  tie. A lasting event delivers its whole size over its weeks. Grief is the spouse's 100 or a relative's 63 LCU at the
  tie's reach (`M6.3g`, `grief_weight` 1.0 replacing `grief_scale`). The additions carry loads for 12 weeks (`M7.C.1l`):
  partnering 50 to the couple, a birth 39 to the parents and siblings, a launch 29 to the child and the parents they
  leave, the coach's retirement 45 at the tie's reach, finding work 26 to the household. Q3 of that proposal (the
  additions carrying a load) stands as the owner decided it and **cites no source**: the case the proposal first cited
  shows an addition moving functioning, not adding load, and the owner may revisit it.
- **An onset is also an illness** (`M7.D.1a`), on whichever channel, since the channels are substitutable (`L08.3`,
  `[B]` `[T]`; D30). The bearer takes 53 LCU (`OWN_ILLNESS`) and each living family member on
  an interactive tie 44 at the tie's reach (`FAMILY_ILLNESS`), for 12 weeks, arriving the week after the onset through
  the stressor path on the `ENDOGENOUS` channel; the evaluation readout's stress term leaves them out (`M11.G.2`),
  the run chart counts them as the exogenous mechanism they travel on. `[I]`.
- **A new composite criterion** (`M11.C.48`, the owner's D12, `[I]`): the run of negative contacts standing on a tie at
  its first cutoff is longer than the mean run standing in that same week on the seed's ties not cut off by then; two
  variants (the Phase B family over ten years, the twelve-person family over forty), 100 seeds; its mutant blinds the
  policy to `CUTOFF`'s learned value. Its verdict is a finding under this revision's rules, reported beside version 1's
  verdicts, never in their place. *Re-sweep of 2026-10-23:* the pass recorded that day is not evidence: the readout gave a
  first cutoff with no matched uncut tie a baseline of 0, and with those left out of both arms the direction reverses on
  both families (T-123, `docs/readouts_phase_c.md`, "Negative runs"). *Revision 43* (T-123, T-163, `[I]`, Claude's recommendation 2026-10-29 under the owner's instruction to proceed, approved by the owner 2026-10-31):
  such an unmatched first cutoff is left out of both arms and counted (`unmatched_cutoffs`), and the criterion runs
  200 seeds, so the sweep's detection-limit rerun never needs more than it sets. At revision 43's regeneration (`da5981f6ec0b`, 200 seeds; `docs/phase_d2_ensemble_record.md`) the criterion **fails** on both families: −0.291 ± 0.12 on the Phase B family and −0.11 ± 0.063 on the twelve-person family, with 1.31 and 13.6 unmatched first cutoffs a seed left out. *Revision 47* (T-179, `[I]`, the owner's option (a) of
  2026-11-02): T-176's trace found the reversal came from the readout, which read a cut tie with no contact by its
  week at a run of 0 against uncut ties that each had a contact; such a first cutoff is now left out of both arms and
  counted (`no_contact_cutoffs`), so both arms carry one contact condition (`docs/readouts_phase_c.md`, "Negative runs"). At its
  regeneration (`0b363cb3186c`, 200 seeds; `docs/phase_d2_ensemble_record.md`) the criterion **fails** on the Phase B
  family with no difference (+0.0286 ± 0.14, the interval containing zero) and **passes** on the twelve-person family
  (+0.344 ± 0.078), in the direction it states. The named mutant `cutoff-blind-to-learned-value` survives there
  (+0.229 ± 0.054, `docs/phase_d_mutation_record.md`), so that pass is not shown to come from the learned value (T-180). *Revision 50* (T-180, T-185, wording only, the owner 2026-11-05): the pass holds with all learning removed
  (`docs/emergence_audit_record.md`), and T-185's probe (`tools/c48_carrier_probe.py`) found it comes in part from what the arms are made of: a cut tie is more often one both members act on, which holds a longer run, and the cutter's other ties run
  longer than the family's. The policy weighs `CUTOFF` the same on every live tie of a person before a first cutoff, so the
  pass is not a finding about learning, and the mutant did not turn it red. *Revision 51* (T-194, T-195, wording only, the owner 2026-11-05): on the Phase B family, where it fails, the arms are unmatched in the same way, and the baseline also mixes tie types and counts ties cut later, so that fail is not a finding about the run before a cutoff either. *Revision 52* (T-196, pending the owner's review): matched on tie class no difference is detected there (−0.004 ± 0.186), and every uncut tie in the baseline is cut later in the run. *Revision 57* (T-185, `[I]`, the owner's Q3 (a) of 2026-11-09): the baseline now reads only the uncut ties acted on by as many of their members as the cut tie (its **sides**: a member acts on a tie by sending across it a move other than the cutoff), so the composition T-185 found is matched out of the comparison rather than described beside it; a first cutoff with no such tie is left out of both arms and counted (`unsided_cutoffs`). Each exit that leaves a cutoff out also reports the mean run of what it left out (`unmatched_left_out_run`, `unsided_left_out_run`), so a drop that selects on the run itself is visible and not only counted. T-185 measured +0.104 ± 0.070 left after matching with all learning off and +0.098 ± 0.082 with learning on; every verdict, count and mutant clause above was measured on the unmatched baseline and is reread at the regeneration on this revision's engine.
- **New fields:** `cutoff_peak` and `reference_level` on the tie (§4, `M14.A`); `tie_state` names five states
  (`M1.B.3`), rejection held meaning `CUT_OFF` (`M1.B.3c`).

---

## 12. What is deliberately not in the model

### 12.1 Five mechanisms that must never be built

Each was proposed on the first reading of the corpus and withdrawn on the second. They are recorded rather than deleted because a mechanism that is merely absent gets re-invented.

| Not this | Why | Ledger |
|---|---|---|
| **A permission scalar** — the excluded third gates a dyad's closeness | The mothers **approved** the father–son efforts and the efforts still failed. The gate is the incumbent's **unreleased investment in the competing tie**, which the model already has. | L02.1 |
| **Ally cancellation** — support from a family member cancels a differentiating move | Bowen never says it. The mechanism is **displacement**: an ally opens a new peripheral triangle. Active detriangling of an ally is verbatim and goes in; the cancellation term does not. | L21.2 |
| **A durable projection target queue** — remove the symptom-bearer and a replacement permanently takes the position | **Bowen retracts this himself and dates the error**: six months of observation confirmed the uptake, two and a half years reversed it. Fast redirection survives; durable uptake does not. | L01.7, L04.6 |
| **Distance as a depletable relief stock** | No per-move draw-down exists. The relief is **availability knowledge** — "even if he never went to it." | L18.3 |
| **"Content is noise"** as an argument for the deterministic core | Not in the text. Bowen gives two *attention* prescriptions; his own blame-versus-responsibility hazard **requires** reading an inner orientation no rate can supply. What survives: the anxiety readout is computable from event rates alone. | L20.3 |

### 12.2 Two things Bowen says he does not know

Recorded so the model does not quietly invent an answer and present it as theory.

- **What decides whether a problem stays in the spouse dyad or is transmitted to a child.** "For some reason, their children remain relatively uninvolved." `[T]` Ch06 · L06.5.
- **What selects which spouse takes the dominant pole at identical levels.** `[T]` Ch06 · L06.5.

Both are `[I]` in the model. Whatever rule is implemented is the modeller's, and must be labelled as such.

### 12.3 One negative finding, recorded so it is not invented later

**There is no anniversary effect.** `[T]` Ch15 · L15.4 — delayed and prolonged effects are reported (2-year chains, symptoms at 5 years, mourning 6 years late) but **no date-anchored recurrence is named anywhere.**

---

## 13. Two contradictions — **resolved at step 6**

Both were carried as genuinely unresolved through pass 2. **Both are now settled**, and both settled the same way: against the primary source rather than the summaries. Full argument in [`theory/_RESOLUTIONS.md`](theory/_RESOLUTIONS.md). What follows is what the model implements.

> **Why they survived pass 2.** In each case the resolving sentence is in the source and in neither extraction. One of them was a contradiction with a section *heading*. Where a contradiction blocks a decision, go to the text.

### 13.1 Threesome or twosome? — **neither. Three live positions.**

**The finding was never about family members.** Ch03 counts only the family because its therapist is deliberately structured out — "the family work on its own problem in the hour while the therapist **observes from the sideline**". Ch14's section is headed "Family Systems Therapy with Two People" and describes, in its own words, "**the triangle of the two most important family members and the therapist**", with "clearer definition of the therapist's functioning **in the triangle**."

**Both configurations satisfy one rule.** What changed between 1959 and 1975 is who occupies the third position, not how many are needed.

```
positions_live(group) = |{ p in group : present AND not fused into another member }|
```

- An external agent in the outside position **counts**. `[T]` Ch10 · L10.4 — "any third person… no matter what the subject matter."
- An external agent who has taken a side **does not** — he has fused into one of the two.
- A member present but **emotionally inactive** does not. `[T]` Ch17 · L17.1 names that state directly.

*In the running model (revision 33, §11.4):* the predicate is computed in three places, and only one reads a side.
Whether a triangle is active (`recompute.recompute_triangles`) and whether a witness holds a live position
(`visibility`) are fed presence only: no caller passes a fusion map, so no family member is fused, and a coach who has
taken a side is still present. Whether the coach's contact lands (`external.coach_live`) is fed the coach's side, so a
sided coach holds no live position there. An avoidance gate is not built; its uncalled helper was removed at revision 39
(D27), and no family member is fused in a run (D28).

**This also dissolves the "reversal" in Ch14.** In Ch03 a family member talking to the therapist *removes* the third position, leaving a twosome that can avoid; in Ch14 the therapist *is* the third position, so talking to him keeps three live. **Same act, opposite meaning, because the third position moved — C10 applied to technique.**

**What Ch14 actually changed**, each with its own stated motive and neither about group size: the child was removed because "in the **physical presence of the child**, it was difficult to get the parents to focus on themselves"; and communication was routed through the therapist — which is not new in Ch14 at all (Ch10 states it in 1971 as "in use more than five years"; Ch11 dates it to "after about 1962").

### 13.2 Does a witness help or displace? — **alignment is the gate, not knowledge.**

**Nothing in the corpus penalises a witness.** What is penalised is a second person **taking a position on the mover's behalf**, because that opens a new peripheral triangle and the tension slips into it — which Bowen names as his own undoing: "I had done fairly well in detriangling myself from one triangle, only to have the tension slip into another triangle; **this pattern had been my undoing.**"

Every statement of the rule is in the language of sides: "come over to **my side**", "getting on my 'side'", "align themselves", "taking sides with me".

**The chapter's one worked ally case settles it.** His younger sister wrote "**I am back of you if I can be of help**" — she already knew everything. Bowen calls it "a red flag" and handles it until "**she retreated from taking sides with me**." Her knowledge was untouched; only her position changed.

**And the same chapter contains a witness who succeeds.** His wife "had no direct knowledge", was present throughout, and "**did not ask a single question nor make positive or negative comments about my family at any time during the trip. This had never happened before.**" He reports her non-participation approvingly, in his most successful effort.

**Ch10 bars alliance from the helper's side in the same terms:** the therapist may help "**without being perceived as against the family**." Its spouse is the *target* of the move and the next mover — the "important other" from whom energy is withdrawn — never a supporter.

**Three objects, three rules.** Conflating them is what produced the contradiction:

| Object | Rule |
|---|---|
| **The programme** | Tell no one **inside the system** — not because knowledge leaks, but because inside the system knowledge produces alignment |
| **The act** | **May be announced**, to the party in that dyad. Ch10 does so, leading with confidence in the other's competence |
| **A third party's position** | **Must be neutral.** A knowing non-aligner is free; a supporter is detriangled; a helper helps only from a position not perceived as against the family |

**Secrecy is therefore a hazard rate over alignment, not an independent gate** — which is why the rule is scoped in the same sentence to "another person **who is part of the system**", and restated a third time hedged ("it is doubtful that any differentiation will result").

```
if third.position == NEUTRAL:            effect = none
if third.position == ALIGNED_WITH_MOVER: open_peripheral_triangle(third, mover)
if third.role == EXTERNAL and perceived_against_family(third):
                                         open_peripheral_triangle(third, mover)

P(align | knows, inside_system)  = high     # "as if by telepathy"
P(align | knows, outside_system) = low      # the wife
```

**One move this adds to §5.7.** `PREVENT_ALIGNMENT` — preemptive, and previously unmodelled. Ch21's two deliberately contradictory letters, sent in the same mail within the hour, exist for exactly this: "**The conflicting messages were designed to prevent any one segment of the family from getting on my 'side.'**" The repertoire has `DETRIANGLE`, which is reactive. It has nothing that acts on *potential* alignment.

**And a third secrecy mechanism**, in the source and in neither extraction — `[T]` Ch21 · L21.11: "**the element of surprise that is essential if a differentiating step is to be successful.**" Surprise attaches to **the target**; latency and ownership attach to **the mover**. Three mechanisms, two objects — which is why an announced *act* costs nothing.

### 13.3 A third, smaller one: when is the basic level fixed?  ✅ **DECIDED 2026-08-26 for the model** — `[X]` among Bowen's papers; Kerr 1988 `[K]` fits the decision

| Chapter | When |
|---|---|
| Ch21 (1972) | consolidated **in a marriage** |
| Ch22 (1974) | **early childhood**, with movement in both directions in childhood *and* adulthood |
| Ch16, Ch17 (1976) | when the young adult **leaves the parental family** |

Ch21 contradicts *itself* here — the freeze claim and a "basic increase… which can never return to the former level" sit ~5,000 words apart in different sections and neither refers to the other.

**Settled by `FE04.9`.** Kerr, 1988, in writing:

> "**Basic level is fairly well established by the time a child reaches adolescence and usually remains fixed for life, although unusual life experiences or a structured effort to increase basic level at a point later in life can lead to some change in it. Clinical experience suggests that a person must be self-sustaining and living independently of his family of origin to be successful at modifying his basic level of differentiation in relationship to the family.**" `[K]` `FE04.9`

That is exactly the shape the project had provisionally chosen — **established by adolescence, usually fixed, changeable by structured effort** — so the decision below stands. Kerr's account supports it; it does not resolve the disagreement among Bowen's own papers, so the item stays `[X]` (re-read 2026-11-17, T-118). It also adds a precondition the model had too narrowly: *self-sustaining independence* gates **basic-level change itself**, not only the `I-POSITION` move (§3.12). ✅ **Applied 2026-08-27** as `M7.A.1a`: `basic_level` cannot rise on the slow tick while the agent is financially dependent, however many exchanges completed. Without it an agent could ratchet upward while still inside the exact condition under which the change-back reaction's third rung has teeth — which would have made the fast-clock gate cosmetic.

**The decision, unchanged:** Ch21's freeze-at-marriage is **outvoted by three chapters, two of them later**, and Ch16 explicitly restores slow movement ("it is possible to make slow changes"). So `basic_level` moves — but ⚠ **not by a ratchet.** It is **derived**, an estimator over sustained, broad, load-tested `functional_level` history (§3.2a), with a capacity that **falls continuously toward zero** at the low end (`M1.A.4d`; the earlier "floor at 25" was withdrawn at revision 7). The fast quantity is the **swing** term inside `functional_level`. Do not implement it as frozen, and do not implement it as incremented. This is a modelling decision over a genuine disagreement, not a resolution of it.

### 13.4 What both resolutions have in common

The same predicate sits under both, and it is already the model's own:

> **A position counts as live only if its occupant is not fused into another.**

In 13.1 it decides whether three people can avoid their issue. In 13.2 it decides whether a third party is a witness or a peripheral triangle. **The coach's neutrality, a family member's self-control, an ally's detriangling and the three-position floor are one rule seen from four angles** — which is what Ch10 says outright: the therapist's neutrality and a family member's self-control are "the same operation from different positions."

**Implement it once.**

---

## 14. A note on framing

Bowen states that he deliberately excluded "models from the sciences of inanimate things" — the class this simulation belongs to.

**The scope is much narrower than it first appears.** It is "for my research"; it "governed nothing except the **background thinking of the research staff**"; it is offered "**without saying this should be done**"; it rests on "no more than an educated guess"; and in the same interview **he concedes the identical charge against his own *triangle***: "It sounds almost mathematical." / "You are correct."

So: **a named methodological preference, scoped to his own research staff.** It belongs in the record and it is worth taking seriously. It is not a prohibition and should not be quoted as one. `[T]` Ch17 · L17.5.

**And the wider framing was wrong, which matters more than the narrowing.** In a late interview with Michael Kerr (`KB01`), Bowen gives it as his view that a theory, to deserve the name, must be grounded in nature — in natural phenomena, the same forces that make grass grow and keep the earth turning — and more than once looks ahead to measurement: he is fairly sure the emotional bond between people has **measurable biochemical markers**, if researchers learn to identify them, and he says that with enough funding and enough subjects a biochemical evaluation could replace observing people. **`Q-VALIDATION = NO` records a limit of what he had, not a principle he held.** He wanted measurement and expected it to arrive. Objecting to models of *inanimate* things while demanding that theory be grounded in *nature* are compatible positions, and this project had been collapsing them into one. See [`theory/_KERR_INTERVIEWS.md`](theory/_KERR_INTERVIEWS.md).

**And one more of his own, worth keeping in view.** `[T]` Ch14 · L14.4 — "The type of approach is not a positive index of success in therapy"; family therapy "is still more of an art than a science." Therapist skill may dominate method choice, which cuts against any model where method fully determines outcome.

### 14.1 The objection in Bowen's own written words — 1988

Until 2026-08-26 this section rested on transcripts the project may not quote. The Epilogue of *Family Evaluation* states the objection directly, and it says three things the paraphrase did not.

> "In the 1940s, there were at least two kinds of systems theory already in existence. One was **general systems theory applied to the human by von Bertalanffy. It contained concepts from mathematics**… Another systems theory had been developed to deal with the **new technological advances in radar and the early computers**… **To have used mathematical ideas would have further blurred the long quest toward science. To get beyond mathematics and technology, I fashioned a natural systems theory, designed to fit precisely with the principles of evolution and the human as an evolutionary being.**" **`[B]`** `FE11.2`

**First — it is a declination, not a prohibition, and he says so.**

> "**I am no longer prepared to debate all the issues that go into connecting living matter with a technological extension of the brain. Anyone is welcome to that field if they wish.** I chose to avoid that complexity." **`[B]`** `FE11.2`

A *technological extension of the brain* is a computer. He declined the road and left it open. That is a materially different thing from the standing charge this section had been reading, and it should not be softened in either direction.

**Second — he names the defect that the agent pivot exists to fix.**

> "**It is factual that certain aspects of human relationships can be described by any form of systems thinking, just as any mechanical machine can be a set of systems within systems. The analogy breaks down in the human when each family member has a brain that can control its part in the drama**, and each is capable of thinking, voluntary action, reproduction, and a host of other functions." **`[B]`** `FE11.2`

A lattice of cells updated by a global rule fails that test exactly. **Agents that each perceive, appraise and select their own move do not.** The move away from the grid engine is recorded elsewhere in this project as a design judgement; it is the correction Bowen names.

**Third — he had built and run an impersonal predictive apparatus over this theory himself.** At NIMH the "master theory" made predictions "about **every item of abnormal behavior that might occur, and the therapeutic action that might change it**"; "**If the prediction was inaccurate, it meant that the theory was incomplete or there had been an error in the staff**"; it was "**an impersonal 'rule book' that was always current**"; and "**A theory can be changed at any time by the logical thinking of respected people, but never in response to PERSONAL feelings of the moment.**" **`[B]`** `FE11.1`

⚠ **Stated carefully, because it flatters the project.** That is **continuity of method, not identity of artefact** — his device was a written rule book applied by a human staff and given to the families in advance, and a simulation is not that. What it earns is narrower and still worth having: **the enterprise of building an impersonal predictive apparatus over this theory is the author's own**, so the objection bears on *how* this one is built — mathematics, technology — and not on whether it should exist. Which is what "anyone is welcome to that field" already said.

**And the criterion he set for any such theory**, now quotable from him rather than from Kerr reporting him: "**a theory which proposes to move toward science must somehow be in harmony with the sun and the earth, the tides and the seasons.**" **`[B]`** `FE11.11`

### 14.2 He shortened his own timeline

The project has read Bowen as sceptical about whether human behaviour could become a science. In 1988 he corrected that himself:

> "**Thirty years ago, I was guessing it might be two centuries before human behavior could become an accepted science. The events of the past 30 years have caused me to change that original estimate.** … Serious people have become interested in theory. **When the human believes he can do something, it will be done. It leads me to believe human behavior will become a science by the middle of the next century.**" **`[B]`** `FE11.16`

That is a man who expected the science to arrive, revising the date **forward**, in his last major publication. It belongs beside the paragraph above: `Q-VALIDATION = NO` is a statement about what he had, and this is a statement about what he expected.

---

## 15. Source index

### 15.1 The six corpus sources, and what each is for

The model was built against Bowen's 22 papers and then checked against five further sources. **They are not one evidence class**, and the differences decide what may be taken from each.

| Source | Date | What it supplies that nothing else does | Grade |
|---|---|---|---|
| **The 22 papers** | 1957–76 | The whole spine — every mechanism in §§2–9 traces here first. A single word is legitimately load-bearing. | `[B]` |
| **1979 Basic Video Series**, 6 tapes | 1979 | The latest Bowen *speaking*; the structural-importance ranking (§3.10), the register constraint (§9.3), the taboo-set reversal (§4.6). **No verbatim quotation** — ASR. | `[B]` |
| **Kerr–Bowen interviews**, 15 | late period | *Emotional* defined as instinct; the three societal variables; the four-sink/three-symptom reconciliation; the two-sidedness of the neutrality gauge. **No verbatim quotation** — ASR, and cite the interview rather than the man. | mixed |
| **Kerr & Bowen, *Family Evaluation*** | **1988** | **Twelve requirements moved off transcripts onto written primary text** — see 15.2. The two-axis identity in its primary source; the scale bands with assignment criteria; the transmission magnitudes; the readout schema (§10); and the **Epilogue, which is Bowen's own written prose and the latest primary Bowen text in the project.** | `[K]` Chs 1–10, **`[B]`** Epilogue |
| **Kerr, *Bowen Theory's Secrets*** | 2019 | The estimator's observables; the capacity falloff toward the low end (read at first as a floor at 25); symptom lock-in; the reciprocity inversion; sibling position as a gate rather than an offset. Some chapters `[K-ext]`. | `[K]` |
| **External measures** — the DSI | post-hoc | Exactly one usable figure (§10.1), and its own failures. Not a Bowen text. | — |

### 15.2 What *Family Evaluation* changed, 2026-08-26

**It changed no mechanism in this document.** What it changed is the quality of the evidence under twelve of them — moving each off an ASR transcript the project may not quote, or off one author reporting another, onto written primary text. Five of the twelve are now quotable from **Bowen's own hand**: the general-systems objection (§14), the validity criterion, the family-level differentiation capacity, the three-outcome transmission rule, and *emotional = instinct* (§2.1).

It also **settled §13.3** (see above), retired the three-versus-four-sinks question for good (§7 I2), and supplied the magnitudes in 15.3.

✅ **It raised four items the approved spec did not match. All four are now decided and applied** — `docs/archive/decisions_family_evaluation.md`, decided 2026-08-27, spec revision 4.

| Item | Decided | Where it landed |
|---|---|---|
| **Learning or constitution selects the symptom category** | **both, with an override.** Constitution sets the channel **prior**; a family-focus term can shift it; a constitutional-strength term can override the shift — "**Genetic predisposition to a disease… can be strong enough to override relationship programming**" (`FE08.3`). `FE09.1` was read as bounding it to the *category*; spec revision 9 withdrew that exclusivity (`M1.A.11c`) | spec `M1.A.11c`; §3.9 below, **no longer provisional** |
| **The transition at 50 — licence or awareness** | **both.** The licence stays the behavioural implementation; `FE04.3`'s awareness criterion becomes the band **discriminator at readout**. Neither is reduced cognitive capacity — what differs is the strength of the emotional circuits over the cognitive ones, and a low-level agent argues just as fluently (`FE02.16`) | spec `M1.A.3b` |
| **Anger as the gate** | **the spec was inverted.** A re-read of Ch13 settled it: the gate is the mover's *freedom from* anger. Corrected here at §5.4 and in the spec | spec `M5.D.4`, `M5.D.4a` |
| **A mechanism for `M12.2`'s first unknown** | **no.** `FE07.3` names the **locus**, not the rule — its own hedge is "determined **largely by**" — so the sink allocation stays `[I]`. What does follow is that the allocation is *identifiable* from the belief configuration, which is a readout | spec `M12.2a`, `M9.6` |

**And twenty-odd new requirements came with them**, the largest being that the **belief layer becomes a channel** rather than a parallel store: chronic anxiety runs on *what might be*, and Bowen's own correction of his term has the transfer running **through descriptions** — so `M9` is what the projection process operates *on*. See the spec's revision-4 log.

### 15.3 Magnitudes the corpus supplies  `[#]`

The corpus almost never gives numbers, so the ones it does give are listed together. **All are bounds and shapes, not rates**, and none licenses a per-generation decrement (§12.3).

| Quantity | Value | Source |
|---|---|---|
| Species median `basic_level` | ≈ **40** — below the midpoint of the scale (there is no transition at 50, `M1.A.3`) | `[K]` `FE03.5` |
| Band edges | 0–10 very poor · >60 well · >70 very well · 100 unreachable | `[K]` `FE03.5` |
| Pseudo-self transfer, worked | **35+35 → 55+15**, conserved exactly — the corpus's only arithmetic instance of I4 | `[K]` `FE04.1` |
| Per-generation step, typical | **< 5 points** | `[K]` `FE08.7` |
| Per-generation step, consequential | **5–10 points** | `[K]` `FE07.7` |
| Parent-to-child bound | **never 30 points** | `[K]` `FE07.7` |
| Quantum jump | ~**10 points/generation over two**, under three conjunctive conditions | `[K]` `FE08.1` |
| Full traversal | 3 generations (quantum jump) to 5–10 (typical), **symmetric in both directions** | `[K]` `FE08.2`; `[X]` contested against the owner's band (`M7.E.1f`, revision 31: about 100 to 35 in ten generations at most) |
| Generation length | ~**25 years** | `[K]` `FE08.2` |
| Sibling-position decay | ≥ **5-year** gap reduces predictability | `[K]` `FE10.7` |
| Treatability floor | **upper two-thirds of the schizophrenic range** | **`[B]`** `FE11.10` |

### 15.4 The 22 papers — what each chapter supplies

| Ch | Year | What the model takes from it |
|---|---|---|
| 01 | 1957 | anxiety transfer as a quantity with **per-edge latency**; position ≠ involvement; the coach is capturable by topology; per-hop fidelity; projection is stress-gated; the change-back ladder already present, with an **inequality** success condition |
| 02 | 1959 | investment is zero-sum across ties; symptom moves opposite to system health short-run; avoidance is a **step function of group size**; **"the surface distance controls a deeper interdependence"** — the earliest source for no-decay |
| 03 | 1959a | over/under-functioning as one bistable coupling **held per area**, with a relative, immediate flip; the full change trajectory with time constants; the **two-rung** avoidance ladder; illness on an attempted pull-up; leadership **vacancy** |
| 04 | 1960 | the seesaw as a **conjunction over both parents**; management technique has zero independent effect; the pole is assigned **by acts**; **source position** determines effect; investment **defined and valence-blind**; the retraction of the target queue |
| 05 | 1961 | symptomatic vs basic change, with tight constants; function absorbed by whoever will carry it, **including the professional**; reciprocity sticks with dyad age; **leaders move first** |
| 06 | 1961a | the child's symptom as a continuously-driven output of **directed parental attention**; relief satisfies the goal — the coach's task is **retargeting**; the unit is actionable through any single member; two stated unknowns |
| 07 | 1965 | ego-mass membership as a **continuous stress-dependent weight**; self conserved and traded, symptom absorbs the deficit; stabiliser efficacy, with level gating the repertoire; the sensitivity ranking; the **fused default** |
| 08 | 1965a | removal fires off the **remaining members' tolerance**; separation as **edge-rewiring**; substitutable discharge channels; the separation crisis as an **involuntary reflex**; the professional system is part of the family system; the symptom-first change-back ladder |
| 09 | 1966 | two-level functioning with the corpus's **only arithmetic**; the conserved "immaturity" across three channels with two falsifiers; triangle threshold, **position-value inversion**, permanent decrement; the **belief layer**; sideline coaching ranked worst in 1966 |
| 10 | 1971 | **two outcome axes**; the **per-person life-energy budget**; the neutral third *is* the intervention; no exit from the field; differentiation transfers between systems; the taboo set; institutional acts write beliefs with hysteresis; the **fifth scale band**; **financial dependence as a hard gate** |
| 11 | 1971a | the displacement sequence; **an open channel works without being used**; more contact ≠ more change; design constants; topology beats insight, second instance |
| 12 | 1974 | signed equal-magnitude transfer, hardening with duration, asymmetric to reverse; the **conflict spike** on recovery; a single non-symptomatic node can control the system; the **closeness ceiling** as a two-sided band |
| 13 | 1974a | society as a **symptom-threshold shift**; the conditional togetherness ratchet with a hard individuality cap; the **differentiation state machine**, whose gate is *freedom from* anger (corrected 2026-08-27); the **counterfeit move** |
| 14 | 1975 | routing gain; satisfaction diverging from structural change; the extended family as the site of work — **and seven contradictions with his own earlier text, which is why it is cited last** |
| 15 | 1976 | integration inverts the **overt** response; multi-hop propagation through asymptomatic carriers; **three tiers** of structural importance; **no anniversary effect** |
| 16 | 1976 | **the scale** — the only source for the numbers; three sinks with distance outside the budget; **pseudo-self** as the conserved quantity, solid self exempt; the generational update rule and the cutoff feedback loop; overt emotionality **peaks in the middle** |
| 17 | 1976 | boundary expansion and contraction; **two variables only, reactivity derived**; the **measurement bias**; the coach as a node with conjointly-gated efficacy; his own retractions; the framing note |
| 18 | 1973 | three inputs to intensity — including **cutoff as an input**; anxiety as master gain with **chronicity, not level**; **availability, not a stock**; the downward channels; the decoupling guard |
| 19 | 1959b | the professional's own dysfunction as readout; the critical point (three triggers); three concrete manipulation moves, **including capture-by-silence**; **token concurrence**; **truth and emotional function are orthogonal** |
| 20 | 1972 | the leadership office generalised, with **sphere as a permission**; the coach's reactive state as detector; the rate readout; blame vs responsibility; a sink **outside the family** |
| 21 | 1972 | the timed trace of one move — the most implementable passage in the book; the **verbatim reaction ladder** and diagnostic rule; three efficacy gates; **sibling conflict is a triangle**; the cross-system before/after; six concepts |
| 22 | 1974 | contact reduces anxiety but does **not** raise differentiation; the live-issue precondition and the **mover's-axis** non-monotonicity; unilateral change propagating without consent; the dosage band |

---

## 16. Provenance and how much to trust a convergence

Nine of the 22 chapters report the **same 1954–59 residential project** — Ch01, Ch02, Ch03, Ch04, Ch05, Ch07, Ch08, Ch16 (in part) and Ch19. Agreement among them is one study reported repeatedly.

Known double-counts: **Ch02 (n=5) and Ch04 (n=6) are the same father case series.** **Ch07 rewrites sixteen of Ch06's propositions**, same order, often the same words. **Ch01's father sequence is n = 1, not 2** — "the second father is still in this stage" — so every timing in it belongs to one family. **Ch21 is n = 1**, Bowen's own family. **Ch13, Ch17, Ch18 and Ch20 carry no clinical series at all** — and Ch20 contains **zero cases**, its announced illustrative case never delivered.

| Convergence | Chapters | Independent settings | Weight |
|---|---|---|---|
| Reciprocal functioning | 6 | ~4 | strong |
| The outside position | 6 | ~5 | strong |
| An act's identity depends on hidden state | 5 | ~4 | strong, and missed entirely on the first reading |
| Anxiety conserved and rerouted | 5 | ~3 | good |
| No decay with distance | 4 | ~3 | good, mechanism revised |
| The investment seesaw | 5 | ~2 | weaker than it looks |
| The differentiating state machine | 4 (+2) | ~3 | strong on shape, weak on constants |
| Relief opposes progress | disputed | — | **has a direct counterexample in Ch22** — reducing cut-off reduces symptoms *and* makes therapy more productive. Restate as *relief obtained without structural change*. |
| Calendar time, not frequency | 2 | ~2 | weak; one retells the other |
| The peripheral member moves first | 4 | **1 setting, 2 series** | **weak, and contradicted by Ch05** |

**On that last one — ✅ better resolved, 2026-08-26.** Ch05 says the family *leaders* began differentiation first, usually the overadequate mother; four other chapters say the peripheral member moves first. The project's reconciliation was *two roles, not one contested slot*. Bowen's own account is simpler and fits both observations:

> "**a more differentiated leader began to emerge. Instead of blaming the other person, he focused on himself.** … **After several weeks, the leader's wife began the same slow process** of becoming more sure of herself. … **The differentiation pattern is one in which leadership shifts back and forth, until the entire family is safely out of the danger zone of undifferentiation.**" **`[B]`** `FE11.6`

**It is a relay.** "Leaders first" and "peripheral member first" are the same alternating process sampled at different moments, and neither is the rule. Test 8 should assert the relay — a second mover following the first after roughly **several weeks** — rather than a single mover.

### 16.1 The one place this corpus has independent witnesses

Everything in the table above is drawn from Bowen reporting his own clinical material, so the independence audit can only ever count *settings*. **One source escapes that.** *Family Evaluation*'s two halves were written without sight of each other:

> "**Dr. Kerr has written a major portion of the book, without my knowledge of its content. This has been purposeful.**" **`[B]`** `FE11.0`

Six claims are stated separately by both men in that volume: that projection is **mutual** rather than one-way; the general-systems objection; the three-outcome transmission rule; that dogmatism is negative evidence for self; that the family is not the system's boundary; and that basic and functional levels are separable **by intervention**. That is the project's first clean two-witness convergence.

**The limit, stated plainly:** independence of *drafting* is not independence of *training*. Kerr had been in Bowen's programme for twenty years, and Bowen says so — "**He probably knows more about my theoretical, therapeutic, and organizational orientation than any other person.**" Two observers from one school, writing without sight of each other. Better than co-authorship; weaker than two schools.

---

## 17. What the model can be asked — and the two ways the answer goes wrong

*Added 2026-08-27, spec revision 5. **This section is method, not corpus.** The reasoning is `[I]`; the
regime boundaries it depends on are corpus claims and carry their own grades.*

### 17.1 Why the trustworthy output is a difference

Sixty to ninety parameters, all `[I]`, against no data. So an absolute number — "the symptom appears in
year 14 in 23% of seeds" — is mostly a statement about the invented constants. Halve the softmax
temperature and it is a different number.

**Two arms fix this.** Run the same family twice from the same seed, changing exactly one thing. The
invented constants enter both arms identically, so most of the error they inject is common to both and
subtracts out. What survives is attributable to the change. That is why `M0.4` permits a **direction of
difference between two arms** and forbids an absolute threshold, and why `M11.2` requires ensembles —
paired by seed, so the sampling noise largely cancels too. With twelve agents and no law of large numbers,
pairing is not a refinement; it is the only way a small effect is visible at all.

**Three limits.** Cancellation is clean only for error that does not interact with the intervention, so the
*sign* and *ordering* survive and the *magnitude* does not. It does nothing about a wrong mechanism — shared
structural error does not cancel, and both arms are then confidently wrong together. And both arms must
differ in exactly one thing: `M4.D.6c` is the worked case where a uniformly degenerate policy shifts both
arms and every paired test stays green.

### 17.2 The first failure: fitting one arm

Tune the parameters until the factual arm reproduces a history you already know, and 17.1's cancellation
stops applying — because its precondition was that the parameters were chosen **independently of the
question**. Three things go wrong together: the parameters are now selected conditional on the factual
trajectory; the residual stops being exchangeable across the arms, because the intervention moves the system
out of the region the fit was performed in and 17.3 lists five boundaries where that reverses the sign; and
the fit is **non-identifiable** — 60–90 free constants against a single family, so many parameter sets
reproduce the history and **disagree about the counterfactual**. The difference is **unidentified** — its sign and size vary freely across the parameter sets that reproduce
the history — not unbounded (spec `M11.F.9(c)`; corrected at spec revision 12).

`M11.F.9(c)` makes this a correctness requirement rather than a framing one: a run whose parameters were
adjusted to reproduce an observed outcome is a **fit**, and must never be reported as a comparison.

*One caution about how to read that.* **In this model's regime** — many free constants, one realisation —
a closer fit does mean a less trustworthy counterfactual. That is not a general law. A better-*specified*
model both fits better and extrapolates better, so the rule is about overfitting, not about fitting; a
deliberately poorer fit buys nothing, and fitting *both* arms does not restore the symmetry.

Reproducing a known history is therefore almost uninformative on its own. Two hundred free parameters
against one family will always fit. The asymmetry is what matters: **failing** to reproduce the pattern says
something about the theory; **succeeding** says only that the knobs are numerous.

### 17.3 The second failure: initial conditions are not nuisance parameters

An invented constant cancels between arms **only where it does not interact with the intervention** (§17.1). Some do: the turning-point table below puts a sign reversal on the `outside_ness` threshold, which is invented. That is why Phase C sweeps the constants its composite criteria depend on (spec revision 12; Phase C plan D9), and why Phase E sweeps them all (`M17.E.1`). *Corrected at spec revision 12; this sentence said every invented constant was a nuisance that does not interact.*
**An initial condition is what the intervention acts on.** Mis-estimate it and you do not shift both arms
together; you cross a regime boundary and the sign reverses.

The model has at least five. *They are **turning points**, not cliffs — §3.1's correction removes every
discontinuity from the scale, so the effect rolls off through a region where it is near zero rather than
flipping over an edge. The conclusion is unchanged, and near the turn the effect is small and noisy, which
is its own problem.* They are corpus claims, not artefacts:

| Boundary | The sign turns on | Grade |
|---|---|---|
| Management technique has **zero** independent effect at high marital distance; when the parents are close "they could do no wrong" | marital distance | `[T]` test 14 |
| A third **destabilises** a stable twosome and **stabilises** an unstable one | the twosome's prior state | `[T]` `FE06.1`, `M11.C.27` |
| The same move below the outside-ness threshold produces the **opposite** sign, not a smaller effect | `outside_ness` | `[M]` `M5.F.2` |
| Lock-in reverses past a severity turn — resistance below it, relief above | symptom severity | `[T]` `FE03.9`, `FE07.15` |
| The peace-agree technique **inverts** for a reactive family — a **SAFETY** property with recorded harms | family type | `[T]` `M5.C.1a` for the inversion (`KB06` · K06.4, `KB05` · K05.1); `[M]` for the safety framing: `KB08`'s harms were recorded for forcing conjoint contact, not for this technique |

And overt emotionality is **non-monotonic** in level (§10), so the most available observable maps one
reading to two states.

**Conclusion, and it is counterintuitive:** direction is the *least* robust output under mis-specified
inputs, not the most. "We only asked for the direction" is not the safe request it sounds like.

### 17.4 What survives — run estimates as ranges

Do not pick a point inside your uncertainty. Give each estimate the interval you would defend and sweep the
box; twelve agents make it free, and §7 already requires global sensitivity analysis before believing
anything.

- **Direction holds across the box** → a real result about the theory.
- **Direction flips inside it** → *also* a real result, and the more useful one: the question cannot be
  answered without a distinction the data does not carry, **and the run names which one**.

`M15.D.2` requires the envelope and forbids a point direction; `M15.D.3` requires a flip to be reported as a
finding rather than a failure.

### 17.5 Import, and what it does not change

`M15` specifies a family-diagram importer for Phase E. Structure imports as **values** — topology, tie kind,
sibling rank, dated events — and that is most of what `M2` otherwise needs by hand. **Ratings import as
ranges**, never as points, for the reason in 17.3.

Four things the import must not do, each of which looks reasonable in adapter code: wire a warmth rating to
`investment`, which is **valence-blind** and would invert the sign on exactly the conflicted families the
model is for (§4, `M1.B.8`); treat a genogram's single "distant" line as one state, when it covers both a
rupture and a resolved low-contact tie — the discrimination §4 calls the most consequential in this part of
the theory; let a **functional** reading initialise `basic_level` (§3.2a, `M2.A.0c`); or import the
identified patient, which is an **output** (§9.4, `M2.A.2`) and belongs in the belief layer if anywhere.

**None of this makes the model able to speak about a real family.** `M11.F.9` holds regardless: import
changes what is convenient, not what is knowable.

### 17.6 Reading a run — the log and the trace

*Added 2026-08-28, spec revision 6. `M16`.*

**Every run produces a log, and the log is a causal trace rather than a list.** Each event is recorded with
its full record (§9) plus the **reason it was chosen** — the propensity scores and the draw — and the
**effect it had** beside it: each receiver's change in anxiety, the tie deltas, any triangle position
change, any reallocation across the three sinks, and the invariant results for that tick. Belief writes
(§9.5) are tagged apart from ground truth: each is a `BeliefWriteRecord`, and a tie belief's carries the tie's true
value, so belief − truth can be read per tick (spec revision 61). The truth is the tie's state when the belief is
written, at step 3, before that week's appraisal; the resting beliefs an entry writes are logged too (spec revision 62). Without the reason and the effect, an event log shows behaviour
and not causation, which is most of what the agent model was supposed to buy over the grid.

**A deterministic renderer turns the log into readable text.** By template, no language model, same log in
and same text out. The worked trace in `agent_model_proposal.html` §4.2 is the shape — the "What it does"
column is the requirement, not an illustration. It renders one agent's view as well as the whole family's.

**The log is also an input.** §5's fourth form of a landed coaching contact is *delayed self-observation* —
presenting an agent with **its own log, delayed**. Bowen required session tapes to be "at least six months
old", explicitly against instant replay, because self-observation gets more accurate as the acute anxiety of
the episode decays. `[#]` That is the default delay, and the query returns only that agent's own events and
only ones older than it.

**Two rules that keep the trace honest.** The engine emits records and the caller decides where they go —
the engine performs no file I/O, and the frozen engine's `sim_audit.csv` is named in the spec as the
anti-pattern. **And two things are being called "logging", only one of them optional.** The **event store**
is in-run state: always present, causally load-bearing, and read by §5's first and fourth forms of a landed
coaching contact — turning it off would change behaviour, so it is not an observer and cannot be disabled.
The **persistence sink**, which writes records outward, *is* a pure observer: the same seed with the sink
attached and detached must reach the same final state, or the trace is not evidence about the run it
describes.

**Narration by a language model is a different thing and is Phase F** — off by default, never in the
ensemble path. A language model brings its own theory, and §7's warning applies with force: a readable story
about a recognisable family is very easy to believe and very hard to falsify. Rendering is reproducible and
adds no interpretation; narration adds fluency and no evidence.

---

## 18. Method rationale — how the model is built and tested  *(spec revision 10, approved 2026-10-06)*

**What this section is, and how it differs from §1–§17.** Every earlier section explains a part of the model
by what the corpus says. This one explains parts that come from somewhere else: the method literature on
agent-based simulation, read in September 2026 and folded into the spec as revision 10. **None of it is a
claim about Bowen theory or about families.** It is about whether a run's output can be trusted — whether a
direction the model reports belongs to the mechanism, or to the random seed, the order of updates, a fallback
rule, a rounding artefact, or a constant tuned until the test passed. Every part here was a proposal; the spec
marks each one ⟦rev10 · …⟧; revision 10 was approved on 2026-10-06 and the marker now records provenance. The rationale lives here, on the
owner's decision of 2026-09-22; the evidence is in `papers/SPEC_CANDIDATES_from_preprints_2026-09-20.md`
(C-numbers) and `papers/DESIGN_LESSONS_model_design_papers_2026-09-17.md` (`DL §…`, and the SEAA drafts
`E-DR`, `E-SH`, `E-RM`, `E-RE`), which play the ledger's role for this section.

### 18.0 How to read a method entry

The corpus grades of "How to read an entry" do not apply: these parts make no claim a chapter could support.
Each entry carries a **method grade** instead, taken from the candidates file.

| Grade | Meaning |
|---|---|
| **`[SHOWN]`** | An experimental or formal result in the paper — about the paper's own system |
| **`[ARGUED]`** | A position or line of reasoning in the paper |
| **`[INF]`** | The transfer to EPModel. Made by the reader or the consolidator, not by the paper |

Most entries are `[SHOWN]` or `[ARGUED]` about the paper's model and `[INF]` for this one, and both are
stated. Several sources study LLM agents, not rule-based ones; where that is so the entry says it. **Every
constant a method entry introduces is `[I]`**, and all of them are listed in spec `M10.C.1a`.

### 18.1 Random draws and identity

**Keyed draws** (spec `M3.D.4a` · C1) — *so that the two arms of a comparison face the same chance events.*
**Does:** every random draw is a pure function of the seed and a label for the event — the tick, who is
involved, what the draw is for, and an index — computed by a counter-based generator. No generator state
carries from one draw to the next. **Why:** the model's trusted output is the difference between two arms
run on the same seed (§17.1). With one generator threaded through the run, any change that alters the
execution path — and deleting a mechanism always does — shifts the position of every later draw, so the arms
stop facing the same chance events and part of their difference is reshuffled noise. Within one arm the old
design was sound; the defect appears only between arms, which is exactly where the model's claims live.
**Source:** `[SHOWN]` Buffalo, Pearson & Klein 2026, §3.3 — a formal result that seed-matched runs with a
stateful generator are not coupled once an arm changes the path; `[ARGUED]` §4.1 for the remedy; Holland et
al. 2026 §5.2 used the practice without stating the mechanism. `[INF]` transfer.

**Stable identifiers** (`M1.A.20`, `M1.B.13`, `M1.C.7`, `M2.A.0h`, `M15.A.1a` · C2) — *so an event label
names the same person in both arms.* **Does:** founders keep fixed identifiers; a child's is derived from its
parents' and its birth order; nothing is numbered from a run-time counter. **Why:** with a counter, a death in
one arm renumbers everyone born later in the other, and keyed draws then pair different people. **Source:**
`[ARGUED]` Buffalo et al. §4.3.

**Declared keys** (`M3.D.4b` · C3) — *so the modelling choice hidden inside "the same event" is written down.*
**Does:** a table of every kind of random draw with its key. A **slot** key (who acts, when) makes "what A
does this week" the coupled event even if A's target differs between arms; a **dyad** key (who, with whom)
treats a different partner as a different chance event. **Source:** `[ARGUED]` Buffalo et al. §4.2. The
assignments are `[INF]`: the sweep reader's for six kinds of draw, and recommended at revision 10 for the
other four, on the owner's instruction.

**Single query, and the placebo arm** (`M3.D.4c`, `M11.D.15` · C4; DL §7.10(a)) — *a cheap alarm for broken
coupling.* **Does:** each key is drawn once and cached; an arm that switches on a mechanism at zero strength
must reproduce the baseline byte for byte. **Source:** `[ARGUED]` Buffalo et al. §2.3, §4.3; SEAA's
zero-strength arm reproduced its control exactly (DL §7.10(a)). Passing does not prove the arms are coupled;
failing proves they are not.

### 18.2 Order, activation and visibility

**Order must not decide the outcome** (`M11.D.16` · C5; DL §7.10(b)) — *the first test of spec `M1.F.8`,
which nothing tested.* **Does:** shuffle the order in which persons are processed and same-tick events are
delivered, and require an identical result; relabel the members of a deliberately symmetric family and
require a relabelled result. **Source:** `[SHOWN]` Sachdeva & van Nuenen 2025 §3.3 — in LLM debates, speaking
order alone moved first-round consensus from about 40% to about 90%; `[ARGUED]` Li & Tao 2026, Action 2.
`[INF]` transfer.

**Activation and visibility as named parts** (`M3.E`, `M16.A.1a` · C6) — *who acts when, and who sees what,
are part of the model, not plumbing.* **Does:** two components with declared interfaces, logged with a
version; "everyone acts every week" is recorded as a choice and graded `[I]`. **Source:** `[ARGUED]` Li & Tao
2026, Definition 4.1 and Action 1. DL §2.1 collects cases where synchronous updating produced results that
were artefacts of the update scheme (Axtell & Farmer 2022; Castellano, Fortunato & Loreto 2009).

**Witnesses are computed, not chosen** (`M1.F.1b`, `M4.E.1a` · C7) — *who overhears is a property of the
household, not of the speaker's intent.* **Does:** the visibility component fills an event's witness list
from co-residence, conductance and route. A sender who wants an audience has to make a move for it
(`TRIANGLE`). **Source:** `[ARGUED]` Li & Tao 2026; `[INF]` transfer. It connects to §9.4's witness path.

**An alternative activation scheme** (`M17.E.6` · DL §2.1) — Phase E re-runs the criteria with persons acting
in a random sequence, or on independent clocks, and reports which directions survive. No paper offers a
principled way to pick the right scheme, so none is preferred.

### 18.3 Witnesses and information

**Witness appraisal** (`M4.C.9`, `M11.C.35` · C8) — *what makes a triangle rather than a diluted dyad.*
**Does:** a witness appraises an exchange from its own state and its ties to **both** parties, with its own
`[I]` weight, never as a scaled copy of the target's reaction. **Why:** in Bowen's account a third party is
drawn in according to its ties to both members of the anxious pair (§6.1, §9.4), and spec `M4.C.1` did not say
which tie's conductance applies to a witness. **Source:** `[SHOWN]` Holland et al. 2026, eqs 4–5 and §4.2 — in
their model the witness channel alone was enough to produce oscillation and polarisation; `[INF]` transfer.
This is the one place the method literature adds a mechanism rather than a test. Their model's bounds act as
absorbing states; that is a property of their functional form and is not imported.

**What a person may read** (`M4.B.2`, `M9.8`, `M16.A.3a`, `M11.C.36` · C9) — *belief is the only route by
which a person's decisions reach other people's state.* **Does:** a person decides from its own state, its
beliefs — including beliefs about ties it is not part of — and the events actually delivered to it. It may
not read another person's true state. A mutant that reads true state must fail a test. **Why:** the belief
layer (§9.5) was a channel into appraisal but nothing forbade a shortcut around it, and with the shortcut a
misperceived alliance cannot happen. **Source:** `[ARGUED]` He 2026 (VISA), rule r14; `[SHOWN]` Zhou et al.
2026 (PIMMUR) §2.3.2 — LLM agents that had to infer others' relationships, rather than being handed them,
reached balanced configurations far less often (from about 61% to about 34%). `[INF]` for a rule-based model.
**As built (Phase C step 4, 2026-10-07):** each person holds a believed tension and a believed closeness
for every tie it is not part of. Both start at an uninformed prior (a tie it has seen nothing of is assumed
to be at rest). Each week they move toward what the person was delivered about that tie: the act's kind and
intensity, weighted by fidelity. They never move toward the truth on their own, so a tense marriage seen
only in its calm moments stays believed calm. The sender's hidden state is not visible to the observer. The
smoothing rule and its rate (`belief_rate`) are `[I]`. A static test fails if the update reads any true state.
**The receiver's anxiety colours the reading** (revision 65, T-082, the owner's answer to MM1): before the step, the
observed tension is mixed with the receiver's own state `a = e/(e + belief_anxiety_scale)`, with weight `a`, upward
only, so the same events read more tense to a more anxious receiver. Direction `[user]` (corpus support K12.8, K04.7,
FE05.10, KS10.6); form and scale `[I]`. `M9.2` binds: the reading is not marked false.
**The learner's exemption** (spec revision 59, T-237): the rule binds the policy, not the learner. The learner reads
other people's true acute anxiety (the cross-person relief, `M4.D.6e`) and their true functional level (the change
after a witnessed cutoff, `M4.D.6f`). That is an invented choice, `[I]`, now stated in `M4.B.2`; the mutant
`learner-reads-own-state-only` removes it. It survives `M11.C.10[family of origin]` (600 seeds, `cut_off_tie_weeks`
+151 on revision 61's engine and +153 on revision 62's, against +166 unmutated): the exemption carries little of that
row, which `witnessed-cutoff-learning-removed` still turns red. A standing survivor by owner decision (T-252, 2026-11-17).

**Belief against truth, as a readout** (`M16.A.5a`, `M17.B.3` · C41) — *so arms in which beliefs and outcomes
move in opposite directions are seen rather than averaged away.* **Source:** `[SHOWN]` Kalluri 2026 §6.3 —
trust and task success came apart across scenarios, and a calibration-error readout separated them.

### 18.4 The policy's bookkeeping

**The legal set, logged** (`M4.D.1e`, `M16.A.3b` · C11) — *so a move that was never possible is not mistaken
for a move never chosen.* **Source:** `[SHOWN]` Buitrago López et al. 2026 §3.2, as practice; in the same
paper, LLM policies drove the rarer actions to zero in most settings.

**Tie-break and fallback, flagged** (`M4.D.1f`, `M16.A.3c`, `M11.D.18` · C12) — *a silent fallback rule can
produce the very behaviour a test looks for.* **Source:** `[SHOWN]` Ye et al. 2026 (TRAILS) App. C, as
practice — a validity flag on every decision, and a fixed fallback when output could not be parsed; `[INF]`
the risk to EPModel.

**Habituation on repeated relief** (`M4.G.3` · C13) — conditional, and **deferred by the owner for later
review**. If any term pays relief for repeating the same move, it should wear off with repetition, or be
shown not to flip between "ignored" and "runaway". **Source:** `[SHOWN]` Prasad 2026 — in a reinforcement
learner, a bonus without habituation was either ignored or looped without limit, with no graded behaviour in
between; a bonus that diminished with repetition gave a graded response.

**Every move is reachable** (`M11.D.19` · C14) — *to catch a move the policy can never produce.* **Source:**
`[SHOWN]` Kurz 2025, Lemma 7 — for bounded-confidence models, whether a pattern of interactions can occur is a
linear-programming feasibility question; `[INF]` the construction for a triad here.

### 18.5 Structure and lifecycle

**The state and mechanism register** (`M14.A`, `M11.D.17` · C10) — *so every variable has a writer, every
mechanism a place in the update order, and nothing reads what its owner cannot observe.* **Source:**
`[ARGUED]` He 2026 (VISA), rules r1, r3, r10, r11, r14, r16. The third check is the static form of "what a
person may read" above.

**Disposition at death** (`M6.3`, `M7.C.1e`, `M11.C.37` · C15) — *so conservation (I6, I7) can be checked across
a death.* A dead person's anxiety, bond energy, debts, positions and budget share have to go somewhere the
invariants can see. **Deferred by the owner for later review**, with this guidance: relationship energy
behaves like chemical bond energy and does not disappear — which agrees with §4.3 (coupling does not decay)
and with I7 (no exit from the field). **Source:** `[ARGUED]` He 2026 (VISA), rules r8 and r13; that the spec left
the disposition open is the consolidator's finding.

### 18.6 Test design

Each is a rule about how a criterion is written or proved, not about what the model does.

| Rule | Spec | Why | Source |
|---|---|---|---|
| Graded monotonicity over four or more levels | `M11.C.38` · C16 | A two-arm test cannot see a threshold; an ordering over several levels uses the corpus's orderings more fully than a sign | `[SHOWN]` Prasad 2026, Tables 2 and 7 — whose own monotonicity claim overstated its tables, which is the point |
| Mutants that keep an input's size and break its link to state | `M11.1b` · C17 | Shows the link to state matters, not only the input's size. Two are built at revision 70 (T-077): each member reads another living member's acute excess, by a per-tick keyed rotation, against `M11.C.16`; and each reads the other member's deviation on the same tie against `M11.C.27` and `M11.C.44` (`[I]`, pending owner review) | `[SHOWN]` Prasad 2026, Figs 3 and 12 |
| A pattern learned under a spell outlasts it | `M11.C.39`, `M10.B.5` · C18 | Distance and cutoff remove the contact that would disconfirm what was learned, so the pattern persists with no persistence rule written | `[SHOWN]` Prasad 2026, Tables 4, 11, 12, some cells on five seeds |
| Ordinal criteria | `M11.4c` · C19 | Rank order across mechanisms uses orderings without magnitudes. The owner's answer (2026-09-22) is that most mechanisms scale with differentiation and stress, so the theory orders **conditions** rather than ranking mechanisms; that ordering is tested as `M11.C.41` (§11.2), and the ranking form stays unused | `[SHOWN]` Kalluri 2026 §5.1 — eight effects ranked correctly while only four magnitudes matched |
| Asymmetric rules tested at matched frequency | `M11.1e`, `M16.A.8` · C20 | A per-event asymmetry does not produce a cumulative one; event frequency decides the total | `[SHOWN]` Kalluri 2026, Table 5 |
| Re-encoding mutants | `M11.1c` · C21 | A direction that changes when only the encoding changes is an artefact of the encoding Three are built: same-tick appraisal summed in reverse order, the contact clamp moved 1e-12 inside [0, 1], and felt danger held on [0, 4] with every read divided by 4 and `danger_gain` quartered (revision 71, T-077), which runs the same bit for bit `[I]` | `[SHOWN]` Ye et al. 2026 (TRAILS) §3.1, for LLM agents; `[INF]` |
| Outcome-directive audit and a premise column | `M11.1d`, `M10.C.5` · C22 | Separates what the model is told (a premise) from what follows from it | `[SHOWN]` Zhou et al. 2026 (PIMMUR) §4.4, for LLM prompts; `[INF]` |
| Constants frozen before the tests | `M10.B.4`, `M16.A.7` · C23 | The acceptance-test twin of §17.2: tuning a constant until a test passes, then reporting the pass | `[ARGUED]` PIMMUR; Kalluri 2026 as a worked example of the failure |
| A null at a bound is an assay limit | `M11.4d` · C24 | A readout already at its floor or ceiling cannot move | `[SHOWN]` Prasad 2026 |
| A statistic for zero-variance arms; multiplicity declared | `M11.4e`, `M17.A.3` · C25 | Some arms have no seed-to-seed variance; several readouts under one criterion need a correction | `[SHOWN]` Ye et al. 2026 (TRAILS) App. C.1, as method |
| A criterion fails when the move it needs never occurs | `M11.1f` · DL §2.6 | High overall accuracy can hide total failure on rare classes | Mou, Wei & Huang 2024 |
| Every passing composite rerun with learning removed | `M11.1g` · T-182 | A named mutant removes the mechanism its row names; it does not ask whether the result needs learning at all. A result that survives with all four learning paths off is carried by something else, and the audit names what | No outside source: it follows from §19's rule that patterns emerge from learning and are not written; `[INF]` |
| Repertoire entropy, per channel | `M16.A.9`, `M11.C.40` · E-RE | The only observable for spec `M4.D.6d`: reinforcement should narrow the automatic channel and not the self-directed one. It measures concentration, **not** differentiation. *Revision 31:* it shows the first half (the automatic channel narrows with learning) but cannot show the second here: the self-directed channel has about 13 acts per half-year window, too few for its entropy to move even when reinforcement is let in. That half is proved by a unit test instead | DL §7.9, from SEAA |
| Two views of one state agree in ordering | `M11.D.20` · DL §7.10(d) | Catches drift in the family-evaluation readout, which nothing else reads | SEAA §5.9 |
| No bound is absorbing unless the theory says so | `M11.D.21` · C29 | A person started at a bound must be able to leave it | `[SHOWN]` Holland et al. 2026, Corollary 4.2 |
| The engine cannot see which arm it is in | `M17.D.3`, `M11.D.22` · C35 | A code path that branches on the arm writes the result into the run | `[SHOWN]` PIMMUR §2.4 — when LLM agents could see what was being tested, the tested outcome became 1.77 times as frequent; `[INF]` |

### 18.7 Phase E — the ensemble runner (`M17`)

`M17` is a first draft of Phase E, kept in the one master specification on the owner's decision. Nothing in it
was built during Phases B–D except the stopping rule, which the owner brought into Phases C and D (`M13.4`).
Version 2's stage 2 builds the constant sweep (`M17.E.1`) and the detection-limit rule it adds to `M17.A.1`
(`implementation_plan_version_2.md` §2; spec revision 37, decided as recommended under the owner's instruction of
2026-10-22, approved by the owner 2026-10-24 in T-125). Its record is `docs/version_2_sweep_record.md`.

- **Stopping** (`M17.A` · C26, C27, C25; DL §2.6). Seeds are added in blocks until the uncertainty on the
  per-seed difference is small enough, up to a cap; a criterion that has not settled at the cap is reported
  **UNDETERMINED**, which is neither a pass nor a fail. A minimum effect is declared in advance so that sheer
  ensemble size cannot make a trivial difference significant. `[SHOWN]` Blando et al. 2026 §4 and §7, as
  practice; Röchert et al. 2022, where 1,000 replicates made every difference significant. **The detection limit
  in a sweep** `[I]` (revision 37, plan D8): a sweep sample whose first run leaves any gating directional effect within
  `detection_limit_multiple` half-widths of zero (an equivalence limb, direction 0, is not read) is run again at a fixed `detection_limit_seeds` seeds, by setting
  the runner's block and cap to that count in the sample's copy of `constants.md`; the sample's verdict is the
  second run's (UNDETERMINED if it has not converged there) and both seed counts are recorded; a first run at or
  above that count is not rerun, and a criterion whose own `seeds` is below the count is refused when a sample needs
  the rerun, before it runs, since the runner reads that count before the block and cap (revision 38; such a criterion
  is swept while no sample needs a rerun; `M11.C.48`'s two variants were refused at the rerun on 100 seeds until
  revision 43 raised their seeds to 200, T-163). The record shows
  a refused criterion as *refused at the rerun*: the sample, both seed counts and the samples run before it, with no
  fraction and no later sample, and it has no sweep result (revision 42; `M11.C.48` at sample 2, 2026-10-29). The multiple
  (2.0) and the count (200) are `[I]`, in `config/sweep/sweep.md`. Since revision 70 (T-018) the gating records
  adopt the same rule (`tools/detection_limit.py`, shared with the sweep): a criterion whose first verdict is near the
  limit on fewer than 200 seeds is run again in one block of 200, its verdict is the second run's, and the record's
  seed cell prints both counts and the first verdict. Since revision 71 (T-297) the two mutation records do the same
  for each mutant's row, the rerun under the same mutant with the block and cap at 200 at any seed fraction. Since
  revision 72 (T-301) a seed fraction leaves a criterion's own seed count (`M11.C.10`'s 600, `M11.C.48`'s 200) as it is.
  Since revision 73 (owner 2026-12-01) a sweep sample runs at most `detection_limit_seeds` seeds: `M11.C.10`'s samples
  run at 200 in the sample's copy, while its gating verdict keeps 600.
- **Per-seed readouts** (`M17.B` · C28, C29, C39, C40, C41; DL §7.10(f)). Each seed is classified — the arms
  agreed, one converted, one reversed; the trajectory settled, oscillated, or had not resolved — instead of
  averaging across seeds. A time-to-event report must not collapse a two-peaked distribution into one
  number. Transition structure and an inertia/conformity split are post-run diagnostics, outside the engine.
- **Variance and initial conditions** (`M17.C` · C30, C32, C33). Initial states are drawn from a declared
  distribution with its correlations stated — spouses matched on basic level, pole independent of sex —
  and four sources of variance are reported separately: seed, initial condition, spell timing, and
  constant sweep. `[ARGUED]` Li & Tao 2026 §3.2.3: identical marginals with different correlations encode
  different mechanisms. The distribution must never be tuned to a known history (§17.2–§17.3).
- **Control arms** (`M17.D` · C34, E-RM; DL §7.10(c), §2.6). No interaction (two forms); no exogenous input;
  a homogeneous family; and a **rival-mechanism** arm that disables the mechanism a criterion credits while
  reinforcement keeps running — if the rival arm reproduces the predicted *shape*, the criterion does not
  discriminate. Floors on null arms stay a SHOULD, by the owner's decision. **Switching a mechanism off is a
  change to the model; the comparison is allowed, but only as a test of the model** (spec `M11.4f`, adopted by
  the owner 2026-09-22): the invented constants cancel only
  between two arms of one model (§17.1), so any comparison with a mechanism disabled — these arms, the
  learning-off arms of §18.6, and the quantum-jump ablation of spec `M10.C.4a` — tests the model's structure and is never reported as an effect on a family.
- **Sweeps** (`M17.E` · DL §2.3, E-DR, C31, C37, C38). The fraction of the invented constants' range over
  which each direction holds — built in stage 2 as `tools/version_2_sweep.py` `[I]` (revision 37, plan D10, D11):
  for each swept criterion the `[I]` constants its mechanism reads are drawn jointly over ranges declared in
  `config/sweep/sweep.md` (half to double the central value, the Phase C D9 sweep's rule, capped at 1 for a
  share and whole for a count of ticks), each sample runs as an edit of `constants.md` in a copy of the
  repository (through `tools/mutant_runner.py`'s child for a Phase C criterion, `tools/phase_d_mutant_child.py`
  for a Phase D one), so the engine hash does not move, and the result is *n of S*
  samples held, with undetermined and errored samples counted apart. A fraction is a measurement beside the
  gating verdict, never a verdict, and no premise or check is swept (`M11.5`). **The named ratio** `[I]` (revision
  39, stage 3 plan step 10, T-128; D24–D26, Q14): how fast a tie hardens or eases against how fast anxiety moves
  through it is what a criterion over many slow ticks reads, not either rate alone, so the sweep draws
  `tie_wear_to_transfer_ratio` = `tie_wear_rate` ÷ (`slow_tick_fast_ticks` × `calm_transfer_rate`) log-uniformly
  over 1/208 to 4/52 (central 1/52) with `calm_transfer_rate` over its own range, and derives `tie_wear_rate` from
  the two, so the pair moves together and apart. It enters only a criterion whose run is longer than one slow tick
  (52 fast ticks), the run length measured on seed 0 of each arm at the central constants; such a criterion's
  *n of S* is also split into the samples below and at or above the central ratio, as counts, never a verdict.
  The first sweep record to carry it is stage 3's stage-end sweep's (plan step 11, 2026-10-27), in which it entered
  26 of the 34 keys. The sweep config is outside
  `config/bowen/` because the engine hash covers that directory and a sweep's ranges are an input to a
  measurement, not to the model; a dose–response curve for the one constant a criterion depends on most, sharing
  that range (kept as two requirements, approved by the owner) — which constant that is, per composite criterion, is proposed by `tools/dominant_constant.py` from the sweep record and the T-236 grid (`docs/dominant_constant_proposals.md`) and confirmed by the owner (revision 71, T-077) `[I]`; for threshold constants, the exact interval within which nothing changes, computed from logged
  margins (`[SHOWN]` Kurz 2025, Lemma 3); sensitivity checked at two or more reference configurations, because a
  perturbation can be harmless at one and decisive at another (`[SHOWN]` TRAILS §4.2); and interaction
  between pairs of parameters the theory says interact (`[SHOWN]` Prasad 2026, Tables 13–14).
- **Shocks and settling** (`M17.F` · E-SH; DL §7.10(e), §2.5). A criterion about what follows a nodal event
  reports the trajectory through it, the distribution of times to the outcome, and the share of seeds where
  it never happens; and no readout is taken before the run has settled.
- **Reporting** (`M17.G` · C36, C42; DL §2.6). Each result carries an audit record naming which design
  dimensions were perturbed and which are **unaudited**, and the use the claim is put to; triangle tests run
  over every initial triad configuration; and misfits against the corpus bounds are reported beside fits.

## 19. Set, random, emergent — what the model is told and what it is left to produce  *(spec revision 11, approved 2026-10-06)*

**The problem this section answers.** A model told how families behave will behave that way, and running it shows nothing beyond what was written in. Read against spec `M11.1d` at revision 10, 2 of the 41 acceptance criteria could produce a result that no single rule states; the rest confirm that the code renders the spec. Revision 11 moves Bowen's patterns out of the rules and into what the rules produce. The working record is `docs/archive/proposal_rev11_emergence.md`.

### 19.1 Three layers

| Layer | What is in it | Status |
|---|---|---|
| **Set** | Two given drives on every tie: toward connection — feeling connected, appreciated, loved — and away from too much of it — being smothered, controlled, threatened, losing autonomy. What each act does to the state of the system, including step 9's settling of the functioning balance toward a pole (`settle_functioning`, spec `M1.B.5`, `M1.B.6`; listed at spec revision 59, T-239 (a)). The capacity limits (gates). Differentiation's role: how steeply anxiety rises with deviation, how wide the tolerated band is, and how much a person runs on the automatic channel | the same in every run; graded below |
| **Random** | Exogenous spells, noise in move selection (how a first triangle happens by chance), initial conditions, who witnesses an exchange | varies by seed |
| **Emergent** | Conflict, over- and underfunctioning, distance, cutoff, projection onto a child, fixed triangles, a family's characteristic style | produced by learning from felt relief; never written as rules |

**Agents do not know consequences** (spec `M4.B.3`). An agent feels its own state change and repeats what relieved it. A cost that arrives later is felt as anxiety when it arrives and is credited to whatever it did within the learning horizon at that time. Distance relieves tension now and produces anxiety later from the lack of the relationship. Projection calms a parent now and later troubles the child, who is learning too. The second round of learning comes from those consequences. `[M]` as a design; every constant `[I]`.

### 19.2 The drives and the appraisal (spec `M4.C.1`–`M4.C.1d`)

- **Two-sided appraisal** `[T]` `[K]` — Kerr 2019: people have "a profound need for emotional closeness" and are averse "to too much of it", and threats of too much distance and too much closeness both activate the stress response (`KS03.2`). Threats to contact and to distance are "the fundamental triggers of anxiety" (`KS06.3`). That extraction recommended re-deriving the appraisal rule from it, and revision 11 did. Whether Kerr is reporting Bowen in each place has not been checked.
- **Level sets steepness and width** `[D]` — "well-differentiated people manage the closeness-distance dilemma more effectively" (`KS03.2`). The functional form is `[I]`; division by functional level, the revision-10 form, is one admissible version.
- **Anxiety moves the optimum toward closeness** `[T]` `[D]` — the togetherness force intensifies by default as anxiety rises (`KS06.5`).
- **One function for events and standing load** `[I]` — the standing load is the "too little" side of the same function, so cutoff produces anxiety of its own without a separate rule.
- **Contact that relieves returns in part to its sender** `[I]` (`M4.C.1d`, revision 39) — the insiders of a triangle are calmed by their alliance (`KS03.1`, `[K]`); a receiver relieved by an approach returns `reciprocal_contact_share` of the contact to the sender, who feels it by their own deviation, so seeking out another relieves only when closeness is wanted. A sender within the band of their optimum or past it feels nothing from it: the band is not felt, and the "too much" side of the deviation is impingement, which the returned contact does not carry. The sender feels it as positive contact, without the delivered event's sign or the receiver's attention (revision 64, T-141).

### 19.3 Learning (spec `M4.D.6a`, reversed)

The automatic channel learns from felt relief over a short horizon. The form approved at G3 (2026-08-24) forbade this signal on the ground that it would punish the differentiating moves; those moves are in the self-directed channel, which is never reinforced (`M4.D.6d`), so the ground does not hold. Relief that keeps the anxious pattern in place is the corpus's own account: blaming each other is "calming for both" while the anxiety stays bound (`KS04.13`, `[T]` `[K]`). Whether a family's repertoire collapses onto one move is now measured (`M11.C.16`), not prevented. The ledger entries that argued against this signal (`FE05.4`, which defines regression as acting to relieve the anxiety of the moment; `FE03.19`; `KS21.1`; `K03.2`) argue that differentiated action and a helper's objective are not relief-driven. That still holds: relief drives only the automatic channel, which is the regressed mode, and the self-directed channel is never scored by relief (`M5.F.5`). **The risk** is that a collapse comes from the learner — its rate, horizon or selection temperature — rather than from any family process, so all three are swept (`M4.D.6b`, `M17.E.1`).

**As built (Phase C step 7, 2026-10-07).** Every form and rate is `[I]`.
- **What is credited.** Each automatic act a person sends is credited for three weeks with how their
  own anxiety changed, plus half the average change of the person they addressed and anyone who
  watched. The cross-person part is how calming another person can teach an act (`FE07.4`). *Revision 26
  (2026-10-12; Claude's recommendation, approved by the owner 2026-10-16):* that average is weighted by how strong the actor's tie
  to each of them is, so a parent's calming counts for more than a witness's. Measured, `M11.C.2` fails: the child who
  received the most projection-type acts early carries no more symptom load later. *Revision 51* (T-194, T-195, the owner 2026-11-05): the two arms are Nadia and Pia, who differ at the start in age, chronic anxiety, symptom channel and sibling rank, so the fail is not separated from that difference and is not reported as a finding about projection alone.
- **Discounting and the horizon.** Later weeks count less. Nothing after the third week reaches the
  act, so a cost that comes later is felt but credited to whatever was done just before it.
- **Habituation.** Relief from the same act toward the same person shrinks with each recent repetition.
  Costs do not shrink.
- **What is learned separately.** Values are kept apart by anxiety band and by triangle position. A
  person counts as "outside" a triangle when they have seen the other two closer than a tie at rest:
  the position is read through belief, never from the tie itself.
- **Never learned.** The self-directed channel.
- **Over 200 weeks.** Each seed ends with a different repertoire, and severed ties are cut and reopened
  repeatedly. These runs are a check that the parts work, not a finding.

### 19.4 Acts and patterns (spec `M5.A.1a`)

The core moves keep their names but each is one act. The pattern of the same name is a readout over a tie's history. Kerr: each pattern "solves the dilemma… in a different way" (`KS04.14`, `[T]` `[K]`), so the patterns are alternative solutions to one problem, not primitives.

**What each act does, as built (Phase C step 5, 2026-10-07).** Every form and rate is `[I]`.
- **`DISTANCE`** moves part of the distancer's excess anxiety into the tie, where it stays. It returns to the
  pair on reconciliation. Total anxiety is unchanged.
- **`TRIANGLE`** recruits the person the sender turns to into the sender's most strained twosome. The
  sender and that partner are the inside pair; each passes part of their anxiety to the recruited third, who
  also generates more of their own (`KS03.1`). Less passes among better-differentiated members. *Decided
  2026-10-08: step 5 had first made the sender and the person turned to the inside pair, which contradicted
  `M1.F.1b`, `M11.C.3`, `M11.C.42` and `M6.4`.* *Revision 39:* `TRIANGLE` is in the oldest layer, with
  distance and cutoff, so falling level does not make it less available (`M4.D.3a`, `KS15.10`, `FE06.20`, `[K]`;
  the placement `[I]`); a third who is relieved by being approached returns contact to the seeker (`M4.C.1d`).
- **Taking charge and giving way** push the tie's functioning balance toward one person's pole, and move
  pseudo-self and functional level between the two, conserved.
  - The balance has no stable middle and hardens with time.
  - A flip is immediate when one person's assertion outweighs the other's current domination, but it
    reverts unless sustained.
  - Raising a marked under-functioner is harder than toning down the over-functioner.
  - **The exchange takes two (revision 21, `M1.B.5`).** A person holding a position toward the sender is not taken
    over, and does not take over for someone who under-functions toward them: nothing moves. Holding a position is read
    from behaviour: a self-directed act or holding back toward that person in the last `practice_window` weeks, and
    no reactive act toward them since — any automatic act toward them, or triangling someone in about them. The owner
    (2026-10-12): "holding a position stops the transfer".
- **`REDUCE_CUTOFF`** lowers both members' rejection (Phase D, B4); the tie reopens on that positive contact once no
  rejection is held (`M1.B.3c`). No stock moves to a third party (`M5.B.3`, the owner's D7, revision 36); the third
  party's cost, the lost outlet (`L22.6`), is not yet shown (§11.5).
- **`DETRIANGLE` and `PREVENT_ALIGNMENT`** change only who counts as aligned. No one's beliefs change.

None of these acts knows its consequences. Whether anyone repeats an act is left to what it relieves (§19.3).

**How a person chooses, as built (Phase C step 6, 2026-10-07).** Every form and rate is `[I]`.
- **What the person can see.** Each week a person sees only their own state, their own ties as they
  experience them, their beliefs, the triangles they belong to, and what reached them.
- **What they can do.** The acts actually open to them: no act across a severed tie (from Phase D B4, a cut-off
  tie stays open: see below), no `TRIANGLE`
  without a closed triad, and no `I-POSITION` while financially dependent.
- **Automatic channel.** It holds the seven reactive acts. Until anything is learned they are equally
  likely, except that newer acts lose availability at low functional level.
- **Self-directed channel.** It holds `I-POSITION`, `STAY-IN-CONTACT` and `WITHHOLD`, and is weighted by
  how far the person is from holding a position, not by relief. Its share grows with functional level,
  and only with functional level.
- **Two results of these forms.**
  - Because level both opens the self-directed channel and narrows the gap to a position, the chance of
    an `I-POSITION` peaks at a middle-high level instead of rising steadily.
  - Undecided competing urges add anxiety.
- **`WITHHOLD`.** It picks the reactive act that was about to happen, does not send it, and leaves
  attention on that tie.

Before learning (step 7) this is close to uniform within each channel. In the scripted family's events,
ties were cut and nothing could reopen them, because `REDUCE_CUTOFF` belonged to no channel. *Owner decision,
2026-10-07:* the four family moves of `M5.B` are now in the self-directed channel, scored by the position
gap. `REDUCE_CUTOFF` is legal only across a severed tie, and it is the only act that can cross one. A
severed tie is usually loaded, so without systems perspective the act carries no weight (`M4.D.3b`). In
this family, therefore, a cutoff is still not reopened without a coach. That follows from the gate as
written; it is not a rule against reopening.

*From Phase D (B4, owner decisions P1 and P2):*
- **A cut tie stays open.** Every act stays legal on it except `I-POSITION`, since a sequence cannot run across a
  cut tie. `REDUCE_CUTOFF` is legal only there. This supersedes the two paragraphs above.
- **Refusal.** While the cutter's rejection is above a threshold, what the rejected person sends is refused, at
  their own cost. Pursuing a person who has cut you off raises their rejection.
- **Fading.** Unrenewed rejection fades week by week, and the tie reopens at zero.
- **The pull.** While the tie is cut, neither member rests at any contact, so both members' "too little" side grows
  (`M4.C.1c`). Reopening the tie relieves it. No pull term is written.

**The `I-POSITION` sequence, as built (Phase C step 8, 2026-10-07).** Every form and rate is `[I]`.
- **The demand share (revision 39, `M5.F.4`).** What a person says at `DEFINE` is part statement of self and part
  demand, the demand share falling as their level and perspective rise; the demand adds impingement, takes less of the
  other's contact, and counts against the speaker. `[K]` `KS05.5`, `KS06.11`, `FE04.13` and the interview `M5.F.4`
  cites (the KB12 interview, `K12.3`, cited and not quoted), for the direction; the form is `[I]`. **The assertion
  form** is the all-demand end: an angry person does not run a sequence, and their `I-POSITION` is one forceful claim.
  A person angry when a sequence reaches `DEFINE` says the position in that form too, and the sequence ends there,
  before any opposition (revision 41, `M5.D.4a`, `[I]`).
- **Otherwise, a sequence over weeks:**
  - **`PREPARE`.** Weeks of private rehearsal lower both impingement axes. It fails if anxiety
    outruns the person's defences. If the other raises the issue first, the person defines unprepared.
  - **`DEFINE`.** The person states their position, and the other loses some of the contact they were
    receiving. Angry then, they say it all as demand and the sequence ends (revision 41).
  - **First opposition.** The mover holds only if their anxiety fits their capacity (conviction × efficacy);
    otherwise they defend, counterattack or go silent, and return to where they started.
  - **Conviction** (revision 67, `M5.D.3b`, T-259) is set when the position is said: the person's basic level, which
    pressure does not move (*FTCP* Ch. 21 ¶15, `[B]` `[T]`), plus how much this position matters to them, all reduced
    the more intense the tie to the other (`bond_energy`; *FE* Ch. 4 ¶94–95, `[K]` `[T]`). Some positions are a
    person's **lines**, which carry a large importance, so even a person at a low level holds them against ordinary
    opposition, though not against any stress; how often a position is a line is a per-person draw (the owner's
    account, `[D]`). Borrowed functioning (positive pseudo-self) adds to conviction only while the person's ties hold
    still, and falls away as they push (§3.5 of the proposal, `M6.I.4`). Stress enters only through anxiety. The form
    and the constants (`importance_max`, `line_importance`, `line_tendency_max`, `tie_discount`) are `[I]`.
  - **`HOLD`.** An angry mover stalls; no peak comes. A calm one who meets the next attack resolves. While the
    sequence runs, the person's own act toward the other each week is made as contact; an extra reactive act toward
    them (`M4.D.3c`) stays reactive, part of the opposition the mover holds against (revision 67).
  - **`RESOLVE`.** The other rises toward the mover's level, unless the mover is the coach: a coach's resolved
    position raises no one (revision 44, T-165).
  - **`FOLLOW_UP`.** Contact the next week completes the exchange. It brings a small level gain, a
    permanent drop in the triangle's intensity, and lower impingement on both sides of the tie.
- **No reaction is not success.** It means the move did not land.
- **A coach acts in sessions only** (revision 67, `M5.D.9b`, T-262). A coach's sequence step due between sessions
  waits for the next session, and its windows count sessions, not weeks (*FTCP* Ch. 10 ¶111–112, `[B]` `[T]`).

The spec requires that aborting is the usual outcome at the first opposition (`M5.D.3`), and the rate at which movers
hold (`hold_gain`, `[I]`, per point of functional level until revision 67 and per point of conviction since) was
first set against that. Since revision 41 (T-133) the model does not meet it. A mover
angry at `DEFINE` says the position as a demand and the sequence ends before any opposition, so the movers who reach
the first opposition are calmer: on the triad with F the mover, over 192 seeds, 55 sequences abort there and 64 hold, and 122
sequences end said in anger (`test_m5d3_abort_is_the_usual_first_outcome`, a strict expected failure; 62, 66 and 118
before spec revision 59, which stopped a second `I-POSITION` from overwriting a running sequence, `M5.D.9`, T-234). The owner kept
the requirement and the divergence as a finding (T-158 (b), 2026-10-31). At revision 65 the counts are 59 abort and 54 hold, within seed noise; the strict xfail is removed, and the
ordering is not read as met until fresh seed blocks show it (T-257). In the Phase C family, preparation fails in
most attempts (1,907 of 1,941 in that test's fixture notes), so the test runs on the triad.

### 19.5 Calmer contact (spec `M4.C.10`)

Contact with a less anxious person lowers anxiety on every tie, generalising the external agent's burden-transfer term (`M1.E.5`). Seeking such contact is learned. Under Bowen theory this is the ordinary lending of self (`M1.A.5d`), and its cost is tested: learned reliance on a calming tie raises the anxiety released when it is lost (`M11.C.43`). The name *social buffering* comes from the stress-physiology literature, outside the six sources; it is `[I]` here and is not cited until a source is recorded.

### 19.6 What this buys, and what it does not

Spec `M11.5` classifies every criterion. At revision 11: 20 premises, 14 composites (4 of them new), 3 mixed, 7 checks, 1 deferred. A premise passing confirms the code; a composite passing or failing says something about whether Bowen's mechanisms, taken together, produce his patterns. **A failing composite is the most informative output the model has.** None of it says whether real families behave this way (§1.1, spec `M11.F.10`).

**The emergence audit (spec `M11.1g`, revision 48).** A composite passing is informative only if it comes from what the agents learned or from time, not from a term written into the policy. `tools/emergence_audit.py` reruns every passing composite and mixed criterion with all learning off (L0: `learning_rate` and `witnessed_cutoff_gain` at 0, so no learned value leaves 0) and with each of the four learning paths off alone (L1–L4), and for each criterion that still passes under L0 it removes, one at a time and with learning off, each non-learning policy term and each of the criterion's own mutants, naming each removal that turns it red as a carrier. A mixed criterion is judged on its composite limbs only, and one each of whose gating readouts is a declared premise limb is not rerun: it has no composite limb (revision 49, T-192). Revision 49 also recorded the carriers of six survivors in `M11.5`'s notes, each kept in its class by the owner (T-186 to T-191). **How to read a survivor:** it is not a defect by itself. Some composites are carried by time and need no learning, as `M11.C.27` is by `M4.C.1`'s two-sided shape `[M]`. A survivor is a defect only when a rule that carries it names its readout or outcome as its own target, `M11.1d`'s test, and the owner decides that for each survivor. Two controls show the ablation removes learning and nothing else: `M11.C.39`, whose arms differ only in learning, must turn red, and `M11.C.3`, the physics of an act, must survive. The record is `docs/emergence_audit_record.md`; it holds L0 and the carriers (`docs/archive/plan_v3_emergence_audit.md` §7 steps 4 and 6), rerun on `d3779684dd53` on 2026-11-11: 9 of the 13 rows survive with all learning off, each with at least one carrier. L1–L4 are not run.

---

*Written against `docs/theory/_LEDGER.md` — **six corpus sources** (149 findings from the 22 papers; 24 consolidated `KS` entries; 6 `FE` sections), plus the domain-expert block. Every `[T]` and `[#]` claim traces to a named entry in the ledger or to the per-source extraction it consolidates; every `[I]` is a modelling decision with no source. If a constant in the code is presented as sourced and does not appear here, treat it as `[I]` until proven otherwise.*

*✅ **All four `FE` items are decided and applied** at spec revision 4, 2026-08-27 — see §15.2. §3.9's account of what selects a symptom channel is no longer provisional: constitution sets the channel prior, a family-focus term can move it, and a constitutional-strength term can override that move.*
