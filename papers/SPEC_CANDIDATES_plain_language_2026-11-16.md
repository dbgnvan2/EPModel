# Suggested enhancements from five 2026-11-16 digest papers, in plain language

Plain-language companion to `SWEEP_READING_REPORTS_2026-11-16.md`. That file has the requirement wording,
the evidence and the spec references. None of these is in the spec. Each is a proposal for the owner, held
for the next revision like the earlier batches.

The five papers: Gu et al. 2026 (*Same Contacts, Different Rooms*), Colmenero-Fernández & Ortega Alvarado
2026 (*Deterministic Narrative Gravity*), Molino et al. 2026 (*GARP*), Liu et al. 2026 (*SPACE*, personality
influence) and Weatherhead et al. 2026 (*Imperfectly Imperfect*, graded cognitive diversity).

Two of the five are about what the model may *claim*: Same Contacts says the room, not the pair count, is
what moves people; Imperfectly Imperfect says a parameter can produce a flat line while the mean looks
right. Three are about what a run must *prove*: Narrative Gravity (determinism, freshness, novelty as a
gated channel), GARP (evidence counted per occasion, declared reads counted, nulls given an amplification
check) and SPACE (retention needs a live effect; report how much survived). NG4, NG5 and GP5 are
narrator-line only and do not enter the v2 spec.

## Where these came from

- **MF candidates** — Gu et al. — Same Contacts, Different Rooms (2611.10641v1)
- **NG candidates** — Colmenero-Fernández & Ortega Alvarado — Deterministic Narrative Gravity (2611.11212v1)
- **GP candidates** — Molino et al. — GARP (2611.11064v1)
- **SP candidates** — Liu et al. — SPACE (2611.12392v1)
- **GC candidates** — Weatherhead et al. — Imperfectly Imperfect (2611.10508v2)

---

The examples use the same invented family as the earlier batches: the grandparents, parents Tom and Ann,
and children Sam (15) and Lily (10). They show how a proposal would work. They are not results.

---


## 1. Tests

### MF4. Say which budget a "same contacts, different arrangements" arm holds fixed — and read it as three arrangements, not two
**What it proposes:** Any arm that changes the packaging must declare what it matched (contacts on every tie,
total contacts, total acts) and what it did not (how many gatherings, total intensity delivered), and the run must
prove the matched quantities are equal before the result is read. The comparison should be reported as an
ordering across at least three arrangements — one-to-one only, small groups, whole family — rather than as a
single two-arm difference.

**Why:** The paper matched the pairwise contacts precisely and did not match the number of meetings (40, 40 and 26)
or the tokens spent — and it says so in its own limitations. That is the trap: an arm that quietly arranges fewer,
longer occasions can look like a format effect when it is really a dose effect. Reporting an ordering rather than
one difference is also what let them show the ranking survives across five different rules and six models.

**Example:** The same sixty acts toward Lily, arranged two ways: as six family dinners, or as sixty separate
one-to-one conversations. Before anyone reads the symptom outcome, the record must show the contacts per tie and
the total acts matching, and must state that the dinners arm has fewer, longer occasions. Otherwise "dinners are
harder on her" may only mean "there were fewer chances to interrupt it".

**Worth saying plainly:** this one collides with an existing rule. Acceptance tests must be a direction between
two arms, and a three-way ordering is not one — so it has to be written as two pairwise directions in the same
row, or added to the short list of stated exceptions. It cannot be left vague.

### MF5. A criterion must say what the change is measured against, and show the raw number beside it
**What it proposes:** Wherever a test says an arm moves someone *toward* or *away from* something, it must name
the reference: the person's own usual level, where the family stood when the arm began, or the starting majority.
The bare signed change must not be the claim. Where the raw change and the relative change disagree in sign, both
are reported and the disagreement is not read as the mechanism failing.

**Why:** The paper's own effect flips sign depending on the model — from −0.34 to +3.19 points — while measured
against the starting majority it is +1.72 points in every model. It also flips with the makeup of the group:
merging rooms raised support when three or four of the five already supported the motion, and lowered it when
only one or two did.

**Example:** "Bigger gatherings raise anxiety" might be false in a calm year and true in a loaded one, with the
raw sign flipping, while "a bigger gathering pushes the family further toward the position it already holds"
is true in both. Written the first way, the model looks broken in half its runs; written the second, it is
falsifiable and it holds.

**Worth saying plainly:** naming a reference must not become a way to rescue a failed result by choosing a kinder
yardstick. Both numbers go in the record, side by side, as the paper does in its main table.

---

### NG3. A run must be a fresh run, and the determinism test must prove it
**What it proposes:** the engine must carry nothing over from one run to the next — no cached number, no memoised
table, no leftover counter — and the same-seed test must run the seed three ways: twice inside one session, and once
in a brand-new process. All three logs must be identical. If the two in-session runs agree with each other but not
with the fresh one, the run is contaminated and must be reported as such, not counted as a result.
**Why:** the paper's own control experiment found that identical runs diverged at turn 2 *because the model was still
loaded in memory between calls*; making it reload from scratch every time removed the divergence entirely. The cause
wasn't the seed, it was leftover state. That is the bug a 2,080-tick engine is most exposed to, because Phase E runs
thousands of runs in one process: if run 200 can see anything run 199 left behind, then "the same seed, different arm"
stops being a fair comparison, and the paired difference every acceptance test rests on quietly stops meaning
anything. There is no symptom except a direction that won't come back.
**Example:** run seed 41 twice in one session and once in a fresh process. Suppose Tom's symptom onset lands at week
380 in the fresh run, week 380 in the first in-session run, and week 401 in the second. Nothing about the family
changed; something in the second run was reading the first. Today nothing in the suite would notice.

### SP1. A "still in role" test needs a role effect to start with *(from SPACE)*
**What it proposes:** Where a criterion says a person's assigned role, position or channel **still shows** under some
counter-pressure, the test must first show that the role does something when nothing is pressing. A cell where the
unpressured arm shows no shift must be reported as "no effect to retain", not as retention, and the count of those
cells must be printed beside every retention figure. A cell where the counter-pressure brings the behaviour exactly
back to the comparison arm is "erased", not retained.

**Why:** SPACE classifies 138 comparisons as retained or reversed by asking whether the two shifts point the same way.
Two zero shifts point the same way as each other, so a cell with no trained shift at all counts as retained — the
paper says so outright, "zero initial or combined shifts count as retained by convention". Twenty-four of the 138
cells have no trained shift, every one is scored retained, and nineteen of them sit at 0% or 100%. Two more return
exactly to the comparison value and are also scored retained. Nobody reading the headline number would know.

**Example:** An arm gives Sam the "one who can't be relied on" role. Under pressure the test asks whether he is still
unreliable. If in the calm arm the role changed nothing — he behaved like any fifteen-year-old — then the "still
unreliable under pressure" test passes while proving nothing. The report has to say so before the test is read.

### SP2. Say how much of the effect survived, not only which way it points *(from SPACE)*
**What it proposes:** Where a criterion says a mechanism or a held position **persists** under a counter-pressure, it
must also report what is left as a fraction of the effect measured with no counter-pressure, against a declared floor.
Below the floor, the result is "attenuated to the floor", not "retained". And a criterion that only checks the sign
must say so in its own wording, and must not be quoted afterwards as evidence that the mechanism still governs
behaviour.

**Why:** The paper says it plainly: "the absence of reversal alone does not establish that its influence is
unchanged". Its own flagship example keeps the sign — the Feeling model still prefers the less-informed machine after
being told to think — but the shift has gone from 43 points to 8, so four fifths of it is gone and the row is still
called retained. Thirteen of the seventy-eight retained cells with any shift at all keep half or less.

**Example:** Ann holds a position toward Tom while he pursues. Before the pressure, position-taking was most of what
she did toward him; under it, it is a handful of weeks. The sign is intact and the mechanism is nearly gone. If the
criterion only asks "does she still hold", it passes, and the run gets reported as a case of a position surviving
pursuit when it is really a case of a position being worn away.

### SP4. A capacity-only arm, where changing the person also changes what they can do *(from SPACE)*
**What it proposes:** Where an arm changes a parameter that also feeds a capacity quantity — the life-energy budget,
symptom load, or whether the person is activated at all this tick — the criterion must add a third arm in which those
capacities are set to the treatment arm's values while the disposition parameter stays at the comparison value. Any
part of the treatment effect the capacity-only arm reproduces is reported as a capacity effect, not as the
disposition's doing.

**Why:** SPACE's third measurement is a capability benchmark, run precisely so that "the Feeling model behaves
differently" cannot be read as "the Feeling model got worse at the task". Its personality shifts run to 48 points
while its capability shifts stay under 1.2 points in 22 of 24 cells — the comparison is what makes the behaviour
attributable. In EPModel the confound is not incidental: `basic_level` reaches the energy budget, symptom hazard and
activation all at once.

**Example:** Tom's basic level is dropped ten points between two arms. He also gets a smaller energy budget and a
higher chance of a symptom. "He pursues less" may be the level, or it may be that he cannot afford to pursue. The
capacity-only arm gives an average-level Tom the low arm's energy and symptom load; whatever drop it reproduces was
never about differentiation.

---

### GC1. Before you say where a graded parameter puts people, show that it puts them anywhere *(from Imperfectly Imperfect)*
**What it proposes:** Every test that sweeps a graded parameter over four or more levels (that is `M11.C.38` and anything
that replaces it) reports, at each level, how spread out the realised readout is and how steeply it rises with the level
assigned. If the realised readout is the same at two or more levels, those levels are reported as **not estimable** and
the ordering verdict is not read at all. A sweep where every level gives the same answer is void — not passed.

**Why:** In the paper's four Claude runs, every agent scored four out of four on both reasoning tests whatever level its
persona was given. "Variance is zero, and calibration R² cannot be estimated." The test the field uses — does the score
rise with the assigned level — was not failed there. It had nothing to measure. Under ties, an ordering claim is decided
by tie-handling, which is not a mechanism.

**Example:** Chapter says the lower the level, the longer to the symptom threshold. Run the family at ten levels of
Tom's `basic_level` and Lily's symptom onset arrives in week 340 at every level, because the same constant sets the
threshold and the whole family is pinned at the floor of the anxiety band. The ordering test is not "passed by default"
and it is not a failure of the theory — it is unreadable, and saying so is the finding. If the model cannot express a
difference between level 20 and level 45, everything downstream that is credited to level is credited to nothing.

### GC2. Two things the theory says are different must not come out as one thing *(from Imperfectly Imperfect)*
**What it proposes:** For each pair of readouts the theory insists are distinct — chronic against acute anxiety, symptom
load against `functional_level`, the automatic channel's repertoire entropy against the self-directed channel's — the
report gives the between-person correlation across the ensemble with an interval. If that interval's lower end is above
a declared ceiling, the pair is reported as **not distinguished**, and no claim of two separate effects may rest on it.

**Why:** The paper's own construct pair that should be related but not identical — two reflection tests — correlates at
.36 in people and at .88 to .97 in its runs. That is the paper's largest single departure from its reference, and in
four other runs the pair could not be estimated at all because both tests were constant. Two measures had stopped being
two measures.

**Example:** If Ann's chronic anxiety and her symptom load correlate at .95 across 200 seeds, then the model has one
quantity and two names for it, and any criterion that says "the anxiety arm moved her symptoms but not her anxiety" is
describing a distinction the run cannot make. Same for the two channels' entropy: if both fall together at .9, learning
has not been shown to narrow one channel only, whatever `M11.C.40` concludes.

**One caution to write into it:** twelve people per run give a very wide correlation interval. The rule catches gross
redundancy only, and the ceiling has to be argued from the theory's claim that the quantities differ — not copied from
the paper's .36, which is a human number EPModel does not have.

---

---

## 2. Reporting rules

### MF3. A family-level number must say where the averaging happened, and must report how much that choice could matter
**What it proposes:** Any composite readout that pushes per-person or per-event quantities through a curve that
bends — the defended-above-threshold gain, the two-sided deviation, the symptom threshold — must state its
*placement*: the curve applied to each piece and the pieces then combined, or the pieces pooled and the curve
applied once. The two are different computations, not rounding. And the report must carry the spread of the
per-person values the pooling collapsed, because that spread is exactly what bounds the difference between them.

**Why:** The paper proves it. The two placements differ by the gap between the average of a curve and the curve of
an average, whose size is bounded by the variance across the units being pooled. Holding the weights identical and
changing only the placement added 0.51 to 0.58 in explained variance for two models and changed nothing for the
other four — and the deciding quantity was the spread across meetings, which tracked the gap at log–log 0.97. They
also show the mirror case: two arrangements with provably identical effective edge weights still differ by up to
8.46 points, because the response passes through a curve.

**Example:** The family evaluation's "intensity of the emotional process" is a family-level number built from four
people's loads. If you average the four loads and then apply the threshold, a family where one person is far over
and three are calm reads as mild; apply the threshold to each and then add, and it reads as severe. Neither is a
bug. The report has to say which was done, and how far apart the four people were, because that spread is the size
of the disagreement between the two answers.

**Worth saying plainly:** the model already logs each delivery's effect, so the spread is free — nothing new has
to be computed inside the engine. The risk is the reverse: once this is a reported number, someone will try to
make it small, which would be tuning the model to flatter its own arithmetic.

---

### NG1. Say which machine the determinism claim is about, and say where two runs first differ
**What it proposes:** the run log's header must record the Python version, the dependency set and the platform, the
same way it already records the seed, the config hash and the spec revision. The spec's byte-identity promise must be
restated as a promise about one pinned environment — the same seed on a different Python or a different machine may
legitimately produce different bytes. And each tick's record must carry a short fingerprint, so that when two runs are
compared the report says *this tick, this field* rather than "the logs differ".
**Why:** the paper got exact agreement within an environment and across two servers with different drivers, then
found the same session branching between two GPU architectures at turn 2 — while the outcome category still matched.
They stated the claim the honest way ("repeatability under specified conditions") and could name the turn where the
two runs parted. EPModel's `M3.D.5` currently promises byte-identical logs with no qualifier at all, which means the
promise is either false the first time it runs on a second machine or untestable on the first, and nothing in the
suite can tell you which.
**Example:** two arms of the coach counterfactual produce logs that differ somewhere in ten years. The useful
sentence is "they first differ at week 903, in Ann's acute anxiety, by 0.4" — that points at a mechanism. "The logs
differ" points at nothing, and the temptation is to shrug and call the direction robust. And when the box gets a new
Python, last year's byte-identity result is unverified until it is re-run, not still true.

### GP1. A story told three times is not three pieces of evidence

**What it proposes:** When a belief is written — Ann's view of where the family's trouble sits, Tom's belief about
a tie he is not part of, a person's expectation of how a partner will behave — the write must record *who* said it
and *when*. The same person saying the same thing twice in the same week counts once, at the best fidelity it
arrived at, not twice. And no single person's same-week restatements may move another person's belief more than a
declared fraction of the way.

**Why:** In GARP the agent's memory filled with four near-duplicate notes about a coffee meeting, and it planned
the coffee meeting instead of the party that appeared once. When they tried to fix it by giving today's
commitments priority, the agent pulled up stale fragments and duplicates and *fewer* runs passed; they had to take
the priority back out. What finally worked was keeping one summary per conversation, so a single exchange could
not keep re-supplying the same evidence.

**Example:** Tom's mother tells Ann that Sam is "the difficult one". Ann hears it from her mother-in-law, then from
Tom repeating what his mother said, then from Tom again after a phone call — all in one week. Without the rule,
Ann's belief about Sam moves three times as far as one telling warrants, and the family has manufactured a
consensus out of one opinion. With it, the second and third tellings are recorded, dated, attributed, and count
once. Over ten years the belief still hardens — that is what a multigenerational story is — but it hardens from
many occasions, not from one occasion repeated.

---

### GP2. Anything the model says it reads should be counted, and a field nobody reads should be reported

**What it proposes:** The spec already makes every state field declare which mechanisms read it. This adds the
check: the run log counts, per declared read, the weeks in which that read actually changed something — a
selection, an appraisal, a belief. A field whose count is zero over a forty-year run is reported as **inert**. A
field that no mechanism claims to read fails at load.

**Why:** In 4 of 11 birthday-party runs, a guest had the invitation in memory and still left the party out of the
day's plan. The paper's own summary: the arrangement "was made and remembered, but did not survive daily
planning". The record existed; nothing consulted it when the decision was taken. That is the single most
transferable failure in the paper, because it is invisible from the outside — the run looks like a family that
forgot, and it is a model that never looked.

**Example:** Tom and Ann's tie carries a `taboo_set` — the subjects that make the other anxious, the drinking, the
money, Ann's mother. Suppose the policy never actually consults it: no criterion fails, because no criterion
depends on it, and forty years of runs are indistinguishable from a model without taboos. The counter says
`taboo_set: 0 selections influenced in 2,080 weeks`, and that sentence is a finding about the *spec*, not about
the family. It is the cheapest way to find the decorative parts of a 427-requirement model.

---

### GP3. When an arm shows nothing, check that the model could have shown something

**What it proposes:** When a directional criterion fails, run one extra arm in which the mechanism's own constant
is deliberately raised — a test-only override, the same shape the spec already uses for switching learning off.
If the readout moves in the asserted direction there, the result is reported as **underpowered at the reference
operating point**, not as disconfirmed. The raised-constant run never counts as a pass.

**Why:** GARP's warmth effect, which makes a warm character feel a kindness more and shrug off a slight, was set
at a modest 1.375×. The result after the same apology was 0.41 against 0.40 — "a difference smaller than the
variation we saw across runs". The mechanism was working; the number was too small for the measurement to see it.
They raised it to 1.75× and the contrast became visible. Without that second look, they would have concluded that
personality does not reach behaviour, which is the opposite of what their own data showed.

**Example:** The coach arm and the no-coach arm come out the same on `basic_level` rise. Before that is written up
as "coaching does not help in this family", run the amplification: raise the coach's effect and see whether the
readout can move at all. If it only moves under amplification, the honest sentence is "this model, at these
constants, cannot resolve the coaching effect" — which is a statement about the model, and one the owner can act
on. The spec already reports statistical power when a null stands, and already sets a minimum effect margin;
neither distinguishes "too few seeds" from "the constant is below the family's own week-to-week noise". This does.

---

### GP4. A parameter change re-derives from the base value, never from the last derived value

**What it proposes:** Where a parameter is set from config or from an imported family diagram, everything derived
from it is recomputed from the declared base value each time it changes. An edit is never applied as a delta on
top of an already-derived number. The log records the base each derived value came from.

**Why:** GARP compiles personality at load and, when a slider is released, re-derives the temperament sentence, the
need-decay rates *from their pre-trait base*, and the chat probability *from the authored value*. One write path
from base to derived, every time. It is an ordinary piece of hygiene that becomes load-bearing in a model with
60–90 parameters, an import path, and runs that are compared arm against arm.

**Example:** An imported family puts Tom's `basic_level` at 42 and the importer writes his conductance values from
it. Someone corrects the diagram and imports again. If the loader applies the second import as a change on top of
the first, Tom's ties are now derived from a value derived from a value, and nothing in the log says so. With the
rule, every import starts from the declared base and the log shows 42 either way.

---

### SP3. Report the weeks with no move chosen, beside any comparison of move mixes *(from SPACE)*
**What it proposes:** Every per-person move-mix readout must print, per arm, the share of weeks on which the person
made no coded move — withheld, not activated, or nothing legal on that tie. If that share differs between the arms by
more than a declared margin, a difference in the move mix must be reported as confounded. The difference in the
uncoded share is its own number in the report, never only inside the denominator.

**Why:** SPACE's Feeling model answered "uncertain" on 96% of one task, which looked like a personality effect until
the format audit: only 77 of its outputs obeyed the required single-label format against 580 for the base model. On
the 75 inputs that were cleanly formatted in all three conditions the rates were 36, 27 and 37 — no difference at
all. The paper concludes the pattern "does not establish an effect independent of output format".

**Example:** Lily at low differentiation withdraws more than Lily at high differentiation. But the low arm also has
more weeks where she makes no move at all — no energy, the tie cut off, nothing legal. The nine-move mix has shifted
because the denominator moved, not because she chose differently. Printing "22% of weeks with no move" beside the mix
is what separates the two readings.

### SP5. Report a role claim at three stages: what it meant, what was done, how it ended *(from SPACE)*
**What it proposes:** Any claim that an assigned role governs a person's behaviour must be reported at three readouts
separately — the appraisal of the arriving event, the move chosen, and how the episode ended. A claim supported at one
stage is labelled "single-stage", and a stage showing no effect must not be dropped from the report.

**Why:** SPACE splits its tasks into interpretation, individual decision and interaction under feedback, and its
results do not agree across the three. One task keeps the personality in 100% of comparisons, another in 37%. Its
first action and its final outcome differ by a factor of three: one model exits on 16% of first actions and ends
disengaged in 48% of histories, so the outcome is "not fully represented by the first action alone".

**Example:** Sam reads his father's silence as rejection (appraisal), decides to distance (move), and the episode ends
with the tie colder for six weeks (trajectory). The assigned role may show at the first stage and be gone by the
third. A report that says only "he distanced" hides which of the three the model actually got.

---

### GC3. Say where each arm actually sits, not just which arm is higher *(from Imperfectly Imperfect)*
**What it proposes:** Every arm comparison reports each arm's absolute level of the readout beside the difference, and
the share of people sitting at a bound of that readout in each arm. If most people in both arms sit at the same bound,
the result is reported as a shift along a saturated readout and not as a graded effect.

**Why:** The paper's cleanest case is a parameter that genuinely moves behaviour and still sits in the wrong place:
personas told the lowest level consult regulators in 57–78% of responses, the highest level 84–100% — while people are at
23–34% at every level. A real dose-response, on top of a baseline that is wrong at both ends. And separately, one run's
average on a test did not differ detectably from people's (+0.16, interval −0.01 to +0.33) while only 20% of its agents
were in the middle of the scale, against 73% of people.

**Example:** The grief arm raises Sam's symptom weeks from 4 to 11 and the criterion holds. Both arms, though, have
everyone's acute anxiety parked at the top of the band by week 60 because the societal-anxiety constant is too high. The
difference is real and it is a difference between two ceilings; reporting the absolute level and the end-mass is what
lets the owner see that.

### GC4. Check that the starting families are the ones you declared *(from Imperfectly Imperfect)*
**What it proposes:** Before anything is read off a run, the runner reports the draw it actually took from `D0` against
what `D0` declares — each attribute's mean and range, and the realised correlation for every pair `D0` states one for —
within a declared tolerance. A draw outside tolerance fails the run rather than being reported.

**Why:** `M17.C.1` requires `D0` to be declared with its correlation structure and requires four variance components to
be reported apart. Nothing checks that the sampler produced it. The paper checks the layer it added (its profile bank's
mean score is within 0.005 points of people's, divergence 0.0004) before reading anything from agents at all.

**Example:** `D0` says the spouses' `basic_level` values are correlated, and says the dominant pole is independent of
sex. If the sampler quietly draws attributes independently, Tom and Ann come out uncorrelated, the family is a different
family, and every result is a result about that one instead. At twelve people the check catches gross mismatch only —
which should be said in the requirement rather than implied.

---

---

## 3. Mechanism

### MF1. A room is a thing the model keeps, not something you can derive from who spoke to whom
**What it proposes:** The family record must include, for each week, the *assemblies* that happened — which two or
more people were in the same place at the same time — as a fact of its own. The tally of who spoke to whom must
not be enough to reconstruct it, nor it the tally, and every act carries the name of the gathering it happened in
(or nothing, if it was private).

**Why:** The paper's three arrangements give every pair identical contact counts, and two of them have the same
contact count *by construction* — so a network model says those two cannot differ. They do differ: reshuffling who
meets in small rooms moved group support by 2.59 points and merging small rooms into larger ones by 4.36, and the
authors' own summary is that "a log of who talked to whom is therefore not a sufficient record". A family model
that has no room in it cannot even express the comparison.

**Example:** Tom criticises Ann at Sunday dinner while Lily and both grandparents are at the table. EPModel today
records four separate deliveries — to Ann, to Lily, to each grandparent — each with its own delay and its own loss
of fidelity, and each witness judging what it heard from its own place and its own two relationships. Nothing in
the week's record says those four deliveries happened at one table. A week in which Tom says the same thing four
times, alone with each of them, is indistinguishable in the log. The theory says those are not the same week:
the family together is where projection happens, and a triangle needs a room to be a triangle in.

**Worth saying plainly:** the room must be state, not a view. A member may only know what the room holds through
what they actually heard; the model must not hand anyone a family-wide summary, or a person would know things no
person in that family could know.

### MF2. Four voices in one room push about a fifth harder than two — not twice as hard — and the push goes with the room
**What it proposes:** When someone receives several acts in one week from people who were together in one room,
the effect must rise more slowly than the count: total influence grows like the count to a power below one, with
the exponent declared as invented. And the effect must be signed by where the room already leans, so a bigger
gathering confirms the prevailing position instead of averaging it away.

**Why:** The paper measures exactly this shape. The weight each extra person carries falls: 0.50–0.77 for two
peers, 0.29–0.49 for four, so doubling the room multiplies the total push by about 1.2 rather than by 2. Simply
adding the effects is far worse than predicting no change at all — its score runs from −0.71 to −3.12. And the
direction is not neutral: merging rooms shifted support toward the members' existing majority by 1.72 points in
every one of the six models, while reshuffling rooms had no direction at all (at most 0.03 points).

**Example:** Tom and Ann both object to Lily staying out late, at the same supper. EPModel adds the two. But Lily
is not hearing two separate objections; she is hearing a table agree. Four people objecting at that table should
push her something like 1.2 times as hard as two, not twice — and the push should land on the side the table
already leans to. If Tom and Ann have both been treating Lily as the difficult one, that supper does not average
out into neutrality: it confirms it, which is the family-projection loop with a room around it.

**Worth saying plainly:** the "amplifies the prevailing position" half is a hypothesis for EPModel, not a finding
carried across. The paper's outcome is a stated opinion on a debate motion, measured once from a fixed starting
point; EPModel's outcome is a felt deviation from what a person can bear. The direction is testable; the number
is not.

---

### NG2. Information is its own channel, and a gate decides whether it can change what someone believes
**What it proposes:** an event must be able to declare, besides how much contact and how much intrusion it carries,
how much *news* it carries — the part that tells the receiver something about the situation it didn't already know.
That news is appraised on its own channel. Only news the receiver could actually check, and that changes what happens
next week, may revise a belief; news that fails either test may raise anxiety and change nothing that is believed.
**Why:** the paper splits what a person receives into pressure (a demand to give way) and novelty (something
unforeseen), and puts every novelty through three questions before letting it count: can I verify it, is it coherent
with what I know, does it change my actual situation rather than just the conversation. EPModel has no such channel.
Every belief in the spec is written from an observed move — attribution, believed tie state, believed cues — plus one
exception, the institutional act that writes "who is sick". So a person can be soothed or stung by what someone does
and **cannot be informed by it**: "the family was told something and the anxiety fell" and "the family was soothed and
the anxiety fell" are the same run. The theory wants the difference, because chronic anxiety is supposed to run on
what might be the case, which only makes sense if there is a believed situation for it to run on.
**Example:** Lily's teacher tells Ann that Sam has been skipping school. Today that arrives as contact and intrusion
and nothing else — Ann can be stung by the tone and cannot be *informed* by the content. With the channel, the news
passes the gate (Ann can check it, and it changes next week's arrangements), so her expectation of Sam changes and her
next move is chosen against the new expectation. Now suppose a neighbour tells Ann that Tom is about to be demoted.
She can't check it and nothing in the household changes yet: her anxiety rises, her belief about Tom does not move,
and she starts over-functioning toward him without any new fact in the model. That is the mechanism the corpus
describes and the model can't currently produce.

---

## 4. Narrator line (does not enter the v2 spec)

Nothing. The paper measures an aggregate of stated opinions and never asks a model to describe a scene, so it has
no lesson for the narrator agent. Inventing one would be padding.

### NG4. Describe the feeling; don't hand the model a number
**What it proposes:** any LLM in the exploratory line — a persona, a narrator, a scene reader — must be given felt
state as first-person description, and a numeric field in a prompt must never be counted as a control over behaviour.
**Why:** the paper says it outright: injecting `Dissonance = 0.71` as text leaves the model sycophantic because it
"would treat it as decorative text", whereas the same quantity written as the Shadow's whisper shifts what the model
actually generates. This bears directly on the "15-year-old brat" question: telling a model that Sam's anxiety is 71
does nothing measurable; describing what Sam does while anxious is the only lever the paper has evidence for. It cuts
the other way too — a protocol that "sets" a persona's maturity by putting a number in the prompt is measuring
nothing.
**Example:** not "Tom: acute anxiety 34, differentiation 41, chronic anxiety 22". Instead: "Tom has been sleeping in
the chair again and keeps finding reasons to be in the garage when Ann gets home." The second one moves the prose;
the first is furniture.

### NG5. Whoever reads a trace shouldn't know which arm it came from
**What it proposes:** where a trace is put in front of a reader to judge — the owner, or an LLM asked "does this read
like a family in trouble" — the arm and condition labels come off, the two traces arrive in randomised order, and the
judgement is recorded per reader with an agreement figure.
**Why:** the paper blinded condition and model while coding all 42 transcripts and reports 95.2% agreement before
consensus. It also had only the two authors reading their own outputs, which is the limit of the practice, not a
refutation of it. EPModel's readouts are computed, so this only bites in Phase F and in the owner's own reading of a
trace — which is exactly the case where the arm he built is the arm that will read right.
**Example:** asked which of two ten-year traces reads more like a family in trouble, the owner gets them as "Trace A"
and "Trace B" in a random order, with the seed and the arm stripped, and his answer is written down before the labels
are restored. Otherwise the answer is known in advance and measures nothing.

### GP5. A trait reaches behaviour only through a number, and reactivity is never a trait

**What it proposes:** In the exploratory LLM line, a persona trait is not a manipulation until it is wired to at
least one numeric parameter with a declared slope and clamp — a rate, a probability, a multiplier — and the
protocol must say which parameter and by how much. Traits that only appear in prose are measured as prose. And
reactivity (how fast a person's state moves, how hard an event lands) is set in the numeric baseline, never as a
personality trait.

**Why:** GARP states the first half flatly: prompt wording colours text but "does not change what a small model's
agent does". Two variants with opposite trait descriptions planned and spent the evening in much the same way;
behaviour changed only after traits were wired into need rates, chat initiation and relationship deltas. On the
second half they removed Neuroticism from the persona entirely, because safety-tuned models under-express negative
affect when asked for it, and put volatility in the emotional baseline and the appraisal function instead.

**Example:** "A 15-year-old brat" as a persona sentence will change how Sam talks and not what Sam does. If the
intent is that Sam escalates under load, the manipulation is a number: how much faster his state rises per
received act, and how much of it he discharges. EPModel already makes this choice in the engine — reactivity is
derived from `basic_level` and anxiety, never a stored trait. The narrator line should make the same choice
explicitly rather than inheriting a persona description and hoping.

Two further constraints from the same paper, both cheap: an unstated trait should mean *no claim*, not "average"
(their four axes are silent unless a character deviates, because a 3B model cannot honour five simultaneous
dimensions but can honour two strong ones); and adding a graded trait sentence to a structured prompt broke the
output format outright — "collapsing one agent's day into a single block" — so any narrator prompt that gains a
trait line should be re-checked for structural collapse, not just for tone.

---

---

## 5. Flagged as already covered / not taken

- **Traits as numeric parameters.** This is EPModel's existing choice, and GARP is the closest published analogue.
  Its recipe (one pole per opposed pair, a grade weight, a multiplicative slope with a clamp, compiled at load)
  is worth having as a template; it is not a new requirement.
- **Persona prompting alone changes text, not behaviour.** Already recorded as DP1/DP2 and in the `SPACE` note in
  the 2026-11-16 digest.
- **Tie strength from positive sentiment.** GARP computes closeness as familiarity × positive sentiment, so a
  hostile but highly invested tie transmits nothing. EPModel forbids exactly this (M11.F.6, M15.C.1): negative
  feeling holds a system together as well as positive. Do not import the formula. The one thing worth importing is
  the *cap* — a single conversation moves a relationship by at most a declared amount.
- **Determinism, ensembles, fallback flags, log-as-observer.** The spec is already stricter than the paper on all
  four. GARP's runs are not seeded, its time step is set by how fast the hardware answers, and its personality
  contrasts are one accepted capture per variant, re-run up to three times until the goal passed. That last one is
  the reporting pattern M11.2 exists to prevent.

---

- **The cross-person spread test.** "Do these twelve behave like twelve different people, more than twelve copies of an
  average person would?" is already proposed as WA1 (2026-10-04 batch). The paper's calibration instrument is the same
  idea; GC1 is the level-to-level half of it.
- **"Preserved" is not "the same".** The paper's own warning — not detectably different at this sample size, not shown
  equivalent — is `M11.4a`'s equivalence bound and power rule, already in the spec.
- **Minimum counts before a rate is read** (their 20-event rule) is `M11.4a` plus `M17.A.1`'s UNDETERMINED outcome.
- **One fixed, stratified panel across configurations** is PW1 plus `M17.C.1`/`M17.C.2`.
- **Everything about prompts, thinking settings and post-training.** EPModel's policy is a finite-state rule, so the
  entire class of failure this paper measures is designed out — and so is its remedy. What survives is the shape of the
  measurement, which is why all four proposals above are readouts and none is a mechanism.

---

## 6. Owner questions

No theory questions. Three adoption decisions, all Phase E / reporting:

1. GP1 (evidence counted per source and occasion) is a mechanism change in M9, with one new `[I]` constant. It is
   the only one of the four that touches the engine rather than the reporting layer, and it changes how fast a
   belief can harden. Adopt, or hold for the revision after Phase B?
2. GP2 (inert-field audit) and GP3 (amplification control) are Phase E reporting rules. Both are cheap and both
   would have caught a failure the spec currently cannot see. Adopt together, or GP2 only?
3. GP4 is hygiene for `M15` and the loader. If the loader is stateless from the start it costs nothing; the
   question is whether it belongs in the spec or in the implementation plan.

GP5 is narrator-line only and joins the existing X-series protocol items.

None of the five is a theory question. All are adoption decisions for Phase E reporting and for how `M11` criteria are
worded.

- **SP1 and SP2 come as a pair.** SP1 asks whether a "still in role" criterion has anything to retain; SP2 asks how
  much of it survived. If the owner wants only one, take SP1 — it is arithmetic on what `M11` already keeps, and it
  cures a defect that is visible in the paper's own tables.
- **SP2 needs one declared floor.** A single global `residual_floor` is defensible under `M10.A.2`'s economy
  principle; a per-criterion floor is not.
- **SP4 is the only one with a real cost** (a third arm per affected criterion) and the only one that touches a rule
  the spec already has: `M11.4f` says a comparison with a mechanism switched off is a test of the model's structure,
  never an intervention on a family, so the capacity-only arm inherits that label and must also ride `M17.E.1`'s
  constant sweep.
- **SP3 and PR1 need to reference each other.** PR1 (2026-10-12) fixes a rate's denominator by legality; SP3 guards a
  distribution's composition when the uncoded share moves. They are adjacent, not duplicates.
- **SP5 overlaps AM4.** AM4 requires a dispositional claim over two or more behaviour *channels*; SP5 requires all
  three *stages*. Both are wanted, but they should be written together so a reader does not take one for the other.

Two, both about GC2. First, which pairs of readouts the theory actually asserts are distinct enough to be worth a
ceiling — chronic against acute anxiety is clear, symptom load against `functional_level` is arguable, and a pair chosen
badly produces a criterion that can only fail. Second, whether "more spread" is ever the right target: the paper wants
its agents to look like its human sample, and EPModel's theory expects a skewed population with most people low. The
proposals above read the spread; none of them maximises it, and the owner should keep it that way.

---
