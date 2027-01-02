# The language-model family arm, Stage 2: family over time — plan

Dec 30, 2026 · **approved by the owner 2027-01-01: every recommendation in §8 and §9 is taken, and the work runs to the end of Stage 2. Steps 1–9 are built; L1 is run ($2.47): Haiku fails V3, V4w and V6, so no model has passed Stage 1 and no Stage 2 run has been paid for (T-366)**. Contract: `docs/virtual_family_spec.md` §12 Stage 2.
Exit gate: V2 at week 52, V5b, V7 and V9; every run completes and replays; the noise floor (VF.35) and the state-blind
control (VF.37) run; pattern readouts neither all zero nor one pattern everywhere; cost measured.

**In short.** The code can be built and tested now with a stub model, at no model cost. The live runs cannot start yet:
Stage 1 is not closed, and the gate set is 15 runs of 52 weeks. That is about $350–440 with Sonnet playing the family, or
about $70 with Haiku playing it, against **$11.40** left under the $80 cap. The owner's decisions are in §9.

## 1. What is built

Under `experiments/virtual_family/`; nothing under `src/bowen/` or `config/bowen/`. The engine hash stays `265af31de9ec`.

| File | Holds | Spec |
| --- | --- | --- |
| `config/tests/stage2.md` | The test: family, weeks, seeds, event schedule, models, arms | VF.32 |
| `config/scheduler.md` | Scene rules and caps | VF.46, VF.47 |
| `config/schemas/`: `intent`, `gist`, `tie_note`, `sidecar`, `facts`, `fact_check`, `mentions` | Seven new formats | VF.7, VF.14, VF.22 |
| `scheduler.py` | Scenes from intents; the turn loop, moved out of `bench.py` so both use one | VF.46, VF.47 |
| `memory.py` | Episodes, tie notes, retrieval, felt change | VF.14, VF.15, VF.23 |
| `source.py`, `sidecar.py` | `FamilySource`: the week inside the engine's selection step; the text-and-coding log | VF.7, VF.21, VF.22 |
| `family.py` | The engine's starting state for a run: events at the engine's sizes, coach ties off | VF.8, VF.32 |
| `harness.py` | Runs arms and seeds week by week; resume, replay, cap | VF.32, VF.35, VF.37–VF.40, VF.49 |
| `year_checks.py`, `config/tests/facts.md` | V2, V5b, V7 and V9; the repeat spread and the direction counts | §10, VF.35, VF.36 |
| `report.py` | The generated report, opening with VF.5's framing; each run's transcript and family diagram | VF.36, VF.39 |

Changed: `agent.py` (intent, gist and tie-note calls; `brief` takes the week to read, because inside the engine's step it
is this week and on the bench it is last week), `bench.py`, `checks.py`, `config.py`, `config/prompts.md`, `config/state_wording.md`.

## 2. Steps that need no live call

Each step is one commit. All tests use the stub transport in `tests/experiments/virtual_family/`. Steps 1–7 do not
depend on how Stage 1 ends. Step 8 waits for the owner's edits and for Stage 1's final wording.

| Step | What | Meets | Test that proves it |
| --- | --- | --- | --- |
| 1 | Move the turn loop to `scheduler.py`; give `brief` its week | VF.47, VF.11 | `test_vf38_r14_replays_after_the_move`: r14 replays from its cache with no call and the same words and codes |
| 2 | `stage2.md` and its loader; coach ties set non-interactive; the event schedule | VF.8, VF.32 | `test_vf32_arms_differ_in_one_setting` (a planted second difference is refused); `test_vf8_coach_ties_carry_no_acts` |
| 3 | `source.py`, `sidecar.py`: one act per tie, dominant act in slot 0, legality check, failed scenes, acts with no tie | VF.21, VF.22 | `test_vf21_one_act_per_tie`, `test_vf22_illegal_act_logged_not_entered`, `test_vf22_failed_scene_enters_nothing`, `test_vf22_no_tie_is_its_own_count`, `test_vf22_run_over_the_cap_is_invalid`, `test_vf7_source_leaves_the_state_unchanged` |
| 4 | The intent call and the scheduler rules | VF.7, VF.46 | `test_vf46_*`, one per rule: contact, avoidance, shared household, 4 speakers, 9 scenes. A dropped scene is logged |
| 5 | Memory and the way back | VF.14–VF.16, VF.23 | `test_vf14_retrieval_stays_in_budget`, `test_vf15_felt_change_comes_from_the_engine`, `test_vf16_no_memory_of_an_unwitnessed_scene`, `test_vf23_symptom_and_event_reach_the_brief` |
| 6 | `harness.py`: the run, records, resume, replay, cap checked before each week | VF.38–VF.40, VF.49 | `test_vf38_52_week_stub_run_replays`, `test_vf49_resume_equals_unbroken_run`, `test_vf49_a_dead_person_stops`, `test_vf40_stops_before_the_cap` |
| 7 | V2, V5b, V7, V9's sheets, the noise floor, the state-blind arm, `report.py` | §10, VF.35–VF.37, VF.39 | Each check passes on a built good record and fails on a built bad one; `test_vf35_repeat_spread`; `test_vf37_blind_arm_shows_no_engine_state` |
| 8 | B2's five brief rows, B3's card field and V2's question on it (the wording stands for the owner's later edit) | VF.10, VF.11 | `test_vf11_every_band_has_words` and `test_vf10_cards_match_the_family_file`, extended; V10 over the new texts |
| 9 | Full suite, one review pass, push. **Stop and report** | VF.8a | Suite green; hash unchanged |

**L1's result, 2027-01-01 (r15, T-366).** Sonnet plays. It fails V6, so L2 waits for Stage 1 or for the owner to let it run first; the full Sonnet set
does not fit the $120 cap (§5).

`phase_c` has no life course, so no one is born, dies or pairs in Stage 2. VF.49 is tested with a scripted event only.

## 3. Steps that need Stage 1's result or a live run

| Step | What | Needs | Cost | Stop if |
| --- | --- | --- | --- | --- |
| L1 | One Haiku bench round at revision 7, which settles T-317 (which model goes forward) | The owner's go-ahead, and the owner's V1 matching for Haiku | about $2.50 | — |
| L2 | A 4-week smoke run, one seed, chosen model | Stage 1 passed; steps 1–9 | $0.36 Haiku, $2.24 Sonnet | It does not replay, or over 10% of codings are illegal or failed `[I]` |
| L3 | One 52-week run, one seed, read by the owner | L2; a new cap if Sonnet plays | $4.70 or $29 | The family never strains, or every tie is cut off (§6) |
| L4 | The other 14 runs: 5 seeds twice, 5 state-blind | L3; a new cap | §5 | The cap |
| L5 | V9: blind sheets to three raters | L4; two colleagues | about $0.50 | — |

**V9's baseline.** Twelve scenes from the runs are played again with the card and the premise only: no brief, no memory. Each
rater scores both versions of the same scene, unlabelled, in random order.

**V7.** One fact is planted in a week-10 scene. The judge reads the next four weeks for it, not the whole year `[I]`.

## 4. Prerequisites that do not exist yet

1. **Stage 1's gate.** V6 fails in r14 (calm in 5 of 10 seeds, needs 8). V8 waits for the owner's hand-coding. No model has passed.
2. **A cap for Stage 2.** The $80 covers Stages 1 and 2 together; $68.60 is spent.
3. **An event schedule** (§6, decision 3) and the owner's edit of the B2 and B3 text (decision 4).
4. **Two Bowen-trained colleagues** who agree to rate V9's transcripts.
5. **Measured run time.** Unknown; L2 measures it.

## 5. Cost

**Measured per call** (Sonnet 5.5 at $2 in and $10 out per million tokens, checked 2026-12-30; no caching). Rounds r13 and r14 both cost
$0.0115 a turn with coding and judging included ($7.13 for 620 turns, $5.79 for 502). Those rounds code each play twice and
judge it, which a Stage 2 run does not, so the estimate is built from r14's calls:

| Call | Tokens in / out | $ each | Calls in 52 weeks | $ a run |
| --- | --- | --- | --- | --- |
| Turn | 2,133 / 231 | .0066 | 52 × 6 scenes × 6 turns = 1,872 | 12.31 |
| Reflect | 2,460 / 226 | .0072 | 14.8% of turns = 277 | 1.99 |
| Coding | 3,665 / 374 | .0111 | 52 × 6 = 312 | 3.45 |
| Intent | as a turn `[I]` | .0066 | 52 × 7 = 364 | 2.39 |
| Memory gist | as a turn `[I]` | .0066 | 52 × 7 = 364 | 2.39 |
| Tie note | as a turn `[I]` | .0066 | 7 × 13 = 91 | 0.60 |
| **Total** | | | **3,280** | **23.14** |
| With 1,000 more tokens in for memory and new brief rows `[I]` | | | | **29.08** |

The spec's own estimate is $19.79 and 2,639 calls. It leaves out reflect and gist calls.

| Who plays / who codes | One run | 15 runs | Runs that fit in $11.40 |
| --- | --- | --- | --- |
| Sonnet / Sonnet | $23.14–29.08 | $347–436 | 0 |
| Sonnet / Sonnet, 3 scenes a week | $14.26–18.05 | $214–271 | 0 |
| **Haiku / Sonnet** | **$4.44–4.73** | **$67–71** | 2 |
| Haiku / Haiku | $1.16–1.45 | $17–22 | 7, but V8 must be repeated on the new coder |

V2, V7 and V9 add about $6 over the set. The Haiku rows use Sonnet's token counts; in r1 Haiku's turns were shorter. Prompt caching could
save about $5 a Sonnet run `[I]` (about 1,000 repeated tokens × 2,600 calls × $1.90 a million; the minimum to cache is 512 tokens). The set would still be far over the cap. It
needs its own cost function, because the shared one charges cached tokens at full price. Build it only if Sonnet plays the family.

## 6. What the frozen engine does over a year

Dry runs on `phase_c`, in memory, no model. "Excess" is acute anxiety above the person's usual; the brief's top band starts at 50.

| Who acts | Events | Excess in the year | Ties cut off, of 8 between members |
| --- | --- | --- | --- |
| Reference policy | Standard: both parents lose a job every 4 weeks, size 120 | Median 117–173 at week 52, up to 452 | 8 by week 26 |
| No one | Two events of ordinary size | At most 9 | 1, the one that starts cut off |
| Each person, one friendly contact a week | The same two | Median 11–14, at most 24 | 1 |
| Each person, friendly contact on every tie | The same two | Median 34–38, at most 43 | 1 |

- **The standard schedule cannot be used.** The brief would say "You lost your job" about 12 times in the year and contradict the
  cards' fixed facts, which V2 tests.
- **Proposed schedule `[I]`:** Ana falls ill in week 8 (53 on the engine's event scale, over 12 weeks); Ravi loses his job in week 30 (47, in one
  week). The engine turns these into 56 a week and 324 (`sized_intensity`). Corrected 2027-01-01: the first dry runs sent the scale values unconverted; the
  table above is the re-run. After week 30, V2 skips Ravi's two job facts.
- **Grounding.** Specific events usually generate the acute anxiety, and people's reactions to the disturbed balance carry the chronic anxiety (Kerr 1988,
  The Atlantic ¶206, `[K]`). Illness and financial setback are among the events to consider (FE Ch. 10 ¶111, `[K]`). The effects of a serious event can run for months or
  years (FTCP Ch. 15 ¶11–13, `[B]`). This supports few and real events; it gives no number, size or date.
- **What the dry runs show.** Two such events move excess by only a few points. How much people contact each other moves it far more. So whether this family strains depends
  on what the agents do, and L3 is where that is seen.

## 7. Risks

1. **No conflict (V5b).** The agents may stay polite for a year and the brief may never leave its lower bands. L3 is read for this before L4 is paid for. The remedy is a declared
   event schedule, not a prompt that tells agents to fight (VF.3).
2. **Runaway strain.** If agents behave like the reference policy, every brief reads "wound very tight" and the state stops telling people apart. The report gives the share of briefs in each band.
3. **Five seeds are weak replication.** Without the reference policy's draws, three engine seeds gave the same rounded results in each scripted dry run. Seeds will differ by reflect
   draws and by the model's own sampling, not by the family's circumstances. The report must say so.
4. **Stage 1 may not pass.** Steps 1–7 would then be unused. They cost build effort, not money.
5. **Some people have no tie in the engine.** Nadia and Pia have none, nor Ana and Nadia, nor Sofia and Marta. What they say to each other cannot enter the engine (decision 5).
6. **The model may change.** Sonnet 5.5 is now listed as a legacy model, with retirement not before 2027-09-28. A different model starts a new series (VF.44) and repeats Stage 1.
7. **A replay breaks if any prompt changes.** Wording is fixed before L2 and not edited until L5 is done.

## 8. Paper candidates

The owner agreed 2027-01-01. "Take" means: added in the step named.

| Item | Recommendation |
| --- | --- |
| T-325 story text never stands in for engine state | **Take**, step 7: one rule in `report.py`; readouts come from the engine's log |
| T-330 disclose arms that differ in more than one thing | **Take**, step 2: the loader refuses them |
| T-331, T-352 activity counts beside each readout | **Take** together, step 7: acts entered, by arm and seed. Agents may simply act more in one arm |
| T-351 replayed events from another family as a control | **Later**: Stage 3 at the earliest; it adds an arm |
| T-353 working level and basic level reported apart | **Take**, step 7: two columns |
| T-354 share of briefs in each band | **Take the report half**, step 7. New band cut-offs would change the wording Stage 1 tests |
| T-355 memory weighted by strain | **Later**: test plain memory first. The corpus is silent on it, by the item's own note |
| T-356 beliefs move only on a surprise | **Drop** for this arm: it changes the frozen engine |
| T-358 recovery against a fixed level | **Later**: Stage 2 scores no recovery |
| T-359 an event's burden on a tie | **Later**: use it when a test compares events |
| T-360 tie measures side by side, no single score | **Take**, step 7 |
| T-361 contact counts in the brief | **Later**: it overlaps memory, so the two could not be told apart |
| T-362 a no-memory arm | **Take the setting**, step 5; run it (5 runs, about $24 on Haiku) only if L4 leaves money |
| T-363 whether an agent had read the trigger | **Drop** for this arm: written for the engine's criteria |
| T-364 a failure names its first divergent week | **Later**: useful once two arms are compared in Stage 3 |
| T-365 an arm with the trigger withheld | **Later**: Stage 3, for the coach test |

## 9. Decisions for the owner

The owner, 2027-01-01: follow the recommendations and continue to the end of Stage 2. Decisions 1–6 and 8 are taken as recommended,
with a Stage 2 cap of **$120** (the owner's figure) in place of $100, apart from the $80 cap of Stage 1. Decision 7 still needs two people.

| # | Decision | Recommendation |
| --- | --- | --- |
| 1 | Build steps 1–7 before Stage 1 closes? | **Approved 2027-01-01.** They cost no model money and hold under any outcome except Stage 1 ending the project |
| 2 | Which model plays, and what cap? | **Run L1 first** ($2.50). If Haiku passes Stage 1's checks, use Haiku with the Sonnet coder and set a separate Stage 2 cap of **$100** ($71 + $6, plus about 25% margin). If only Sonnet passes, do not start L4: choose between about $550 for the full set, or 3 scenes a week, 3 seeds and 9 runs for about $130–165 before margin, with weaker evidence |
| 3 | The event schedule | **Ana's illness and Ravi's job loss** (§6), in place of the standard one |
| 4 | B2's five brief rows and B3's "What they hold to" (`docs/vf_revision6.md` §8, questions 7 and 8) | **Accept both, for your edit before step 8.** B3: the solid self is what a person stands for and will or will not do (FTCP Ch. 16 ¶62, `[B]`). B2's blame row: the blamer looks outside the self, and more immaturity goes with more intense blaming (FTCP Ch. 8 ¶25, `[B]`). The wording is `[I]`. Adding them changes the prompts Stage 1 tested, so L2 is read with V6 in mind |
| 5 | May people with no tie in the engine meet? | **Yes**, and count their acts apart as "no tie", outside the invalid-run cap. Siblings' conflict is described as one side of a triangle with the mother (FE Ch. 6 ¶226, `[K]`), so leaving the sisters out would lose something the theory describes |
| 6 | "Most seeds" in Stage 2 | **4 of 5**, as VF.36 says. The 8 of 10 rule stays for the bench |
| 7 | Who rates V9? | **Name two colleagues now**; the sheets come after L4 |
| 8 | The paper candidates in §8 | **As listed** |

**Spec changes proposed, not made** (the owner has edits open in that file). VF.22: a "no tie" count. VF.37: the state-blind arm also withholds the
felt change in memory, or the engine's state leaks back in. VF.40: the cap is checked before each week, so a run can stop and resume. VF.14: one gist call per person
per week. VF.10, VF.11 and V2: B2 and B3 if accepted. §11: the cost table replaced by §5. D5: the cap reads $70 and is $80. The owner's open note asks for
emotion and conviction: each turn has returned both since revision 6 (VF.13), and step 5 carries them into memory.
From step 9's review: VF.22, a run is also invalid when over 10% of any kind of player call gives no usable answer `[I]`, since a failed turn
is a silence and would pass. V7: the judge must find the planted line itself, or the run's V7 is not read. §12's pattern gate: a run must show a
pattern that the same seed does not show when nobody acts, since the family file starts with a cutoff and distance grows without contact. VF.37:
the blind arm's reflect gate still reads the engine's level, and the report says so.

Adjacent issues, not fixed: `phase_c`'s missing sister tie is an engine matter, for Stage 6.
