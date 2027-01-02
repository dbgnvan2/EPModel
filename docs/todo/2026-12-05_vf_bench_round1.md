# Virtual family Stage 1, live bench round r1 (2026-12-05)

Both candidate models fail the Stage 1 exit gate on round r1 (`CHANGELOG.md`, 2026-12-05). Each item is the owner's.

- [x] T-314 ⟨now⟩ **V4: does "change" count as a held-back reaction?** The gate works (Ravi had room on 1 of 15 turns
  at level 25, 13 of 15 at level 85), but no agent chose "hold" in 93 reflect calls: Haiku changes, Sonnet keeps.
  V4 as written counts holds only, so it reads 0 against 0. Counting "change" would pass Haiku and still fail Sonnet.
  Choosing after seeing the data is a fit; the alternative is a prompt revision and a new round.
  Decided 2026-12-12 (owner, option 2 of three): a first reaction the agent changes or holds is kept as held back
  and coded, and V4 uses V4w's share (T-340): a smaller share of reactive impulses held back at the lower level.
  Corpus: the construct is not acting automatically on a feeling (FE Ch. 5 ¶165; FTCP Ch. 18 ¶65), and "hold"
  is closer to suppression (FE Ch. 7 ¶192). Set before r8, read from r8 on. Counting changes on r7 gives 5 of 10.
- [ ] T-315 ⟨now⟩ **V4 words-only and V5a/V6: the agents de-escalate.** The `held_back` field is filled on every
  turn at both levels. Marta at the highest probe placates Ana in all 5 seeds, and Ana backs down within a turn; Ravi
  is 96–97% STAY-IN-CONTACT. This is the "average persona" risk the spec names under V1; the levers are the cards,
  the brief's wording, and the prompts (VF.6 allows three revisions before the stop rule).
- [ ] T-316 ⟨now⟩ **Fill the V1 and V8 sheets** in `experiments/virtual_family/runs/bench/r1-claude-sonnet-5-5/`:
  `v1_excerpts.csv` (match 14 excerpts to members), `v1_turns.csv` (20 turns, in character yes/no), `v8_exchanges.csv`
  (100 exchanges, one move kind or NONE, reading `transcripts.md`). Do not open `sheet_key.json` first. Then run
  `python3 -m experiments.virtual_family.checks --round r1 --model claude-sonnet-5-5 --score`.
  2026-12-06: the owner filled r3's excerpts: 13 of 14 right reading "Sofi" as Sofia and "Pia??" as Pia (11 strict;
  pass is 8), so the match half of V1 passes. The turns sheet came back with the speaker's name in every row rather
  than Y or N.
  The owner then said every turn is in character; recorded as Y in all 20 rows. The judge agrees on 20 of 20 (pass is
  17), so V1 passes for r3. V8 not started.
- [x] T-317 ⟨now⟩ **Which model goes forward.** Sonnet passes V3 and the judge gate, Haiku neither; Sonnet cost
  $2.81 of the round's $4.02. 2027-01-01: **Sonnet**; Haiku still fails V3 at revision 7 (r15, T-366).
- [x] T-318 ⟨now⟩ **Round r2 (revision 1, Sonnet) still fails V4, V4w, V5a and V6.** No "hold" in 46 reflect
  calls (keep 30, change 16), and the words-only field is filled on every turn at both levels. V5a: Marta now opens
  with CONFLICT or PURSUE, but every scene ends in a reconciliation at turn 6 that the mediator codes STAY-IN-CONTACT
  at a higher intensity, and V5a reads the most intense act. V6 got worse: Marta's opening act at low anxiety is
  CONFLICT in 4 of 5 seeds, so revision 1 raised reactivity at both probes. Ravi stays 96% STAY-IN-CONTACT. V3 (5 of
  5), the judge (93.9%), V10 and repeat κ (0.95) pass. Open for the owner: whether V5a should read the scene's
  opening reaction rather than its most intense act (a change to a check after seeing data), and what revision 2
  should change (the scene-ending repair, the low-anxiety overshoot, "hold").
- [ ] T-319 ⟨now⟩ **Round r3 (revision 2, Sonnet): V6 recovers part way; V4, V4w, V5a unchanged.** Revision 2
  dropped "story" from `agent.role` and asked for neither peace-making nor stirring for its own sake. V6 calm 3 of 5
  (r2 1, r1 5; pass is 4) and Ravi 94% one kind (cap 80%). V5a: scenes still end in a coded STAY-IN-CONTACT, the most
  intense act in all 5 seeds. No "hold" in 47 reflect calls. V3 4 of 5, judge 98.0%, repeat κ 0.98, V10 pass. One
  revision remains before the stop rule (VF.6); T-314 and T-318's check option are still the owner's.
- [x] T-320 ⟨now⟩ **V5a now reads the opening act (owner, 2026-12-05) and still fails.** Rescored from the saved
  records: r1 Haiku 2 of 5, r1 Sonnet 0, r2 3, r3 2 (pass is 5 of 5). In the failing seeds Marta's first turn is coded
  with a reactive act and a stronger STAY-IN-CONTACT in the same turn. Open for the owner: whether revision 3 aims
  at that opening, and T-314.
  Closed 2026-12-07: the owner chose both for revision 3, which aimed at that opening; r4's result is T-321.
- [ ] T-321 ⟨now⟩ **Round r4 (revision 3, Sonnet): V5a 4 of 5; the stop rule is reached.** Revision 3 (owner chose
  both): `agent.first_reaction` asks for the reaction before any weighing up; the coding guide does not code a courtesy
  inside a pressing, withdrawing or attacking turn as STAY-IN-CONTACT. V5a CONFLICT in seeds 1-4 (r3 2 of 5); seed 5's
  opening ("You haven't rung me all week, and the first thing you bring me is this") was coded STAY-IN-CONTACT. V3 5 of
  5, judge 95.0%, repeat κ 0.93, V10 pass; V6 calm 3 of 5, Ravi 91% one kind; V4, V4w 0 (no "hold" in 49 reflect
  calls). $2.82 ($12.68 of $50). After three revisions no model passes both V3 and V5a, so by the spec's stop rule
  the next step is the owner's: stop, fall back to the engine deciding and a model narrating, or revise the invented
  gates (D8: V5a's 5 of 5), which after seeing the data is a fit.
- [x] T-337 ⟨now⟩ **Round r5 (revision 4, Sonnet): V5a 5 of 5 as a fit; V3 falls to 3 of 5.** Revision 4 (T-335) is a
  fourth revision; the owner raised D8's cap to four for r5 (2026-12-09) and chose to read V5a as a fit, since the
  calm-blame example targets r4's seed-5 opening. V5a: CONFLICT in seeds 1, 3, 4, 5, DISTANCE in seed 2. V3 (reactive
  acts, low vs high anxiety): 5-3, 3-5, 2-3, 5-5, 3-7, so 3 of 5 (r4 5 of 5). V6 calm 1 of 5 (r4 3), Ravi 92% one
  kind; V4, V4w 0; judge 96.4%, κ 0.90, V10 pass. $2.92 ($15.60 of $50). The V3 drop cannot be told from noise in
  one round of 5 seeds. Owner's next step under the stop rule: stop, fall back to the engine deciding and a model
  narrating, or another round; the V1 and V8 sheets for r5 are written for the owner to fill.
  *Closed 2026-12-10:* the owner chose another round; r6 repeated revision 4 (T-338).
- [x] T-338 ⟨now⟩ **Round r6 (revision 4 repeated, Sonnet): V3 and V5a swap.** No prompt change, so not a revision.
  V3 (low vs high anxiety): 3-4, 3-5, 2-7, 2-5, 4-3, so 4 of 5, a pass (r5 3 of 5). V5a: CONFLICT in seeds 1, 3, 4, 5,
  STAY-IN-CONTACT in seed 2, so 4 of 5, a fail (r5 5 of 5 as a fit; seed 2 was DISTANCE). V6 calm 3 of 5; V4, V4w 0;
  judge 96.8%, κ 0.92, V10 pass. $2.91 ($18.51 of $50). Each check passes in one repeat and fails in the other; over
  the two, V3 7 of 10, V5a 9 of 10. With 5 seeds and a 4-of-5 or 5-of-5 line, a single round cannot separate the
  model from noise. Owner's choice: more seeds per round (a D8 change, decided before seeing them), stop, or fall
  back to the engine deciding and a model narrating. The r6 V1 and V8 sheets are written for the owner to fill.
  *Closed 2026-12-10:* the owner chose 10 seeds and `most` 8, set before r7 (`b0e54ff`); r7 is T-339.
- [ ] T-339 ⟨now⟩ **Round r7 (revision 4, Sonnet, 10 seeds): V3 and V5a pass; V4 and V6 do not.** V3 (low vs high
  anxiety): 3-6, 8-6, 1-1, 3-4, 1-7, 4-6, 4-5, 3-6, 1-5, 2-3, so 8 of 10, exactly at the line. V5a: reactive in 9 of
  10 (seed 2 STAY-IN-CONTACT, as in r6). Seed 5 is the opening revision 4 was aimed at; on seeds 6 to 10, new to
  every round, V3 and V5a are 5 of 5. So the stop rule's condition is met on Sonnet. Stage 1's exit also needs:
  V4 and V4w (0 of 10: no agent holds back more at the higher level, the long-standing T-314 question); V6 (calm 7
  of 10, short of 8, and Ravi's acts 94% one kind against the 80% cap); and the owner's V1 and V8 sheets for r7.
  $5.30 ($23.81 of $50). Owner's next step: fill the r7 sheets, and decide T-314 and how to treat V6.
- [ ] T-341 ⟨now⟩ **Round r8 (revision 4, Sonnet, 10 seeds, the new V4 and V4w): V5a passes; V3, V4, V4w and V6
  do not.** No prompt revision since r7; the T-314 change is in the code, not the prompts, so it is not a revision
  under the stop rule. V3: 5-7, 5-5, 1-3, 4-6, 4-6, 3-3, 4-7, 5-4, 4-3, 2-3, so 6 of 10 (r7 8 of 10 on the same
  seeds and prompts: V3 sits at the line and moves with sampling). V5a 9 of 10 (seed 10 STAY-IN-CONTACT). V4 (gate)
  1 of 10: at the low level Ravi has room on 1 of 30 turns and no reactive impulse in 9 of 10 seeds, at the high
  level he changes 3 first reactions and keeps 21, so 7 seeds have no share either way. V4w 3 of 10, the wrong way:
  at the low level he holds back every reactive impulse in 7 seeds (2 of 2, 3 of 3), at the high level fewer. V6
  calm 2 of 10, Ravi 92% one kind. Judge 95.4%, repeat κ 0.86, V10 pass, no failed turns. $5.49 ($29.30 of $50).
  Read: scene S2 rarely provokes Ravi into a reactive act at the low level, which T-314 named as the risk; and the
  words-only low-level agent writes its reactions into `held_back` and acts calmly. Both point at the agents'
  de-escalation (T-315), not the checks. Owner's next step: whether to revise S2 or the level wording (revision 5,
  past the cap of four), how to read V3 at the line, and the r8 sheets.
  2026-12-13: the owner allowed revision 5 (cap five). Drafted: S2 opens with Marta's fixed line on Ravi's sore point
  (a money mistake) instead of Ravi speaking first unprovoked; `level.low` adds that what the person feels decides
  what they say and do. Ravi's card ("when pressed he goes very calm and very literal") is left as the owner's.
- [ ] T-342 ⟨now⟩ **Round r9 (revision 5, Sonnet, 10 seeds): V3 and V5a pass; V4, V4w and V6 do not.** V3: 5-7,
  3-6, 3-4, 4-6, 3-3, 4-5, 5-6, 3-5, 2-3, 2-3, so 9 of 10. V5a 9 of 10 (seed 2 STAY-IN-CONTACT). V4 1 of 10, V4w 1 of
  10, V6 calm 1 of 10 with Ravi 89% one kind. Judge 95.8% (one judge call failed its schema, seed 4 of `v4w_low`),
  repeat κ 0.87, V10 pass. $5.21 ($34.51 of $50). Marta's new opening reaches Ravi, but he answers it by explaining
  and defending himself calmly ("I didn't just say yes, Mar. I rang him twice."), as his card writes him ("when
  pressed he goes very calm and very literal"), and the coder codes that STAY-IN-CONTACT: his coded acts in S2 are
  30 STAY-IN-CONTACT and 4 OVERFUNCTION at the low level, 29 and 1 at the high, in the gate arms. The words-only
  low-level agent still holds back its reactions (16 CONFLICT held, 0 acted). So V4 and V6 do not fail on level:
  Ravi acts the same at every level. Revision 5 was the last under the cap. Owner's options: edit Ravi's card; a
  coding-guide row for justifying oneself under blame (revision 6); move the V4 probe to a person whose card is not
  written calm; or accept V3 and V5a and set V4 and V6 aside for Stage 1. And the r8 and r9 sheets.
  2026-12-13: the owner chose the card. "When pressed he goes very calm and very literal" removed from `ravi.md`;
  not a revision under the stop rule, but made after seeing r9, so the next round is read as a fit for V4 and V6.
- [ ] T-349 ⟨now⟩ **Round r14 (revision 7, Sonnet, 10 seeds, no B1 arms): V3, V4, V4w, V5a and V10 pass; V6 does
  not.** A fit for V3 to V6. 84 plays, 502 turns, no failures. $5.80 ($68.60 of $80). Judge 94.1%, repeat κ 0.88.
  Probe r7a before it ($1.56): level gap 0.95, week gap 1.00, calm-week gap 0.10. V3 9 of 10 by summed intensity
  (6 by count). V4 9 of 10, V4w 10 of 10, V5a 10 of 10. V6 calm 5 of 10 (r13 2); spread passes, Sofia at 0.80, the
  cap. Marta's 5 CONFLICT seeds are each one or two acts at 0.25 to 0.55, her first answer to Ana's attack, said
  "quick, bright and a little too polite". V3 and V5a both pass, so the stop rule is not met; seven revisions are
  used. Owner's sheets (2026-12-21): V1 passes (excerpts 12 of 14, gate 8; turns agree 18 of 20, gate 17). V8 is
  provisional at 11 of 100 coded, κ 0.28 (gate 0.6); 4 of the 7 disagreements are Marta toward Nadia, which the
  owner codes CONFLICT or TRIANGLE and the coder PURSUE. Owner (2026-12-21): V8 rebuilt per turn, main kind and an
  optional second; r14's sheet rewritten as `v8_turns.csv` and those 11 scene codes left in git history.
- [ ] T-348 ⟨now⟩ **Revision 7 drafted: level shown through the week's anxiety (owner's review).** The cap on
  revisions raised to seven (owner, 2026-12-19). `docs/vf_revision7.md`: V3 ties because S1 forces PURSUE in both
  arms (about 25 each, r11 to r13); anxiety shows in CONFLICT and intensity (by summed intensity r11 9, r12 7, r13 9
  of 10). Revision 6's `feel.*` rows ignore the week, against FE Ch. 9 ¶42. Six questions in its §5; r14 needs the
  cap raised ($8.76 left, estimate $9.67).
  2026-12-19 (owner): all six accepted. Built the same day and folded into the spec (VF.11, the V3 row, VF.50) and
  `bench.md`; the draft removed. r14 runs without B1's arms, and the cap goes to $80 only once the probe passes.
- [ ] T-347 ⟨now⟩ **Round r13 (revision 6 and B1's two arms, Sonnet, 10 seeds): V4, V4w and V5a pass; V3 and V6 do
  not.** A fit for V3 to V6 (revision 6 came after r10 to r12). 104 plays, 620 turns, no failures. $7.14 ($61.24
  of $70). Judge 94.5%, repeat κ 0.90, V10 pass.
  V4 9 of 10 (r12 2), V4w 9 of 10 (r12 4). In V4 the high level showed no reactive impulse in 8 seeds, which
  passes by T-343's rule. V5a 9 of 10. V3 5 of 10 (r12 7): 5 seeds tie, and Marta's reactive acts at low anxiety
  are 38 against 47 at high. V6 calm 2 of 10 (r12 4); its spread now passes (largest share Nadia 70%, Ravi 65%,
  was 86%). So telling the level moved V4, and Marta now reacts at low anxiety almost as at high.
  *B1 readout* (not a gate): with their own earlier thoughts in view the probe acted on fewer reactive impulses in
  6 seeds, more in 2, the same in 2, in both pairs. Gate (`v3_high`, `b1_high`): 47 acted on against 42.
  Words-only (`v4w_low`, `b1w_low`): 21 against 18, and impulses in all 39 against 30. Six against two is p 0.29
  on a sign test, so it is not read as an effect. For the owner: repeat the pair, or leave B1 unadopted.
- [ ] T-346 ⟨now⟩ **Revision 6 drafted: emotion and conviction, to and from the agent (owner's review).**
  `docs/vf_revision6.md`. The gate arms never told the agent its level; no turn carried manner or conviction. The
  draft splits level into feeling, belief and pause; adds `manner` and `conviction` to each turn; puts V4 under
  strain; and runs a one-turn calibration probe (about $3) before any round. Five questions for the owner in its §6.
  *Part B added 2026-12-17* (§8, three more questions): the agent reads its own earlier thoughts (a pair of arms);
  five more brief rows from the person's own engine state and "What they hold to" on the cards (both Stage 2).
  2026-12-17 (owner): all five accepted; the revision cap raised to six. Built the same day and folded into the spec
  (VF.11, VF.12, VF.13, VF.20, VF.50, the V4 row, D3, D8); Part A stays in the draft until Part B is decided.
  The probe's control is the gate brief without the level sentences but with revision 6's manner and conviction, so it isolates the told level.
  *Probe r6a* (Sonnet, 2026-12-17, $2.07, $52.03 of $70, 160 of 160 coded, no failures): **passes**, gap 0.80
  (told the level, anxiety high: low 1.00 reactive, high 0.20). Untold: 0.75 and 0.55. Told, anxiety mid: low 1.00,
  high 0.00. Conviction tracks the wording: low 20 of 20 `pressing` at both anxieties; high `unsure` or `settled`.
  For the owner: the low level reacts at mid anxiety as at high, so the told level now outweighs anxiety, and
  `belief.low`'s "You say it hard when you feel strongly" may tell the agent how to react (VF.3).
  *Probe r6b* (owner: that sentence removed; $2.07, $54.10 of $70, 160 of 160 coded): **passes**, gap 0.85 (told,
  anxiety high: low 1.00, high 0.15; untold 0.85 and 0.95). Told, anxiety mid: low 1.00, high 0.00; untold 0.00
  and 0.15. `pressing` at the low level fell from 40 of 40 to 34 of 40; the reactive shares did not move.
  *B1* (owner, 2026-12-17: a pair of arms): built, no live call. Arms `b1_high` (against `v3_high`) and `b1w_low`
  (against `v4w_low`) run in the next full round; the report's `B1` entry is a readout, not a gate. B2 and B3
  (questions 7 and 8) wait for the owner.
- [ ] T-345 ⟨now⟩ **Round r12 (r11 repeated, Sonnet, 10 seeds): V5a passes; V3, V4, V4w and V6 do not.** A fit for
  V4, V4w and V6. V3 7 of 10 (r11 8), V5a 8 of 10. V4 2 of 10, V4w 4 of 10, V6 calm 4 of 10 with Ravi 86% one kind.
  Judge 95.8%, repeat κ 0.83, V10 pass, no failures. $5.09 ($49.96 of $70).
  The level difference in Ravi did not repeat. In the gate arms his low level acted on 3 reactive reactions of 33
  acts and held back none; his high level acted on 2 of 32 and held back 4 CONFLICT, so the low level had a reactive
  impulse in only 2 of 10 seeds. Across r10, r11 and r12 the low level's reactive acts were 7, 4 and 3: at both
  levels Sonnet's Ravi answers Marta's blame by staying in contact in most turns.
- [ ] T-344 ⟨now⟩ **Round r11 (revision 5, Ravi's card edited, V4 as of T-343, Sonnet, 10 seeds): V3 and V5a pass;
  V4, V4w and V6 do not.** A fit for V4, V4w and V6. V3 8 of 10, V5a 9 of 10. V4 5 of 10, V4w 3 of 10, V6 calm 5 of
  10 with Ravi 84% one kind. Judge 95.3%, repeat κ 0.95, V10 pass, no failures. $5.16 ($44.86 of $50).
  The T-343 rule now passes the seeds where only the low level reacts, but in 5 of 10 seeds Ravi's low level shows no
  reactive impulse at all, so those seeds still fail. In the gate arms his low level acted on 4 reactive reactions of
  31 acts (r10: 7 of 35) and held back 2; his high level acted on 1 of 30 and held back 4. In the words-only arms
  both levels hold back many reactions (CONFLICT: low 17, high 14) and both act on 7 reactive reactions (low mostly
  CONFLICT, high OVERFUNCTION, PURSUE and UNDERFUNCTION), so the high level holds back the larger share in only 3
  seeds. About $5.14 of the cap is left, just under
  one round at r11's cost.
  2026-12-16 (owner): the cap for Stages 1 and 2 is raised to $70 (`cap_stage12_usd`). The bench's pre-round
  estimate for Sonnet is $9.67, so about two more rounds fit.
- [ ] T-343 ⟨now⟩ **Round r10 (revision 5, Ravi's card edited, Sonnet, 10 seeds): V3 and V5a pass; V4, V4w and V6
  do not.** A fit for V4 and V6 (the card was edited after r9). V3 8 of 10, V5a 9 of 10. V4 2 of 10, V4w 3 of 10, V6
  calm 3 of 10 with Ravi 86% one kind. Judge 95.2%, repeat κ 0.91, V10 pass, no failures. $5.19 ($39.70 of $50).
  Ravi now acts on some reactions at the low level in the gate arms (CONFLICT 2, DISTANCE 3, OVERFUNCTION 2 of 35
  acts) and on none at the high (OVERFUNCTION 1 of 31). But V4 reads shares, and at the high level he has no reactive
  impulse in 6 of 10 seeds, so those seeds have no share and cannot pass: the measure set in T-314 fails a seed in
  which the higher level shows no reactive impulse at all, the outcome the theory predicts. Changing it now would be
  a change after seeing the data. The worktree lost 502 tracked files to the macOS temp cleaner before the run; they
  were restored from git and the run started after.
  2026-12-16 (owner): V4 now passes a seed whose higher level has no reactive impulse when the lower level has one;
  a seed with none at the lower level still does not pass (`checks._v4_win`). Set before r11, after seeing r10, so
  r11's V4 and V4w are read as a fit.
- [x] T-340 ⟨now⟩ **V4w cannot pass as measured: the held-back field is always filled.** Checked 2026-12-11, no call.
  No counting bug: `checks.held_back` counts turns with a non-empty `held_back`, and the probe (Ravi) fills it on every
  turn at both levels, in every round since r1 on both models (r7: 30 of 30 low, 30 of 30 high). So V4w reads 3-3 in
  every seed and has never had room to pass. The coder's reading of the held-back lines does differ by level: low,
  CONFLICT 15, PURSUE 3, STAY-IN-CONTACT 7 (self-defence, money); high, STAY-IN-CONTACT 12, CONFLICT 6, PURSUE 4,
  TRIANGLE 2, DISTANCE 1 (wishes for time together). Counting reactive kinds only, low < high in 2 of 10 seeds, the
  wrong way for V4. That count was built after seeing r7, so it is a description, not a test. The measure mixes how
  much a person feels with how much they hold back. Options, the owner's: (1) a prompt revision so `held_back` is
  left empty unless a reaction was strong and kept in; (2) a new V4w measure fixed before the next round and read
  only on it, e.g. the share of reactive impulses held back; (3) drop V4w, since D3 chose the gate and V4 (T-314)
  is the check that decides it.
  Decided 2026-12-11, option 2: V4w now compares the share of the probe's coded reactive impulses (acted on
  plus held back) that were held back, smaller at the lower level in `most` seeds (`checks.v4w`). Set before
  r8 and read from r8 on; not computed on r1 to r7.
- [ ] T-366 ⟨now⟩ **Round r15 (revision 7, Haiku, r14's arms, 10 seeds): V4, V5a, the judge and V10 pass; V3, V4w and V6 do
  not.** 84 plays, 494 turns, one judge call failed (m7). $2.47 ($71.07 of $80). V3 5 of 10 by summed intensity (3 by count;
  gate 8): raising anxiety does not change what Haiku does. V4 8 of 10, V4w 5 of 10, V5a 10 of 10. V6 calm 1 of 10. Judge
  90.4%, repeat κ 0.86. So no model passes Stage 1: Sonnet fails V6 (5 of 10, r14), with V8 open. The owner decides whether
  Stage 2's four-week trial (about $2.24, Sonnet) runs before Stage 1 closes, and how V6 is met. Haiku needs no V1 sheet.
