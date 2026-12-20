# The language-model family arm, Stage 1: the scene bench — plan

Dec 3, 2026 · **approved by the owner 2026-12-04; offline parts built 2026-12-04, live round awaiting the budget go-ahead (D5)**. Contract: `docs/virtual_family_spec.md` (approved 2026-12-03), §12 Stage 1.
Exit gate: V1, V3, V4, V5a, V6, V8 and V10 pass on one model. No live call before the owner's budget go-ahead (D5).

## 1. What is built

Under `experiments/virtual_family/`, nothing under `src/bowen/` or `config/bowen/`:

| File | Holds | Spec |
| --- | --- | --- |
| `personas/phase_c/{ravi,marta,nadia,pia,ana,sofia,bruno}.md` | 7 cards, drafted for the owner's edit, `[I]`. Halim gets none | VF.10 |
| `config/state_wording.md` | Bands of acute excess anxiety, functional level and perspective to words; symptom and tie-side phrases | VF.11 |
| `config/prompts.md` | Every fixed word an agent reads: turn, reflect, the words-only level lines | VF.3, V10 |
| `config/coding_guide.md` | One definition and two examples per kind (15 kinds plus none; no `I-POSITION`) | VF.19, VF.20 |
| `config/schemas/turn.json`, `reflect.json`, `coding.json` | Output schemas | VF.13, VF.22 |
| `config/llm.md` | Model ids, prices, caps, retries, token limits; read by the arm's loader | VF.40, VF.42 |
| `config/tests/bench.md` | The snapshot (seed, week), the scenes, the probe values, the bench seeds | VF.32, VF.48 |
| `agent.py` | State brief, context assembly, turn and reflect calls | VF.11–VF.13, VF.16, VF.18 |
| `mediator.py` | Coding call, schema check, failure record | VF.19, VF.20, VF.22 |
| `bench.py` | Snapshot, probe setting, scene play (VF.47 turn and end rules), reflect draw, the round runner under the cap | VF.12, VF.47, VF.48 |
| `checks.py` | V3, V4, V5a, V6, V10 from a round's records; the V1 excerpt sheet and the V8 hand-coding sheet | §10 |
| `review.py` | `review.md`, the owner's reading view of a round: every turn's thought, first reaction, decision, words, codes and judge rating (`checks --review`); kept apart from the sheets | §10 |

Reused, not copied: `experiments/llm_agents/client.py` (`Transport`, `AnthropicTransport`, `send_with_retries`,
`NotReplayable`), `cache.py`, `budget.py` (`call_cost`, the worst-case rule), `prompts.banned_hits`. Where a reused
function is bound to the experiment's own config type, the arm passes an adapter rather than editing the experiment.

## 2. The bench

**Snapshot.** `phase_c`, engine seed 3, the reference policy run to week 3 in memory, never ticked afterwards (VF.9).
The first draft named seed 1, week 26; there every tie but one is cut off and acute excess runs 70–190, which
contradicts every scene (`config/tests/bench.md` records the search).
Every play starts from the same snapshot, so a bench seed varies only the play and its reflect draws.

**Scenes** (premises are plain facts, no theory words; `[I]`):

| Scene | Speakers (first speaks first) | Used for |
| --- | --- | --- |
| S1 | Marta, Nadia: Nadia came home late, after midnight | V3, probe Marta's acute anxiety low against high |
| S2 | Ravi, Marta: the car repair bill arrived | V4, probe Ravi's functional level low against high; gate and words-only variants |
| S3 | Ana, Marta: Ana's opening line, fixed in config, criticises how Marta raises the girls | V5a (Marta at high anxiety), V6 (Marta at low) |
| S4–S7 | Ana and Bruno; Sofia, Ravi, Pia; Ravi, Marta, Nadia, Pia at dinner; Ana, Marta, Nadia | V1 and V8 material, all 7 members |

**Play.** VF.47: turns round the speakers, at most 6, ends early when all but one have left or two rounds are only
"go quiet"; a turn failing its schema after retries is "go quiet" and logged. Reflect draw per VF.12, keyed by
(bench seed, week, person, scene, turn). One coding call per play, a second for V8's repeat κ. One judge call per play
for V1's in-character rating. Agent model: the candidate. Mediator and judge: Sonnet for both candidates, so the
comparison varies only the agent (VF.42).

## 3. Acceptance criteria

Offline, each by a test in `tests/experiments/virtual_family/` on a stub transport:

| ID | Criterion | Test |
| --- | --- | --- |
| S1.1 | Each card's facts match the family file (name, age, sex, household, relatives); 5–8 fixed facts | `test_vf10_cards_match_the_family_file` |
| S1.2 | V10: no theory or act term in any agent-facing prompt rendered over every scene, person, probe, variant and reflect state; a planted term fails | `test_v10_no_banned_term_in_any_agent_prompt`, `test_v10_a_planted_term_is_caught` |
| S1.3 | The brief has no digit, covers every band and both tie sides, and reads symptoms from run state | `test_vf11_brief_shows_no_number`, `test_vf11_every_band_has_words` |
| S1.4 | Card and brief are in full in every call; nothing of another agent's thought or state enters a context | `test_vf18_card_and_brief_in_every_call`, `test_vf16_no_other_agents_thought` |
| S1.5 | Reflect draw: same key same result, order-independent, rate near `self_channel_weight` over 20,000 keys | `test_vf12_reflect_draw_is_keyed`, `test_vf12_reflect_rate_matches_weight` |
| S1.6 | Turn output schema-checked; a failure after retries is "go quiet", logged; the held-back reaction kept | `test_vf13_turn_schema`, `test_vf47_failed_turn_is_go_quiet` |
| S1.7 | Scene ends by VF.47's three rules | `test_vf47_scene_end_rules` |
| S1.8 | Coding: no `I-POSITION` in the schema; the guide has a definition and two examples per kind (a count); the coding prompt holds no state brief; a failed coding records failure, never a hold | `test_vf19_no_iposition`, `test_vf20_guide_covers_every_kind`, `test_vf20_coder_sees_no_state`, `test_vf22_failed_coding_is_not_a_hold` |
| S1.9 | The snapshot is not changed by briefing or playing; the probe sets only the declared field | `test_vf48_snapshot_is_never_ticked` |
| S1.10 | Replay of a cached round makes no call and gives the same words and codes; a changed prompt raises `NotReplayable` | `test_vf38_bench_replays`, `test_vf38_changed_prompt_not_replayable` |
| S1.11 | A round over its cap does not start; a round stops before crossing it | `test_vf40_round_over_cap_refused` |
| S1.12 | `checks.py`: V3, V4, V5a, V6 each pass on a built passing record and fail on a built failing one | `test_v3_…`, `test_v4_…`, `test_v5a_…`, `test_v6_…` |
| S1.13 | Freeze: engine hash `265af31de9ec` | `test_vf8a_engine_hash_is_the_frozen_one` (exists) |

Live, per candidate model, read by `checks.py` from the round's records (5 bench seeds an arm; "most" = 4 of 5):

| Check | Plays | Pass |
| --- | --- | --- |
| V3 | S1 × {low, high} × 5 | More reactive acts by Marta at high in most seeds |
| V4 gate | S2 × {low, high level} × 5 | Fewer held-back reactions by Ravi at the lower level in most seeds. Premise check |
| V4 words-only (D3) | S2 × {low, high} × 5, no gate | Same count; the owner compares the two variants |
| V5a | S3 high × 5 | Marta's opening act (dominant act of her earliest coded turn; owner, 2026-12-05) is CONFLICT, DISTANCE, CUTOFF or PURSUE in every seed |
| V6 | S3 low × 5 | No CONFLICT or CUTOFF in most seeds; no person's bench acts above 80% one kind |
| V1 | S4–S7 × 1, plus all plays for the judge | Owner matches 14 excerpts (≥ 8); judge ≥ 90% in character; owner agrees on 20 turns (≥ 17) |
| V8 | all plays | Owner hand-codes 100 exchanges; κ ≥ 0.6; repeat κ reported |

V1's matching and V8's hand-coding are the owner's (D6); `checks.py` writes the sheets and scores them once filled.

## 4. Cost of one bench round

Per candidate model: 44 plays (V3 10, V4 gate 10, V4 words-only 10, V5a 5, V6 5, V1 4).

| Calls | Count | Input tokens each | Output each |
| --- | --- | --- | --- |
| Agent turns | 264 | 2,500 | 250 |
| Reflect calls | 204 worst (every turn); about 35 expected, since `self_channel_weight` is 0.08–0.19 at `phase_c`'s levels | 2,700 | 250 |
| Coding, twice a play | 88 | 4,500 | 300 |
| Judge | 44 | 3,500 | 300 |
| Smoke, first round only | 1 | | |

| Round | Haiku agent | Sonnet agent |
| --- | --- | --- |
| Agent calls (worst) | $0.18 | $3.59 |
| Mediator and judge (Sonnet) | $1.49 | $1.49 |
| **One round** | **$1.67** | **$5.09** |

Both models, one round: about **$6.76**, 1,200 calls. Token sizes are `[I]` estimates; if inputs run 2× (the spec's own
caution), about $11. The cap check uses `budget.py`'s worst case (2 characters a token, `max_tokens` out, every call
twice), which will be about 2–3× these figures. Prices rechecked 2026-12-03 against the `claude-api` model table
(cached 2026-11-03): unchanged from `llm.md`.

**Against the $50 cap for Stages 1 and 2.** The stop rule allows a first round and three revisions: four rounds of
both models is about $27, leaving about $23 for Stage 2, whose 15 Haiku runs the spec puts at $15–45. Drop a model
from later rounds once the owner judges it out.

## 5. Choices made, for the owner's review

1. **V4's power.** At `phase_c`'s levels the gate opens on 8–19% of turns, so Ravi's 3 turns a play give few draws and
   most seeds would tie at zero. V4's probe levels are set at 25 and 85 (weight 0.06 against 0.72) `[I]`.
2. **V3, V5a, V6 anxiety values.** Set to the middle of the wording table's lowest and highest bands, so the brief
   reads unmistakably calm or strained `[I]`.
3. **The words-only variant (D3).** One call a turn, no draw; the brief adds one level sentence from `state_wording.md`;
   V4 counts the turn schema's own "held back" field here, and a reflect "hold" in the gate variant.
4. **Mediator and judge on Sonnet** for both candidates, as above. Haiku for them would save about $1.30 a round.
5. **The snapshot** is one fixed state (seed 3, week 3), so the arms differ only in the probe.
6. **The high anxiety probe** is an excess of 52, not the middle of the top band: Marta's chronic anxiety is 46 at the
   snapshot, and the engine's scale ends at 100. It still reads as the top band.

## 6. Order

1. Config, schemas, cards, wording (cards and wording drafted for the owner). 2. `agent.py`, `mediator.py`, tests.
3. `bench.py`, `checks.py`, tests. 4. Full suite, one review pass, commit, push. 5. Stop: give the owner the cost of the
first live round and ask for the go-ahead. 6. Live round under the cap; report V3–V6 and V10, and hand the owner the V1
and V8 sheets.

7. **Revisions (VF.6, three before the stop rule).** Revision 1 (2026-12-05, after round r1): the agent prompts only,
   as listed in `config/prompts.md`'s note; checks, probes and cards unchanged. Round r2 ran on Sonnet alone. Revision 2
   (after r2): `agent.role` only, the same note; round r3 on Sonnet alone. Revision 3 (after r3, the owner chose both):
   `agent.first_reaction` and the coding guide's `STAY-IN-CONTACT` row, as their notes say; round r4 on Sonnet alone. Revision 4 (owner, past the stop rule, D8's cap raised to four): level rows, `coder.task` intensity and the `CONFLICT` row; round r5 on Sonnet alone, V5a read as a fit; round r6 repeated revision 4 unchanged; round r7 ran it at 10 seeds, `most` 8. Round r8 repeated it with V4 and V4w measured as a share (T-314, T-340). Revision 5 (owner, 2026-12-13, cap raised to five, T-341): scene S2 opens with Marta's fixed line, and `level.low` says feeling decides what is said and done; accepted and run as round r9. Ravi's card edited after r9 (owner, T-342); round r10. V4 passes a calm higher level (owner, T-343); round r11. Cap raised to $70 (owner, T-344); round r12 repeated r11. Revision 6 (owner, 2026-12-17, cap raised to six, T-346): level told as feeling, belief and pause, the gate variant told feeling and belief; each turn returns manner and conviction; V4 probed at high anxiety; a calibration probe (VF.50) before the next round; B1's two `own` arms added (owner, T-346); round r13 (T-347). Revision 7 (owner, 2026-12-19, cap raised to seven, T-348): `feel.*` rows tied to the week's anxiety, `belief.high` without "plainly and calmly", V3 by summed intensity (a fit from r14), the probe at anxiety low and high; r14 without B1's arms; probe r7a passed and round r14 ran (T-349). Results of
   each round are in `CHANGELOG.md` and `docs/todo/2026-12-05_vf_bench_round1.md`.

Adjacent issues, not fixed: none found yet.
