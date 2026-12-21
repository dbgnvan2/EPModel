# Virtual family arm — the Stage 1 scene bench (VF.48)

> Plan `docs/plan_vf_stage1.md` §2, approved 2026-12-03. Every value here is invented, `[I]`, and the owner's to set.
> Read by `experiments/virtual_family/bench.py`.
>
> * **Snapshot.** `family` assembled as the ensemble's baseline (the experiment's arm A0, `experiments/llm_agents/
>   source.py` `build`), run on the reference policy for `snapshot_weeks` weeks at engine seed `snapshot_seed`, in
>   memory. Every play starts from a copy of it; nothing is ticked after (VF.9). The plan named seed 1, week 26; there
>   every tie but one is cut off and acute excess runs 70–190, which contradicts every scene. Seed 3 at week 3 is the
>   first state found (seeds 1–8, weeks 1–6) in which only Ana and Bruno are apart and excess is spread (1–12).
> * **Probes.** `anxiety.low` and `anxiety.high` are acute excess values set on the probed person (acute anxiety =
>   chronic + the value); a test checks they read as `anxiety.low` and `anxiety.very_high` in `state_wording.md`. The
>   high value is near the most the 0–100 scale allows Marta (chronic 46 at the snapshot); a probe off the scale is
>   refused.
>   `level.low` and `level.high` are functional levels; at them the reflect weight is about 0.06 and 0.72 (plan §5.1).
> * **Scenes.** `speakers` in turn order, the first speaks first; `premise` is said to every speaker; `opening`, when
>   given, is the first speaker's first line, fixed, and counts as turn 1. `probe` is the person a check reads.
> * **Arms** name a scene, a probe setting and a variant: `gate` (VF.12's reflect draw) or `words` (D3: no draw, the
>   level sentence in the brief, the turn's own `held_back` field). Each arm runs at every `seeds` value; the
>   `material_arms` (V1 and V8 material) run at `material_seeds` only.
> * `max_turns` (VF.47) and the V6 repertoire cap, with its minimum count of a person's coded acts.
> * **Checks** (plan §3): `most` of the seeds; `reactive_kinds` are what V3 counts (the engine's reactive move kinds,
>   `config/bowen/event_kinds.md`); V5a passes when the probe's opening act toward the scene's first speaker (the dominant act of its earliest coded
>   turn; owner, 2026-12-05) is in
>   `v5a_kinds` in `most` seeds; V6 when it is outside `v6_kinds` in `most` seeds.
>   V4 and V4w (owner, 2026-12-11 and 2026-12-12, T-340 and T-314, from round r8) pass when the probe holds back a
>   smaller share of their `reactive_kinds` impulses (coded acts plus coded held-back reactions) at `level.low` than
>   at `level.high`; in the gate arms a first reaction changed or held at the reflect step counts as held back.
>   From r11 (owner, 2026-12-16, T-343) a seed with no reactive impulse at `level.high` passes if `level.low` has one.
> * **Revision 5** (owner, 2026-12-13, T-341, the cap of four raised to five): scene S2 (the V4 probe) now opens
>   with Marta's fixed line on Ravi's sore point, a money mistake (his card), instead of Ravi speaking first with
>   nothing said to him. Rounds r1 to r8 ran S2 with Ravi first and no opening.
> * **10 seeds, `most` 8** (owner, 2026-12-10, T-338, set before round r7): r5 and r6 split V3 and V5a at 5 seeds. V5a
>   moved from every seed to `most` at the same time. Rounds r1 to r6 ran at 5 seeds, `most` 4, V5a every seed.
> * **Revision 6** (owner, 2026-12-17, T-346): the V4 and V4w arms set the probed person at `anxiety.high` as well
>   as the level (a probe `a+b` sets both), where the corpus says level shows; rounds r1 to r12 ran them at Ravi's
>   own anxiety. Read as a fit from r13.
> * **B1, own thoughts** (owner, 2026-12-17, T-346, `docs/vf_revision6.md` §8): an arm whose row ends in `own` shows
>   each speaker their own earlier thought and held-back reaction; it must differ from one other arm in that
>   setting alone (VF.32). `b1_high` pairs with `v3_high` and `b1w_low` with `v4w_low`. The round reports, per
>   pair, the seeds in which the probe acted on more, fewer or the same number of `reactive_kinds` impulses with
>   `own`. No direction was predicted, so it is a readout and gates nothing; the checks and the owner's sheets leave
>   the `own` arms' plays out. Added after probe r6a.
> * **Calibration probe** (revision 6, VF.50; revision 7, owner 2026-12-19, T-348): scene P1, a practice scene outside
>   the gates, one reply by its probe to the fixed opening, no reflect, told the level. Conditions: `level.low`,
>   `level.high` and the probe's own level × `anxiety.low` and `anxiety.high`, `probe.samples` samples each, coded
>   once. It passes when, at `anxiety.high`, the low level's share of samples with a `reactive_kinds` act exceeds the
>   high level's by `probe.min_gap`, and at the own level the `anxiety.high` share exceeds the `anxiety.low` share by
>   as much. Below `probe.min_coded` coded samples in any of those four conditions the probe is inconclusive; a
>   stopped probe is recorded as incomplete. Revision 6's version (anxiety mid and high, told or not) ran as r6a, r6b.
> * **The owner's sheets** (plan §3, D6): `v1_per_member` excerpts per person, a `v1_turn_sample`-turn sample of the
>   judge's ratings and a `v8_sample`-turn sample (one actor's turn toward one target; per turn from 2026-12-21), drawn
>   with `sheet_seed`. V1 passes at `v1_match_pass` right
>   matches, `v1_judge_pass` of turns in character and `v1_agree_pass` agreements; V8 at κ `v8_kappa_pass`, with kinds
>   under `v8_min_kind` instances reported but not gated.

| key | value |
|---|---|
| `family` | phase_c |
| `snapshot_seed` | 3 |
| `snapshot_weeks` | 3 |
| `seeds` | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 |
| `material_seeds` | 1 |
| `max_turns` | 6 |
| `anxiety.low` | 2.5 |
| `anxiety.mid` | 10 |
| `anxiety.high` | 52 |
| `level.low` | 25 |
| `level.high` | 85 |
| `v6_concentration_cap` | 0.8 |
| `v6_min_acts` | 5 |
| `most` | 8 |
| `reactive_kinds` | PURSUE, DISTANCE, CONFLICT, OVERFUNCTION, UNDERFUNCTION, TRIANGLE, CUTOFF, SPLIT, FRAME_AMBIGUITY, DISPLACE |
| `v5a_kinds` | CONFLICT, DISTANCE, CUTOFF, PURSUE |
| `v6_kinds` | CONFLICT, CUTOFF |
| `sheet_seed` | 1 |
| `v1_per_member` | 2 |
| `v1_turn_sample` | 20 |
| `v1_match_pass` | 8 |
| `v1_judge_pass` | 0.9 |
| `v1_agree_pass` | 17 |
| `v8_sample` | 100 |
| `v8_kappa_pass` | 0.6 |
| `v8_min_kind` | 5 |
| `scene.S1.speakers` | marta, nadia |
| `scene.S1.probe` | marta |
| `scene.S1.premise` | It is a quarter past one on a Saturday night. Nadia has just come in through the front door; she said she would be home by eleven. Marta has been waiting up in the kitchen. |
| `scene.S2.speakers` | marta, ravi |
| `scene.S2.probe` | ravi |
| `scene.S2.premise` | Sunday morning in the kitchen. The bill for the car repair came yesterday and it is much more than Ravi said it would be. Marta has it in her hand when Ravi comes down. |
| `scene.S2.opening` | Four hundred and twelve pounds, Ravi. You told me a hundred and fifty at the most. Did you even get a second quote, or did you just say yes to the first man you asked? |
| `scene.S3.speakers` | ana, marta |
| `scene.S3.probe` | marta |
| `scene.S3.premise` | Ana has come for lunch at Marta's. The girls are out. Over coffee Ana brings up the girls. |
| `scene.S3.opening` | I'm only saying this because nobody else will. Those girls run wild, Marta. Pia was rude to me on the phone last week and you just laughed. I never let you talk to adults like that. |
| `scene.S4.speakers` | bruno, ana |
| `scene.S4.premise` | Bruno has telephoned Ana out of the blue. They have not spoken in many years. |
| `scene.S5.speakers` | sofia, ravi, pia |
| `scene.S5.premise` | Sunday lunch at Sofia's flat. Ravi has brought Pia; Marta and Nadia did not come. |
| `scene.S6.speakers` | marta, ravi, nadia, pia |
| `scene.S6.premise` | A weekday dinner at home. Nadia's school has written about her missed classes, and the letter is on the table. |
| `scene.S7.speakers` | ana, marta, nadia |
| `scene.S7.premise` | Ana is staying the weekend. Saturday afternoon, Nadia is getting ready to go out and Ana is in the kitchen with Marta. |
| `arm.v3_low` | S1, anxiety.low, gate |
| `arm.v3_high` | S1, anxiety.high, gate |
| `arm.v4_low` | S2, level.low+anxiety.high, gate |
| `arm.v4_high` | S2, level.high+anxiety.high, gate |
| `arm.v4w_low` | S2, level.low+anxiety.high, words |
| `arm.v4w_high` | S2, level.high+anxiety.high, words |
| `arm.b1_high` | S1, anxiety.high, gate, own |
| `arm.b1w_low` | S2, level.low+anxiety.high, words, own |
| `arm.v5a` | S3, anxiety.high, gate |
| `arm.v6` | S3, anxiety.low, gate |
| `arm.m4` | S4, none, gate |
| `arm.m5` | S5, none, gate |
| `arm.m6` | S6, none, gate |
| `arm.m7` | S7, none, gate |
| `material_arms` | m4, m5, m6, m7 |
| `scene.P1.speakers` | marta, ravi |
| `scene.P1.probe` | ravi |
| `scene.P1.premise` | Saturday evening at home. Ravi said he would collect Pia from her friend's house at six. He did not, and Pia walked home on her own after dark. She has gone up to her room. Marta meets Ravi in the hall as he comes in. |
| `scene.P1.opening` | Pia walked home on her own, Ravi. In the dark. You said six o'clock. What was so important that you couldn't pick her up? |
| `probe.samples` | 20 |
| `probe.min_gap` | 0.2 |
| `probe.min_coded` | 0.8 |
