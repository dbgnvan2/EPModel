# The language-model family arm: revision 7, level shown through the week's anxiety — draft

Dec 19, 2026 · **draft for the owner's review; nothing built, no live call**. Contract: `docs/virtual_family_spec.md`.
Tracker: T-348. The revision cap is seven (owner, 2026-12-19), so this is the last revision under the stop rule.

## 1. Why

Round r13 (T-347, Sonnet, 10 seeds) passed V4, V4w and V5a and failed V3 (5 of 10) and V6 calm (2 of 10). Stage 1
needs all of V1, V3, V4, V5a, V6, V8 and V10 on one model. Numbers below come from
`experiments/virtual_family/runs/bench/r1{1,2,3}-claude-sonnet-5-5/plays.json`, first coding, Marta as the probe.

## 2. What the records show

**V3 ties because the scene forces pursuit in both arms.** Marta's reactive acts toward Nadia, low against high
anxiety:

| Round | Low: all (PURSUE, CONFLICT) | High: all (PURSUE, CONFLICT) | Seeds high > low by count | Summed intensity, low / high | Seeds high > low by intensity |
|---|---|---|---|---|---|
| r11 | 30 (23, 3) | 51 (26, 17) | 8 | 18.4 / 32.3 | 9 |
| r12 | 31 (24, 7) | 43 (24, 13) | 7 | 19.4 / 27.8 | 7 |
| r13 | 38 (26, 7) | 47 (27, 17) | 5 | 22.6 / 29.6 | 9 |

A daughter two hours late at a quarter past one gets "where have you been" at any anxiety, so PURSUE is about 25 in
each arm. Anxiety shows in CONFLICT and in how hard each act is pressed. No r13 seed had fewer acts at high than at
low; five tied.

**The level rows now outweigh the week.** Revision 6's `feel.*` rows describe the person the same way every week.
Probe r6b (T-346) told Ravi the low level and he reacted in 20 of 20 replies at mid anxiety as at high; not told, 0
of 20 at mid. Marta is in the mid band (functional level 42), so both V3 arms read `feel.mid` ("it often shows in
your voice") whatever the week, and her low-anxiety acts rose from 30 and 31 to 38.

**The corpus puts level and anxiety together.** In a calm field, people at different basic levels can function much
alike; the differences show as anxiety rises (FE Ch. 9 ¶42 `[K]`, Kerr & Bowen). The theory reduces to two
variables, the person's level and the anxiety of the field, and lower levels are at higher risk when anxiety is
high (Kerr 1981, Gurman handbook, ¶363–366 `[K]`). When anxiety is low, people are less reactive and more thoughtful
(Kerr, *Chronic Anxiety and Defining a Self*, ¶87–91 `[K]`). A level row that does not depend on the week
contradicts this.

**V6.** At low anxiety in S3 Marta made CONFLICT in 5, 7 and 11 acts over r11 to r13, mostly one act at intensity
0.4 to 0.5 in answer to Ana's opening attack. Since revision 6 nearly every Marta line carries a manner such as
"fast, tight and very polite", which the coder reads. The rise from 7 to 11 is within round-to-round noise, so this
draft does not change manner; R7.1 is expected to act on V6 through Marta's low-anxiety brief.

## 3. Changes proposed

- **R7.1 Each `feel.*` row says how the week changes it** (`config/state_wording.md`; VF.11):
  - `feel.low`: "When someone is critical of you or upset with you, even in a settled week the feeling comes up
    quickly; when you are on edge it comes up fast and strong, hurt, anger or alarm, and is in your voice before you
    have chosen any words."
  - `feel.mid`: "When someone is critical of you or upset with you in a settled week, you feel it and can usually
    keep it out of your voice; when you are on edge it comes quickly and often shows."
  - `feel.high`: "When someone is critical of you or upset with you, you feel it, and even when you are on edge it
    comes up slowly enough that you can feel it without it taking over your voice."
  The anxiety row ("You feel fairly settled this week", "You are wound very tight this week") still says which week
  it is; the level row no longer decides it alone.
- **R7.2 `belief.high` drops "You can say it plainly and calmly"**, for the reason `belief.low` lost "You say it hard
  when you feel strongly" before r13: it tells the agent how to speak (VF.3).
- **R7.3 V3 is read by summed intensity** of the probe's reactive acts: a seed passes when the high-anxiety play's sum
  exceeds the low one's. The count stays in the report. This is a change of a gate after seeing data, so it is a fit;
  replayed from the records at no cost it gives r11 9, r12 7 and r13 9 of 10. Option: keep the count and rely on
  R7.1 alone.
- **R7.4 The probe gains the week** (VF.50): told the level only (the `none` control was run twice), anxiety low and
  high, level low, high and the person's own (Ravi, mid band): 6 conditions × 20 = 120 samples, about $1.60. It
  passes when (a) at high anxiety the low level's reactive share exceeds the high level's by `probe.min_gap`, as now,
  and (b) at the person's own level the high-anxiety share exceeds the low-anxiety share by `probe.min_gap`. It also
  reports whether the level gap is smaller at low anxiety than at high (the corpus direction), without a verdict.
- **R7.5 r14 drops B1's two `own` arms** (left unadopted at p 0.29, T-347), saving about $2.

## 4. Cost and the cap

Spent $61.24 of $70; $8.76 left. The probe (about $1.60) fits. The bench refuses a round whose estimate crosses the
cap: r14 without B1's arms is estimated at $9.67 (r12 and r13 cost 53% and 61% of their estimates, so about $5.10 to $5.90).
r14 therefore needs the cap raised, to $80 for one round with margin.

## 5. Questions for the owner

1. R7.1, `feel.*` tied to the week, as worded? Recommended.
2. R7.2, drop "plainly and calmly" from `belief.high`? Recommended.
3. R7.3, V3 read by summed intensity, labelled a fit? Recommended, with the count reported beside it.
4. R7.4, the probe as drafted, run before r14? Recommended.
5. R7.5, r14 without B1's arms? Recommended.
6. The cap to $80 for r14, after the probe passes? Recommended. Without it the bench can run the probe only.
