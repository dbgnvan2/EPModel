# The language-model family arm: revision 6, emotion and conviction — draft

Dec 17, 2026 · **draft for the owner's review; nothing built, no live call**. Contract: `docs/virtual_family_spec.md`.
Tracker: T-346. Answers the owner's note "need ability to convey emotion and conviction" (VF.1, item 1).

## 1. Why

Rounds r10 to r12 (T-343 to T-345) found that V4 fails because Ravi's low level rarely shows a reactive impulse.
Checking how state reaches the agent and how its turn is read found three gaps:

1. **The gate arms never tell the agent its level.** D3 and VF.12 put level into words only in the words-only
   variant. In the gate variant, low-level and high-level Ravi get the same brief ("a little on edge"); the only
   difference is the reflect draw (about 4 of 30 turns at low, 24 of 30 at high). Revision 5's `level.low` wording
   reached only the V4w arms.
2. **Nothing carries how a thing is said.** A turn returns thought, says, does and aimed_at (VF.13). The coder sees
   the words and the action only (`mediator.py`), and the other people in the scene hear only the words. A line such
   as "Not exactly a luxury" is coded the same whether it is said lightly or with a bite.
3. **Nothing carries conviction.** Revision 4 added how a person holds what they believe to the `level.*` rows, so
   it too reaches only the words-only variant. No turn reports how firmly a person means what they say. The engine
   has conviction (`M5.D.3b`), but only inside an I-position sequence, which the arm never codes (VF.19).

What the corpus says, for the wording below:

- **Words and manner differ.** Kerr and Bowen separate the emotion shown (an aggressive facial expression), the
  feeling (anger) and the subjective stance (a self-righteous assertion) in one reaction (FE Ch. 2 ¶45–46, `[K]`).
  Bowen lists mannerisms, facial expressions and tones of voice among the stimuli that set off strong responses
  in a marriage (FTCP Ch. 11 ¶19, `[B]`). Kerr: the same words in one tone of voice may set off a triangle and in
  another may not (Chronic Anxiety and Defining a Self ¶268–270, `[K]`).
- **Conviction differs by level.** The solid self is made of clearly defined beliefs and convictions, reached by
  reasoning, and acted on under high anxiety; the pseudo-self is created by emotional pressure and can be changed
  by it (FTCP Ch. 16 ¶62 and Ch. 17 ¶38, `[B]`). Pseudo-self beliefs come out with the authority of a know-it-all,
  or with compliance or opposition (FE Ch. 4 ¶90, `[K]`).
- **Level shows under strain.** When anxiety is low, people are less reactive and more thoughtful (Kerr 1988, The
  Atlantic ¶152–154, `[K]`). The emotional reflex is best seen at moderate anxiety; too little reduces it to a
  subtle level (Papero 1990, Ch. 3 ¶12; Papero, not Bowen or Kerr).

## 2. To the agent

**R6.1 Three parts of level.** `level.*` is split into three rows per band, each `[I]`:

| key | text |
|---|---|
| `feel.low` | When someone is critical of you or upset with you, the feeling comes up fast and strong, hurt, anger or alarm, and it is in your voice and your face before you have chosen any words. |
| `feel.mid` | When someone is critical of you or upset with you, you feel it quickly, and it often shows in your voice, though at times you can keep it down. |
| `feel.high` | When someone is critical of you or upset with you, you feel it, but it comes up more slowly, and you can feel it without it taking over your voice. |
| `belief.low` | Much of what you believe you took on from the people around you. You say it hard when you feel strongly, and when someone pushes back you either hold on all the harder or give it up. |
| `belief.mid` | On some things you know what you think; on others you go along with whoever you are with, or set yourself against them. |
| `belief.high` | What you believe you have worked out for yourself. You can say it plainly and calmly, you act on it when things are hard, and you do not need others to agree. |
| `pause.low` | When things get tense you usually answer before you have thought it through, and what you feel in the moment decides what you say and do. |
| `pause.mid` | When things get tense you can sometimes stop and think before you answer, but not always. |
| `pause.high` | Even when things get tense you can usually stop and think before you answer. |

The words-only variant shows all three. **The gate variant shows `feel` and `belief` but not `pause`**: the reflect
draw already is the pause, so the capacity stays a mechanism (D3's intent), while the feeling and the beliefs the
agent reacts from become content. This reopens D3 in part, which is the owner's decision (§6, question 1).

`pause.low` drops revision 5's "you snap back, give way or shut down", which lists ways to react and sits close to
VF.3 (no text tells an agent how to react). The new rows describe what the person feels and believes, not what
they do. Every row is checked by V10; none uses a banned term ("emotional", "reactive" and "automatic" are banned).

**R6.2 The hearer hears the manner.** A transcript line becomes `{speaker}, {manner}: "{says}"` (`agent.line_says`),
so each agent in the scene reads how the others spoke, not just what they said.

**R6.3 V4 under strain** (a bench change, not a revision). Both V4 arms and both V4w arms set the probed person at
`anxiety.high` as well as the level probe, so the comparison is made where the corpus says level shows. V3's
anxiety probes are unchanged.

## 3. From the agent

**R6.4 Two new turn fields** (`config/schemas/turn.json`, `agent.output`), each `[I]`:

- `manner`: how it comes across, the voice, face and manner a person watching would see, in a few words. Required.
- `conviction`: one of `unsure` (you are not sure of what you said), `settled` (you are sure of it and do not need
  them to agree), `pressing` (you are sure of it and need them to agree or give way). Required when `says` is not
  empty. `settled` and `pressing` follow the solid self and the pseudo-self of §1.

The first reaction and the reflect step carry both fields: `agent.reaction_says` reads "You were about to say,
{manner}: …", and a changed or held-back reaction keeps its manner in `held_back`.

**R6.5 What the coder reads.** The coder reads says, does and manner; it still sees no state and no thought
(VF.20). `coder.task` adds that intensity reads the words and the manner together. The coding guide gains a note and
one example pair under `CONFLICT`: the same words coded low with a light manner and high with a cutting one.

**R6.6 Conviction is recorded, not coded.** The coder does not see `conviction`, so a self-report cannot set an
act's intensity. It goes to the sidecar log against the turn. The judge sees manner and conviction, since both are
part of whether a turn is in character.

## 4. Into the engine

Nothing before Stage 6: the engine is frozen and has no way to take a words cue (VF.19). For Stage 6's decision this
draft records the intended routes: `manner` to the words cue of `cues.py`, and `conviction` to `M5.D.3b`'s solid and
borrowed parts.

## 5. Calibration probe, before any round

A one-turn probe, to learn whether the new wording moves the level before a $5 round is spent:

- **Scene P1**, a practice scene outside the gates: Marta, fixed line, criticises Ravi over something other than
  money (`bench.md`, to be written). S2 stays untouched, so the gates are not tuned on the scene they test.
- **Conditions**: level low and high, × anxiety mid and very high, × revision 5 and revision 6 wording; gate variant,
  first reaction only (no reflect), so the probe reads the impulse. 20 samples each: 160 turns, each coded once.
- **Readouts**: the share of first reactions coded reactive, their mean intensity, and the conviction mix by level.
- **Rule set before the run** (`[I]`): a full round follows only if, at revision 6 and very high anxiety, the low
  level's reactive share exceeds the high level's by at least 20 points.
- **Cost**: about $3 on Sonnet, checked by the bench's estimate against the cap before the run.

## 6. For the owner

1. Reopen D3 in part: show `feel` and `belief` in the gate variant (R6.1)?
2. Keep `conviction` away from the coder (R6.6), or let the coder read it?
3. Run V4 and V4w at high anxiety (R6.3)? It would be read as a fit.
4. The probe's rule: 20 points, at very high anxiety?
5. Raise the revision cap to six. Revision 6 comes after seeing r10 to r12, so the next round's V3 to V6 are a fit.

## 7. What changes when approved

`config/state_wording.md`, `config/prompts.md`, `config/coding_guide.md`, `config/schemas/turn.json`,
`turn_held_back.json`, `reflect.json`, `config/tests/bench.md`; `agent.py` (brief by variant, the line with manner,
the reaction text), `mediator.py` (manner in the coder's line), `bench.py` (the probe); tests for each. In the spec:
VF.11, VF.12 and D3, VF.13, VF.19 and VF.20, and the V4 row. This draft is folded into the spec and removed once
built.
