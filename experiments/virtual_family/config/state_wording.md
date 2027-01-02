# Virtual family arm — engine state to plain words (VF.11)

> Drafted 2026-12-04 for the owner's edit; every phrase and threshold here is invented, `[I]`, and under test (V3).
> Revision 4 (VF.6), 2026-12-09 (T-335): each `level.*` row adds how the person holds what
> they believe, from FE Ch. 4 and FTCP Ch. 9, 16 (own and kept under pressure, or taken from others and held hard or
> dropped). Reaches agents in the words-only variant only, and the bench's level probes.
> Revision 5 (owner, 2026-12-13, T-341): `level.low` says that what the person feels decides what they say and do
> (Kerr 1988, The Atlantic ¶147–148: the less differentiated, the more a life is governed by feelings; FE Ch. 5 ¶165:
> the capacity not to act automatically on one's feelings). In r8 the words-only low-level agent wrote every reactive
> impulse into `held_back` and acted calmly.
> Revision 6 (owner, 2026-12-17, T-346; VF.11): each `level.*` row is split into
> `feel.*` (how fast and strongly feeling rises and shows: FE Ch. 2 ¶45–46), `belief.*` (how what one believes is
> held: the solid self and the pseudo-self, FTCP Ch. 16 ¶62, FE Ch. 4 ¶90) and `pause.*` (whether one can stop and
> think). The gate variant shows `feel` and `belief`, the words-only variant all three; `pause.low` drops revision
> 5's list of reactions (VF.3).
> After probe r6a (owner, 2026-12-17): `belief.low` drops "You say it hard when you feel strongly", which told
> the agent how to speak (VF.3); the low level was 20 of 20 `pressing`.
> Revision 7 (owner, 2026-12-19, T-348): each `feel.*` row says how the week's anxiety changes it, since levels
> differ little in a calm field and more as anxiety rises (FE Ch. 9 ¶42); `belief.high` drops "You can say it plainly
> and calmly" (VF.3).
> Read by `experiments/virtual_family/agent.py`. No number reaches an agent: the brief is built only from these
> phrases, the person's own name and the names of the people they deal with.
>
> * **Anxiety.** The person's acute excess (`observe().acute_excess`) is banded by the engine's own `band_of`
>   (`anxiety_band_low` 5, `anxiety_band_high` 15, `config/bowen/constants.md`); the high band is split once more at
>   `anxiety.very_high_from` so the snapshot's very strained people read differently from the mildly strained.
> * **Level** is shown as `feel` and `belief` in both variants and as `pause` in the words-only variant only; in the
>   gate variant the pause is the reflect draw (VF.12, revision 6). Bands at `level.mid_from` and `level.high_from` on the 0–100 functional level.
> * **Perspective** is shown when `systems_perspective` is at least `perspective.from`.
> * **Symptoms**: one line per active channel (`symptom_active`, run state; `Observation` has none).
> * **Ties**: one line per tie to a person with a card. A cut-off tie reads `tie.apart`; otherwise the larger of
>   `contact.too_little` and `contact.too_much`, if at least `tie.from`, picks `tie.too_little` or `tie.too_much`.
> * **More of the person's own state** (VF.11, B2 of `docs/vf_revision6.md`; 2027-01-01; Stage 2 only, `brief(own=True)`): `blame.other` names
>   the person, other than oneself, with the largest `attribution`, from `blame.from`; `urge.critical` is shown from
>   `urge.from` of the `critical_urge` detector; `mind.other` names whoever takes the largest share of this person's
>   attention times that person's own excess, when `inside_other_problem` is at least `mind.from`; `tie.shut_out`
>   replaces `tie.apart` on the side that holds `rejection`; `tie.dread` is added from `dread.from` of `felt_danger`.
> * **This week**: one line per event delivered to the person this week, `got.<KIND>` when they were a target and
>   `saw.<KIND>` when a witness. `{sender}` and `{target}` are names; an event with no sender (a life event) reads `name.someone` for it; a repeated line is said once with `again.twice`
>   or `again.more`. Every kind in `config/bowen/event_kinds.md` has both rows (a test checks).
> * **Felt change** (VF.14, VF.15; Stage 2, 2027-01-01): the person's acute anxiety at one week's choices against the
>   week before, from the engine. A change of at least `felt.from` points reads `felt.calmer` or `felt.tenser`, else
>   `felt.same`. It is said once for each remembered week and never reaches the state-blind arm (VF.37).

| key | value |
|---|---|
| `anxiety.very_high_from` | 50 |
| `level.mid_from` | 35 |
| `level.high_from` | 55 |
| `perspective.from` | 0.15 |
| `tie.from` | 0.1 |
| `anxiety.low` | You feel fairly settled this week. |
| `anxiety.mid` | Something has been nagging at you this week, and you are a little on edge. |
| `anxiety.high` | You are on edge this week: small things get to you and it is hard to let them go. |
| `anxiety.very_high` | You are wound very tight this week. It is hard to think straight, and almost anything could set you off. |
| `feel.low` | When someone is critical of you or upset with you, even in a settled week the feeling comes up quickly; when you are on edge it comes up fast and strong, hurt, anger or alarm, and is in your voice before you have chosen any words. |
| `feel.mid` | When someone is critical of you or upset with you in a settled week, you feel it and can usually keep it out of your voice; when you are on edge it comes quickly and often shows. |
| `feel.high` | When someone is critical of you or upset with you, you feel it, and even when you are on edge it comes up slowly enough that you can feel it without it taking over your voice. |
| `belief.low` | Much of what you believe you took on from the people around you. When someone pushes back you either hold on all the harder or give it up. |
| `belief.mid` | On some things you know what you think; on others you go along with whoever you are with, or set yourself against them. |
| `belief.high` | What you believe you have worked out for yourself. You act on it when things are hard, and you do not need others to agree. |
| `pause.low` | When things get tense you usually answer before you have thought it through, and what you feel in the moment decides what you say and do. |
| `pause.mid` | When things get tense you can sometimes stop and think before you answer, but not always. |
| `pause.high` | Even when things get tense you can usually stop and think before you answer. |
| `perspective.some` | Lately you notice more often how what one person does sets off the next. |
| `symptom.physical` | Your body has been playing up: headaches, a sore back, poor sleep. |
| `symptom.mental` | Your mind has been heavy: you feel low and cannot concentrate. |
| `symptom.social` | Things are slipping with school, work or friends, and you have been letting people down. |
| `tie.too_little` | You miss {other}; you would like more time with {other} than you are getting. |
| `tie.too_much` | {other} has been too much for you lately; you want some room. |
| `tie.apart` | You and {other} are not in touch at the moment. |
| `tie.shut_out` | You have shut {other} out and do not want to hear from them. |
| `tie.dread` | You have come to dread dealing with {other}. |
| `blame.from` | 0.5 |
| `urge.from` | 1 |
| `mind.from` | 0.3 |
| `dread.from` | 0.5 |
| `blame.other` | Lately it seems to you that most of the trouble in the family comes from {other}. |
| `urge.critical` | You keep noticing what the people around you are doing wrong. |
| `mind.other` | {other}'s troubles are on your mind much of the time. |
| `felt.from` | 2 |
| `felt.calmer` | By the week after, you felt calmer than you had. |
| `felt.same` | By the week after, you felt much as you had. |
| `felt.tenser` | By the week after, you felt more on edge than you had. |
| `heading.state` | How you are this week |
| `heading.people` | The people in your life, as you feel about them now |
| `heading.week` | What happened to you this week |
| `name.someone` | Someone |
| `heading.nothing` | Nothing out of the ordinary reached you this week. |
| `again.twice` | This happened twice. |
| `again.more` | This happened several times. |
| `got.PURSUE` | {sender} kept after you, wanting more of you. |
| `saw.PURSUE` | You saw {sender} keep after {target}, wanting more. |
| `got.DISTANCE` | {sender} kept away from you. |
| `saw.DISTANCE` | You saw {sender} keep away from {target}. |
| `got.CONFLICT` | {sender} had a go at you. |
| `saw.CONFLICT` | You saw {sender} have a go at {target}. |
| `got.OVERFUNCTION` | {sender} took over something that was yours to do. |
| `saw.OVERFUNCTION` | You saw {sender} take over for {target}. |
| `got.UNDERFUNCTION` | {sender} left things to you that they would usually do. |
| `saw.UNDERFUNCTION` | You saw {sender} leave things to {target}. |
| `got.TRIANGLE` | {sender} came to you about someone else. |
| `saw.TRIANGLE` | You saw {sender} go to {target} about someone else. |
| `got.CUTOFF` | {sender} stopped answering you. |
| `saw.CUTOFF` | You saw {sender} stop answering {target}. |
| `got.I-POSITION` | {sender} told you plainly where they stand. |
| `saw.I-POSITION` | You heard {sender} tell {target} plainly where they stand. |
| `got.STAY-IN-CONTACT` | {sender} stayed in touch with you. |
| `saw.STAY-IN-CONTACT` | You saw {sender} keep in touch with {target}. |
| `got.DETRIANGLE` | {sender} would not take sides when you brought up someone else. |
| `saw.DETRIANGLE` | You saw {sender} decline to take sides with {target}. |
| `got.PREVENT_ALIGNMENT` | {sender} would not let you line up with them against someone. |
| `saw.PREVENT_ALIGNMENT` | You saw {sender} refuse to line up with {target} against someone. |
| `got.REDUCE_CUTOFF` | {sender} got in touch with you after a long silence. |
| `saw.REDUCE_CUTOFF` | You saw {sender} get back in touch with {target}. |
| `got.PROVOKE` | {sender} said something to you that seemed meant to get a rise. |
| `saw.PROVOKE` | You saw {sender} try to get a rise out of {target}. |
| `got.SPLIT` | {sender} spoke well of one person to you and badly of another. |
| `saw.SPLIT` | You heard {sender} praise one person to {target} and run down another. |
| `got.FRAME_AMBIGUITY` | {sender} said something to you that you could not tell how to take. |
| `saw.FRAME_AMBIGUITY` | You heard {sender} say something to {target} that could be taken two ways. |
| `got.DISPLACE` | {sender} took something out on you that had nothing to do with you. |
| `saw.DISPLACE` | You saw {sender} take something out on {target}. |
| `got.TRIGGER` | Something brought back an old hurt about {sender}. |
| `saw.TRIGGER` | Something brought back an old hurt between {sender} and {target}. |
| `got.RECONCILIATION` | {sender} and you made up. |
| `saw.RECONCILIATION` | You saw {sender} and {target} make up. |
| `got.INSTITUTIONALIZE` | Arrangements were made for you to go into care. |
| `saw.INSTITUTIONALIZE` | Arrangements were made for {target} to go into care. |
| `got.SEPARATION` | You and {sender} separated. |
| `saw.SEPARATION` | {sender} and {target} separated. |
| `got.BINDER_UNAVAILABLE` | Someone you used to lean on was not there for you. |
| `saw.BINDER_UNAVAILABLE` | Someone {target} used to lean on was not there for them. |
| `got.JOB_LOSS` | You lost your job. |
| `saw.JOB_LOSS` | {target} lost their job. |
| `got.DIVORCE` | Your marriage ended. |
| `saw.DIVORCE` | {target}'s marriage ended. |
| `got.JOB_CHANGE` | You changed jobs. |
| `saw.JOB_CHANGE` | {target} changed jobs. |
| `got.MOVE` | You moved house. |
| `saw.MOVE` | {target} moved house. |
| `got.SERIOUS_ILLNESS` | Someone close to you fell seriously ill. |
| `saw.SERIOUS_ILLNESS` | Someone close to {target} fell seriously ill. |
| `got.SYMPTOM_ONSET` | You started to feel unwell. |
| `saw.SYMPTOM_ONSET` | {target} started to seem unwell. |
| `got.GRIEF` | You lost someone close to you. |
| `saw.GRIEF` | {target} lost someone close to them. |
| `got.INCOME_LOSS` | Money got tighter for you. |
| `saw.INCOME_LOSS` | Money got tighter for {target}. |
| `got.DEATH` | Someone close to you died. |
| `saw.DEATH` | {target} died. |
| `got.BIRTH` | A baby arrived in your life. |
| `saw.BIRTH` | A baby was born to {target}. |
| `got.PARTNERING` | You started a life with someone new. |
| `saw.PARTNERING` | {target} started a life with someone new. |
| `got.LAUNCH` | You left home to live on your own. |
| `saw.LAUNCH` | {target} left home to live on their own. |
| `got.FIND_WORK` | You found work. |
| `saw.FIND_WORK` | {target} found work. |
| `got.RETIREMENT` | You retired. |
| `saw.RETIREMENT` | {target} retired. |
| `got.OWN_ILLNESS` | You fell ill. |
| `saw.OWN_ILLNESS` | {target} fell ill. |
| `got.FAMILY_ILLNESS` | Someone in your family fell ill. |
| `saw.FAMILY_ILLNESS` | Someone in {target}'s family fell ill. |
| `got.PARTNERING_LOAD` | Getting used to a new partner is taking a lot out of you. |
| `saw.PARTNERING_LOAD` | Getting used to a new partner is taking a lot out of {target}. |
| `got.RETIREMENT_LOAD` | Getting used to retirement is taking a lot out of you. |
| `saw.RETIREMENT_LOAD` | Getting used to retirement is taking a lot out of {target}. |
| `got.BIRTH_LOAD` | Looking after a new baby is taking a lot out of you. |
| `saw.BIRTH_LOAD` | Looking after a new baby is taking a lot out of {target}. |
| `got.LAUNCH_LOAD` | Someone leaving home is taking a lot out of you. |
| `saw.LAUNCH_LOAD` | Someone leaving home is taking a lot out of {target}. |
| `got.FIND_WORK_LOAD` | Starting new work is taking a lot out of you. |
| `saw.FIND_WORK_LOAD` | Starting new work is taking a lot out of {target}. |
