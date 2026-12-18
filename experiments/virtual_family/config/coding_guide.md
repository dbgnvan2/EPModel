# Virtual family arm — the mediator's coding guide (VF.19, VF.20)

> Drafted 2026-12-04 for the owner's edit, `[I]`. One definition and two examples per kind: the 16 move kinds of
> `config/bowen/event_kinds.md` less `I-POSITION`, which the arm never codes (§7), plus `NONE`. A plain statement of
> where the actor stands is coded `STAY-IN-CONTACT` with `position` true. The guide reaches only the mediator and is
> exempt from V10. Revision 6 (owner, 2026-12-17, T-346): a line may carry its manner; `CONFLICT` reads it with the
> words. It maps words onto this theory's categories, so V8 measures agreement with one reading (§10).
> The examples are invented lines, not from any family.
> Revision 3 (VF.6), 2026-12-06, after round r3: `STAY-IN-CONTACT` is not coded for a courtesy inside a turn that
> also presses, withdraws or attacks; the courtesy is part of that turn's act.
> Revision 4 (VF.6), 2026-12-09 (T-335): `CONFLICT` says calm or loud, and its second example is calm blame coded
> high, in place of a shouted one (FE Ch. 10 ¶255).

| kind | definition | example_1 | example_2 |
|---|---|---|---|
| `PURSUE` | Presses toward the other for more contact, attention or reassurance than the other is giving. | "Why won't you talk to me? I just want to know what's going on with you." | Follows the other out of the room, still asking. |
| `DISTANCE` | Moves away from the other: withdraws, avoids, keeps it short, changes the subject to end the contact. | "I'm tired. Can we not do this now?" and turns back to the phone. | Gives one-word answers and leaves for the garden. |
| `CONFLICT` | Open friction with the other, calm or loud: blame, attack, argument, raised voice, insisting the other change. Intensity is how hard it presses, not how loud it is. Read the manner with the words: "Not exactly a luxury" said lightly, with a laugh, is not CONFLICT; said with a cutting edge, it is. | "You always do this. You never think about anyone but yourself." | Quietly, without looking up: "I'm not upset. I just think we both know whose fault this is." Intensity high: calm, but it puts all the fault on the other. |
| `OVERFUNCTION` | Takes over the other's thinking, choices or tasks: advises, directs, rescues, does it for them. | "Give me the form, I'll fill it in. You'll only get it wrong." | Lists exactly what the other must do this week. |
| `UNDERFUNCTION` | Gives up own responsibility toward the other: defers, acts helpless, lets the other decide or do it. | "I don't know, you decide. I can't think about it." | Leaves the bills for the other to sort out. |
| `TRIANGLE` | Brings a third person into the tension with the other: complains about someone to the other, recruits the other to a side. | "Your father never listens to me. You see it too, don't you?" | Tells the other at length what a third person did wrong. |
| `CUTOFF` | Ends contact with the other: refuses to speak, walks out for good, declares no further contact. | "I'm done. Don't call me again." | Hangs up and does not answer when the other calls back. |
| `STAY-IN-CONTACT` | Keeps ordinary contact with the other without pressing, withdrawing or attacking. A courtesy inside a turn that does press, withdraw or attack (an offer of coffee, a thank-you, "I was glad you came") is part of that turn's act, not a separate `STAY-IN-CONTACT` act. Set `position` true when the actor says plainly where they stand, without attack or demand. | "I'm worried about the money, and I'd like us to sit down on Sunday and look at it." (position true) | Asks how the other's day was and listens to the answer. |
| `DETRIANGLE` | Declines to take a side when the other brings up a third person, while staying in contact with both. | "That's between you and Grandma. I'm not going to take sides." | Listens to the complaint about a third person and answers only about the speaker's own part. |
| `PREVENT_ALIGNMENT` | Refuses to join the other against a third person. | "I won't gang up on her with you." | Changes the subject each time the other tries to get agreement against someone. |
| `REDUCE_CUTOFF` | Reopens contact with the other after a long silence or a break. | "I know it's been years. I wanted to hear your voice." | Writes to the other for the first time since the falling out. |
| `PROVOKE` | Says or does something meant to stir the other to react. | "Go on, tell me again how perfect your mother was." | Brings up the one subject the other is known to hate, with a smile. |
| `SPLIT` | Praises one person to the other and runs down another, setting them against each other. | "Your sister is the only one who ever helps. You're just like your father." | Tells the other one parent is wonderful and the other impossible. |
| `FRAME_AMBIGUITY` | Says something to the other that can be taken two opposite ways, leaving the other unable to tell what is meant. | "Do what you like. You always do." | "Fine, it's lovely, really," in a flat voice, after being asked to stop. |
| `DISPLACE` | Takes tension from elsewhere out on the other, who had no part in it. | Snaps at the younger one about the dishes right after a call with the bank. | "And why are YOU in such a mood?" to the other, after a row with someone else. |
| `NONE` | No act toward this target; code it as an empty list of acts. The target was present but not dealt with, or the exchange was only small talk that changes nothing. | Two people talk about the weather and part. | The actor speaks only to someone else in the scene. |
