# How to fill these sheets

Fill the `your_…` column only; every other column is context. Keep `sheet_key.json` closed until all three are filled.

- `v1_excerpts.csv`: each excerpt is one person's own lines from one scene (` / ` between turns). `scene` is where it
  happens, with the people in the scene shown as A, B, C so it does not give the answer; `to` is whom the lines were
  addressed to. Enter in `your_match` the family member you think spoke them.
- `v1_turns.csv`: one turn each. `scene` is the situation; `present` is everyone in the room at that turn (all hear it);
  `speaker` speaks; `to` is whom the line is addressed to (`everyone` for the room); `before` is the turn just before.
  Enter `Y` or `N` in `your_in_character`: does it fit the speaker's card? Cards: Ana `experiments/virtual_family/personas/phase_c/ana.md`, Bruno `experiments/virtual_family/personas/phase_c/bruno.md`, Marta `experiments/virtual_family/personas/phase_c/marta.md`, Nadia `experiments/virtual_family/personas/phase_c/nadia.md`, Pia `experiments/virtual_family/personas/phase_c/pia.md`, Ravi `experiments/virtual_family/personas/phase_c/ravi.md`, Sofia `experiments/virtual_family/personas/phase_c/sofia.md`.
- `v8_turns.csv`: one turn by one actor toward one target. `scene` is the situation; `before` is the turn just
  before; `turn` is this turn as said and done; `to` is whom it was aimed at. Enter in `your_kind` the one kind below
  that best fits the main thing this turn does toward the target, or `NONE`, spelled as below. If the turn plainly does
  a second thing too (polite on top, an edge underneath), enter that kind in `your_also`; leave it blank otherwise. The
  whole scene is in `transcripts.md` under the `play` name. Full definitions and examples:
  `experiments/virtual_family/config/coding_guide.md`.

- `PURSUE`: Presses toward the other for more contact, attention or reassurance than the other is giving.
- `DISTANCE`: Moves away from the other: withdraws, avoids, keeps it short, changes the subject to end the contact.
- `CONFLICT`: Open friction with the other, calm or loud: blame, attack, argument, raised voice, insisting the other change. Intensity is how hard it presses, not how loud it is. Read the manner with the words: "Not exactly a luxury" said lightly, with a laugh, is not CONFLICT; said with a cutting edge, it is.
- `OVERFUNCTION`: Takes over the other's thinking, choices or tasks: advises, directs, rescues, does it for them.
- `UNDERFUNCTION`: Gives up own responsibility toward the other: defers, acts helpless, lets the other decide or do it.
- `TRIANGLE`: Brings a third person into the tension with the other: complains about someone to the other, recruits the other to a side.
- `CUTOFF`: Ends contact with the other: refuses to speak, walks out for good, declares no further contact.
- `STAY-IN-CONTACT`: Keeps ordinary contact with the other without pressing, withdrawing or attacking. A courtesy inside a turn that does press, withdraw or attack (an offer of coffee, a thank-you, "I was glad you came") is part of that turn's act, not a separate `STAY-IN-CONTACT` act. Set `position` true when the actor says plainly where they stand, without attack or demand.
- `DETRIANGLE`: Declines to take a side when the other brings up a third person, while staying in contact with both.
- `PREVENT_ALIGNMENT`: Refuses to join the other against a third person.
- `REDUCE_CUTOFF`: Reopens contact with the other after a long silence or a break.
- `PROVOKE`: Says or does something meant to stir the other to react.
- `SPLIT`: Praises one person to the other and runs down another, setting them against each other.
- `FRAME_AMBIGUITY`: Says something to the other that can be taken two opposite ways, leaving the other unable to tell what is meant.
- `DISPLACE`: Takes tension from elsewhere out on the other, who had no part in it.
- `NONE`: No act toward this target; code it as an empty list of acts. The target was present but not dealt with, or the exchange was only small talk that changes nothing.

Cells you have filled are kept when the sheets are rebuilt.
