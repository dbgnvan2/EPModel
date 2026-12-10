# Virtual family: emotion and conviction in the agents (2026-12-09)

From the owner's note in `docs/virtual_family_spec.md` VF.1 (uncommitted, 2026-12-09): the agents need a way to
convey emotion and conviction. Each item is the owner's to decide; nothing here is built.

- [x] T-335 ⟨now⟩ **Emotion and conviction: what the corpus says and three ways the arm could carry them.**
  *What the corpus says.* Emotion and conviction are not two independent dials.
  - Intensity is not loudness. Kerr and Bowen say a person who turns obsessive, indecisive or inactive under
    pressure is as intense a responder as one who shows feeling openly (FE Ch. 3, footnote 15, ¶150–152 `[K,T]`).
    A spouse who is calm because he is sure the other is at fault is reacting: the conviction is the reaction, and
    so is a parent's calm denial (FE Ch. 10, ¶255 `[K,T]`).
  - Conviction comes in two kinds. Solid self is beliefs a person reached by their own reasoning, consistent with
    each other, acted on under high anxiety, and changed only from within (Bowen, FTCP Ch. 16 ¶62 and Ch. 17 ¶38
    `[B,T]`; FE Ch. 4 ¶100–101). Pseudo-self is beliefs taken from others under emotional pressure and given up
    under it; it is voiced as the know-it-all, the disciple or the rebel, and the conviction can be so fused with
    feeling that it becomes a cause (Bowen, FTCP Ch. 9 ¶36 `[B,T]`; FE Ch. 4 ¶90; ledger FE04.10, KS05.7).
  - A firm position stated without insisting the other is wrong steadies an anxious family (Kerr 1988, *The
    Atlantic*, ¶166–171 `[K,T]`, OCR text).
  So "high conviction" can come from a high-level person or a low-level one; what differs is the source and whether
  it needs the other to agree.

  *What the arm has now.* Each week's state words carry the anxiety band (`anxiety.*`) and, in the words-only
  variant, the level (`level.*`: whether the person can stop and think before answering;
  `experiments/virtual_family/config/state_wording.md:27-33`). No persona card says what a person holds to. The coder
  codes intensity as "how strong the act was" (`config/prompts.md:39`); read as loudness, that scores calm blame
  low and loud distress high, which is the error FE Ch. 10 names.

  *Options, each config-only, no engine change:*
  1. Level wording (`state_wording.md`): add one line per band on convictions. Low: what you believe comes from
     others, and you hold it hard or drop it when pressed. High: you know what you think, keep to it when pressed,
     and do not need others to agree. Derived from the engine's level, so nothing is invented per person.
  2. Coding guide (`prompts.md`, `coder.task`): define intensity as how hard the act presses on the other (demand,
     blame, insistence, withdrawal), not how loud it is, with one example of calm blame coded high.
  3. Persona cards (VF.10): a short "What I hold to" section, two or three beliefs each marked as the person's own
     or taken from someone named. Every one is invented, `[I]`.
  Recommendation: 1 and 2 together as the next prompt revision; 3 only if V1 shows personas sounding alike. 1 and
  2 change what rounds r1–r4 measured, so they start a new round rather than amend one.
  *Drafted 2026-12-09 at the owner's request:* 1 and 2 are in `state_wording.md` and `prompts.md` as revision 4,
  marked DRAFT; the owner edits them before any round. Option 1 reaches only the words-only variant and the level probes.
  *Accepted 2026-12-09 (owner: "Add the calm-blame example to the coding guide too, and then proceed"):* revision 4
  adds the example as `CONFLICT`'s second in `coding_guide.md`. *Done 2026-12-09:* round r5 ran on it (T-337).

- [ ] T-336 ⟨now⟩ **Two paper-method rules from 2026-12-07 apply to the bench now.** Sorted in
  `docs/todo/2026-12-07_paper_candidates.md`. T-330: a round that changes the prompt revision and the model at
  once cannot say which caused a difference; the review should say which changed. T-331: counts of reactive acts
  can follow the number of turns, since a longer transcript gives the coder more to code; report acts per turn
  beside the count. Owner to say whether the bench reports adopt both.
