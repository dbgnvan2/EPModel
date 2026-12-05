# Virtual family Stage 1, live bench round r1 (2026-12-05)

Both candidate models fail the Stage 1 exit gate on round r1 (`CHANGELOG.md`, 2026-12-05). Each item is the owner's.

- [ ] T-314 ⟨now⟩ **V4: does "change" count as a held-back reaction?** The gate works (Ravi had room on 1 of 15 turns
  at level 25, 13 of 15 at level 85), but no agent chose "hold" in 93 reflect calls: Haiku changes, Sonnet keeps.
  V4 as written counts holds only, so it reads 0 against 0. Counting "change" would pass Haiku and still fail Sonnet.
  Choosing after seeing the data is a fit; the alternative is a prompt revision and a new round.
- [ ] T-315 ⟨now⟩ **V4 words-only and V5a/V6: the agents de-escalate.** The `held_back` field is filled on every
  turn at both levels. Marta at the highest probe placates Ana in all 5 seeds, and Ana backs down within a turn; Ravi
  is 96–97% STAY-IN-CONTACT. This is the "average persona" risk the spec names under V1; the levers are the cards,
  the brief's wording, and the prompts (VF.6 allows three revisions before the stop rule).
- [ ] T-316 ⟨now⟩ **Fill the V1 and V8 sheets** in `experiments/virtual_family/runs/bench/r1-claude-sonnet-5-5/`:
  `v1_excerpts.csv` (match 14 excerpts to members), `v1_turns.csv` (20 turns, in character yes/no), `v8_exchanges.csv`
  (100 exchanges, one move kind or NONE, reading `transcripts.md`). Do not open `sheet_key.json` first. Then run
  `python3 -m experiments.virtual_family.checks --round r1 --model claude-sonnet-5-5 --score`.
- [ ] T-317 ⟨now⟩ **Which model goes forward.** Sonnet passes V3 and the judge gate, Haiku neither; Sonnet cost
  $2.81 of the round's $4.02.
