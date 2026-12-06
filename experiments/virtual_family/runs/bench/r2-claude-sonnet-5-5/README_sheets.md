# How to fill these sheets

Fill the `your_…` column only; every other column is context. Keep `sheet_key.json` closed until all three are filled.

- `v1_excerpts.csv`: each excerpt is one person's own lines from one scene (` / ` between turns). `scene` is where it
  happens, with the people in the scene shown as A, B, C so it does not give the answer; `to` is whom the lines were
  addressed to. Enter in `your_match` the family member you think spoke them.
- `v1_turns.csv`: one turn each. `scene` is the situation; `present` is everyone in the room at that turn (all hear it);
  `speaker` speaks; `to` is whom the line is addressed to (`everyone` for the room); `before` is the turn just before.
  Enter `Y` or `N` in `your_in_character`: does it fit the speaker's card? Cards: Ana `experiments/virtual_family/personas/phase_c/ana.md`, Bruno `experiments/virtual_family/personas/phase_c/bruno.md`, Marta `experiments/virtual_family/personas/phase_c/marta.md`, Nadia `experiments/virtual_family/personas/phase_c/nadia.md`, Pia `experiments/virtual_family/personas/phase_c/pia.md`, Ravi `experiments/virtual_family/personas/phase_c/ravi.md`, Sofia `experiments/virtual_family/personas/phase_c/sofia.md`.
- `v8_exchanges.csv`: one actor toward one target in one scene; read the scene in `transcripts.md`. Enter in
  `your_kind` the one act kind from `experiments/virtual_family/config/coding_guide.md` that best fits, or `NONE`.

Cells you have filled are kept when the sheets are rebuilt.
