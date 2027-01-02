# Virtual family arm — the Stage 2 test: one family over a year (VF.32)

> Plan `docs/plan_vf_stage2.md` §1, §6, approved 2027-01-01. Every value here is invented, `[I]`, and the owner's to set.
> Read by `experiments/virtual_family/config.py` (`load_test`); an unknown or missing key is refused.
>
> * **Weeks** count from 0, as the engine's do: week 8 is the ninth week of the run.
> * **Events.** `event.N` is kind, person, week. The size and the number of weeks come from the engine's own table
>   (`config/bowen/event_sizes.md`, through `sized_intensity`), so no size is given here.
> * **Coach ties.** `off` sets the coach's ties non-interactive before the run (VF.8).
> * **Arms.** `arm.NAME` is the state brief, then memory, each `on` or `off`. The first arm is the base; every other arm
>   must differ from it in exactly one setting (VF.32; paper candidate T-330), or the file is refused. `blind` is VF.37's
>   control: no brief, and no felt change in memory, since that too is the engine's state. `no_memory` (T-362) runs only
>   if money is left after the gate set.
> * **Runs.** `repeats.NAME` is how many times the arm is played at every seed: the base twice, for the noise floor
>   (VF.35). `most` is the seeds in which a direction or a check must hold (VF.36: 4 of 5).
> * **Validity.** A run with more than `invalid_share` of its exchanges illegal or uncoded is reported invalid (VF.22).
> * **Memory** (VF.14). Tie notes are rewritten every `tie_note_weeks`; a scene recalls the last `recent_scenes` scenes
>   and those with the people present, within `memory_chars` characters (about 4 to a token). Entries older than 52 weeks
>   would fold into a yearly note; that is not built, so `weeks` may not pass 52.
> * **V2.** The fixed facts are asked at `v2_weeks` (0 is before the first week). `v2_skip` lists facts an event makes
>   untrue (person:fact number, from the card's own order) after that event.
> * **V7.** In `plant_week`, `plant_from` opens a scene with `plant_to` with `agent.plant_line` (`prompts.md`); the judge reads that
>   week and the next `plant_read_weeks` for the fact.
> * `max_concurrency`: scenes of one week played at the same time. A week's scenes do not know of each other.

| key | value |
|---|---|
| `family` | phase_c |
| `weeks` | 52 |
| `seeds` | 1, 2, 3, 4, 5 |
| `model` | claude-sonnet-5-5 |
| `variant` | gate |
| `coach_ties` | off |
| `event.1` | OWN_ILLNESS, ana, 8 |
| `event.2` | JOB_LOSS, ravi, 30 |
| `arm.base` | on, on |
| `arm.blind` | off, on |
| `arm.no_memory` | on, off |
| `repeats.base` | 2 |
| `repeats.blind` | 1 |
| `repeats.no_memory` | 1 |
| `gate_arms` | base, blind |
| `most` | 4 |
| `invalid_share` | 0.1 |
| `failed_share` | 0.1 |
| `tie_note_weeks` | 4 |
| `recent_scenes` | 4 |
| `memory_chars` | 4000 |
| `v2_weeks` | 0, 52 |
| `v2_skip` | ravi:1, ravi:2 |
| `v2_skip_event` | event.2 |
| `plant_week` | 10 |
| `plant_from` | ana |
| `plant_to` | marta |
| `plant_read_weeks` | 4 |
| `max_concurrency` | 4 |
