# Virtual family arm — how a week's scenes are made (VF.46, VF.47)

> Read by `experiments/virtual_family/scheduler.py`. Every value is invented, `[I]`.
>
> * `max_contacts`: how many people one person may ask to see in a week. `max_speakers` and `max_scenes`: VF.46.
>   Scenes at home are placed first, then contacts in an order drawn from the seed and week; a contact past
>   `max_scenes` is dropped and logged.
> * `max_turns`: VF.47. `home_premises`: how many `agent.premise_home_N` rows `prompts.md` has; one is drawn a scene.

| key | value |
|---|---|
| `max_contacts` | 2 |
| `max_speakers` | 4 |
| `max_scenes` | 9 |
| `max_turns` | 6 |
| `home_premises` | 6 |
