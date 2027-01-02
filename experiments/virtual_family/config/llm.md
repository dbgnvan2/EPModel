# Virtual family arm — models, prices, caps and call settings

> Read by `experiments/virtual_family/config.py`; an unknown or missing setting is refused at load. Spec:
> `docs/virtual_family_spec.md` VF.40, VF.42, D5; plan `docs/plan_vf_stage1.md` §4. Nothing here is under
> `config/bowen/`, so no edit here moves the engine hash.
>
> * **Models** (VF.42). `candidates` play the family; `mediator` codes; `judge` rates turns for V1. Within one bench
>   round every play uses the same mediator and judge. Thinking and effort as `experiments/llm_agents/config/llm.md`
>   records them for the same two models. Sampling is never sent: both models refuse non-default values.
> * **Prices** in dollars per million tokens, rechecked 2026-12-03 against the `claude-api` model table (cached
>   2026-11-03).
> * **Cap** (D5): `cap_stage12_usd` holds every live call of Stages 1 and 2 together, counted from the arm's response
>   caches. Before each play the worst case (prompt characters ÷ `worst_case_chars_per_token`, `max_tokens` out,
>   every call twice) is checked against what is left. $50 until 2026-12-16, then $70 (owner, T-344), then $80 from 2026-12-19 for r14 (owner, T-348).
> * **Stage 2's cap** (owner, 2027-01-01): `cap_stage2_usd` holds the 52-week runs (`runs/stage2/`), apart from the $80; the
>   bench rounds stay under `cap_stage12_usd`. It is checked before each week of a run, so a run stops whole and resumes.
> * **Estimates** per call, by role, for the round estimate before a round starts: `[I]`, from the plan's §4.
> * `schema_attempts`: how many times a call whose output fails its schema is asked; after the last, a turn is
>   "go quiet" (VF.47) and a coding is a failure (VF.22).

| setting | value |
|---|---|
| `candidates` | claude-haiku-5-5, claude-sonnet-5-5 |
| `mediator` | claude-sonnet-5-5 |
| `judge` | claude-sonnet-5-5 |
| `thinking.claude-haiku-5-5` | disabled |
| `effort.claude-haiku-5-5` | low |
| `thinking.claude-sonnet-5-5` | between_tools |
| `effort.claude-sonnet-5-5` | low |
| `price_input.claude-haiku-5-5` | 0.10 |
| `price_output.claude-haiku-5-5` | 0.50 |
| `price_input.claude-sonnet-5-5` | 2.00 |
| `price_output.claude-sonnet-5-5` | 10.00 |
| `prices_read` | 2026-12-03 |
| `max_tokens.turn` | 600 |
| `max_tokens.reflect` | 600 |
| `max_tokens.coding` | 1500 |
| `max_tokens.judge` | 800 |
| `max_tokens.intent` | 400 |
| `max_tokens.gist` | 1200 |
| `max_tokens.tie_note` | 1000 |
| `max_tokens.facts` | 800 |
| `max_tokens.check` | 800 |
| `estimate_input.turn` | 2500 |
| `estimate_input.reflect` | 2700 |
| `estimate_input.coding` | 4500 |
| `estimate_input.judge` | 3500 |
| `estimate_input.intent` | 3000 |
| `estimate_input.gist` | 3500 |
| `estimate_input.tie_note` | 3000 |
| `estimate_input.facts` | 3000 |
| `estimate_input.check` | 3000 |
| `estimate_output.turn` | 250 |
| `estimate_output.reflect` | 250 |
| `estimate_output.coding` | 300 |
| `estimate_output.judge` | 300 |
| `estimate_output.intent` | 100 |
| `estimate_output.gist` | 250 |
| `estimate_output.tie_note` | 250 |
| `estimate_output.facts` | 200 |
| `estimate_output.check` | 200 |
| `worst_case_chars_per_token` | 2 |
| `cap_stage12_usd` | 80 |
| `cap_stage2_usd` | 120 |
| `schema_attempts` | 2 |
| `timeout_seconds` | 60 |
| `max_attempts` | 5 |
| `backoff_base_seconds` | 1 |
| `backoff_cap_seconds` | 60 |
| `retry_after_max_seconds` | 300 |
