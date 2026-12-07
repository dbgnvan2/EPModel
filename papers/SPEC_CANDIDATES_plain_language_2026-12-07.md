# Spec Candidates — Plain Language — 2026-12-07

Plain-language companion to `SWEEP_READING_REPORTS_2026-12-07.md`. Four papers deep-reviewed this batch;
candidates below are organised by the family it applies to (Tests / Reporting rules / Narrator line), using
the invented family throughout: grandparents, Tom & Ann, Sam (15), Lily (10).

# Plain-language companion: Multi-Level Analysis of Communication in Multi-Agent LLM Games (2611.40554v1)

**What it proposes.** The paper has AI chatbots play simple two-player and four-player trust games (like "I'll cooperate if you cooperate") over and over, some of them honest and some of them sneaky, and lets them send each other short messages between rounds. It checks three things: what the messages actually say vs. what the chatbot then does, what's going on inside the chatbot's "brain" (its internal numbers) when it's about to lie, and — over many repeated tournaments — which personality (honest, sneaky, or neutral) wins out in the long run.

**Why it matters for EPModel.** EPModel doesn't use chatbots and doesn't have free-text messages — everyone communicates via fixed moves (PURSUE, DISTANCE, CUTOFF, etc.), and we always know exactly what a person "really" intends because we wrote the rule that picked it. But three ideas carry over usefully:
1. Keep a clear record of what a person *meant* to do versus what actually got delivered (noise can scramble a message in transit) — so later checks can be honest about which one they're testing.
2. Don't trust a "narrated explanation" of a person's choice as proof of their real motive — the paper found that even when an AI was secretly planning to betray someone, its own stated reasoning gave no hint of that; only looking at its raw internal state did. EPModel already mostly avoids this trap, but it's worth saying so explicitly for any future narration layer.
3. Whether a slippery, self-serving family member gets caught quickly depends on whether the person they're taking advantage of is one specific person who can refuse to deal with them, or a whole group sharing something in common (like a shared chore or a shared reputation) where no one person can hold them accountable — the sneaky strategy got away with much more in the group setting than the one-on-one setting.

**Example using the invented family.** Imagine Sam (15) makes a show of volunteering to walk the dog and clean his room "for the whole family," loudly announcing good intentions where everyone can hear — but mostly doesn't follow through. If only one person, say his sister Lily (10), were depending on him directly (a private deal: "I'll do your chore if you do mine"), she could simply refuse to cooperate with him next time once he reneges, and the arrangement would collapse quickly, making his unreliability visible and costly. But because he announced it to the whole family — a shared, diffuse audience — no single person feels it's specifically their job to call him out or withhold something in return, so the pattern of "announce good intentions, don't deliver" can persist much longer. That's the structural point worth testing in EPModel: triangled or family-wide commitments can let an underfunctioning or unreliable pattern go unaddressed longer than a direct one-on-one commitment would, simply because responsibility for enforcing it is split across everyone rather than resting on one person.

---

# Plain-language companion: Redundancy Is Not Independence (2611.37216v1)

## What it proposes

The paper studies groups of AI chatbot "agents" (not real people) that each get a persona and an opening opinion on a hot-button topic, then take turns reading each other's written arguments and restating their position over ten rounds. The authors ask: when a group talks it out, how much of the group's opinions converging into one view is really caused by the *group discussion*, versus just each individual agent drifting on its own? Their trick is to always run a matched "solo" version of the same agents — each one talking only to its own earlier answers, never seeing anyone else — as a control. They also test three "keep people talking past each other less" tricks (a private-opinion buffer, a fairer way of presenting arguments, and a reminder to reason from one's own role) to see if any of them slow the slide toward everyone agreeing.

## Why it matters for EPModel

EPModel doesn't use chatbot agents talking in free text — it uses fixed rules (nine discrete moves like PURSUE, DISTANCE, CUTOFF) and never lets an AI language model make decisions inside a simulated family. So none of this paper's actual "fix" mechanisms transfer directly. What *does* transfer is good scientific bookkeeping: (1) always compare a "together" run against a matched "alone" run of the same agents before crediting the togetherness itself for any change — EPModel already does this by design; (2) don't just report the end result, report *when* an effect kicks in and how long it lasts; (3) a single number like "variance" can hide the difference between "everyone compromised a bit" and "everyone caved to one loud side" — you need a few different measures read together; and (4) check that your conclusion holds across several random re-runs (seeds), not just on average, because sometimes the overall average hides the fact that half your re-runs actually went the other way.

## Example using the invented family (grandparents, Tom & Ann, Sam 15, Lily 10)

Imagine running an EPModel counterfactual: "What happens to this family's shared beliefs about, say, how strict to be with Sam, if Tom starts going to individual therapy (I-POSITION arm) versus if he doesn't (baseline arm)?" You'd run both arms many times with different random seeds for 40 years. This paper's lesson says: don't just look at the family's belief-convergence number at year 40 and declare therapy worked. First, check an "alone" control — if even in a version where nothing changes, the family's beliefs would naturally converge over time just from everyone aging and settling into roles, you need to subtract that baseline drift before crediting therapy for anything. Second, check *when* the two arms start to diverge — if the therapy arm only pulls ahead in year 35 of 40 and might not hold, that's a much weaker finding than if it diverges by year 10 and stays diverged. Third, don't collapse "the family agrees now" into one good/bad number — a family where everyone quietly caved to Ann's view (e.g., Tom and the kids all went along once Ann took a firm stance) looks identical on a simple "how spread out are their opinions" scale to a family that calmly found genuine middle ground, but those are very different outcomes for Sam and Lily growing up. Finally, run it with at least three different random seeds, and if two of three say therapy helped but one says it didn't, report that honestly instead of just averaging it into one confident-sounding number.

---

# Plain-language companion: PsyCogSim

## What it proposes
Researchers built a system where two AI agents — a "patient" and an "interviewer" — have long back-and-forth conversations (25–55 turns), simulating a psychiatric intake interview. The clever part: they gave the patient-agent a "cognitive model" — a packet of info about the patient's core beliefs ("I'm trapped," "I'm a fraud"), their automatic thoughts, how they cope (e.g. drinking, avoidance), and their history — and compared transcripts generated WITH that packet against transcripts generated WITHOUT it, everything else held the same. They then had other AI judges rate both sets of transcripts on 11 qualities (does it stay on one topic, does it connect to family/relationships, does it mention bodily sensations, etc.) and found the "with cognitive model" transcripts scored better on 10 of 11 qualities.

## Why this matters for EPModel
EPModel already has something that plays the same role as this "cognitive model packet": the belief layer, and the appraisal step where an event becomes an emotional reaction and then a move (pursue, distance, conflict, etc.). This paper is reassuring in a specific way — it shows that giving an agent a stable, structured inner life (beliefs → triggers → coping pattern) produces much more coherent, connected, "in-character" behaviour over a long conversation than letting the agent improvise turn by turn. That is exactly the bet EPModel is making with its appraisal→state→move pipeline, just done with hand-written rules instead of an LLM prompt.

The more useful lesson is a caution, not a success: the authors admit they can't tell whether the improvement came from the belief packet itself, or from the *extra history information* that came bundled along with it — because both changed at once. EPModel should take that as a reminder: whenever we compare two simulation arms (e.g., "belief layer on" vs "off"), make sure we're changing exactly one thing, and say clearly in the report which other things might have changed too, so nobody mistakes a confounded result for a clean one.

## Example using Tom, Ann, Sam (15), Lily (10), and the grandparents
Imagine Lily, age 10, gets anxious before a parent-teacher night because she believes "if my grades slip, Mom and Dad will be disappointed in me, like I'm failing the whole family." In PsyCogSim's approach, an AI playing "Lily" would be handed that belief directly as a prompt ingredient, and would stay in character around it for pages of dialogue, mentioning it when asked about school, about her parents, about sleep.

In EPModel, nobody hand-feeds Lily a belief as a prompt. Instead, over years of ticks, if Tom and Ann's own chronic anxiety repeatedly gets discharged onto Lily (child-focus triangling, in Bowen's terms), Lily's own belief layer would accumulate something like "I am the reason things go wrong at home" as a byproduct of repeated appraisal — not written in, but grown in. The PsyCogSim paper's lesson is: once a belief like that exists, it should consistently shape how Lily later interprets ambiguous events (a raised voice, a missed dinner) rather than each tick starting from a blank slate — which is exactly what EPModel's appraisal rules reading from the belief layer (M9.7) are meant to guarantee. The paper also warns: if we ever ran "Lily with belief layer active" vs. "Lily without," we'd need to make sure nothing else about her simulated history changed between the two runs, or we couldn't trust which part made the difference.

---

# Plain-language companion: Steering Multistakeholder Negotiations Towards a Balanced Solution with LLM Agents (2611.38305v1)

## What it proposes

Researchers built a pipeline where four AI "stakeholder" agents (consumers, industry, regulators, environmental groups) negotiate over a food-safety rule. Each agent only knows its own secret preferences and a scoreboard of what counts as a "fair enough" deal for it. Before and during the talks, a separate math model (not an LLM) keeps a running, evidence-based guess about what each *other* party secretly wants, updated only from things they actually said out loud. Separately, the researchers calculate — with pure math, no AI — what a perfectly fair split would look like (the "Nash Bargaining Solution"). Then they check: did the AI agents' negotiated deal land near that fair-math answer, or not? When it didn't land there, they could point to *why* — not "the agents didn't understand," but "the person running the meeting kept steering it back to their own preferred answer" and "three agents outvoted the fourth."

## Why it matters for EPModel

EPModel doesn't negotiate contracts — it's a simulation of one family's emotional patterns over 40 years, built from rules, not from language models talking. But this paper's core trick is worth stealing in spirit: have an independent, formally-computed yardstick for what a "balanced" outcome would look like, and when the simulated family's outcome misses that yardstick, require the report to say exactly *which piece of the mechanism* caused the miss — not just "it was off." Right now EPModel's rules already do a version of the second half (e.g. removing a troubled family member changes things differently for different relatives, and the spec requires explaining why). This paper suggests making it standard practice to also compute a reference "what would an even split look like" number for comparison, purely as a reporting tool, never as a target the simulation is forced toward.

## Example using the invented family (grandparents, Tom & Ann, Sam age 15, Lily age 10)

Imagine a family squabble: grandparents, Tom, and Ann are all putting pressure on 15-year-old Sam to "fix" tension in the house — he's become the family's outside-member in a triangle, absorbing anxiety that really belongs to the adults' marriage. The simulation runs this out and finds that, over several ticks, Sam ends up carrying most of the burden while Lily, age 10, is barely touched. 

Using this paper's idea: the model could also calculate, separately, what an "evenly spread" version of that same anxiety load would look like across all five people — the fair-split yardstick. The run log wouldn't try to force the simulation toward that even split (that's not how Bowen theory says families work — some unevenness is expected and realistic). Instead, it would report the gap between what actually happened and the even-split reference, and — crucially — name the specific rule that caused Sam to take the hit: for instance "Tom and Ann's conflict-avoidance move routed anxiety onto Sam because he's the triangle's outside position, per the triangle-shift rule," rather than just reporting "Sam's symptom load went up" with no explanation. That makes it much easier for someone checking the model's behavior to tell the difference between "the theory's mechanism is doing exactly what Bowen predicted" and "something in the code is behaving oddly for no labeled reason."

---

