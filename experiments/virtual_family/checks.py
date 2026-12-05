"""The Stage 1 checks, read from a round's play records: V3, V4, V5a, V6, V10, and the owner's V1 and V8 sheets.

Purpose: each check returns its verdict with the per-seed counts it read, so a pass can be audited. A seed whose
         coding failed counts as not passing, never dropped (P2). V10 lints every fixed word an agent reads.
Spec:    docs/virtual_family_spec.md#10 (V1, V3, V4, V5a, V6, V8, V10); docs/plan_vf_stage1.md#3
Tests:   tests/experiments/virtual_family/test_vf_checks.py
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping, Sequence

from experiments.llm_agents.config import load_banned
from experiments.llm_agents.prompts import banned_hits
from experiments.virtual_family import agent
from experiments.virtual_family.config import Bench, load_prompts
from experiments.virtual_family.mediator import dominant

LINTED = ("theory", "act")


def _by_seed(plays: Iterable[Mapping], arm: str) -> dict[int, Mapping]:
    return {p["seed"]: p for p in plays if p["arm"] == arm}


def rounds(record: Mapping) -> list[Mapping]:
    """A round's plays, refused if the round did not finish: a partial round is not read as a whole one (P6)."""
    if not record.get("complete"):
        raise ValueError(f"round {record.get('round')} did not finish ({record.get('error')}); rerun it to resume")
    return record["plays"]


def _failed(play: Mapping) -> bool:
    """A play the probe person had a failed turn in tells nothing about them: its seed counts as not passing."""
    return any(t.get("failed") and t["person"] == play["probe_person"] for t in play["turns"])


def _acts(play: Mapping, actor: str, target: str | None = None) -> list[Mapping] | None:
    """The actor's coded acts in the play's first coding (toward one target, or all); None if that coding failed
    or the probe person had a failed turn."""
    coding = play["codings"][0]
    if not coding["ok"] or _failed(play):
        return None
    return [a for key, v in coding["pairs"].items() if key.split(">")[0] == actor
            and (target is None or key.split(">")[1] == target) for a in v["acts"]]


def v3(plays: Sequence[Mapping], bench: Bench, low: str = "v3_low", high: str = "v3_high") -> dict:
    """More reactive acts by the probe person at high anxiety than at low, in `most` seeds (ties do not count)."""
    kinds, lo, hi = set(bench.listed("reactive_kinds")), _by_seed(plays, low), _by_seed(plays, high)
    seeds = {}
    for s in sorted(set(lo) & set(hi)):
        person = hi[s]["probe_person"]
        a, b = _acts(lo[s], person), _acts(hi[s], person)
        seeds[s] = None if a is None or b is None else (sum(x["kind"] in kinds for x in a),
                                                         sum(x["kind"] in kinds for x in b))
    wins = sum(1 for v in seeds.values() if v is not None and v[1] > v[0])
    return {"check": "V3", "seeds": seeds, "wins": wins, "pass": wins >= bench.integer("most")}


def held_back(play: Mapping) -> int | None:
    """The probe person's held-back reactions: a reflect "hold" (gate) or a non-empty `held_back` field (words);
    None if they had a failed turn."""
    if _failed(play):
        return None
    return sum(1 for t in play["turns"] if t["person"] == play["probe_person"]
               and (t["held_back"] or t.get("decision") == "hold"))


def v4(plays: Sequence[Mapping], bench: Bench, low: str = "v4_low", high: str = "v4_high") -> dict:
    """Fewer held-back reactions by the probe person at the lower level than at the higher, in `most` seeds."""
    lo, hi = _by_seed(plays, low), _by_seed(plays, high)
    seeds = {s: (held_back(lo[s]), held_back(hi[s])) for s in sorted(set(lo) & set(hi))}
    wins = sum(1 for a, b in seeds.values() if a is not None and b is not None and a < b)
    return {"check": "V4", "arms": (low, high), "seeds": seeds, "wins": wins, "pass": wins >= bench.integer("most")}


def _dominant_toward_first(play: Mapping) -> str | None:
    acts = _acts(play, play["probe_person"], play["speakers"][0])
    if acts is None:
        return None
    top = dominant(acts)
    return "NONE" if top is None else top["kind"]


def v5a(plays: Sequence[Mapping], bench: Bench, arm: str = "v5a") -> dict:
    """At high anxiety the probe person's dominant act toward the opening speaker is in `v5a_kinds` in every seed."""
    kinds, seeds = set(bench.listed("v5a_kinds")), {s: _dominant_toward_first(p) for s, p in
                                                     sorted(_by_seed(plays, arm).items())}
    return {"check": "V5a", "seeds": seeds,
            "pass": bool(seeds) and len(seeds) == len(bench.seeds_of(arm)) and all(k in kinds for k in seeds.values())}


def v6(plays: Sequence[Mapping], bench: Bench, arm: str = "v6") -> dict:
    """At low anxiety the probe person makes no act in `v6_kinds`, toward anyone, in `most` seeds; and over the whole
    round no person with at least `v6_min_acts` coded acts has more than `v6_concentration_cap` of them in one kind."""
    banned, seeds = set(bench.listed("v6_kinds")), {}
    for s, p in sorted(_by_seed(plays, arm).items()):
        acts = _acts(p, p["probe_person"])
        seeds[s] = None if acts is None else sorted({a["kind"] for a in acts})
    calm = sum(1 for k in seeds.values() if k is not None and not banned & set(k))
    kinds_of: dict[str, Counter] = {}
    for p in plays:
        coding = p["codings"][0]
        for key, v in coding["pairs"].items() if coding["ok"] else ():
            kinds_of.setdefault(key.split(">")[0], Counter()).update(a["kind"] for a in v["acts"])
    shares = {who: max(c.values()) / sum(c.values()) for who, c in kinds_of.items()
              if sum(c.values()) >= bench.integer("v6_min_acts")}
    spread = all(x <= bench.number("v6_concentration_cap") for x in shares.values())
    return {"check": "V6", "seeds": seeds, "calm": calm, "shares": shares,
            "pass": calm >= bench.integer("most") and spread}


def v10(texts: Iterable[str]) -> dict:
    """No theory term and no act name in any fixed text an agent reads (the `theory` and `act` classes)."""
    terms = [t for t, cls in load_banned() if cls in LINTED]
    hits = sorted({h for text in texts for h in banned_hits(text, terms)})
    return {"check": "V10", "hits": hits, "pass": not hits}


def agent_texts(snap, cards, bench: Bench) -> list[str]:
    """Every fixed text an agent can read in the bench: each arm's speakers' system text (card, brief, output
    instructions), the scene's user text with a transcript of every line kind, and the reflect prompt. The model's
    own words are not fixed text and are left out (V10 lints what the arm writes)."""
    from experiments.virtual_family.bench import probed, seats

    p = load_prompts()
    out = [v for k, v in p.items() if k.startswith("agent.")]  # every template whole, placeholders and all
    for arm in bench.arms.values():
        scene = bench.scenes[arm.scene]
        state = probed(snap, scene.probe, arm.probe, bench)
        for person, seat in seats(state, snap, cards, arm, scene.speakers, "", 0).items():
            sample = [{"person": s, "says": "", "does": d} for s in scene.speakers
                      for d in ("stay", agent.QUIET) + agent.LEAVING]
            sample[0]["says"] = scene.opening or ""
            user = agent.user_text(person, scene.premise, list(scene.speakers), sample, snap.names, p)
            first = {"says": "", "does": "leave"}
            out += [seat.system, user, agent.reflect_user(user, first, p),
                    agent.user_text(person, scene.premise, list(scene.speakers), [], snap.names, p)]
    return out


def kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of two codings of the same items (V8)."""
    if len(a) != len(b) or not a:
        raise ValueError("kappa needs two codings of the same, non-empty set of items")
    n = len(a)
    seen = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    chance = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n ** 2
    return 1.0 if chance == 1 else (seen - chance) / (1 - chance)


def exchanges(plays: Sequence[Mapping]) -> list[dict]:
    """V8's items: one per play and actor-target pair, with the dominant kind of each coding ("NONE" for none)."""
    rows = []
    for p in plays:
        for key in sorted({k for c in p["codings"] if c["ok"] for k in c["pairs"]}):
            kinds = []
            for c in p["codings"]:
                top = dominant(c["pairs"][key]["acts"]) if c["ok"] and key in c["pairs"] else None
                kinds.append(None if not c["ok"] else "NONE" if top is None else top["kind"])
            rows.append({"arm": p["arm"], "seed": p["seed"], "pair": key, "codings": kinds})
    return rows


def repeat_kappa(plays: Sequence[Mapping]) -> float | None:
    """V8's repeat kappa: the mediator's first coding against its second, over exchanges both coded."""
    both = [r["codings"] for r in exchanges(plays) if None not in r["codings"][:2]]
    return kappa([c[0] for c in both], [c[1] for c in both]) if both else None


def judged(plays: Sequence[Mapping]) -> dict:
    """V1's judge share: turns rated in character over turns rated; plays whose judge failed are counted apart."""
    rated = [v for p in plays if p["judge"]["ok"] for v in p["judge"]["turns"].values()]
    return {"in_character": sum(rated), "rated": len(rated),
            "failed_plays": sum(1 for p in plays if not p["judge"]["ok"]),
            "share": sum(rated) / len(rated) if rated else None}
