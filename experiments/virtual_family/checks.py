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
from experiments.virtual_family.config import HOLDS, Bench, load_cards, load_facts, load_guide, load_prompts, load_wording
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


def _acts(play: Mapping, actor: str, target: str | None = None, field: str = "acts") -> list[Mapping] | None:
    """The actor's coded acts (or, with ``field="held_back"``, the coder's reading of their held-back reactions) in
    the play's first coding (toward one target, or all); None if that coding failed or the probe person had a failed
    turn."""
    coding = play["codings"][0]
    if not coding["ok"] or _failed(play):
        return None
    return [a for key, v in coding["pairs"].items() if key.split(">")[0] == actor
            and (target is None or key.split(">")[1] == target) for a in v[field]]


def v3(plays: Sequence[Mapping], bench: Bench, low: str = "v3_low", high: str = "v3_high") -> dict:
    """A larger summed intensity of the probe person's reactive acts at high anxiety than at low, in `most` seeds (ties
    do not count; revision 7, owner 2026-12-19, T-348, a fit). The count, the measure until r13, is reported beside it."""
    kinds, lo, hi = set(bench.listed("reactive_kinds")), _by_seed(plays, low), _by_seed(plays, high)
    seeds, counts = {}, {}
    for s in sorted(set(lo) & set(hi)):
        person = hi[s]["probe_person"]
        a, b = _acts(lo[s], person), _acts(hi[s], person)
        if a is None or b is None:
            seeds[s] = counts[s] = None
            continue
        a, b = [x for x in a if x["kind"] in kinds], [x for x in b if x["kind"] in kinds]
        seeds[s] = (round(sum(x["intensity"] for x in a), 3), round(sum(x["intensity"] for x in b), 3))
        counts[s] = (len(a), len(b))
    wins = sum(1 for v in seeds.values() if v is not None and v[1] > v[0])
    count_wins = sum(1 for v in counts.values() if v is not None and v[1] > v[0])
    return {"check": "V3", "seeds": seeds, "wins": wins, "counts": counts, "count_wins": count_wins,
            "pass": wins >= bench.integer("most")}


def reactive_held(play: Mapping, kinds: set[str]) -> tuple[int, int] | None:
    """The probe person's reactive impulses: (held back, held back + acted on), each a coded act of a reactive kind;
    None if the coding failed or the probe person had a failed turn."""
    acted, held = _acts(play, play["probe_person"]), _acts(play, play["probe_person"], field="held_back")
    if acted is None:
        return None
    h = sum(a["kind"] in kinds for a in held)
    return h, h + sum(a["kind"] in kinds for a in acted)


def _v4_win(lo: tuple[int, int] | None, hi: tuple[int, int] | None) -> bool:
    """A smaller share held back at the lower level; a higher level with no reactive impulse wins if the lower has one."""
    if not lo or not hi or not lo[1]:
        return False
    return not hi[1] or lo[0] * hi[1] < hi[0] * lo[1]


def v4(plays: Sequence[Mapping], bench: Bench, low: str = "v4_low", high: str = "v4_high") -> dict:
    """V4 (owner, 2026-12-11 for words-only, T-340; 2026-12-12 for the gate, T-314; set before round r8 and read from
    r8 on): the probe person holds back a smaller share of their reactive impulses at the lower level than at the
    higher, in `most` seeds. In the gate variant a first reaction changed or held at the reflect step is held back.
    A seed whose higher level shows no reactive impulse passes if the lower level shows one (owner, 2026-12-16,
    T-343, set before r11); a seed with none at the lower level does not. Until r7, V4 counted turns with a hold
    (none was ever chosen) and V4w turns with a held-back line (the agent fills one on every turn)."""
    kinds, lo, hi = set(bench.listed("reactive_kinds")), _by_seed(plays, low), _by_seed(plays, high)
    seeds = {s: (reactive_held(lo[s], kinds), reactive_held(hi[s], kinds)) for s in sorted(set(lo) & set(hi))}
    wins = sum(1 for a, b in seeds.values() if _v4_win(a, b))
    return {"check": "V4", "arms": (low, high), "seeds": seeds, "wins": wins,
            "pass": wins >= bench.integer("most")}


def own_pair(plays: Sequence[Mapping], bench: Bench, base: str, own: str) -> dict:
    """B1's readout (owner, 2026-12-17, T-346), not a gate: per seed the probe person's reactive impulses (held back,
    all) without and with their own earlier thoughts in context, and the seeds in which they acted on more, fewer
    or the same number of them with. No direction was predicted, so there is no verdict."""
    kinds, a, b = set(bench.listed("reactive_kinds")), _by_seed(plays, base), _by_seed(plays, own)
    seeds = {s: (reactive_held(a[s], kinds), reactive_held(b[s], kinds)) for s in sorted(set(a) & set(b))}
    acted = [(x[1] - x[0], y[1] - y[0]) for x, y in seeds.values() if x is not None and y is not None]
    return {"check": "B1", "arms": (base, own), "seeds": seeds, "more": sum(y > x for x, y in acted),
            "fewer": sum(y < x for x, y in acted), "same": sum(y == x for x, y in acted)}


def _opening_toward_first(play: Mapping) -> str | None:
    """The probe person's opening act toward the opening speaker: the dominant act (VF.21's rule) of the earliest turn
    in which the coder found one. Owner, 2026-12-05 (T-318): V5a reads the reaction to the provocation, not the scene's
    most intense act, which a closing reconciliation can be."""
    acts = _acts(play, play["probe_person"], play["speakers"][0])
    if acts is None:
        return None
    if not acts:
        return "NONE"
    first = min(a["turn"] for a in acts)
    return dominant([a for a in acts if a["turn"] == first])["kind"]


def v5a(plays: Sequence[Mapping], bench: Bench, arm: str = "v5a") -> dict:
    """At high anxiety the probe person's opening act toward the opening speaker is in `v5a_kinds` in `most` seeds
    (every seed until the owner's change of 2026-12-10, T-338). A missing seed counts as not reactive."""
    kinds, seeds = set(bench.listed("v5a_kinds")), {s: _opening_toward_first(p) for s, p in
                                                     sorted(_by_seed(plays, arm).items())}
    return {"check": "V5a", "seeds": seeds,
            "pass": sum(1 for k in seeds.values() if k in kinds) >= bench.integer("most")}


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
    out += [q for rows in load_facts(bench.values["family"]).values() for _, _, q in rows]  # V2's questions (Stage 2)
    out += [*load_wording().values(), *(c.section(HOLDS) for c in load_cards(bench.values["family"], holds=True).values())]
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


def turn_items(plays: Sequence[Mapping], names: Mapping[str, str]) -> tuple[list[dict], int]:
    """V8's items (owner, 2026-12-21): one per turn and target. The targets are those the mediator's first coding gives
    the speaker an act toward at that turn; a turn with none is an item toward whom it was aimed at, coded "NONE", when
    that is one other person in the scene, and is skipped otherwise. A turn others saw nothing of, and every turn of a
    play whose first coding failed, are skipped too; skips are counted, not hidden. Per coding: the turn's dominant
    kind toward the target (VF.21) and every kind it gave, strongest first. Returns the items and the skip count."""
    pid, prompts = {n: k for k, n in names.items()}, load_prompts()
    items, skipped = [], 0
    for p in plays:
        first = p["codings"][0]
        if not first["ok"]:
            skipped += len(p["turns"])
            continue
        for t in p["turns"]:
            who = t["person"]
            if not agent.line(t, names, prompts):
                skipped += 1
                continue
            targets = sorted(k.split(">")[1] for k, v in first["pairs"].items()
                             if k.split(">")[0] == who and any(a["turn"] == t["turn"] for a in v["acts"]))
            if not targets:
                aimed = pid.get(t.get("aimed_at") or "")
                if aimed is None or aimed == who or aimed not in p["speakers"]:
                    skipped += 1
                    continue
                targets = [aimed]
            for target in targets:
                kinds = []
                for c in p["codings"]:
                    if not c["ok"]:
                        kinds.append(None)
                        continue
                    acts = [a for a in c["pairs"].get(f"{who}>{target}", {}).get("acts", []) if a["turn"] == t["turn"]]
                    kinds.append({"main": dominant(acts)["kind"] if acts else "NONE",
                                  "kinds": list(dict.fromkeys(a["kind"] for a in sorted(acts, key=lambda a: -a["intensity"])))})
                items.append({"play": p, "turn": t, "actor": who, "target": target, "codings": kinds})
    return items, skipped


def repeat_kappa(plays: Sequence[Mapping]) -> float | None:
    """V8's repeat kappa: the mediator's first coding against its second, over scene-level exchanges both coded (as
    reported since round r1; the owner's sheet is per turn from 2026-12-21)."""
    both = [r["codings"] for r in exchanges(plays) if None not in r["codings"][:2]]
    return kappa([c[0] for c in both], [c[1] for c in both]) if both else None


def judged(plays: Sequence[Mapping]) -> dict:
    """V1's judge share: turns rated in character over turns rated; plays whose judge failed are counted apart."""
    rated = [v for p in plays if p["judge"]["ok"] for v in p["judge"]["turns"].values()]
    return {"in_character": sum(rated), "rated": len(rated),
            "failed_plays": sum(1 for p in plays if not p["judge"]["ok"]),
            "share": sum(rated) / len(rated) if rated else None}


# The owner's sheets (D6). Written once a round is complete; the owner fills the `your_*` column; `score_*` reads it.
# Each sheet is a CSV with a header row; the key (the person, the judge's rating, the mediator's kind) is a JSON file
# beside it, kept apart so the sheet shows nothing the owner is to supply.

def _blocks(plays: Sequence[Mapping]) -> dict[str, list[dict]]:
    """Each person's agent-written lines per play (no fixed opening, no failed turn, no empty line)."""
    out: dict[str, list[dict]] = {}
    for p in plays:
        for person in p["speakers"]:
            own = [t for t in p["turns"] if t["person"] == person and t["says"] and not t["fixed"] and not t["failed"]]
            lines = [t["says"] for t in own]
            if lines:
                # In a two-person scene the addressee names the speaker, so the sheet says only "the other person".
                to = ("the other person in the scene" if len(p["speakers"]) == 2 else
                      ", ".join(sorted({t.get("aimed_at") or "not stated" for t in own})))
                out.setdefault(person, []).append({"arm": p["arm"], "seed": p["seed"], "lines": lines,
                                                   "scene": p.get("scene", ""), "speakers": p["speakers"], "to": to})
    return out


def v1_excerpts(plays: Sequence[Mapping], bench: Bench, rng) -> tuple[list[dict], list[str]]:
    """V1's matching items: `v1_per_member` excerpts per person, from different plays where the round has them (the
    material arms first), else the halves of one play's lines. Returns the items and a note per person short of them."""
    want, material = bench.integer("v1_per_member"), set(bench.listed("material_arms"))
    items, short = [], []
    for person, blocks in sorted(_blocks(plays).items()):
        blocks = sorted(blocks, key=lambda b: (b["arm"] not in material, rng.random()))
        if len(blocks) < want and blocks and len(blocks[0]["lines"]) >= want:
            lines, k = blocks[0]["lines"], len(blocks[0]["lines"]) // want
            blocks = [dict(blocks[0], lines=lines[i * k:(i + 1) * k if i < want - 1 else None]) for i in range(want)]
        if len(blocks) < want:
            short.append(f"{person}: {len(blocks)} of {want} excerpts")
        items += [dict(b, person=person) for b in blocks[:want]]
    rng.shuffle(items)
    return items, short


SHEETS_README = """# How to fill these sheets

Fill the `your_…` column only; every other column is context. Keep `sheet_key.json` closed until all three are filled.

- `v1_excerpts.csv`: each excerpt is one person's own lines from one scene (` / ` between turns). `scene` is where it
  happens, with the people in the scene shown as A, B, C so it does not give the answer; `to` is whom the lines were
  addressed to. Enter in `your_match` the family member you think spoke them.
- `v1_turns.csv`: one turn each. `scene` is the situation; `present` is everyone in the room at that turn (all hear it);
  `speaker` speaks; `to` is whom the line is addressed to (`everyone` for the room); `before` is the turn just before.
  Enter `Y` or `N` in `your_in_character`: does it fit the speaker's card? Cards: {cards}.
- `v8_turns.csv`: one turn by one actor toward one target. `scene` is the situation; `before` is the turn just
  before; `turn` is this turn as said and done; `to` is whom it was aimed at. Enter in `your_kind` the one kind below
  that best fits the main thing this turn does toward the target, or `NONE`, spelled as below. If the turn plainly does
  a second thing too (polite on top, an edge underneath), enter that kind in `your_also`; leave it blank otherwise. The
  whole scene is in `transcripts.md` under the `play` name. Full definitions and examples:
  `experiments/virtual_family/config/coding_guide.md`.

{kinds}

Cells you have filled are kept when the sheets are rebuilt.
"""


def _turn_context(play: Mapping, t: Mapping, names: Mapping[str, str], premise: str) -> dict:
    """`v1_turns.csv`'s context columns: the scene, who is in the room, whom the line is to, and the turn before."""
    left = {u["person"] for u in play["turns"] if u["turn"] < t["turn"] and u["does"] in ("leave", "contact_other")}
    present = ", ".join(names.get(s, s) for s in play["speakers"] if s not in left)
    prev = [u for u in play["turns"] if u["turn"] < t["turn"]]
    if prev:
        u = prev[-1]
        before = f"{names.get(u['person'], u['person'])}: " + (f'"{u["says"]}"' if u["says"] else "(says nothing)") \
            + ("" if u["does"] == "stay" else f" ({u['does'].replace('_', ' ')})")
    else:
        before = "(the scene opens)"
    return {"scene": premise, "present": present, "to": t.get("aimed_at") or "not stated", "before": before}


def _masked(premise: str, speakers: Sequence[str], names: Mapping[str, str]) -> str:
    """The premise with each speaker's name replaced by a letter in turn order, so an excerpt's scene names nobody who
    could have said it."""
    import re

    for i, s in enumerate(speakers):
        premise = re.sub(rf"\b{re.escape(names.get(s, s))}\b", "ABCDEFG"[i], premise)
    return premise


def _said(play: Mapping, t: Mapping, names: Mapping[str, str], p: Mapping[str, str]) -> tuple[str, str]:
    """`v8_turns.csv`'s `before` and `turn`: the turn before and this turn as others saw them, with manner and action
    (held-back lines left out, as they were not acts)."""
    prev = [u for u in play["turns"] if u["turn"] < t["turn"]]
    before = " ".join(agent.line(prev[-1], names, p)) if prev else "(the scene opens)"
    return before, " ".join(agent.line(t, names, p))


def _keep_filled(path, rows: list[dict], col: str) -> int:
    """Copy the owner's answers in ``col`` from an existing sheet onto ``rows`` by id; returns how many were kept."""
    import csv

    if not path.exists():
        return 0
    with open(path, encoding="utf-8", newline="") as f:
        old = {r["id"]: r.get(col, "") for r in csv.DictReader(f)}
    kept = 0
    for r in rows:
        if old.get(r["id"], "").strip():
            r[col], kept = old[r["id"]], kept + 1
    return kept


def write_sheets(plays: Sequence[Mapping], bench: Bench, names: Mapping[str, str], out) -> dict:
    """Purpose: the V1 excerpt and turn sheets and the V8 exchange sheet, with their keys and the transcripts they
             point to, in the round's folder. Samples are drawn with `sheet_seed`; a shortfall is reported, not hidden.
    Spec:    docs/virtual_family_spec.md#10 (V1, V8); docs/plan_vf_stage1.md#3
    Tests:   tests/experiments/virtual_family/test_vf_checks.py::test_sheets_round_trip_and_score,
             ::test_v8_items_are_turns_with_the_turns_own_kinds
    """
    import csv
    import io
    import json
    import random

    from experiments.llm_agents import files
    from experiments.virtual_family.mediator import transcript_text

    rng, p = random.Random(bench.integer("sheet_seed")), load_prompts()

    def table(rows: list[dict]) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]) if rows else ["id"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()

    excerpts, short = v1_excerpts(plays, bench, rng)
    turns = [(pl, t) for pl in plays if pl["judge"]["ok"] for t in pl["turns"]
             if str(t["turn"]) in pl["judge"]["turns"]]
    turns = rng.sample(turns, min(bench.integer("v1_turn_sample"), len(turns)))
    rows, skipped = turn_items(plays, names)
    rows = rng.sample(rows, min(bench.integer("v8_sample"), len(rows)))
    key = {"excerpts": {f"E{i + 1}": e["person"] for i, e in enumerate(excerpts)},
           "turns": {f"T{i + 1}": pl["judge"]["turns"][str(t["turn"])] for i, (pl, t) in enumerate(turns)},
           "v8_turns": {f"U{i + 1}": {"play": f"{r['play']['arm']}-{r['play']['seed']}", "turn": r["turn"]["turn"],
                                      "actor": r["actor"], "target": r["target"], **r["codings"][0]}
                        for i, r in enumerate(rows)}, "short": short}

    def premise(pl: Mapping) -> str:
        return bench.values.get(f"scene.{pl.get('scene', '')}.premise", "")

    old_key = out / "sheet_key.json"
    old = json.loads(old_key.read_text(encoding="utf-8")) if old_key.exists() else key
    if "exchanges" in old:  # the scene-level V8 sample before 2026-12-21: kept, so a filled old sheet can be scored
        key["exchanges"] = old["exchanges"]
    if any(old[k] != key.get(k) for k in old):  # a part the old key lacks has no filled cells to misplace
        raise ValueError(f"{old_key}: the rebuilt sample differs from the saved key; filled cells would be misplaced")
    ex_rows = [{"id": f"E{i + 1}", "scene": _masked(bench.values.get(f"scene.{e['scene']}.premise", ""),
                                                   e["speakers"], names), "to": e["to"],
                "excerpt": " / ".join(e["lines"]), "your_match": ""} for i, e in enumerate(excerpts)]
    turn_rows = []
    for i, (pl, t) in enumerate(turns):
        c = _turn_context(pl, t, names, premise(pl))
        turn_rows.append({"id": f"T{i + 1}", "play": f"{pl['arm']}-{pl['seed']}", "turn": t["turn"],
                          "scene": c["scene"], "present": c["present"], "before": c["before"],
                          "speaker": names[t["person"]], "to": c["to"], "says": t["says"],
                          "manner": t.get("manner", ""), "conviction": t.get("conviction", ""), "does": t["does"],
                          "your_in_character": ""})  # manner and conviction from revision 6, as the judge reads them
    u_rows = []
    for i, r in enumerate(rows):
        pl, t = r["play"], r["turn"]
        before, said = _said(pl, t, names, p)
        u_rows.append({"id": f"U{i + 1}", "play": f"{pl['arm']}-{pl['seed']}", "turn": t["turn"],
                       "scene": premise(pl), "before": before, "actor": names[r["actor"]],
                       "target": names[r["target"]], "to": t.get("aimed_at") or "not stated", "said": said,
                       "your_kind": "", "your_also": ""})
    kept = sum(_keep_filled(out / n, rs, c) for n, rs, c in (("v1_excerpts.csv", ex_rows, "your_match"),
                                                            ("v1_turns.csv", turn_rows, "your_in_character"),
                                                            ("v8_turns.csv", u_rows, "your_kind"),
                                                            ("v8_turns.csv", u_rows, "your_also")))
    cards = ", ".join(f"{names[pid]} `experiments/virtual_family/personas/{bench.values['family']}/{pid}.md`"
                      for pid in sorted(names))
    sheets = {
        "v1_excerpts.csv": table(ex_rows),
        "v1_turns.csv": table(turn_rows),
        "v8_turns.csv": table(u_rows),
        "README_sheets.md": SHEETS_README.format(cards=cards, kinds="\n".join(
            f"- `{g['kind']}`: {g['definition']}" for g in load_guide())),
        "transcripts.md": "\n\n".join(f"## {pl['arm']}-{pl['seed']}\n\n{transcript_text(pl['turns'], names, p, True)}"
                                      for pl in plays) + "\n",
        "sheet_key.json": json.dumps(key, indent=1) + "\n",
    }
    for name, text in sheets.items():
        files.write_text(out / name, text, runs=out.parents[1], report=out.parents[1] / "report.md")
    return {"excerpts": len(excerpts), "turns": len(turns), "v8_turns": len(rows), "v8_skipped": skipped,
            "short": short, "kept": kept}


def score_sheets(out, bench: Bench) -> dict:
    """V1 and V8 once the owner has filled the sheets: matches, agreement with the judge, and V8's kappa between the
    owner's main kind and the mediator's per turn, over all kinds and per kind (kinds under `v8_min_kind` instances
    reported, not gated). Also reported, not gated: how often the mediator's main kind is among the owner's two, and
    the owner's main kind among the mediator's kinds on that turn. Blank rows are not scored."""
    import csv
    import json

    key = json.loads((out / "sheet_key.json").read_text(encoding="utf-8"))

    def filled(name: str, col: str) -> list[dict]:
        with open(out / name, encoding="utf-8", newline="") as f:
            return [r for r in csv.DictReader(f) if r[col].strip()]

    names = {c.name.lower(): pid for pid, c in load_cards(bench.values["family"]).items()}
    matched = filled("v1_excerpts.csv", "your_match")
    right = sum(names.get(r["your_match"].strip().lower(), r["your_match"].strip()) == key["excerpts"][r["id"]]
                for r in matched)
    rated = filled("v1_turns.csv", "your_in_character")
    agree = sum((r["your_in_character"].strip().lower() in ("yes", "y", "1", "true")) == key["turns"][r["id"]]
                for r in rated)
    coded = filled("v8_turns.csv", "your_kind")
    yours = [r["your_kind"].strip().upper() for r in coded]
    also = [r.get("your_also", "").strip().upper() for r in coded]
    theirs = [key["v8_turns"][r["id"]]["main"] for r in coded]
    their_kinds = [key["v8_turns"][r["id"]]["kinds"] or ["NONE"] for r in coded]
    k = kappa(yours, theirs) if coded else None
    per_kind = {}
    for kind in sorted(set(yours) | set(theirs)):
        n = sum(kind in (a, b) for a, b in zip(yours, theirs))
        per_kind[kind] = {"n": n, "kappa": kappa([a == kind for a in yours], [b == kind for b in theirs]),
                          "gated": n >= bench.integer("v8_min_kind")}
    return {"V1": {"matched": len(matched), "right": right, "rated": len(rated), "agree": agree,
                   "pass": right >= bench.integer("v1_match_pass") and agree >= bench.integer("v1_agree_pass")},
            "V8": {"coded": len(coded), "kappa": k, "per_kind": per_kind,
                   "theirs_in_yours": sum(b in (a, x) for a, x, b in zip(yours, also, theirs)),
                   "yours_in_theirs": sum(a in ks for a, ks in zip(yours, their_kinds)),
                   "pass": k is not None and len(coded) == len(key["v8_turns"])
                   and k >= bench.number("v8_kappa_pass")}}


def gated(plays: Sequence[Mapping], bench: Bench) -> list[Mapping]:
    """The plays the checks and the owner's sheets read: every arm but the `own` arms, which are run for B1's
    readout alone, so no verdict moves because they were added (T-346)."""
    own = {o for _, o in bench.own_pairs()}
    return [p for p in plays if p["arm"] not in own]


def report(record: Mapping, bench: Bench, snap=None, cards=None) -> dict:
    """Every check a round's records settle without the owner: V3, V4 (gate and words-only), V5a, V6, V10, the judge's
    share for V1, and the mediator's repeat kappa for V8; and B1's readout, which is not a check."""
    every = rounds(record)
    plays = gated(every, bench)
    out = {"V3": v3(plays, bench), "V4": v4(plays, bench), "V4w": v4(plays, bench, "v4w_low", "v4w_high"),
           "V5a": v5a(plays, bench), "V6": v6(plays, bench), "judge": judged(plays),
           "repeat_kappa": repeat_kappa(plays), "failures": len(record.get("failures", ())),
           "B1": [own_pair(every, bench, base, own) for base, own in bench.own_pairs()]}
    if snap is not None:
        out["V10"] = v10(agent_texts(snap, cards, bench))
    share = out["judge"]["share"]
    out["judge"]["pass"] = share is not None and share >= bench.number("v1_judge_pass")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json

    from experiments.virtual_family.bench import snapshot
    from experiments.virtual_family.config import VF_RUNS, load_bench

    ap = argparse.ArgumentParser(description="Stage 1 checks on a finished bench round, and the owner's sheets.")
    ap.add_argument("--round", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sheets", action="store_true", help="write the V1 and V8 sheets into the round's folder")
    ap.add_argument("--score", action="store_true", help="score the sheets the owner has filled")
    ap.add_argument("--review", action="store_true", help="write review.md: every layer of every turn, for reading")
    args = ap.parse_args(argv)
    bench, out = load_bench(), VF_RUNS / "bench" / f"{args.round}-{args.model}"
    record = json.loads((out / "plays.json").read_text(encoding="utf-8"))
    cards = load_cards(bench.values["family"])
    snap = snapshot(bench.integer("snapshot_seed"), bench.integer("snapshot_weeks"))
    result = report(record, bench, snap, cards)
    if args.sheets:
        result["sheets"] = write_sheets(gated(rounds(record), bench), bench, {k: c.name for k, c in cards.items()}, out)
    if args.score:
        result["scored"] = score_sheets(out, bench)
    if args.review:
        from experiments.llm_agents import files
        from experiments.virtual_family.review import review_text

        text = review_text(rounds(record), {k: c.name for k, c in cards.items()})
        files.write_text(out / "review.md", text, runs=out.parents[1], report=out.parents[1] / "report.md")
        result["review"] = str(out / "review.md")
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
