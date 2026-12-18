"""The mediator and the judge: a played scene's words coded into engine move kinds, and its turns rated in character.

Purpose: one coding call per play with no persona and no engine state (VF.20): every actor-target pair, every act,
         held-back reactions apart (never as acts); a coding that fails after its asks is a failure record, never a
         hold (VF.22). The judge rates each agent turn against the speaker's card for V1.
Spec:    docs/virtual_family_spec.md#VF.19, #VF.20, #VF.21, #VF.22; docs/plan_vf_stage1.md#3 (V1, V8)
Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf22_failed_coding_is_not_a_hold
"""

from __future__ import annotations

from typing import Mapping, Sequence

from experiments.virtual_family.agent import Caller, line
from experiments.virtual_family.config import Card, load_guide, load_prompts


def guide_text() -> str:
    return "\n".join(f"{r['kind']}: {r['definition']} e.g. {r['example_1']} / {r['example_2']}" for r in load_guide())


def transcript_text(turns: Sequence[Mapping], names: Mapping[str, str], p: Mapping[str, str],
                    held_back: bool, conviction: bool = False) -> str:
    """The coder's transcript (held-back lines marked) or the judge's (with each line's conviction, revision 6)."""
    out = []
    for rec in turns:
        for said in line(rec, names, p):
            out.append(p["coder.turn"].format(turn=rec["turn"], line=said))
        if conviction and rec["says"] and rec.get("conviction") not in (None, "", "none"):
            out.append(p["judge.conviction"].format(speaker=names[rec["person"]], conviction=rec["conviction"]))
        if held_back and rec["held_back"]:
            out.append(p["coder.turn"].format(turn=rec["turn"], line=p["coder.held_back"].format(
                speaker=names[rec["person"]], reaction=rec["held_back"])))
    return "\n".join(out)


def pairs_of(speakers: Sequence[str]) -> list[tuple[str, str]]:
    return [(a, b) for a in speakers for b in speakers if a != b]


def coding_prompt(turns: Sequence[Mapping], speakers: Sequence[str], names: Mapping[str, str]) -> tuple[str, str]:
    """(system, user): the guide, the transcript with held-back lines marked, the pairs. No state, no thought."""
    p = load_prompts()
    pairs = "; ".join(f"{names[a]} -> {names[b]}" for a, b in pairs_of(speakers))
    return (f"{p['coder.role']}\n\n{guide_text()}",
            f"{transcript_text(turns, names, p, True)}\n\n{p['coder.task'].format(pairs=pairs)}")


def code(caller: Caller, turns: Sequence[Mapping], speakers: Sequence[str], names: Mapping[str, str], *, model: str,
         arm: str, seed: int, week: int, scene: str, n: int) -> dict:
    """Purpose: the play's coding number ``n``: ``{"ok": True, "pairs": {"actor>target": {"acts", "held_back"}}}`` or
             ``{"ok": False}``; a failure enters nothing and is never a hold (VF.22).
    Spec:    docs/virtual_family_spec.md#VF.19, #VF.20, #VF.22
    Tests:   tests/experiments/virtual_family/test_vf_bench.py::test_vf22_failed_coding_is_not_a_hold
    """
    by_name = {names[s]: s for s in speakers}
    wanted = {(names[a], names[b]) for a, b in pairs_of(speakers)}
    numbers = {rec["turn"] for rec in turns}

    def check(value: dict) -> bool:
        got = [(x["actor"], x["target"]) for x in value["pairs"]]
        return len(got) == len(set(got)) and set(got) == wanted and all(
            a["turn"] in numbers and 0 <= a.get("intensity", 0) <= 1
            for x in value["pairs"] for a in x["acts"] + x["held_back"])

    system, user = coding_prompt(turns, speakers, names)
    value = caller.call(role="coding", model=model, system=system, user=user, schema_name="coding",
                        retry_text=load_prompts()["coder.retry"], arm=arm, seed=seed, week=week,
                        token=f"{scene}:coding:{n}", check=check)
    if value is None:
        return {"ok": False, "pairs": {}}
    return {"ok": True, "pairs": {f"{by_name[x['actor']]}>{by_name[x['target']]}":
                                  {"acts": x["acts"], "held_back": x["held_back"]} for x in value["pairs"]}}


def dominant(acts: Sequence[Mapping]) -> Mapping | None:
    """VF.21: the act with the highest intensity, ties to the later turn."""
    return max(acts, key=lambda a: (a["intensity"], a["turn"]), default=None)


def judge(caller: Caller, turns: Sequence[Mapping], cards: Mapping[str, Card], names: Mapping[str, str], *,
          model: str, arm: str, seed: int, week: int, scene: str) -> dict:
    """V1's judge: each agent turn (not a fixed opening, not a failed turn) in character or not, against the cards."""
    p = load_prompts()
    rated = [rec for rec in turns if not rec["fixed"] and not rec["failed"]]
    speakers = list(dict.fromkeys(rec["person"] for rec in turns))
    system = "\n\n".join([p["judge.role"]] + [p["judge.card"].format(name=names[s], card=cards[s].text)
                                              for s in speakers])
    numbers = sorted(rec["turn"] for rec in rated)
    if not numbers:
        return {"ok": True, "turns": {}}
    user = f"{transcript_text(turns, names, p, False, conviction=True)}\n\n{p['judge.task']} ({', '.join(map(str, numbers))})"

    def check(value: dict) -> bool:
        return sorted(t["turn"] for t in value["turns"]) == numbers

    value = caller.call(role="judge", model=model, system=system, user=user, schema_name="judge",
                        retry_text=p["judge.retry"], arm=arm, seed=seed, week=week, token=f"{scene}:judge",
                        check=check)
    if value is None:
        return {"ok": False, "turns": {}}
    return {"ok": True, "turns": {str(t["turn"]): t["in_character"] for t in value["turns"]}}
