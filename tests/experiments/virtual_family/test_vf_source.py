"""Stage 2 step 3: coded acts into the engine, and what is logged when they do not enter (docs/plan_vf_stage2.md §2).

Purpose: one act per tie with the dominant in slot 0 (VF.21); illegal, failed and tieless items logged apart (VF.22).
Spec:    docs/virtual_family_spec.md#VF.7, #VF.21, #VF.22
Tests:   this file
"""

from experiments.llm_agents.source import step
from experiments.virtual_family import sidecar, source as S
from experiments.virtual_family.config import load_test
from experiments.virtual_family.family import build_family
from src.bowen.engine.act import WITHHOLD

TEST = load_test()


def act(kind, intensity=0.5, turn=1):
    return {"kind": kind, "intensity": intensity, "turn": turn, "position": False}


def scene(sid, speakers, pairs=None, ok=True):
    """``pairs``: "a>b" -> (acts, held back)."""
    return {"id": sid, "kind": "contact", "speakers": speakers, "witnesses": [], "premises": {}, "turns": [],
            "end": "turns", "coding_prompt_hash": "x", "coding": {"ok": ok, "pairs": {
                k: {"acts": a, "held_back": h} for k, (a, h) in (pairs or {}).items()}}}


def entered(scenes, run=None):
    run = run or build_family(TEST, "base", 1)
    return S.enter(scenes, run.state, run.params)


def test_vf21_one_act_per_tie():
    first = scene("1", ["ravi", "marta"], {"ravi>marta": ([act("PURSUE", 0.4), act("CONFLICT", 0.6)], [])})
    later = scene("2", ["ravi", "marta", "nadia"], {
        "ravi>marta": ([act("DISTANCE", 0.6)], [{"kind": "CUTOFF", "turn": 2}]), "ravi>nadia": ([act("OVERFUNCTION", 0.9)], []),
        "marta>ravi": ([], [{"kind": "CONFLICT", "turn": 2}])})
    selections, rows = entered([first, later])
    got = [(s.actor.value, s.index, s.kind, s.targets[0].value, s.withheld) for s in selections]
    # Ravi's strongest act across ties is in slot 0; on Marta's tie the later scene wins the draw at 0.6; an act beats
    # a held-back reaction; a tie with only a held-back reaction enters it as a hold.
    assert got == [("marta", 0, WITHHOLD, "ravi", "CONFLICT"), ("ravi", 0, "OVERFUNCTION", "nadia", None),
                   ("ravi", 1, "DISTANCE", "marta", None)]
    assert S.counts(rows) == {"entered": 3, "other": 3}


def test_vf22_illegal_act_logged_not_entered():
    # REDUCE_CUTOFF is legal only across a severed tie: Ana and Bruno's, not Ravi and Marta's.
    scenes = [scene("1", ["ravi", "marta"], {"ravi>marta": ([act("REDUCE_CUTOFF", 0.9), act("PURSUE", 0.2)], [])}),
              scene("2", ["ana", "bruno"], {"ana>bruno": ([act("REDUCE_CUTOFF")], [])})]
    selections, rows = entered(scenes)
    assert [(s.actor.value, s.kind) for s in selections] == [("ana", "REDUCE_CUTOFF")]
    assert S.counts(rows) == {"illegal": 1, "other": 1, "entered": 1}


def test_vf22_failed_scene_enters_nothing():
    selections, rows = entered([scene("1", ["ravi", "marta"], ok=False)])
    assert selections == () and S.counts(rows) == {"failed": 2}


def test_vf22_no_tie_is_its_own_count():
    selections, rows = entered([scene("1", ["nadia", "pia"], {"nadia>pia": ([act("CONFLICT")], [])})])
    assert selections == () and S.counts(rows) == {"no_tie": 1} and S.invalid_share(rows) == 0


def test_vf22_sidecar_names_the_engines_events(tmp_path):
    run = build_family(TEST, "base", 1)
    played = [scene("1", ["ravi", "marta"], {"ravi>marta": ([act("PURSUE")], [{"kind": "CONFLICT", "turn": 1}])})]
    record = {"week": 0, "people": [], "intents": [], "scenes": played, "dropped": [], "remembered": [], "tie_notes": []}
    run.source = S.FamilySource(run.source, run.params, frozenset({"ravi", "marta"}), lambda w, agents, state: record)
    step(run)
    (row,) = [r for r in run.source.rows() if r["outcome"] == "entered"]
    assert {str(e.id): e.kind for e in run.state.store.events()}[row["event"]] == "PURSUE"
    sidecar.write(tmp_path / "s.jsonl.gz", run.source.weeks, runs=tmp_path)
    assert sidecar.read(tmp_path / "s.jsonl.gz") == run.source.weeks


def test_vf7_source_leaves_the_state_unchanged():
    """Two runs, one of which has a week's acts worked out and thrown away each week: their engine logs are equal."""
    played = [scene("1", ["ravi", "marta"], {"ravi>marta": ([act("PURSUE")], []), "marta>ravi": ([act("CONFLICT")], [])})]
    logs = []
    for read in (False, True):
        run = build_family(TEST, "base", 1)
        for _ in range(3):
            if read:
                assert entered(played, run)[0]
            step(run)
        logs.append([repr(r) for r in run.records])
    assert logs[0] == logs[1]
