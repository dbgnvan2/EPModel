"""Stage 2 steps 1 and 4: the shared turn loop, and the scheduler's rules (docs/plan_vf_stage2.md §2).

Purpose: the turn loop moved out of the bench replays round r14 unchanged (VF.38); one test per rule of VF.46.
Spec:    docs/virtual_family_spec.md#VF.38, #VF.46, #VF.47
Tests:   this file
"""

import hashlib
import json

from experiments.virtual_family import bench as B
from experiments.virtual_family.config import VF_RUNS


def _digest(plays):
    return hashlib.sha256(json.dumps(plays, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def test_vf38_r14_replays_after_the_move():
    """Compared by hash, so a failure never prints how a turn was coded (V8 is being hand-coded blind)."""
    model = "claude-sonnet-5-5"
    saved = json.loads((VF_RUNS / "bench" / f"r14-{model}" / "plays.json").read_text(encoding="utf-8"))["plays"]
    arms = list(dict.fromkeys(p["arm"] for p in saved))
    assert _digest(B.run_round("r14", model, arms=arms)) == _digest(saved)
