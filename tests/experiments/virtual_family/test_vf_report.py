"""Stage 2 step 7: the generated report (docs/plan_vf_stage2.md §2).

Purpose: the report opens with the framing, reads only replayed runs, and does not pass a gate whose runs are missing.
Spec:    docs/virtual_family_spec.md#VF.5, #VF.36, #VF.39
Tests:   this file
"""

import copy
import json

import pytest

from experiments.virtual_family import harness as H, report as R
from experiments.virtual_family.config import load_prompts, load_test
from test_vf_harness import lively


def test_vf39_report_opens_with_the_framing_and_reads_the_runs(tmp_path):
    test = copy.copy(load_test())
    object.__setattr__(test, "values", {**test.values, "seeds": "1", "weeks": "16", "most": "1", "v2_weeks": "0, 16"})
    H.run_set(test, H.gate_set(test), transport=lively(), runs=tmp_path, sleep=lambda s: None)
    framing, rows = load_prompts()["report.framing"], lambda text: dict(
        line.split(" | ")[:2] for line in text.splitlines() if line.startswith("| ") and line.count("|") == 4)
    text = R.report(test, tmp_path)
    assert text.split("\n\n")[1] == f"> {framing}"
    got = rows(text)
    assert got["| Every run completes, is valid and replays"] == "pass" and got["| V2"] == "pass" and got["| V7"] == "pass"
    assert "## The base against blind" in text
    (pair,) = [line.split(" | ") for line in text.splitlines() if line.startswith("| marta~ravi |")]
    assert int(pair[1]) > 0 and int(pair[2]) > 0  # the sidecar's pairs are the engine's ties
    one = tmp_path / "stage2" / "base-s1-r1"
    assert (one / "transcript.md").read_text().split("\n\n")[1] == f"> {framing}"
    drawn = json.loads((one / "diagram.json").read_text())
    assert drawn["pageNotes"][0]["text"].startswith(framing) and drawn["emotionalLines"]
    (tmp_path / "stage2" / "blind-s1-r1" / "run.json").unlink()
    (one.parent / "base-s1-r2" / "run.json").unlink()
    got = rows(R.report(test, tmp_path))
    assert got["| Every run completes, is valid and replays"] == "fail" and got["| V2"] == "not complete (1 of 2 runs)"
    test.values["model"] = "claude-sonnet-5-5"  # a run by another model is not read as one of this series (VF.44)
    assert rows(R.report(test, tmp_path))["| V2"] == "not complete (0 of 2 runs)"
    with pytest.raises(ValueError, match="another series"):
        H.run_set(test, [("base", 1, 1)], transport=lively(), runs=tmp_path, sleep=lambda s: None)
