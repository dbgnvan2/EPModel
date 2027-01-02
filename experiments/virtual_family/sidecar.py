"""The sidecar log: what was said and how it was coded, week by week, beside the engine's own log.

Purpose: write and read a run's week records in one schema (`config/schemas/sidecar.json`): each person's brief,
         intents, scenes with their words and coding, what was remembered, and every coded item with the engine event
         id it became (VF.22). A record that does not fit the schema is refused, not written.
Spec:    docs/virtual_family_spec.md#VF.22, #VF.39
Tests:   tests/experiments/virtual_family/test_vf_source.py::test_vf22_sidecar_names_the_engines_events
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Mapping, Sequence

from experiments.llm_agents import files
from experiments.llm_agents.cache import canonical_json
from experiments.virtual_family.config import VF_RUNS, load_schema, valid


def write(path: Path, weeks: Sequence[Mapping], runs: Path = VF_RUNS) -> None:
    schema = load_schema("sidecar")
    for w in weeks:
        if not valid(w, schema):
            raise ValueError(f"week {w.get('week')} does not fit config/schemas/sidecar.json")
    text = "".join(canonical_json(w) + "\n" for w in weeks)
    files.write_bytes(path, gzip.compress(text.encode("utf-8"), mtime=0), runs=runs, report=runs / "report.md")


def read(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
