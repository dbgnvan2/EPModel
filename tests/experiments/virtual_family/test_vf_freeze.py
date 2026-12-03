"""VF.8a, VF.4: the reference engine stays frozen, and the engine never imports the arm.

Purpose: fail if the engine hash moves from the freeze at tag non-llm-freeze-r73 before Stage 6 (VF.8a), and if
         anything under src/bowen/ or config/bowen/ names the arm (VF.4).
Spec:    docs/virtual_family_spec.md#VF.8a, #VF.4
Tests:   this file
"""

import re
from pathlib import Path

from tools.record_cache import engine_hash

REPO_ROOT = Path(__file__).resolve().parents[3]
FROZEN_ENGINE = "265af31de9ec"  # engine hash at 7ffd083, spec revision 73


def test_vf8a_engine_hash_is_the_frozen_one():
    assert engine_hash()[:12] == FROZEN_ENGINE, "the reference engine moved; it is frozen until Stage 6 (VF.8a)"


def test_vf4_engine_never_imports_the_arm():
    for root in ("src/bowen", "config/bowen"):
        for path in (REPO_ROOT / root).rglob("*"):
            if path.is_file() and path.suffix in (".py", ".md"):
                assert not re.search(r"virtual_family", path.read_text(encoding="utf-8")), path
