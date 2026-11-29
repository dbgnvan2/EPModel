"""Generate the pages of what a regeneration changed in the records: one page per regeneration, each between two refs.

Purpose: a regeneration moves the records; this tool reads each generated record on two sides and writes a page of
         every row whose verdict changed, every effect that moved by more than the precision the earlier record
         stated (its half-width), every row on one side only, and the records it does not compare, with why. The
         stage 1 page (`docs/archive/version_2_stage_1_changes.md`) compares the tag `version-1` with stage 1's regeneration,
         commit `7aa9fc5` — both sides read from git, so the page is frozen (T-028): stage 1 changed no rule, and a
         changed verdict there is a measured change for the owner, not a defect (plan §1.6). The revision 36 page
         (`docs/archive/version_2_revision_36_changes.md`) compares `7aa9fc5` with the records as committed at `9ebf327`, the
         last commit before revision 39's regeneration moved them, so it too is frozen: revision 36 changed rules, so
         a changed verdict there is a new result under a new rule, reported beside version 1's verdict and never in
         its place (`M11.F`), and a premise passing is never a finding (`M11.5`). The revision 39 page
         (`docs/archive/version_2_revision_39_changes.md`, stage 3 plan step 10, S3.24) compares `9ebf327` with the records as
         committed at `1ca9bb4` (revision 40, the last commit before revision 41's regeneration moved them), so it
         too is frozen. The revision 41 page (`docs/archive/version_2_revision_41_changes.md`, the stage 3 milestone review's
         triage batch) compares `1ca9bb4` with the records as committed at `c9b9b0c`, and the revision 43 page
         (`docs/archive/version_2_revision_43_changes.md`) compares `c9b9b0c` with the records at `64512b6`, so both are frozen.
         The revision 44 page (`docs/archive/version_2_revision_44_changes.md`, the owner's D4 and D5) compares `64512b6` with
         the records at `02ea189` (the last commit before revision 47's regeneration moved them), so it too is frozen,
         the revision 47 page (`docs/archive/version_2_revision_47_changes.md`, T-179) compares `02ea189` with the records at
         `a694e78` and the revision 55 page (`docs/archive/version_3_revision_55_changes.md`, T-202) compares `a694e78` with
         the records at `3d84065`, so both are frozen too, the revision 57 page
         (`docs/archive/version_3_revision_57_changes.md`, the version 2 definition plan's step 4) compares `3d84065` with the
         records at `7c0b63f`, so it is frozen too, the revision 59 page (`docs/archive/version_3_revision_59_changes.md`,
         T-001 step 4) compares `7c0b63f` with the records at `66ba6f3`, so it is frozen too, the revision 61 page
         (`docs/archive/version_3_revision_61_changes.md`, T-243 and T-004) compares `66ba6f3` with the records at
         `d7fba85`, so it is frozen too, and the revision 62 page (`docs/archive/version_3_revision_62_changes.md`, T-247
         and T-248) compares `d7fba85` with the records at `57c80f9`, so it is frozen too, the revision 63 page
         (`docs/archive/version_3_revision_63_changes.md`, T-254) compares `57c80f9` with the records at `ebbaeca`, so it
         is frozen too, the revision 64 page (`docs/archive/version_3_revision_64_changes.md`, engine batch E1) compares
         `ebbaeca` with the records at `0359119`, so it is frozen too, the revision 66 page
         (`docs/archive/version_3_revision_66_changes.md`, T-258) compares `0359119` with the records at `41b14c3`, so it
         is frozen too, the revision 67 page (`docs/archive/version_3_revision_67_changes.md`, T-266) compares `41b14c3`
         with the records at `dd7b4d6`, so it is frozen too, the revision 68 page
         (`docs/archive/version_3_revision_68_changes.md`, T-268) compares `dd7b4d6` with the records at `16e07e0`, so
         it is frozen too, the revision 69 page (`docs/archive/version_3_revision_69_changes.md`, T-294) compares
         `16e07e0` with the records at `0b95abf`, so it is frozen too, and the revision 70 page
         (`docs/version_3_revision_70_changes.md`, T-296) compares `0b95abf` with the records as committed now, in the
         same terms; its two records at a fraction of their seeds say so in their headers. A record whose hash
         line is still the earlier side's was not regenerated, and the tool refuses to write a page that would call it
         unchanged (P35).
         `python3 tools/record_changes.py [stage-1|revision-36|revision-39|revision-41|revision-43|revision-44|revision-47|revision-55|revision-57|revision-59|revision-61|revision-62|revision-63|revision-64|revision-66|revision-67|revision-68|revision-69|revision-70|revision-71|revision-72|all]`;
         default `all`.
Spec:    docs/implementation_plan_version_2.md#S1.10b; docs/archive/implementation_plan_version_2_stage_3.md (S3.24)
Tests:   tests/test_record_changes.py::test_s1_10b_changes_page_is_current,
         tests/test_record_changes.py::test_s1_10b_both_pages_read_their_refs,
         tests/test_record_changes.py::test_s1_10b_a_changed_verdict_and_a_moved_effect_are_listed,
         tests/test_record_changes.py::test_s1_10b_every_field_is_compared,
         tests/test_record_changes.py::test_s1_10b_every_generated_record_is_compared_or_listed_as_not
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.record_json import record_json  # noqa: E402

TAG = "version-1"
STAGE_1_REGENERATION = "7aa9fc5"  # "build: version 2 stage 1 step 7 — one regeneration", 2026-10-19
REVISION_38 = "9ebf327"  # stage 3 step 5, 2026-10-25: the records as revision 36 and 38 left them, which D31's batch kept
REVISION_40 = "1ca9bb4"  # 2026-10-28: the records as revision 39's regeneration and step 11's sweep left them
REVISION_42 = "c9b9b0c"  # 2026-10-29: the records as revision 41's regeneration and its stage-end sweep (T-159) left them
REVISION_43_END = "64512b6"  # 2026-10-31: the records as revision 43's regeneration and its stage-end sweep (T-167) left them
REVISION_46_END = "02ea189"  # 2026-11-02: the records as revision 44's regeneration, its sweep and revision 46 left them
REVISION_54_END = "a694e78"  # 2026-11-08: the records as revision 47's regeneration, its sweep (T-181) and revision 54 left them
REVISION_57_START = "3d84065"  # 2026-11-10: the records as revision 55's regeneration left them, which revisions 56 and 57 did not move
REVISION_59_START = "7c0b63f"  # 2026-11-12: the records as revision 57's regeneration, its audit and its sweep left them, which revisions 58 and 59 did not move
REVISION_61_START = "66ba6f3"  # 2026-11-14: the records as revision 59's regeneration and its stage-end sweep left them, which revision 60 did not move
REVISION_62_START = "d7fba85"  # 2026-11-14: the records as revision 61's regeneration left them
REVISION_63_START = "57c80f9"  # 2026-11-16: the records as revision 62's regeneration left them (T-253 moved none)
REVISION_64_START = "ebbaeca"  # 2026-11-17: the records as revision 63's regeneration left them (revision 64's build)
REVISION_66_START = "0359119"  # 2026-11-20: the records as revision 64's regeneration left them (revision 65 had none)
REVISION_67_START = "41b14c3"  # 2026-11-21: the records as revision 66's regeneration left them (revision 67's build)
REVISION_68_START = "dd7b4d6"  # 2026-11-23: the records as revision 67's regeneration left them (revision 68's build)
REVISION_69_START = "16e07e0"  # 2026-11-25: the records as revision 68's regeneration left them (revision 69's build)
REVISION_72_START = "d349256"  # 2026-11-28: the records as revision 71's regeneration left them (revision 72's build)
REVISION_71_START = "55f789d"  # 2026-11-26: the records as revision 70's regeneration left them (revision 71's build)
REVISION_70_START = "0b95abf"  # 2026-11-25: the records as revision 69's regeneration left them (revision 70's build)
OUT = REPO / "docs" / "archive" / "version_2_stage_1_changes.md"


@dataclass(frozen=True)
class Page:
    """One comparison: the records at ``then`` (a git ref) against the records at ``now`` (a git ref, or the working
    tree when None), written to ``out``."""
    then: str
    now: str | None
    out: Path
    title: str
    intro: tuple[str, ...]
    then_label: str  # how the earlier side is named in the page's prose ("the tag", "stage 1")


STAGE_1 = Page(
    TAG, STAGE_1_REGENERATION, OUT, "Version 2 stage 1: what changed in the records",
    (f"Generated by `tools/record_changes.py`; do not edit. Each generated record at the tag `{TAG}` against the",
     f"record as committed at stage 1's one regeneration, commit `{STAGE_1_REGENERATION}` (2026-10-19;",
     "`docs/implementation_plan_version_2.md` §1.6, S1.10b); both sides are read from git, so this page is frozen",
     "(T-028). Stage 1 changed no rule; a changed verdict here is a **measured change**, reported to the owner, not a"),
    "the tag")
REVISION_36 = Page(
    STAGE_1_REGENERATION, REVISION_38, REPO / "docs" / "archive" / "version_2_revision_36_changes.md",
    "Spec revision 36: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at stage 1's",
     f"regeneration, commit `{STAGE_1_REGENERATION}` (2026-10-19; stage 1 changed no verdict against the tag `{TAG}`,",
     "so this is also the change against version 1), against the record after revision 36's one regeneration",
     "(version 2 group G and the Holmes–Rahe event sizes, 2026-10-22), read at commit",
     f"`{REVISION_38}`, the last before revision 39's regeneration moved the records; both sides are read from git,",
     "so this page is frozen. Revision 36 changed rules, so a",
     "changed verdict here is a **new result under a new rule**, reported beside version 1's verdict and never in its",
     "place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "stage 1")
REVISION_39 = Page(
    REVISION_38, REVISION_40, REPO / "docs" / "archive" / "version_2_revision_39_changes.md",
    "Spec revision 39: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_38}` (2026-10-25: the records of revision 36's regeneration, which revisions 37 and 38 left as they",
     "were and stage 3's open batch kept, D31), against the record as committed now, after revision 39's one",
     "regeneration (version 2 stage 3, plan step 10: groups C, F and A, T-130 and T-014, built at steps 6–9 on",
     "2026-10-25–26), read at commit",
     f"`{REVISION_40}`, the last before revision 41's regeneration moved the records; both sides are read from git,",
     "so this page is frozen. Revision 39 changed rules, so a changed verdict here is a **new result under a new rule**,",
     "reported beside revision 38's and version 1's verdicts and never in their place (`M11.F`); a premise passing",
     "is never a finding (`M11.5`). It is not a"),
    "revision 38")
REVISION_41 = Page(
    REVISION_40, REVISION_42, REPO / "docs" / "archive" / "version_2_revision_41_changes.md",
    "Spec revision 41: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_40}` (2026-10-28: the records of revision 39's regeneration, which revision 40 left as they were),",
     "against the record after revision 41's one regeneration (the stage 3 milestone review's",
     "triage batch, 2026-10-28: T-131 (b), T-133 (b), T-145 (a), T-146, T-147, T-149), read at commit",
     f"`{REVISION_42}`, the last before revision 43's regeneration moved the records; both sides are read from git,",
     "so this page is frozen. Revision 41 changed rules, so",
     "a changed verdict here is a **new result under a new rule**, reported beside revision 40's and version 1's",
     "verdicts and never in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 40")
REVISION_43 = Page(
    REVISION_42, REVISION_43_END, REPO / "docs" / "archive" / "version_2_revision_43_changes.md",
    "Spec revision 43: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_42}` (2026-10-29: the records of revision 41's regeneration, which revision 42 left as they were),",
     "against the record after revision 43's one regeneration (the version 2 definition batch,",
     "2026-10-29: T-123, T-163, and the Phase D mutants of T-120, T-121, T-162 and `M11.C.17`; Claude's",
     f"recommendations, approved by the owner 2026-10-31), read at commit `{REVISION_43_END}`, the last before",
     "revision 44's regeneration moved the records; both sides are read from git, so this page is frozen. Revision 43",
     "changed rules, so",
     "a changed verdict here is a **new result under a new rule**, reported beside revision 42's and version 1's",
     "verdicts and never in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 42")
REVISION_44 = Page(
    REVISION_43_END, REVISION_46_END, REPO / "docs" / "archive" / "version_2_revision_44_changes.md",
    "Spec revision 44: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_43_END}` (2026-10-31: the records of revision 43's regeneration and its stage-end sweep, T-167),",
     "against the record after revision 44's one regeneration (the owner's D4 and D5 of",
     "2026-10-31: T-161 (b), `M11.C.21`'s scripted acts end at `t0` in both arms; T-165, `M5.D.5`'s pull-up does not",
     f"apply to an external mover), read at commit `{REVISION_46_END}`, the last before revision 47's regeneration",
     "moved the records; both sides are read from git, so this page is frozen. Those records also hold what came",
     "after on the same engine, with no regeneration: T-173's two `M11.C.34` mutants (spec revision 46, 2026-11-01)",
     "are the Phase D mutation record's rows only there, and are not revision 44's. Revision 44 changed rules, so",
     "a changed verdict here is a **new result under a new rule**, reported beside revision 43's and version 1's",
     "verdicts and never in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 43")
REVISION_47 = Page(
    REVISION_46_END, REVISION_54_END, REPO / "docs" / "archive" / "version_2_revision_47_changes.md",
    "Spec revision 47: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_46_END}` (2026-11-02: the records of revision 44's regeneration and its stage-end sweep, with",
     "revision 46's two `M11.C.34` mutants), against the record as committed now, after revision 47's one",
     "regeneration (T-179, the owner's option (a) of 2026-11-02: `M11.C.48`'s readout leaves a first cutoff on a tie",
     "with no contact by its week out of both arms and counts it; T-177, a sentence in `config/bowen/constants.md`).",
     "Revision 47 changed a readout, so a changed verdict here is a **new result under a new reading**, reported",
     "beside revision 46's and version 1's verdicts and never in their place (`M11.F`); a premise passing is never a",
     "finding (`M11.5`). It is not a"),
    "revision 46")
REVISION_55 = Page(
    REVISION_54_END, REVISION_57_START, REPO / "docs" / "archive" / "version_3_revision_55_changes.md",
    "Spec revision 55: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_54_END}` (2026-11-08: the records of revision 47's regeneration, its sweep (T-181) and the emergence",
     "audit, as revision 54 left them), against the record after revision 55's one regeneration",
     "(T-202: the social cues, every rule behind `social_cues_enabled`, which is off by default), read at commit",
     f"`{REVISION_57_START}`, the last before revision 57's regeneration moved the records; both sides are read from",
     "git, so this page is frozen. With the switch off",
     "no existing run can change, so an existing row whose verdict or numbers moved here is a defect; the rows of",
     "`M11.C.50` to `M11.C.55` and their mutants are new, run with the switch on, and are composites (`M11.5`): a",
     "pass or a fail is a finding, reported beside the earlier verdicts and never in their place (`M11.F`). It is",
     "not a"),
    "revision 54")
REVISION_57 = Page(
    REVISION_57_START, REVISION_59_START, REPO / "docs" / "archive" / "version_3_revision_57_changes.md",
    "Spec revision 57: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_57_START}` (2026-11-10: the records of revision 55's regeneration, which revisions 56 and 57 left",
     "as they were), against the record after revision 57's one regeneration (the version 2",
     f"definition plan's step 4), read at commit `{REVISION_59_START}`, the last before revision 59's regeneration",
     "moved the records; both sides are read from git, so this page is frozen. Revision 57 changed two criteria's",
     "readings, each decided by the owner on",
     "2026-11-09: `M11.C.48`'s baseline reads only uncut ties acted on by as many of their members as the cut tie,",
     "with a fourth exit for a first cutoff that has no such tie (T-185, the owner's Q3 (a)); and `M11.C.55` compares",
     "its relief predictor with the supply before the window and with the run's own chance, not with birth order, and",
     "reads the relief `relief_lead_weeks` (52) before the window rather than at its start (T-206). `M11.C.48` runs",
     "with `social_cues_enabled` off, so its rows here are the same criterion read a new way; `M11.C.55` runs with the",
     "switch on. A changed verdict is therefore a **new result under a new reading**, reported beside revision 55's",
     "and version 1's verdicts and never in their place (`M11.F`); a premise passing is never a finding (`M11.5`).",
     "It is not a"),
    "revision 55")
REVISION_59 = Page(
    REVISION_59_START, REVISION_61_START, REPO / "docs" / "archive" / "version_3_revision_59_changes.md",
    "Spec revision 59: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_59_START}` (2026-11-12: the records of revision 57's regeneration, its emergence audit and its",
     "stage-end sweep, which revisions 58 and 59 left as they were), against the record after revision 59's one",
     f"regeneration (T-001 step 4) and its stage-end sweep, read at commit `{REVISION_61_START}`, the last before",
     "revision 61's regeneration moved the records; both sides are read from git, so this page is frozen. Revision 59 is the engine batch of the whole-repo review of",
     "2026-11-11 (`docs/plan_engine_batch_2026-11-12.md`): it changed rules (among them `M5.D.3`, `M5.D.6`,",
     "`M5.D.9`, `M5.C.1`, `M6.4`) and the verdict's own fields (`M11.1f`: each arm's own required moves, every",
     "count an arm records, each readout's share of differing pairs), and added two mutants (T-237). A changed",
     "verdict is therefore a **new result under new rules**, reported beside revision 57's and version 1's verdicts",
     "and never in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 57")
REVISION_61 = Page(
    REVISION_61_START, REVISION_62_START, REPO / "docs" / "archive" / "version_3_revision_61_changes.md",
    "Spec revision 61: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_61_START}` (2026-11-14: the records of revision 59's regeneration and its stage-end sweep, which",
     f"revision 60 left as they were), against the record after revision 61's one regeneration, read at commit `{REVISION_62_START}`, the last before revision 62's regeneration moved the records; both sides are read from git, so this page is frozen.",
     "Revision 61 (T-243 and the rest of T-004) changed rules: a self-directed rise converts borrowed pseudo-self",
     "(`M1.A.5c`), the loaded-tie gate and the demand share read perspective on that tie (`M1.A.18d`), and every",
     "belief write is its own log record (`M16.A.5`). A changed verdict is therefore a **new result under new",
     "rules**, reported beside revision 59's and version 1's verdicts and never in their place (`M11.F`); a premise",
     "passing is never a finding (`M11.5`). It is not a"),
    "revision 59")
REVISION_62 = Page(
    REVISION_62_START, REVISION_63_START, REPO / "docs" / "archive" / "version_3_revision_62_changes.md",
    "Spec revision 62: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_62_START}` (2026-11-14: the records of revision 61's regeneration), against the record after",
     f"revision 62's one regeneration (T-247 and T-248), read at commit `{REVISION_63_START}`, the last before revision 63's regeneration moved the records; both sides are read from git, so this page is frozen. Revision 62 changed rules: a",
     "conversion of borrowed pseudo-self (`M1.A.5c`) lowers the lenders' lent pseudo-self by the same amount, their",
     "functional level unchanged, and an entrant's resting tie beliefs are logged (`M16.A.5`). A changed verdict is",
     "therefore a **new result under new rules**, reported beside revision 61's and version 1's verdicts and never",
     "in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 61")
REVISION_63 = Page(
    REVISION_63_START, REVISION_64_START, REPO / "docs" / "archive" / "version_3_revision_63_changes.md",
    "Spec revision 63: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_63_START}` (2026-11-16: the records of revision 62's regeneration), against the record as",
     f"read at commit `{REVISION_64_START}`, the last before revision 64's regeneration moved the records, after revision 63's one regeneration (T-254); both sides are read from git, so this page is frozen. Revision 63 changed no rule: `M11.C.10` and its",
     "family-of-origin variant run 600 seeds instead of 200 (the owner, 2026-11-16), and the engine hash moved with",
     "`config/bowen/criteria.md`, so every record was rerun; a row other than theirs should not move. A changed",
     "verdict is reported beside revision 62's and version 1's verdicts and never in their place (`M11.F`); a",
     "premise passing is never a finding (`M11.5`). It is not a"),
    "revision 62")
REVISION_64 = Page(
    REVISION_64_START, REVISION_66_START, REPO / "docs" / "archive" / "version_3_revision_64_changes.md",
    "Spec revision 64: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_64_START}` (2026-11-17: the records of revision 63's regeneration), against the record as",
     f"read at commit `{REVISION_66_START}`, the last before revision 66's regeneration moved the records, after revision 64's one regeneration (engine batch E1); both sides are read from git, so this page is frozen. Revision 64 changed one rule's input",
     "(`M4.C.1d`: the sender's appraisal of returned contact reads neither the event's sign nor attention), moved the",
     "coach's side onto its own constant at the same value, and added and removed log records; the engine hash moved,",
     "so every record was rerun. A changed verdict is reported beside revision 63's and version 1's verdicts and never",
     "in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 63")
REVISION_66 = Page(
    REVISION_66_START, REVISION_67_START, REPO / "docs" / "archive" / "version_3_revision_66_changes.md",
    "Spec revision 66: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_66_START}` (2026-11-20: the records of revision 64's regeneration; revision 65 had none), against the",
     f"record as read at commit `{REVISION_67_START}`, the last before revision 67's regeneration moved the records, after revision 66's one regeneration (T-258); both sides are read from git, so this page is frozen. Revision 66 is revision 65's engine batch",
     "with extra reactive acts under anxiety (`M4.D.3c`), CONFLICT consuming capacity (`M4.D.3d`) and scripted divorce",
     "(`M7.C.1m`); the engine hash moved, so every record was rerun. A changed verdict is a new result under new rules,",
     "reported beside revision 64's and version 1's verdicts and never in their place (`M11.F`); a premise passing is",
     "never a finding (`M11.5`). It is not a"),
    "revision 64")
REVISION_67 = Page(
    REVISION_67_START, REVISION_68_START, REPO / "docs" / "archive" / "version_3_revision_67_changes.md",
    "Spec revision 67: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_67_START}` (2026-11-21: the records of revision 66's regeneration), against the record as read at",
     f"commit `{REVISION_68_START}`, the last before revision 68's regeneration moved the records, after revision 67's one regeneration (T-266); both sides are read from git, so this page is frozen. Revision 67 adds conviction to holding an I-position",
     "(`M5.D.3b`), makes a coach's sequence steps wait for session weeks (`M5.D.9b`) and keeps an extra reactive act",
     "toward the sequence's other person automatic (`M5.D.9`); the engine hash moved, so every record was rerun. A",
     "changed verdict is a new result under new rules, reported beside revision 66's and version 1's verdicts and never",
     "in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 66")
REVISION_68 = Page(
    REVISION_68_START, REVISION_69_START, REPO / "docs" / "archive" / "version_3_revision_68_changes.md",
    "Spec revision 68: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_68_START}` (2026-11-23: the records of revision 67's regeneration), against the record as read at",
     f"commit `{REVISION_69_START}`, the last before revision 69's regeneration moved the records, after revision 68's one regeneration (T-268); both sides are read from git, so this page is frozen. Revision 68 makes the act kinds that consume capacity a",
     "config class (`M4.D.3d`), logs the reactive acts drawn but not made (`M4.D.3c`) and refuses a scripted divorce",
     "with a dead spouse or a tie outside the nuclear family (`M7.C.1m`); the engine hash moved, so every record was",
     "rerun. A changed verdict is a new result under new rules, reported beside revision 67's and version 1's verdicts",
     "and never in their place (`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 67")
REVISION_69 = Page(
    REVISION_69_START, REVISION_70_START, REPO / "docs" / "archive" / "version_3_revision_69_changes.md",
    "Spec revision 69: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_69_START}` (2026-11-25: the records of revision 68's regeneration), against the record as read at",
     f"commit `{REVISION_70_START}`, the last before revision 70's build, after revision 69's one regeneration (T-294); both sides are read from git, so this page is frozen. Revision 69 builds a scripted divorce in its own week from the",
     "run's state and drops one whose spouse has died (`M7.C.1m`); no run schedules a divorce, but the engine hash",
     "moved, so every record was rerun. A changed verdict is a new result under new rules, reported beside revision",
     "68's and version 1's verdicts and never in their place (`M11.F`); a premise passing is never a finding",
     "(`M11.5`). It is not a"),
    "revision 68")
REVISION_70 = Page(
    REVISION_70_START, REVISION_71_START, REPO / "docs" / "archive" / "version_3_revision_70_changes.md",
    "Spec revision 70: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_70_START}` (2026-11-25: the records of revision 69's regeneration), against the record as read at",
     f"commit `{REVISION_71_START}`, after revision 70's one regeneration (T-296); both sides are read from git, so this page is frozen. Revision 70 changes `M11.C.7`'s sided arm (T-019), reruns a",
     "criterion whose interval reaches its limit at 200 seeds (T-018), adds `M11.C.52[by channel]` (T-209) and two",
     "mutants (T-077); the engine hash moved, so every record was rerun under the run mix of T-299",
     "(`docs/review/2026-11-26_short_rerun_test.md`): `docs/phase_d2_ensemble_record.md` and",
     "`docs/phase_d_mutation_record.md` ran at 0.2 of their seeds (`--seed-fraction 0.2`), every other record at full",
     "seeds, and the emergence audit waits for the milestone run. A verdict from a record at 0.2 is the short run's;",
     "a move whose intervals overlap is borderline and waits for the milestone run at full seeds. A changed verdict is",
     "a new result under new rules, reported beside revision 69's and version 1's verdicts and never in their place",
     "(`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 69")
REVISION_71 = Page(
    REVISION_71_START, REVISION_72_START, REPO / "docs" / "archive" / "version_3_revision_71_changes.md",
    "Spec revision 71: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_71_START}` (2026-11-26: the records of revision 70's regeneration), against the record as read at",
     f"commit `{REVISION_72_START}`, after revision 71's one regeneration (T-297); both sides are read from git, so this page is frozen. Revision 71 stops a sided coach's `CUTOFF` from lending and a",
     "retired coach's move in flight from lending or landing (`M1.E.7e`), and the two mutation records rerun a",
     "near-limit row at 200 seeds (`M17.A.1`); the engine hash moved, so every record was rerun under the run mix of",
     "T-299: `docs/phase_d2_ensemble_record.md` and `docs/phase_d_mutation_record.md` ran at 0.2 of their seeds",
     "(`--seed-fraction 0.2`), every other record at full seeds, and the emergence audit waits for the milestone run.",
     "A move whose intervals overlap is borderline and waits for the milestone run at full seeds. A changed verdict is",
     "a new result under new rules, reported beside revision 70's and version 1's verdicts and never in their place",
     "(`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 70")
REVISION_72 = Page(
    REVISION_72_START, None, REPO / "docs" / "version_3_revision_72_changes.md",
    "Spec revision 72: what changed in the records",
    ("Generated by `tools/record_changes.py`; do not edit. Each generated record as committed at",
     f"`{REVISION_72_START}` (2026-11-28: the records of revision 71's regeneration), against the record as committed",
     "now, after revision 72's one regeneration, the milestone run (T-300). Revision 72 stops a retired coach's move",
     "in flight from making any effect of its own (`M1.E.7e`) and a seed fraction from scaling a criterion that fixes",
     "its own seeds (`M17.A.1`); the engine hash moved, so every record was rerun at full seeds, with the emergence",
     "audit. `docs/phase_d2_ensemble_record.md` and `docs/phase_d_mutation_record.md` ran at 0.2 of their seeds at",
     "revision 71, so their moves here are the full-seed reading of that short run's. A changed verdict is",
     "a new result under new rules, reported beside revision 71's and version 1's verdicts and never in their place",
     "(`M11.F`); a premise passing is never a finding (`M11.5`). It is not a"),
    "revision 71")
PAGES = {"stage-1": STAGE_1, "revision-36": REVISION_36, "revision-39": REVISION_39, "revision-41": REVISION_41,
         "revision-43": REVISION_43, "revision-44": REVISION_44, "revision-47": REVISION_47,
         "revision-55": REVISION_55, "revision-57": REVISION_57, "revision-59": REVISION_59,
         "revision-61": REVISION_61, "revision-62": REVISION_62, "revision-63": REVISION_63,
         "revision-64": REVISION_64, "revision-66": REVISION_66,
         "revision-67": REVISION_67, "revision-68": REVISION_68,
         "revision-69": REVISION_69, "revision-70": REVISION_70, "revision-71": REVISION_71,
         "revision-72": REVISION_72}
# the tag's Phase D mutation record spells its hash line engine_hash; the current one, phase_d_mutation_hash (T-124)
HASH_LINE = re.compile(r"^(?:code_hash|engine_hash|phase_d_mutation_hash): ([0-9a-f]{64})$", re.M)


@dataclass(frozen=True)
class Record:
    path: str
    unit: str  # what one row is
    fields: tuple[str, ...]  # the row's key
    verdict: str | None  # the verdict field; None: a record of values with no verdict (compared value by value)
    # At the tag the D2 record printed `Criterion.id`, so a variant shared its criterion's key or had none of its own
    # (S1.7b fixed this): its rows are matched by position, each to a current key that names the same criterion.
    positional: bool = False


# A criterion's verdict is its outcome; a mutant's is whether the criterion caught it (`result`); a sweep setting's
# is the criterion's outcome under it.
RECORDS = (
    Record("docs/phase_c_ensemble_record.md", "criterion", ("criterion",), "outcome"),
    Record("docs/phase_d_ensemble_record.md", "criterion", ("criterion",), "outcome"),
    Record("docs/phase_d2_ensemble_record.md", "criterion", ("criterion",), "outcome", positional=True),
    Record("docs/phase_c_mutation_record.md", "mutant", ("mutant", "criterion"), "result"),
    Record("docs/phase_d_mutation_record.md", "mutant", ("mutant", "criterion"), "result"),
    Record("docs/phase_c_sweep_record.md", "setting", ("setting", "criterion"), "outcome"),
    Record("docs/phase_c_level_occupancy.md", "variant", ("variant", "arm"), None),
)
NOT_COMPARED = (
    # ``{ref}`` is the page's earlier git ref, ``{side}`` how its prose names that side ("the tag", "stage 1").
    ("docs/phase_c_diagnostic_record.md", "it has no machine-readable block; "
     "`git diff {ref} -- docs/phase_c_diagnostic_record.md` shows what changed"),
    ("docs/review/phase_c_trace_seed7.md, docs/review/phase_c_chart_seed7.html", "one seed's run, rendered; S1.7a "
     "adds lock-in release rows by design, so `git diff {ref}` on them shows that and any change of trajectory"),
    ("docs/review/phase_b_trace_seed7.md, docs/review/phase_b_trace_seed7_nadia.md", "Phase B's seed-7 traces, "
     "rendered at Phase B's close (`3132c69`) and not regenerated since, so they are {side}'s"),
    ("docs/phase_c_completion_report.md §11", "generated from the Phase C records compared here (`tools/c16_report.py`)"),
    ("docs/spec_coverage.md", "generated from the tests and the ensemble and mutation records compared here"),
    ("docs/STATUS.md", "generated by `tools/status.py` from the spec, its index, the revision log and the records "
     "compared here (T-225, 2026-11-11); it holds no result of its own"),
    ("docs/phase_b_mutation_record.md", "the record of Phase B's close at commit `3132c69`, frozen (plan D5) and not "
     "regenerated, so it is {side}'s apart from the status line stage 1 added; `tools/mutation_gate.py` refuses to "
     "rewrite it"),
    ("docs/version_2_sweep_record.md, docs/version_2_status.md", "stage 2's pages, new at revision 37 and generated "
     "from the records compared here (the status page) and from the stage 2 sweep's own cache (the sweep record, "
     "`tools/version_2_sweep.py`), which has no earlier version at {side}"),
    ("docs/sensitivity_distance_triangle.md", "T-236's sensitivity grid, new on 2026-11-13 and rendered from its own "
     "cache (`tools/sensitivity_grid.py`); a measurement, not a record compared here; nothing at {side} to compare"),
    ("docs/dominant_constant_proposals.md", "T-077 (c)'s proposals (`M17.E.2`), new at revision 71 and derived from the "
     "sweep record and the T-236 grid (`tools/dominant_constant.py`); proposals for the owner, not a record compared "
     "here; nothing at {side} to compare"),
    ("docs/emergence_audit_record.md", "the emergence audit (`M11.1g`), new at spec revision 48 and rendered from its own cache (`tools/emergence_audit.py`); nothing at {side} to compare"),
    ("docs/review/group_g_readout.md", "revision 36's before-and-after measurement on 20 seeds "
     "(`tools/group_g_readout.py`), new at revision 36: its \"before\" section is the earlier engine's, kept as "
     "measured, and its \"after\" section the regenerated engine's; nothing at {side} to compare"),
    ("docs/review/stage_3_projection_trace.md, docs/review/stage_3_iposition_probe.md, "
     "docs/review/stage_3_t130_event_sizes.md, docs/review/stage_3_displaced_coping_probe.md", "stage 3's measurements "
     "before any rule changed (step 2's trace and probe and step 3's displaced coping probe, "
     "`tools/stage_3_projection_trace.py`, `tools/stage_3_iposition_probe.py` and "
     "`tools/stage_3_displaced_coping_probe.py`, in no record's hash) and step 1's T-130 comparison, new in stage 3; "
     "nothing at {side} to compare"),
    ("docs/review/stage_3_unit_mutation_gate.md, docs/review/stage_3_step_7_criteria.md, "
     "docs/review/stage_3_step_7_c2_mutants.md, docs/review/stage_3_step_8_criteria.md, "
     "docs/review/stage_3_step_9_criteria.md",
     "stage 3's measurements between the open batch's commits (D31): "
     "the unit mutation proofs (`tools/mutation_gate.py`) and steps 7's to 9's targeted criteria and mutant runs "
     "(`tools/stage_3_targeted_run.py`), new in stage 3; nothing at {side} to compare"),
    ("docs/review/social_cues_unit_mutation_gate.md", "spec revision 55's unit mutation proofs for the social cues "
     "(`tools/mutation_gate.py`, T-202), measured before the regeneration and new at revision 55; nothing at {side} to "
     "compare"),
    ("docs/version_1_status.md", "version 1's status page, frozen at the tag: "
     "`tests/test_version_1_status.py` checks that it is the tag's, byte for byte"),
    ("docs/review/phase_c_famdiag_seed7.json", "the seed-7 run as a family diagram (`tools/famdiag_export.py`); "
     "{famdiag}"),
    ("docs/review/t176_negative_run_trace.md", "T-176's trace of `M11.C.48`, after the tag "
     "(`tools/t176_negative_run_trace.py`, in no record's hash); nothing at {side} to compare"),
    ("docs/review/2026-11-09_sc_pass_probes.md, "
     "docs/review/sc_pass_probes/c52_recorded.jsonl, "
     "docs/review/sc_pass_probes/c52_recorded_mutant.jsonl, "
     "docs/review/sc_pass_probes/c52_equal.jsonl, "
     "docs/review/sc_pass_probes/c52_equal_mutant.jsonl, "
     "docs/review/sc_pass_probes/c52_off.jsonl, "
     "docs/review/sc_pass_probes/c55_recorded.jsonl, "
     "docs/review/sc_pass_probes/c55_off.jsonl",
     "T-206's and T-208's probes of `M11.C.52` and `M11.C.55`, after "
     "revision 55, and their per-seed rows (`tools/sc_pass_probe.py`, in no record's hash); nothing at {side} to compare"),
    ("docs/review/2026-11-10_revisions_51_55_review_prep.md", "the review prep for spec revisions 51 to 55, "
     "written from the documents and the committed records and deciding nothing (2026-11-10); it runs nothing, "
     "so there is no result of its own to compare"),
    ("docs/review/2026-11-15_t253_seed_blocks.md, docs/review/t253_seed_blocks.json",
     "T-253's seed blocks of `M11.C.7[joint over one spouse]` and `M11.C.10` on revisions 61 and 62 and their "
     "per-seed values (`tools/t253_seed_blocks.py`, in no record's hash); nothing at {side} to compare"),
    ("docs/review/2026-11-21_t264_seed_blocks.md, docs/review/t264_seed_blocks.json",
     "T-264's fresh seed blocks of revision 66's borderline verdict moves on revisions 64 and 66 and their per-seed "
     "values (`tools/t264_seed_blocks.py`, in no record's hash); nothing at {side} to compare"),
    ("docs/review/2026-11-22_t267_seed_blocks.md, docs/review/t267_seed_blocks.json",
     "T-267's fresh seed blocks of revision 67's borderline verdict moves, two surviving mutants and three sweep "
     "settings on revisions 66 and 67 and their per-seed values (`tools/t267_seed_blocks.py`, in no record's hash); "
     "nothing at {side} to compare"),
    ("docs/review/2026-11-23_t257_seed_blocks.md, docs/review/t257_seed_blocks.json",
     "T-257's seed blocks of `M5.D.3`'s abort-before-hold test on revision 67 and their per-seed counts "
     "(`tools/t257_seed_blocks.py`, in no record's hash); nothing at {side} to compare"),
    ("docs/review/2026-11-26_short_rerun_test.md, docs/review/2026-11-26_short_rerun_test.json",
     "T-299's short rerun of revisions 64 and 66 at a fifth of the seeds in scratch checkouts, and the rows it read "
     "(`tools/short_rerun.py`, in no record's hash); nothing at {side} to compare"),
    ("docs/review/2026-11-21_t259_conviction_predictions.json",
     "T-259's registered predictions P1–P5 for revision 67, run once on Mac Mini1 before any constant was tuned "
     "(`tools/t259_conviction_predictions.py`, in no record's hash); nothing at {side} to compare"),
)
# A not-compared entry whose reason differs by the page's earlier side: path -> {earlier ref: why}. A page whose ref is
# not named takes the entry's reason in NOT_COMPARED.
BY_SIDE = {
    "docs/emergence_audit_record.md": {
        REVISION_54_END: "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) and not "
                         "rerun on revision 55's engine (D4 of `docs/archive/plan_t202_social_cues.md`): it is {side}'s, and its "
                         "is-current test is a strict expected failure until the stage end or the owner's decision on "
                         "the switch's default",
        REVISION_57_START: "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) "
                           "and not rerun on revision 57's engine: by the owner's Q7 of 2026-11-09 it reruns after "
                           "this regeneration (the version 2 definition plan's step 5), so it is {side}'s, and its "
                           "record-current test and its scope test are strict expected failures until then",
        REVISION_59_START: "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) "
                           "and rerun on revision 59's engine by this regeneration (T-001 step 4); it has no "
                           "machine-readable verdicts this tool compares, so `git diff {ref}` on it shows what moved",
        REVISION_61_START: "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) "
                           "and rerun on revision 61's engine by this regeneration; it has no machine-readable "
                           "verdicts this tool compares, so `git diff {ref}` on it shows what moved",
        REVISION_62_START: "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) "
                           "and rerun on revision 62's engine by this regeneration; it has no machine-readable "
                           "verdicts this tool compares, so `git diff {ref}` on it shows what moved",
    },
    "docs/version_2_sweep_record.md, docs/version_2_status.md": {
        REVISION_38: "the status page is generated from the records compared here (`tools/version_2_status.py`); "
                     "the sweep record is rendered from its own cache (`tools/version_2_sweep.py`) and was rerun by "
                     "stage 3's stage-end sweep (plan step 11, D17) on the engine of steps 6 to 9, drawing the named "
                     "ratio in place of `tie_wear_rate` where it enters, so its results are not {side}'s; "
                     "`git diff {ref}` on it shows "
                     "each criterion's held fraction then and now",
        REVISION_40: "the status page is generated from the records compared here (`tools/version_2_status.py`); "
                     "the sweep record is rendered from its own cache (`tools/version_2_sweep.py`) and was rerun "
                     "on revision 41's engine by the stage-end sweep, split across both Macs (T-159), so its results "
                     "are not {side}'s; `git diff {ref}` on it shows each criterion's held fraction, or its refusal "
                     "at the rerun (`M17.A.1`), then and now",
        REVISION_42: "the status page is generated from the records compared here (`tools/version_2_status.py`); "
                     "the sweep record is rendered from its own cache (`tools/version_2_sweep.py`) and is rerun on "
                     "revision 43's engine by its stage-end sweep, so its results are not {side}'s; `git diff {ref}` "
                     "on it shows each criterion's held fraction then and now",
        REVISION_43_END: "the status page is generated from the records compared here (`tools/version_2_status.py`); "
                         "the sweep record is rendered from its own cache (`tools/version_2_sweep.py`) and is rerun "
                         "on revision 44's engine by its stage-end sweep, so its results are not {side}'s; "
                         "`git diff {ref}` on it shows each criterion's held fraction then and now",
        REVISION_46_END: "the status page is generated from the records compared here (`tools/version_2_status.py`); "
                         "the sweep record is rendered from its own cache (`tools/version_2_sweep.py`); only "
                         "`M11.C.48`'s two keys were run on revision 47's engine, into the cache (`--criteria`, the "
                         "owner 2026-11-03), so the record cannot render and is revision 46's until the full sweep "
                         "reruns (T-181)",
        REVISION_54_END: "the status page is generated from the records compared here (`tools/version_2_status.py`); "
                         "the sweep record is rendered from its own cache (`tools/version_2_sweep.py`) and is not rerun "
                         "on revision 55's engine (D4 of `docs/archive/plan_t202_social_cues.md`): it is {side}'s, and its "
                         "is-current test is a strict expected failure until the stage end or the owner's decision on "
                         "the switch's default",
        REVISION_57_START: "the status page is generated from the records compared here "
                           "(`tools/version_2_status.py`); the sweep record is rendered from its own cache "
                           "(`tools/version_2_sweep.py`) and is not rerun on revision 57's engine, which is the "
                           "stage-end sweep (the version 2 definition plan's step 7): it is {side}'s, and its "
                           "record-current test is a strict expected failure until then",
        REVISION_59_START: "the status page is generated from the records compared here "
                           "(`tools/version_2_status.py`); the sweep record is rendered from its own cache "
                           "(`tools/version_2_sweep.py`) and was rerun on revision 59's engine by the stage-end "
                           "sweep, split across both Macs, so its results are not {side}'s; `git diff {ref}` on it "
                           "shows each criterion's held fraction then and now",
        REVISION_61_START: "the status page is generated from the records compared here "
                           "(`tools/version_2_status.py`); the sweep record is rendered from its own cache "
                           "(`tools/version_2_sweep.py`) and is not rerun on revision 61's engine, which is the "
                           "stage-end sweep: it is {side}'s, and its record-current test is a strict expected "
                           "failure until then",
        REVISION_62_START: "the status page is generated from the records compared here "
                           "(`tools/version_2_status.py`); the sweep record is rendered from its own cache "
                           "(`tools/version_2_sweep.py`) and is not rerun on revision 62's engine, which is the "
                           "stage-end sweep: it is {side}'s, and its record-current test is a strict expected "
                           "failure until then",
    },
    "docs/review/group_g_readout.md": {
        REVISION_38: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                     "\"before\" section is the engine before revision 36, kept as measured, and its \"after\" section "
                     "is regenerated on each later engine, so `git diff {ref}` on it shows what revision 39 moved",
        REVISION_40: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                     "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows what "
                     "revision 41 moved",
        REVISION_42: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                     "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows what "
                     "revision 43 moved",
        REVISION_43_END: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                         "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows "
                         "what revision 44 moved",
        REVISION_46_END: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                         "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows "
                         "what revision 47 moved",
        REVISION_54_END: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                         "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows what "
                         "revision 55 moved, which with the social cues off should be its hash line only",
        REVISION_57_START: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                           "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows "
                           "what revision 57 moved",
        REVISION_59_START: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                           "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows "
                           "what revision 59 moved",
        REVISION_61_START: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                           "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows "
                           "what revision 61 moved",
        REVISION_62_START: "revision 36's before-and-after measurement on 20 seeds (`tools/group_g_readout.py`): its "
                           "\"after\" section is regenerated on each later engine, so `git diff {ref}` on it shows "
                           "what revision 61 moved",
    },
    "docs/review/stage_3_projection_trace.md, docs/review/stage_3_iposition_probe.md, "
    "docs/review/stage_3_t130_event_sizes.md, docs/review/stage_3_displaced_coping_probe.md": {
        REVISION_40: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and "
                     "not regenerated, so they are {side}'s",
        REVISION_42: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and "
                     "not regenerated",
        REVISION_43_END: "stage 3's measurements before any rule changed, kept as measured on their steps' engines "
                         "and not regenerated",
        REVISION_46_END: "stage 3's measurements before any rule changed, kept as measured on their steps' engines "
                         "and not regenerated",
        REVISION_54_END: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and not regenerated",
        REVISION_57_START: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and not regenerated",
        REVISION_59_START: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and not regenerated",
        REVISION_61_START: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and not regenerated",
        REVISION_62_START: "stage 3's measurements before any rule changed, kept as measured on their steps' engines and not regenerated",
    },
    "docs/review/stage_3_unit_mutation_gate.md, docs/review/stage_3_step_7_criteria.md, "
    "docs/review/stage_3_step_7_c2_mutants.md, docs/review/stage_3_step_8_criteria.md, "
    "docs/review/stage_3_step_9_criteria.md": {
        REVISION_40: "stage 3's measurements between the open batch's commits (D31), kept as measured on their "
                     "steps' engines and not regenerated, so they are {side}'s",
        REVISION_42: "stage 3's measurements between the open batch's commits (D31), kept as measured on their "
                     "steps' engines and not regenerated",
        REVISION_43_END: "stage 3's measurements between the open batch's commits (D31), kept as measured on their "
                         "steps' engines and not regenerated",
        REVISION_46_END: "stage 3's measurements between the open batch's commits (D31), kept as measured on their "
                         "steps' engines and not regenerated",
        REVISION_54_END: "stage 3's measurements between the open batch's commits (D31), kept as measured on their steps' engines and not regenerated",
        REVISION_57_START: "stage 3's measurements between the open batch's commits (D31), kept as measured on their steps' engines and not regenerated",
        REVISION_59_START: "stage 3's measurements between the open batch's commits (D31), kept as measured on their steps' engines and not regenerated",
        REVISION_61_START: "stage 3's measurements between the open batch's commits (D31), kept as measured on their steps' engines and not regenerated",
        REVISION_62_START: "stage 3's measurements between the open batch's commits (D31), kept as measured on their steps' engines and not regenerated",
    },
    "docs/review/t176_negative_run_trace.md": {
        REVISION_46_END: "T-176's trace of `M11.C.48` (`tools/t176_negative_run_trace.py`, in no record's hash), rerun "
                         "on revision 47's engine with its rows restated to the new readout (T-179), so `git diff "
                         "{ref}` on it shows what the readout changed",
        REVISION_54_END: "T-176's trace of `M11.C.48` (`tools/t176_negative_run_trace.py`, in no record's hash), rerun "
                         "on revision 55's engine with the social cues off, so `git diff {ref}` on it should show "
                         "only its hash line",
        REVISION_57_START: "T-176's trace of `M11.C.48` (`tools/t176_negative_run_trace.py`, in no record's hash), "
                           "rerun on revision 57's engine, whose baseline is matched on the tie's sides (T-185), so "
                           "`git diff {ref}` on it shows what that reading changed",
        REVISION_59_START: "T-176's trace of `M11.C.48` (`tools/t176_negative_run_trace.py`, in no record's hash), "
                           "rerun on revision 59's engine, so `git diff {ref}` on it shows what the engine batch moved",
        REVISION_61_START: "T-176's trace of `M11.C.48` (`tools/t176_negative_run_trace.py`, in no record's hash), "
                           "rerun on revision 61's engine, so `git diff {ref}` on it shows what the batch moved",
        REVISION_62_START: "T-176's trace of `M11.C.48` (`tools/t176_negative_run_trace.py`, in no record's hash), "
                           "rerun on revision 62's engine, so `git diff {ref}` on it shows what the batch moved",
    },
}
FAMDIAG = {
    TAG: "not regenerated in stage 1 because the working copy held the owner's uncommitted edits to it; built from the "
         "current engine on 2026-10-19 and compared with the committed export, it differed only in its note, which "
         "names revision 32 and the tag's config hash",
    STAGE_1_REGENERATION: "regenerated at revision 36 (no uncommitted edits to it stood in the way on 2026-10-23), so "
                          "`git diff 7aa9fc5` on it shows the new illness events and any change of trajectory",
    REVISION_38: "regenerated at each of stage 3's steps and at step 10 (`tools/famdiag_export.py --seed 7`), so "
                 "`git diff 9ebf327` on it shows the change of trajectory under revision 39's rules",
    REVISION_40: "regenerated by revision 41's batch (`tools/famdiag_export.py --seed 7`), so `git diff 1ca9bb4` on it "
                 "shows the change of trajectory under revision 41's rules",
    REVISION_42: "regenerated by revision 43's batch (`tools/famdiag_export.py --seed 7`), so `git diff c9b9b0c` on it "
                 "shows any change of trajectory under revision 43's rules",
    REVISION_43_END: "regenerated by revision 44's batch (`tools/famdiag_export.py --seed 7`), so `git diff 64512b6` "
                     "on it shows any change of trajectory under revision 44's rules",
    REVISION_46_END: "regenerated by revision 47's batch (`tools/famdiag_export.py --seed 7`), so `git diff 02ea189` "
                     "on it shows any change of trajectory; revision 47 changed a readout, not a rule",
    REVISION_54_END: "regenerated by revision 55's batch (`tools/famdiag_export.py --seed 7`), so `git diff a694e78` "
                     "on it shows any change of trajectory; with the social cues off there should be none",
    REVISION_57_START: "regenerated in revision 57's own commit and again by this regeneration "
                       "(`tools/famdiag_export.py --seed 7`), so `git diff 3d84065` on it shows any change of "
                       "trajectory; revision 57 changed two readings, not a rule",
    REVISION_59_START: "regenerated by revision 59's regeneration (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 7c0b63f` on it shows any change of trajectory under revision 59's rules",
    REVISION_61_START: "regenerated by revision 61's regeneration (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 66ba6f3` on it shows any change of trajectory under revision 61's rules",
    REVISION_62_START: "regenerated by revision 62's regeneration (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff d7fba85` on it shows any change of trajectory under revision 62's rules",
    REVISION_63_START: "regenerated by revision 63's regeneration (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 57c80f9` on it shows any change of trajectory; revision 63 changed a criterion's "
                       "seed count, not a rule, so there should be none",
    REVISION_64_START: "regenerated by revision 64's regeneration (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff ebbaeca` on it shows any change of trajectory under revision 64's rules",
    REVISION_66_START: "regenerated by revision 66's regeneration (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 0359119` on it shows any change of trajectory under revision 66's rules",
    REVISION_67_START: "regenerated by revision 67's build (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 41b14c3` on it shows any change of trajectory under revision 67's rules",
    REVISION_68_START: "regenerated by revision 68's build (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff dd7b4d6` on it shows any change of trajectory under revision 68's rules",
    REVISION_69_START: "regenerated by revision 69's build (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 16e07e0` on it shows any change of trajectory under revision 69's rules",
    REVISION_70_START: "regenerated by revision 70's build (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 0b95abf` on it shows any change of trajectory under revision 70's rules",
    REVISION_71_START: "regenerated by revision 71's build (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff 55f789d` on it shows any change of trajectory under revision 71's rules",
    REVISION_72_START: "regenerated by revision 72's build (`tools/famdiag_export.py --seed 7`), so "
                       "`git diff d349256` on it shows any change of trajectory under revision 72's rules",
}
# Revision 63 (T-254) reads every not-compared page as revision 62 did, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_63_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 63's").replace(
            "what revision 61 moved", "what revision 63 moved")
# Revision 64 (engine batch E1) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_64_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 64's").replace(
            "what revision 61 moved", "what revision 64 moved")
# Revision 66 (T-258) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_66_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 66's").replace(
            "what revision 61 moved", "what revision 66 moved")
# Revision 67 (T-266) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_67_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 67's").replace(
            "what revision 61 moved", "what revision 67 moved")
# Revision 68 (T-268) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_68_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 68's").replace(
            "what revision 61 moved", "what revision 68 moved")
# Revision 69 (T-294) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_69_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 69's").replace(
            "what revision 61 moved", "what revision 69 moved")
# Revision 70 (T-296) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_70_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 70's").replace(
            "what revision 61 moved", "what revision 70 moved")
# Revision 71 (T-297) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_71_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 71's").replace(
            "what revision 61 moved", "what revision 71 moved")
# Revision 72 (T-300) reads them the same way, on its own engine.
for _entry in BY_SIDE.values():
    if REVISION_62_START in _entry:
        _entry[REVISION_72_START] = _entry[REVISION_62_START].replace("revision 62's", "revision 72's").replace(
            "what revision 61 moved", "what revision 72 moved")
BY_SIDE["docs/emergence_audit_record.md"][REVISION_72_START] = (
    "the emergence audit (`M11.1g`), rerun at full seeds on revision 72's engine at the milestone run (T-300) and "
    "rendered from its own cache (`tools/emergence_audit.py`); it has no block this tool compares, so "
    "`git diff {ref} -- docs/emergence_audit_record.md` shows what changed")
BY_SIDE["docs/emergence_audit_record.md"][REVISION_71_START] = (
    "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) and not rerun on "
    "revision 71's engine: the run mix of T-299 leaves it for the milestone run, so it is {side}'s, and its "
    "record-current test is a strict expected failure until then")
BY_SIDE["docs/emergence_audit_record.md"][REVISION_70_START] = (
    "the emergence audit (`M11.1g`), rendered from its own cache (`tools/emergence_audit.py`) and not rerun on "
    "revision 70's engine: the run mix of T-299 leaves it for the milestone run, so it is {side}'s, and its "
    "record-current test is a strict expected failure until then")


def not_compared(page: Page) -> list[tuple[str, str]]:
    """The not-compared list with the page's earlier side named in it."""
    return [(path, BY_SIDE.get(path, {}).get(page.then, why).format(ref=page.then, side=page.then_label,
                                                                    famdiag=FAMDIAG[page.then]))
            for path, why in NOT_COMPARED]


def ref_text(ref: str, path: str) -> str:
    """The file at a git ref. A missing ref fails; it is never skipped (CI checks out with fetch-depth 0)."""
    result = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=REPO, capture_output=True, timeout=120)
    if result.returncode != 0:
        raise SystemExit(f"git show {ref}:{path} failed: {result.stderr.decode(errors='replace').strip()} "
                         f"(the ref must be present locally: git fetch --tags, or the full history)")
    return result.stdout.decode("utf-8")


def tag_text(path: str) -> str:
    """The file at the tag `version-1`."""
    return ref_text(TAG, path)


def record_hash(text: str) -> str | None:
    found = HASH_LINE.search(text)
    return found.group(1) if found else None


def _key(row: dict, fields: tuple[str, ...]) -> str:
    return " · ".join(str(row[f]) for f in fields)


def keyed(rows: list[dict], fields: tuple[str, ...]) -> dict[str, dict]:
    out = {}
    for row in rows:
        key = _key(row, fields)
        if key in out:
            raise ValueError(f"key {key!r} twice")
        out[key] = row
    return out


def tag_keyed(then: list[dict], now: list[dict], record: Record, by_position: bool = True) -> dict[str, dict]:
    """The earlier side's rows by the current key: by position for a positional record when the earlier side is the
    tag (``by_position``), each matched only to a current row whose key names the same criterion
    (``M11.C.10[family of origin]`` is ``M11.C.10``'s variant); by key otherwise. A positional record is one whose
    keys at the tag were not the current ones; a later ref (stage 1's regeneration) already has the current keys, so a
    page from it matches by key, and a criterion added since is a row only now (revision 36 added `M11.C.48`)."""
    if not (record.positional and by_position):
        return keyed(then, record.fields)
    if len(then) != len(now):
        raise ValueError(f"{record.path}: {len(then)} rows at the tag and {len(now)} now; stage 1 adds or removes no "
                         "criterion, so the rows cannot be matched by position")
    out = {}
    for i, (old, new) in enumerate(zip(then, now)):
        old_key, new_key = _key(old, record.fields), _key(new, record.fields)
        if new_key.split("[", 1)[0] != old_key:
            raise ValueError(f"{record.path}: row {i} is {old_key!r} at the tag and {new_key!r} now")
        out[new_key] = old
    return out


@dataclass(frozen=True)
class Comparison:
    compared: int
    changed: list[tuple[str, dict, dict]]  # (key, at the tag, now): the verdict changed
    moved: list[tuple[str, str, dict, dict]]  # (key, readout, at the tag, now): moved past the tag's half-width
    values: list[tuple[str, str, object, object]]  # (key, field, at the tag, now): every field not exactly the tag's
    gone: list[tuple[str, dict]]  # rows only at the tag
    new: list[tuple[str, dict]]  # rows only now

    @property
    def differ(self) -> int:
        """Fields not exactly the tag's, on rows on both sides (review 2026-10-19: this counted only mean
        differences, while the page said every value)."""
        return len(self.values)


MISSING = object()  # a field on one side only


def _readouts(row: dict) -> dict[str, dict]:
    """A row's readouts by name. A name twice in one row is refused: the second would hide the first from the
    comparison (fix re-sweep, 2026-10-20)."""
    out = {}
    for r in row.get("readouts", []):
        if r["readout"] in out:
            raise ValueError(f"readout {r['readout']!r} twice in one row, so its fields cannot be paired")
        out[r["readout"]] = r
    return out


def _values(row: dict, fields: tuple[str, ...], prefix: str = "") -> dict[str, object]:
    """A value row's numbers and labels, flattened, its key fields left out."""
    out = {}
    for k, v in row.items():
        if not prefix and k in fields:
            continue
        if isinstance(v, dict):
            out.update(_values(v, fields, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def _flat(row: dict, fields: tuple[str, ...]) -> dict[str, object]:
    """Every field of a row but its key, flattened: the verdict, the seed count, the flags, and each readout's mean
    difference, half-width, p and the rest under ``readouts.<name>.``, so readouts pair by name whatever their
    order."""
    out = _values({k: v for k, v in row.items() if k != "readouts"}, fields)
    for name, r in _readouts(row).items():
        out.update(_values(r, (), f"readouts.{name}."))
    return out


def _nan(v) -> bool:
    return isinstance(v, float) and math.isnan(v)


def _same(a, b) -> bool:
    """Equal, or both NaN: a NaN in both records is no difference."""
    return a == b or (_nan(a) and _nan(b))


def differing(then: dict, now: dict, fields: tuple[str, ...]) -> list[tuple[str, object, object]]:
    """Each field of two rows that is not exactly the same, or is on one side only (``MISSING`` on the other)."""
    a, b = _flat(then, fields), _flat(now, fields)
    return [(name, a.get(name, MISSING), b.get(name, MISSING)) for name in sorted(set(a) | set(b))
            if name not in a or name not in b or not _same(a[name], b[name])]


def moved_effects(then: dict, now: dict) -> list[tuple[str, dict, dict]]:
    """Each readout whose effect moved by more than the tag's stated half-width, that became or stopped being NaN,
    or that is only on one side."""
    a, b = _readouts(then), _readouts(now)
    out = []
    for name in sorted(set(a) | set(b)):
        old, new = a.get(name), b.get(name)
        if old is None or new is None:
            out.append((name, old or {}, new or {}))
        elif _nan(old["mean_difference"]) or _nan(new["mean_difference"]):
            if not _same(old["mean_difference"], new["mean_difference"]):
                out.append((name, old, new))
        elif abs(new["mean_difference"] - old["mean_difference"]) > old["half_width"]:
            out.append((name, old, new))
    return out


def compare(then_rows: list[dict], now_rows: list[dict], record: Record, by_position: bool = True) -> Comparison:
    then, now = tag_keyed(then_rows, now_rows, record, by_position), keyed(now_rows, record.fields)
    both = [k for k in now if k in then]
    gone = [(k, then[k]) for k in then if k not in now]
    new = [(k, now[k]) for k in now if k not in then]
    values = [(k, name, old, new) for k in both for name, old, new in differing(then[k], now[k], record.fields)]
    if record.verdict is None:
        changed = [(k, then[k], now[k]) for k in both if differing(then[k], now[k], record.fields)]
        return Comparison(len(both), changed, [], values, gone, new)
    changed = [(k, then[k], now[k]) for k in both if then[k][record.verdict] != now[k][record.verdict]]
    moved = [(k, name, old, new) for k in both if then[k][record.verdict] == now[k][record.verdict]
             for name, old, new in moved_effects(then[k], now[k])]
    return Comparison(len(both), changed, moved, values, gone, new)


def _effect(r: dict) -> str:
    if not r:
        return "—"
    p = f"; p {r['p']:.3g}" if r.get("p") is not None else ""
    return f"{r['mean_difference']:+.4g} ± {r['half_width']:.3g}{p}"


def _effects(row: dict) -> str:
    return "<br>".join(f"{name} {_effect(r)}" for name, r in _readouts(row).items()) or "—"


def _value(v) -> str:
    if v is MISSING:
        return "—"
    return repr(v) if isinstance(v, float) else str(v)  # in full: a difference in the last bit must show


def _section(record: Record, c: Comparison, then_label: str = "the tag") -> list[str]:
    lines = ["", f"## `{record.path}`", ""]
    unit = record.unit.capitalize()
    at = f"At {then_label}"
    if not (c.changed or c.moved or c.gone or c.new or c.values):
        return lines + [f"No change: {c.compared} of {c.compared} rows are exactly {then_label}'s, every field."]
    if record.verdict is None and c.changed:
        lines += [f"**Rows whose values changed: {len(c.changed)} of {c.compared}.**", "",
                  f"| {unit} | Value | {at} | Now |", "|---|---|---|---|"]
        lines += [f"| {key} | {name} | {_value(old)} | {_value(new)} |" for key, name, old, new in c.values]
        lines.append("")
    elif c.changed:
        lines += [f"**Verdicts changed: {len(c.changed)} of {c.compared}.**", "",
                  f"| {unit} | {at} | Now | Effects at {then_label} | Effects now |", "|---|---|---|---|---|"]
        lines += [f"| {key} | {old[record.verdict]} | {new[record.verdict]} | {_effects(old)} | {_effects(new)} |"
                  for key, old, new in c.changed]
        lines.append("")
    if c.moved:
        lines += [f"**Effects moved past {then_label}'s half-width, verdict held: {len(c.moved)}.**", "",
                  f"| {unit} | Readout | {at} | Now |", "|---|---|---|---|"]
        lines += [f"| {k} | {name} | {_effect(old)} | {_effect(new)} |" for k, name, old, new in c.moved]
        lines.append("")
    if record.verdict is not None and c.values:
        lines += [f"**Fields not exactly {then_label}'s, in rows on both sides: {len(c.values)}.**", "",
                  f"| {unit} | Field | {at} | Now |", "|---|---|---|---|"]
        lines += [f"| {key} | {name} | {_value(old)} | {_value(new)} |" for key, name, old, new in c.values]
        lines.append("")
    for title, rows in ((f"Rows only at {then_label}", c.gone), ("Rows only now", c.new)):
        if rows:
            lines += [f"**{title}: {len(rows)}.**", "", f"| {unit} | Verdict | Effects |", "|---|---|---|"]
            lines += [f"| {key} | {row.get(record.verdict, '—') if record.verdict else '—'} | {_effects(row)} |"
                      for key, row in rows]
            lines.append("")
    return lines


def render(sections: list[tuple[Record, str, str, Comparison]], page: Page = STAGE_1) -> str:
    then = page.then_label
    lines = [
        f"# {page.title}",
        "",
        *page.intro,
        "defect. A row's verdict is its outcome (a criterion, or a criterion under a sweep setting) or whether the",
        "criterion caught the mutant (a mutation row). An effect **moved** when its mean difference changed by more than",
        f"the half-width {then}'s record stated; moved effects are listed only for rows whose verdict held. \"Differ at",
        f"all\" counts every field of a row on both sides that is not exactly {then}'s (the verdict, the seed count, the",
        "flags, each readout's mean difference, half-width and p), including a field on one side only; each is listed",
        f"under its record, and \"No change\" means none differs. A record's hash line must differ from {then}'s, or the",
        "tool refuses: an unchanged hash means it was not regenerated. A record with no row on both sides is refused too.",
        "",
        f"| Record | Hash at {then} | Hash now | Rows compared | Verdicts changed | Effects moved | Differ at all | "
        f"Only at {then} | Only now |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for record, h_then, h_now, c in sections:
        lines.append(f"| `{record.path}` | `{h_then[:12]}` | `{h_now[:12]}` | {c.compared} | {len(c.changed)} | "
                     f"{len(c.moved)} | {c.differ} | {len(c.gone)} | {len(c.new)} |")
    lines += ["", "In the level-occupancy record, which has no verdicts, \"Verdicts changed\" counts the rows whose "
              "values changed.", "", "**Not compared here:**", ""]
    lines += [f"- `{path}`: {why}." for path, why in not_compared(page)]
    for record, _, _, c in sections:
        lines += _section(record, c, then)
    return "\n".join(lines).rstrip("\n") + "\n"


def build(page: Page | None = None) -> str:
    """The page's text. With no page: the tag against the working tree (the tests' fixture form)."""
    sections = []
    for record in RECORDS:
        if page is None or page.then == TAG:
            then_text = tag_text(record.path)
        else:
            then_text = ref_text(page.then, record.path)
        if page is not None and page.now is not None:
            now_text = ref_text(page.now, record.path)
        else:
            now_text = (REPO / record.path).read_text(encoding="utf-8")
        h_then, h_now = record_hash(then_text), record_hash(now_text)
        if h_then is None or h_now is None:
            raise SystemExit(f"{record.path}: no code_hash or engine_hash line, on one side or the other")
        if h_now == h_then:
            raise SystemExit(f"{record.path}: its hash is the earlier side's, so it was not regenerated; "
                             "regenerate it first")
        c = compare(record_json(then_text), record_json(now_text), record,
                    by_position=page is None or page.then == TAG)
        if not c.compared:
            raise SystemExit(f"{record.path}: no row is on both sides, so nothing was compared")
        sections.append((record, h_then, h_now, c))
    return render(sections, page or STAGE_1)


def main(argv: list[str] | None = None) -> int:
    which = (argv if argv is not None else sys.argv[1:]) or ["all"]
    names = list(PAGES) if which == ["all"] else which
    for name in names:
        page = PAGES[name]
        page.out.write_text(build(page), encoding="utf-8")
        print(f"wrote {page.out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
