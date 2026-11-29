"""The pages of what a regeneration changed in the records are current, and list what they say they list (S1.10b).

Purpose: `docs/archive/version_2_stage_1_changes.md` is generated from the records at the tag `version-1` and at stage 1's
         regeneration (`7aa9fc5`), both from git, so it is frozen (T-028); `docs/archive/version_2_revision_36_changes.md`
         from `7aa9fc5` and the records as committed now. A hand edit, or a record regenerated without the second
         page, fails the first test. The others check the
         comparison on rows built here: a changed verdict is listed, an effect that moved past the tag's half-width
         is listed and one that moved less is not (P7), the D2 record's variants are matched to the tag's rows by
         position, a value record lists a changed value, every field of a row is compared, and a record that was not
         regenerated, or that compares no row, is refused (P35). One more checks that every generated record is
         compared or listed as not compared (P33).
Spec:    docs/implementation_plan_version_2.md#S1.10b
Tests:   this file
"""

from __future__ import annotations

import itertools
import re
import subprocess
from unittest import mock

import pytest

from tools import record_changes as rc

CRITERIA = rc.Record("x", "criterion", ("criterion",), "outcome")
D2 = rc.Record("d2", "criterion", ("criterion",), "outcome", positional=True)


def test_s1_10b_changes_page_is_current():
    """The page that reads the working tree is rebuilt; the pages whose two sides are both git refs are frozen and
    are not rebuilt on every run (T-222, 2026-11-11)."""
    live = {name: page for name, page in rc.PAGES.items() if page.now is None}
    assert live
    for name, page in live.items():
        assert page.out.read_text(encoding="utf-8") == rc.build(page), \
            f"stale: rerun python3 tools/record_changes.py {name}"


def test_s1_10b_both_pages_read_their_refs():
    """The stage 1 page reads both sides from git (frozen, T-028); the revision 36 page reads stage 1's regeneration
    against `9ebf327`, the last commit before revision 39's regeneration, so it is frozen too (stage 3 plan step 10);
    the revision 39 page's earlier side is that commit and its later side `1ca9bb4`, the last commit before revision
    41's regeneration, so it is frozen too; the revision 41 page's earlier side is `1ca9bb4` and its later side
    `c9b9b0c`, the last commit before revision 43's regeneration, so it is frozen too; the revision 43 page's earlier
    side is `c9b9b0c` and its later side `64512b6`, the last commit before revision 44's regeneration, so it is frozen
    too; the revision 44 page's earlier side is `64512b6` and its later side `02ea189`, the last commit before revision
    47's regeneration, so it is frozen too; the revision 47 page's earlier side is `02ea189` and its later side `a694e78`,
    the last commit before revision 55's regeneration, so it is frozen too; the revision 55 page's earlier side is
    `a694e78` and its later side `3d84065`, the last commit before revision 57's regeneration, so it is frozen too;
    the revision 57 page's earlier side is `3d84065`; the revision 62 page's later side is the working tree; each names its earlier side
    in its prose; the default build is the tag against the tree (the fixture form below)."""
    assert rc.STAGE_1.then == rc.TAG and rc.STAGE_1.now == rc.STAGE_1_REGENERATION
    assert rc.REVISION_36.then == rc.STAGE_1_REGENERATION and rc.REVISION_36.now == rc.REVISION_38
    assert rc.REVISION_39.then == rc.REVISION_38 and rc.REVISION_39.now == rc.REVISION_40
    assert rc.REVISION_41.then == rc.REVISION_40 and rc.REVISION_41.now == rc.REVISION_42
    assert rc.REVISION_43.then == rc.REVISION_42 and rc.REVISION_43.now == rc.REVISION_43_END
    assert rc.REVISION_44.then == rc.REVISION_43_END and rc.REVISION_44.now == rc.REVISION_46_END
    assert rc.REVISION_47.then == rc.REVISION_46_END and rc.REVISION_47.now == rc.REVISION_54_END
    assert rc.REVISION_55.then == rc.REVISION_54_END and rc.REVISION_55.now == rc.REVISION_57_START
    assert rc.REVISION_57.then == rc.REVISION_57_START and rc.REVISION_57.now == rc.REVISION_59_START
    assert rc.REVISION_59.then == rc.REVISION_59_START and rc.REVISION_59.now == rc.REVISION_61_START
    assert rc.REVISION_61.then == rc.REVISION_61_START and rc.REVISION_61.now == rc.REVISION_62_START
    assert rc.REVISION_62.then == rc.REVISION_62_START and rc.REVISION_62.now == rc.REVISION_63_START
    assert rc.REVISION_63.then == rc.REVISION_63_START and rc.REVISION_63.now == rc.REVISION_64_START
    assert rc.REVISION_64.then == rc.REVISION_64_START and rc.REVISION_64.now == rc.REVISION_66_START
    assert rc.REVISION_66.then == rc.REVISION_66_START and rc.REVISION_66.now == rc.REVISION_67_START
    assert rc.REVISION_67.then == rc.REVISION_67_START and rc.REVISION_67.now == rc.REVISION_68_START
    assert rc.REVISION_68.then == rc.REVISION_68_START and rc.REVISION_68.now == rc.REVISION_69_START
    assert rc.REVISION_69.then == rc.REVISION_69_START and rc.REVISION_69.now == rc.REVISION_70_START
    assert rc.REVISION_70.then == rc.REVISION_70_START and rc.REVISION_70.now == rc.REVISION_71_START
    assert rc.REVISION_71.then == rc.REVISION_71_START and rc.REVISION_71.now == rc.REVISION_72_START
    assert rc.REVISION_72.then == rc.REVISION_72_START and rc.REVISION_72.now is None
    assert [p for p in rc.PAGES.values() if p.now is None] == [rc.REVISION_72], "one page reads the working tree"
    assert rc.ref_text(rc.REVISION_72_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_71_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_70_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_69_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_67_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_66_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_62_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_63_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_61_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_59_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_57_START, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_54_END, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_46_END, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_43_END, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_42, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.REVISION_38, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.ref_text(rc.STAGE_1_REGENERATION, "docs/phase_c_ensemble_record.md").startswith("#")
    assert rc.PAGES["stage-1"].out == rc.OUT
    page = rc.render([(CRITERIA, "a" * 64, "b" * 64, rc.compare([_row("A", "PASS")], [_row("A", "PASS")], CRITERIA))],
                     rc.REVISION_36)
    assert page.startswith("# Spec revision 36") and "exactly stage 1's" in page and "Hash at stage 1" in page


def _header(path, lines=12) -> str:
    with path.open(encoding="utf-8", errors="replace") as f:
        return "".join(itertools.islice(f, lines))


def test_s1_10b_every_generated_record_is_compared_or_listed_as_not():
    """Every page under docs/ whose first lines say "Generated by `tools/...", and every committed file under
    docs/review/ (one run's renders, which carry no such line), is compared or is listed with why it is not (cold
    sweep, 2026-10-20, C5: the Phase B mutation record and version 1's status page were in neither list; its narrow
    re-sweep found the Phase B traces in neither). A generated page without that line, outside docs/review/, is not
    seen."""
    generated = {p.relative_to(rc.REPO).as_posix() for p in (rc.REPO / "docs").rglob("*")
                 if p.is_file() and p.suffix in (".md", ".html") and "Generated by `tools/" in _header(p)}
    assert {r.path for r in rc.RECORDS} <= generated  # the scan finds the records it compares
    review = subprocess.run(["git", "ls-files", "docs/review"], cwd=rc.REPO, capture_output=True, text=True,
                            check=True, timeout=60).stdout.split()  # committed only: the owner's drafts stay out
    assert "docs/review/phase_c_trace_seed7.md" in review
    generated |= set(review)
    listed = {r.path for r in rc.RECORDS} | {p.out.relative_to(rc.REPO).as_posix() for p in rc.PAGES.values()}
    listed |= {path for paths, _ in rc.NOT_COMPARED for path in re.findall(r"docs/[\w/.\-]+", paths)}
    assert not generated - listed, f"generated, but neither compared nor in NOT_COMPARED: {sorted(generated - listed)}"


def _row(criterion, outcome, *readouts):
    return {"criterion": criterion, "outcome": outcome,
            "readouts": [{"readout": n, "mean_difference": m, "half_width": h, "p": 0.01} for n, m, h in readouts]}


def test_s1_10b_a_changed_verdict_and_a_moved_effect_are_listed():
    then = [_row("A", "PASS", ("r", 1.0, 0.5)), _row("B", "PASS", ("r", 1.0, 0.5)), _row("C", "PASS", ("r", 1.0, 0.5)),
            _row("D", "FAIL", ("r", 1.0, 0.5))]
    now = [_row("A", "FAIL", ("r", 0.2, 0.5)), _row("B", "PASS", ("r", 1.6, 0.5)), _row("C", "PASS", ("r", 1.4, 0.5)),
           _row("E", "PASS", ("r", 1.0, 0.5))]
    c = rc.compare(then, now, CRITERIA)
    assert c.compared == 3 and [k for k, _, _ in c.changed] == ["A"]
    assert c.differ == 4  # A's outcome and mean difference, B's and C's mean difference
    assert [(k, name) for k, name, _, _ in c.moved] == [("B", "r")]  # C moved 0.4, inside the tag's 0.5
    assert [k for k, _ in c.gone] == ["D"] and [k for k, _ in c.new] == ["E"]
    page = rc.render([(CRITERIA, "a" * 64, "b" * 64, c)])
    assert "| A | PASS | FAIL |" in page and "| B | r |" in page and "| C | r |" not in page
    assert "Rows only at the tag: 1" in page and "| D | FAIL |" in page and "| E | PASS |" in page


def test_s1_10b_a_readout_on_one_side_only_is_listed():
    """A readout the tag's row has and the current row does not, or the reverse, is a moved effect and a difference,
    whatever its size (fix re-sweep, 2026-10-19)."""
    then = [_row("A", "PASS", ("r", 1.0, 0.5), ("gone", 0.1, 0.5))]
    now = [_row("A", "PASS", ("r", 1.0, 0.5), ("added", 0.1, 0.5))]
    c = rc.compare(then, now, CRITERIA)
    assert [(k, name) for k, name, _, _ in c.moved] == [("A", "added"), ("A", "gone")]
    assert c.differ == 8  # each one-sided readout's four fields


def test_s1_10b_every_field_is_compared():
    """A row whose verdict and mean differences are the tag's but whose p, half-width, seed count or flags are not is
    counted and listed, and the record is not called unchanged; a NaN on both sides is no difference, and a mean
    difference that became NaN is a moved effect (narrow re-sweep, 2026-10-19: the tool compared only verdicts and
    mean differences while the page said every value)."""
    then = [{**_row("A", "PASS", ("r", 1.0, 0.5)), "seeds": 100, "flags": []}, _row("B", "PASS", ("r", 1.0, 0.5))]
    now = [{**_row("A", "PASS", ("r", 1.0, 0.5)), "seeds": 50, "flags": ["low"]}, _row("B", "PASS", ("r", 1.0, 0.5))]
    now[0]["readouts"][0].update(p=0.2, half_width=0.6)
    c = rc.compare(then, now, CRITERIA)
    assert not c.changed and not c.moved
    assert [(k, name) for k, name, _, _ in c.values] == [
        ("A", "flags"), ("A", "readouts.r.half_width"), ("A", "readouts.r.p"), ("A", "seeds")]
    page = rc.render([(CRITERIA, "a" * 64, "b" * 64, c)])
    assert "No change:" not in page and "Fields not exactly the tag's, in rows on both sides: 4." in page
    assert "| A | readouts.r.p | 0.01 | 0.2 |" in page and "| A | seeds | 100 | 50 |" in page
    nan = float("nan")
    assert not rc.compare([_row("A", "PASS", ("r", nan, 0.5))], [_row("A", "PASS", ("r", nan, 0.5))], CRITERIA).values
    became = rc.compare(then[1:], [_row("B", "PASS", ("r", nan, 0.5))], CRITERIA)
    assert [(k, name) for k, name, _, _ in became.moved] == [("B", "r")]
    unchanged = rc.render([(CRITERIA, "a" * 64, "b" * 64, rc.compare(then, then, CRITERIA))])
    assert "No change: 2 of 2 rows are exactly the tag's, every field." in unchanged
    # fix re-sweep, 2026-10-20: a readout named twice in a row is refused, not half compared, and a last-bit
    # difference shows in the table
    twice = _row("A", "PASS", ("r", 1.0, 0.5), ("r", 9.0, 0.5))
    with pytest.raises(ValueError, match="twice in one row"):
        rc.compare([twice], [twice], CRITERIA)
    last_bit = rc.compare([{**then[1], "seeds": 0.1 + 0.2}], [{**then[1], "seeds": 0.3}], CRITERIA)
    assert "| B | seeds | 0.30000000000000004 | 0.3 |" in rc.render([(CRITERIA, "a" * 64, "b" * 64, last_bit)])


def test_s1_10b_the_tags_d2_rows_are_matched_by_position():
    """At the tag the D2 record printed `M11.C.10` for its family-of-origin variant, and `M11.C.2` for the
    twelve-person family (S1.7b): both are matched to their current keys, so a change in either is listed."""
    then = [_row("M11.C.10", "FAIL"), _row("M11.C.10", "PASS"), _row("M11.C.2", "FAIL")]
    now = [_row("M11.C.10", "FAIL"), _row("M11.C.10[family of origin]", "FAIL"),
           _row("M11.C.2[twelve-person family]", "PASS")]
    c = rc.compare(then, now, D2)
    assert c.compared == 3 and not c.gone and not c.new
    assert [k for k, _, _ in c.changed] == ["M11.C.10[family of origin]", "M11.C.2[twelve-person family]"]
    with pytest.raises(ValueError, match="row 2"):
        rc.compare(then, now[:2] + [_row("M11.C.6", "FAIL")], D2)


def test_s1_10b_a_later_page_matches_d2_rows_by_key_and_lists_a_new_criterion():
    """A page whose earlier side is stage 1's regeneration (revision 36's) reads the current keys on both sides, so
    the D2 record is matched by key, and a criterion added since (`M11.C.48`) is a row only now, not a mismatch."""
    then = [_row("M11.C.10[family of origin]", "PASS"), _row("M11.C.2[twelve-person family]", "PASS")]
    now = then[:1] + [_row("M11.C.2[twelve-person family]", "FAIL"), _row("M11.C.48", "PASS")]
    c = rc.compare(then, now, D2, by_position=False)
    assert c.compared == 2 and not c.gone and [k for k, _ in c.new] == ["M11.C.48"]
    assert [k for k, _, _ in c.changed] == ["M11.C.2[twelve-person family]"]
    with pytest.raises(ValueError, match="2 rows"):
        rc.compare(then, now, D2)


def test_s1_10b_a_value_record_lists_a_changed_value():
    record = rc.Record("occ", "variant", ("variant", "arm"), None)
    then = [{"variant": "v", "arm": "a", "whole_run": {"x": 0.5, "y": 1.0}}]
    now = [{"variant": "v", "arm": "a", "whole_run": {"x": 0.5, "y": 1.25}}]
    c = rc.compare(then, now, record)
    assert [k for k, _, _ in c.changed] == ["v · a"] and c.differ == 1
    assert "| v · a | whole_run.y | 1.0 | 1.25 |" in rc.render([(record, "a" * 64, "b" * 64, c)])
    assert not rc.compare(then, then, record).changed


def test_s1_10b_a_record_not_regenerated_is_refused(tmp_path):
    text = "# r\n\ncode_hash: " + "a" * 64 + "\n\n```json\n[]\n```\n"
    (tmp_path / "x").write_text(text, encoding="utf-8")
    with mock.patch.object(rc, "RECORDS", (CRITERIA,)), mock.patch.object(rc, "tag_text", return_value=text), \
            mock.patch.object(rc, "REPO", tmp_path):
        with pytest.raises(SystemExit, match="not regenerated"):
            rc.build()
        (tmp_path / "x").write_text(text.replace("code_hash: ", "hash: "), encoding="utf-8")
        with pytest.raises(SystemExit, match="no code_hash or engine_hash line"):
            rc.build()
        regenerated = text.replace("a" * 64, "b" * 64)
        (tmp_path / "x").write_text(regenerated, encoding="utf-8")
        with mock.patch.object(rc, "tag_text", return_value=text.replace("code_hash: ", "hash: ")), \
                pytest.raises(SystemExit, match="no code_hash or engine_hash line"):
            rc.build()  # the tag's side without a hash line is refused too
        with pytest.raises(SystemExit, match="nothing was compared"):
            rc.build()  # regenerated, but no row on both sides: refused, not "no change" (narrow re-sweep)
        rows = '[{"criterion": "A", "outcome": "PASS", "readouts": []}]'
        with mock.patch.object(rc, "tag_text", return_value=text.replace("[]", rows)):
            (tmp_path / "x").write_text(regenerated.replace("[]", rows), encoding="utf-8")
            assert "No change: 1 of 1 rows" in rc.build()  # regenerated with rows: the page is written
