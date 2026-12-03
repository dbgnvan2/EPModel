"""V7's mechanical part: every output kind still carries the framing `docs/archive/REVIEW_version_1_outputs.md` lists.

Purpose: fail when a regenerated trace, export or record loses the line that says it is not about a real family
         (`M11.F.9`), or when "virtual family" appears in a document other than the two that frame it (`M11.F.10`).
         Whether the framing is enough is the owner's review (V7), not this test.
Spec:    docs/version_1_definition.md#1 (V7); docs/bowen_agent_model_spec_v2.md#M11.F.9, #M11.F.10
Tests:   this file
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DOCS = REPO / "docs"


def test_v7_every_rendered_trace_carries_the_framing_block():
    traces = sorted((DOCS / "review").glob("*_trace_*.md"))
    assert traces, "no rendered traces found"
    for trace in traces:
        text = trace.read_text(encoding="utf-8")
        assert "It does not concern any real family or person, and nothing here is advice (`M11.F.9`)" in text, trace.name
        assert "`M11.F.10`" in text, trace.name


def test_v7_every_rendered_chart_carries_the_framing_block():
    charts = sorted((DOCS / "review").glob("*_chart_*.html"))
    assert charts, "no rendered charts found"
    for chart in charts:
        text = chart.read_text(encoding="utf-8")
        assert "It does not concern any real family or person, and nothing here is advice (M11.F.9)" in text, chart.name
        assert "M11.F.10" in text, chart.name


def test_v7_the_famdiag_export_says_it_is_not_a_real_family():
    for export in sorted((DOCS / "review").glob("*famdiag*.json")):
        assert "not a real family (spec M11.F.9)" in export.read_text(encoding="utf-8"), export.name


def test_v7_every_ensemble_record_says_a_premise_pass_is_not_a_finding_about_families():
    for name in ("phase_c_ensemble_record.md", "phase_d_ensemble_record.md", "phase_d2_ensemble_record.md"):
        text = " ".join((DOCS / name).read_text(encoding="utf-8").split())
        assert "it is not a finding about families" in text, name


def test_v7_virtual_family_appears_only_where_it_is_framed():
    """`M11.F.10`: the term only beside its framing. The spec defines the rule; the explainer's §1.1 is the framing."""
    # CHANGELOG_archive.md: the root CHANGELOG's entries before 2026-10-19, moved verbatim 2026-10-22; the scan never
    # read the root file, and the one use there is the entry that added `M11.F.10` itself.
    # llm_agent_experiment_report.md: the LLM-agent experiment's generated report, whose framing block uses the term
    # to deny it (its LX.20, tests/experiments/llm_agents/test_report.py::test_lx20_framing_block_present).
    # virtual_family_spec.md: since spec revision 74 `M11.F.10` binds the reference arm; the language-model arm takes the
    # name under its own framing, VF.5, which the spec must carry.
    allowed = {"bowen_agent_model_spec_v2.md", "model_explainer.md", "REVIEW_version_1_outputs.md",
               "CHANGELOG_archive.md", "llm_agent_experiment_report.md", "virtual_family_spec.md"}
    using = sorted(p.name for p in DOCS.glob("*.md") if "virtual family" in p.read_text(encoding="utf-8").lower())
    assert set(using) <= allowed, set(using) - allowed
    assert "This is not a measurement of any family, not a test of the theory" in \
        (DOCS / "virtual_family_spec.md").read_text(encoding="utf-8")
    assert "virtual family" not in (REPO / "README.md").read_text(encoding="utf-8").lower()
