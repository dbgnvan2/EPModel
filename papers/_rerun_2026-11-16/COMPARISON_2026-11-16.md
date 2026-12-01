# Comparison: rerun vs existing 2026-11-16 reports

Existing: `papers/SWEEP_READING_REPORTS_2026-11-16.md` (five readers, full reads incl. appendices), 24 candidates,
3 of them narrator-line only. Rerun: `RERUN_READING_REPORT_2026-11-16.md` (one session; appendices of SPACE and
Imperfectly Imperfect not read), 5 candidates.

## Same screen
Both runs read the same five papers and excluded the same six.

## Candidate by candidate

| Existing | Rerun | Result |
|---|---|---|
| MF3 aggregation placement | R-SC1 | Agree. Both SHOWN. |
| MF4 packaging arms declare matched budgets | R-SC2 | Agree. Existing adds a three-arm ordering and names the `M0.4` conflict. |
| NG1 environment-scoped determinism | R-DG1 | Agree. Existing adds a per-tick digest and first-divergence report. Existing does not mention that `docs/two_mac_sweep.md` and `tools/two_mac_sweep.py` already compare environments and cross-check before a split. |
| GP1 evidence per source-and-occasion | R-GA1 | Same idea. Existing grades the evidence SHOWN; the paper gives two anecdotes in "Lessons learned" (§VI d-e) and no experiment. |
| GC2 ceiling on coupling of distinct readouts | R-GC1 | Agree, same caveats. |
| NG3 fresh run, three-way determinism test | listed as already covered | **Already in the spec and tested.** `M11.D.5` (`test_m11d5_same_seed_same_log`: twice in one process, two fresh processes) and `M11.D.6` (`test_m11d6_second_run_is_clean`), both status done. |
| GP3 amplification control on a failed criterion | listed as already covered | Largely covered by `M17.E.2` (dose-response over the dominant constant, operating point on plateau or rise), which the existing write-up does not cite. Residue: the trigger on failure and the "underpowered at the operating point" label. |
| GC3 absolute level and share at a bound per arm | listed as already covered | Partly covered by `M11.4d` (baseline arm's position in the attainable range), not cited under GC3. Residue: both arms, and non-null comparisons. |
| MF2 sublinear, majority-directed influence | rejected | Mechanism whose only evidence is 1.2B-4B LLMs; the paper says not to read it as human group behaviour. Existing labels the transfer INFERENCE and the direction "a hypothesis". |
| NG2 novelty channel with doubt gate | rejected | Existing labels it ARGUED and notes the paper never ablates the gate. A mechanism with no evidence of effect. |
| MF1 assembly as a state object | treated as covered by `M1.F.1`/`M1.F.1b` | Unresolved. Existing says the engine cannot distinguish packaging. `M11.C.7` already varies "who talks to whom in whose presence". Not checked against the engine code. |
| MF5 criteria name their reference | not listed | Citations check out. Rerun judged it covered by two-arm differencing and `M17.E.4`; that is a judgement, not a demonstrated overlap. |
| GP2 inert-read audit | not listed | The requirement is sound. Its SHOWN grade is generous: the paper shows an LLM planning failure, and the link to a read counter is the reader's inference. |
| GP4 re-derive from base | listed as covered by `M10.A.1` | Existing argues `M10.A.1` covers per-tick derived fields, not config or import edits. Existing's reading is the more specific. |
| GC1 estimability before ordering | folded into `M11.4d`/`M11.4e` | Existing's reading is the more specific: `M11.C.38`'s level-to-level ties are not addressed by either rule. |
| SP1, SP3, SP5, GC4 | not found | Rest on appendices the rerun did not read (SPACE §C.1, §D.2, §D.5; Imperfectly Imperfect A.4). The quoted passages for SP1 and SP3 are present in the text. The reader's own counts (24 of 138, 13 of 78) were not checked. |
| SP2 residual fraction, SP4 capacity-only arm | rejected | Rerun judged SP2 in tension with the directions-not-magnitudes position and SP4 a stretch. Existing names real EPModel objects for both. Owner call. |
| NG4, NG5, GP5 (narrator line) | not listed | Outside the v2 spec in both runs. |

## Citation check on the existing report
About twenty quoted figures and passages were checked against the paper text (Same Contacts Tables 1, 4, 6, 8; DNG
§2.1.3-2.1.4, §2.3.3, §2.4.1; GARP §III-A4, §V-C, §VI c-e; Imperfectly Imperfect §5.1, §5.4, §6; SPACE §4.4, Fig. 8a,
§C.1, §D.1-D.2). All matched. Not checked: Imperfectly Imperfect B.7 figures and the SPACE table counts.

## Net
- The rerun found no candidate that the existing report lacks.
- The existing report has one candidate that duplicates the spec (NG3) and two whose main content is already
  there (GP3, GC3).
- Two existing candidates are mechanisms resting on LLM-only or untested evidence (MF2, NG2); both are labelled
  as such in the existing report.
- The rerun was shallower on SPACE and Imperfectly Imperfect because their appendices were not read.
