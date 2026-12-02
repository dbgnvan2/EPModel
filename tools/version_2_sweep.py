"""The constant sweep of version 2 stage 2 (`M17.E.1`): draw joint samples of the `[I]` constants a criterion's
mechanism reads, run each as a cached mutant of ``config/bowen/constants.md``, apply the detection-limit rule, and
report the fraction of samples in which the asserted direction held.

Purpose: for each criterion declared in ``config/sweep/sweep.md``, report *n of S* samples over the declared ranges
         in which the direction held — a measurement beside the gating verdict, never a verdict. A sample is a
         ``Mutant`` whose edits write the sampled values into the constants file's rows in a temporary copy of the
         repository (``tools/mutant_runner.py``), so nothing in ``src/bowen/`` or the working tree changes and the
         engine hash does not move; results are cached by the engine hash and the edits (``tools/record_cache.py``),
         so this file can change without rerunning anything. A criterion of a Phase D record is run by
         ``tools/phase_d_mutant_child.py`` and cached under ``tools/phase_d_mutation_record.py``'s hash, which covers
         that child; any other by ``tools/mutant_runner.py``'s child under the engine hash.
Spec:    docs/bowen_agent_model_spec_v2.md#M17.E.1, #M17.A.1 (the detection-limit rule, revision 37);
         docs/implementation_plan_version_2.md#2.2 (D8, D10, D11);
         docs/archive/implementation_plan_version_2_stage_3.md#3.4 (the named ratio, D24–D26, Q14)
Tests:   tests/test_version_2_sweep.py

    python3 tools/version_2_sweep.py [--workers N] [--criteria KEY ... [--recompute] | --render-only]

``--criteria`` runs one machine's share and writes only the cache (``--recompute`` drops that share's cached
results first, for the two machines' cross-check); ``--render-only`` renders the record from the cache and runs nothing (the two-Mac run, ``docs/two_mac_sweep.md``). A run refuses a NumPy other than the sweep
machines' pin (``requirements-sweep.txt``) or the one its cache records.

The detection-limit rule (D8): a sample whose first run, under the runner's adaptive stop, leaves any gating
readout's mean difference within ``detection_limit_multiple`` half-widths of zero is run again with the stopping
rows (``ensemble_block``, ``ensemble_cap``) set to ``detection_limit_seeds``, so the runner takes exactly that many
seeds; the sample's verdict is the second run's and both seed counts are recorded. A first run that already used
that many seeds or more is not rerun. The fraction counts a sample as holding only when its verdict is PASS;
UNDETERMINED is counted apart; an errored sample (RAISED, BROKEN or FAILED) is counted apart and left out of the
denominator, never dropped (P2), and a FAILED one is not cached, so it runs again next time (P1).

The named ratio (`M17.E.1`, spec revision 39, D24–D26): a ratio declared under ``## Named ratios`` enters the set of
every swept criterion whose run is longer than its period constant's value in fast ticks (Q14), so that a slow tick
fires before the run's last tick, and of no other. A criterion's run length is measured, not read from a setting: one
seed (seed 0) of each arm at the central constants, counting the fast ticks the engine steps, the longest arm's count
kept (``measure_run_length``); it is cached beside the results under the hash of ``src/bowen`` and ``config/bowen``.
An entered criterion's sample draws the ratio and the denominator and derives the numerator from them; the record
lists the criteria the ratio entered and those it did not, with each run length, and splits each entered criterion's
*n of S* at the ratio's central value.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import inspect
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CRITERIA_FILE = "config/bowen/criteria.md"  # a criterion's own seed count, capped in a sample's copy
sys.path.insert(0, str(REPO))
from tools.atomic_write import write_text_atomic  # noqa: E402

from tools.ensemble_record import code_hash  # noqa: E402  (a run length is keyed by the code it was measured on)
from tools.mutant_runner import Mutant  # noqa: E402
from tools.phase_d_mutation_record import CHILD as PHASE_D_CHILD  # noqa: E402
from tools.phase_d_mutation_record import engine_hash as phase_d_engine_hash  # noqa: E402
from tools.phase_d_record import VERDICT_NOTES, noted  # noqa: E402  (a known defect beside a verdict, review MR-3)
from tools.record_cache import CHILD, ERRORED, Cache, engine_hash, exit_status, result_key, run_cached, timeout_for  # noqa: E402
from tools.record_json import record_json  # noqa: E402
from tools.seed_fraction import line_edit  # noqa: E402  (the one row edit, as the rerun's)
from tools.detection_limit import near_limit, rerun_mutant  # noqa: E402  (revision 70, T-018; T-301 (3): one rerun's edits)
from tools.sweep_config import SHARE_BOUND, Range, Ratio, central_values, load_config, not_run_keys  # noqa: E402

RECORD = REPO / "docs" / "version_2_sweep_record.md"
SWEEP_REQUIREMENTS = REPO / "requirements-sweep.txt"  # the sweep machines' NumPy pin; CI installs requirements.txt
CACHE_NAME = "sweep_v2"
CONSTANTS = "config/bowen/constants.md"
ENSEMBLE_RECORDS = (REPO / "docs" / "phase_c_ensemble_record.md", REPO / "docs" / "phase_d_ensemble_record.md",
                    REPO / "docs" / "phase_d2_ensemble_record.md")
PASS, UNDETERMINED = "PASS", "UNDETERMINED"
DIRECTIONAL = ("composite", "mixed")  # the classes a sweep reads (M11.5); never a premise or a check
# A criterion of these records is run by the Phase D child, which knows CRITERIA_D and CRITERIA_D2; any other by
# Phase C's, which knows only CRITERIA (the part I sweep's first run raised KeyError on all 104 samples).
PHASE_D_RECORDS = ("phase_d_ensemble_record", "phase_d2_ensemble_record")


# --- sampling ---------------------------------------------------------------------------------------------------

def draw(ranges: list[Range], n: int, seed: int, key: str) -> list[dict[str, int | float]]:
    """``n`` joint samples of ``ranges``, seeded by ``seed`` and ``key``, drawn one sample at a time so the first
    samples of a longer draw are the shorter draw's. A log range is log-uniform, an integer range uniform over its
    whole values, a linear range uniform. A value outside its range raises; nothing is clipped."""
    rng = np.random.default_rng([int(seed), *key.encode("utf-8")])
    out = []
    for _ in range(n):
        sample: dict[str, int | float] = {}
        for r in ranges:
            if r.scale == "integer":
                value: int | float = int(rng.integers(int(r.low), int(r.high) + 1))
            elif r.scale == "log":
                value = float(math.exp(rng.uniform(math.log(r.low), math.log(r.high))))
            else:
                value = float(rng.uniform(r.low, r.high))
            if not r.low <= value <= r.high:
                raise ValueError(f"{key} {r.constant}: drew {value} outside [{r.low}, {r.high}]")
            sample[r.constant] = value
        out.append(sample)
    return out


def format_value(value: int | float) -> str:
    """The value as the constants file's strict parser reads it back: a whole number for an integer constant, else a
    float with six significant digits (``float()`` reads every form ``g`` prints)."""
    return str(value) if isinstance(value, int) else f"{value:.6g}"


def ratio_ranges(key: str, declared: list[Range], ratio: Ratio) -> list[Range]:
    """The ranges an entered criterion's sample draws: its own, then the ratio's denominator over its declared range
    (unless the criterion declares it), then the ratio itself. The numerator is not drawn: ``with_ratio`` derives it."""
    extra = [] if any(r.constant == ratio.denominator for r in declared) else [
        Range(key, ratio.denominator, ratio.denominator_range.low, ratio.denominator_range.high,
              ratio.denominator_range.scale, ratio.denominator_range.bound, ratio.denominator_range.grade,
              ratio.denominator_range.why)]
    return [*declared, *extra, Range(key, ratio.name, ratio.low, ratio.high, ratio.scale, None, ratio.grade, ratio.spec)]


def with_ratio(sample: dict[str, int | float], ratio: Ratio, ticks: int) -> tuple[dict[str, int | float], float]:
    """The sample with the drawn ratio replaced by the numerator it implies: ratio × ``ticks`` × denominator, the
    denominator taken as its row will be written. Returns the sample and the ratio its written rows give (D24)."""
    out = {k: v for k, v in sample.items() if k != ratio.name}
    denominator = float(format_value(out[ratio.denominator]))
    out[ratio.numerator] = float(sample[ratio.name]) * ticks * denominator
    if not 0 < out[ratio.numerator] <= SHARE_BOUND:
        raise ValueError(f"{ratio.name}: derived {ratio.numerator} {out[ratio.numerator]} outside (0, {SHARE_BOUND}]")
    return out, float(format_value(out[ratio.numerator])) / (ticks * denominator)


# --- mutants ----------------------------------------------------------------------------------------------------

def _row_edit(name: str, central: dict[str, str], value: str) -> tuple[str, str, str]:
    return CONSTANTS, f"| `{name}` | {central[name]} | ", f"| `{name}` | {value} | "


def sample_mutant(key: str, index: int, sample: dict[str, int | float], central: dict[str, str]) -> Mutant:
    """One sample as a mutant: every sampled constant's row replaced, the first as the mutant's own edit and the rest
    in ``also`` (``M11.1a``: every write named; ``apply`` refuses a row text that is not found exactly once)."""
    edits = [_row_edit(name, central, format_value(v)) for name, v in sample.items()]
    what = ", ".join(f"{name}={format_value(v)}" for name, v in sample.items())
    return Mutant(f"{key} sample {index}", "sweep", (key,), *edits[0], f"{key} sample {index}: {what}",
                  tuple(edits[1:]))


# --- the rule and the fraction ----------------------------------------------------------------------------------

def ratio_split(rows: list[dict], ratio: Ratio) -> dict:
    """D26: *held* of *counted* below and at-or-above the ratio's central value, so a direction that flips across it
    shows. Errored samples are left out, as from the fraction."""
    counted = [r for r in rows if r["outcome"] not in ERRORED]
    sides = {"below": [r for r in counted if r["ratio"] < ratio.central],
             "above": [r for r in counted if r["ratio"] >= ratio.central]}
    return {"ratio": ratio.name, "central": ratio.central,
            **{side: {"held": sum(1 for r in rs if r["outcome"] == PASS), "counted": len(rs)} for side, rs in sides.items()}}


def summarise(rows: list[dict]) -> dict:
    """The fraction from a criterion's sample rows: ``held`` of ``counted`` (errored samples left out of the
    denominator and counted apart), with the undetermined and rerun counts."""
    errored = [r for r in rows if r["outcome"] in ERRORED]
    counted = [r for r in rows if r["outcome"] not in ERRORED]
    return {"samples": len(rows), "counted": len(counted), "held": sum(1 for r in counted if r["outcome"] == PASS),
            "undetermined": sum(1 for r in counted if r["outcome"] == UNDETERMINED), "errored": len(errored),
            "reruns": sum(1 for r in rows if r["rerun"])}


# --- running ----------------------------------------------------------------------------------------------------

def _result(cache: Cache, mutant: Mutant, key: str, workers: int | None, engine: str, child: str) -> dict:
    if workers is not None:
        return run_cached(cache, mutant, [key], workers, child=child, engine=engine,
                          timeout=timeout_for(child, whole_part=False))[0]
    cached = cache.get(result_key(engine, mutant.definition(), key))
    if cached is None:
        raise KeyError(f"{mutant.id}: no cached result for the current engine and sample")
    return cached


def _readouts(row: dict) -> list[dict]:
    return [{"readout": r["readout"], "mean_difference": r["mean_difference"], "half_width": r["half_width"],
             "direction": r["direction"]} for r in row.get("readouts", ()) if not r.get("report_only")]


def capped_seeds(mutant: Mutant, key: str, cap: int) -> Mutant:
    """A sample runs at most ``cap`` (`detection_limit_seeds`) seeds (owner 2026-12-01, revision 73): a criterion that
    fixes more (`M11.C.10`'s 600) has its row set to ``cap`` in the sample's copy, so its central verdict keeps its own
    count and the engine hash does not move. A count at or below ``cap``, or none, adds no edit and keeps the key."""
    own = own_seeds(key)
    if own is None or own <= cap:
        return mutant
    edit = line_edit(REPO, CRITERIA_FILE, f"| {key.split('[', 1)[0]} | seeds | ", lambda _value: str(cap))
    return dataclasses.replace(mutant, id=f"{mutant.id} at {cap} seeds", also=(*mutant.also, edit))


def own_seeds(key: str) -> int | None:
    """The seed count a criterion fixes for itself in ``config/bowen/criteria.md`` (a variant key reads its base ID's
    section), or None when it fixes none. The runner reads it before the block and cap (`M17.A.1`)."""
    from src.bowen.ensemble.criteria import load_settings

    seeds = load_settings().get(key.split("[", 1)[0], {}).get("seeds")
    return None if seeds is None else int(seeds)


def refusal_text(sample: int, seeds: int, own: int) -> str:
    return (f"Sample {sample} needs a rerun at {seeds} seeds, but the criterion fixes its own seed count at {own} "
            "(`config/bowen/criteria.md`), which the runner reads before the block and cap, so the sweep cannot rerun "
            "it at the declared count and refuses the criterion there (`M17.A.1`)")


def sweep_criterion(cache: Cache, key: str, ranges: list[Range], rules: dict, central: dict[str, str],
                    workers: int | None, engine: str, child: str = CHILD, ratio: Ratio | None = None,
                    samples: frozenset[int] | None = None) -> dict:
    """One criterion's samples and fraction. With ``samples``, only those sample numbers run (one machine's share of
    a criterion, owner 2026-12-01); every sample is still drawn, so each keeps its values and cache key. With ``ratio`` (an entered criterion, D26), each sample also draws the
    ratio and its denominator and derives the numerator (``with_ratio``), and the result is split at its central
    value. A criterion refused at a rerun its own seed count cannot give (`M17.A.1`) has no fraction: its result is
    the refusal (``refused``) and the samples that ran, the refusing one last."""
    multiple, fixed = rules["detection_limit_multiple"], int(rules["detection_limit_seeds"])
    drawn = ratio_ranges(key, ranges, ratio) if ratio else ranges
    ticks = int(central[ratio.period]) if ratio else 0
    rows = []
    for index, sample in enumerate(draw(drawn, int(rules["sweep_samples"]), int(rules["sweep_seed"]), key)):
        if samples is not None and index not in samples:
            continue
        sample, realised = with_ratio(sample, ratio, ticks) if ratio else (sample, None)
        mutant = capped_seeds(sample_mutant(key, index, sample, central), key, fixed)
        first = _result(cache, mutant, key, workers, engine, child)
        row = {"index": index, "values": {k: format_value(v) for k, v in sample.items()}, "outcome": first["outcome"],
               "seeds": first["seeds"], "readouts": _readouts(first), "rerun": False, "error": first.get("error", "")}
        if ratio:
            row["ratio"] = realised
        if first["outcome"] not in ERRORED and near_limit(first, multiple) and first["seeds"] < fixed:
            # Refused before the rerun runs, not after (review MR-12, owner 2026-10-24): a criterion that fixes fewer
            # seeds than the declared count would run its own seeds again. One that never needs a rerun is swept.
            # The refusal is the criterion's result, with the samples that ran and no fraction, so the other criteria
            # and the record go on (T-159, owner 2026-10-29).
            own = own_seeds(key)
            if own is not None and own < fixed:
                rows.append({**row, "refused": True})
                print(f"{key}: refused at the rerun: {refusal_text(index, fixed, own)}", flush=True)
                return {"criterion": key, "refused": {"sample": index, "seeds": fixed, "own_seeds": own},
                        "samples": len(rows), "constants": _constants(drawn), "rows": rows}
            second = _result(cache, rerun_mutant(mutant, fixed), key, workers, engine, child)
            if second["outcome"] not in ERRORED and second["seeds"] != fixed:
                raise SystemExit(f"{key} sample {index}: the rerun took {second['seeds']} seeds, not {fixed}; the criterion "
                                 "fixes its own seed count (config/bowen/criteria.md), which the runner reads before the "
                                 "block and cap, so the sweep cannot rerun it at the declared count (M17.A.1)")
            row.update({"rerun": True, "first_outcome": first["outcome"], "outcome": second["outcome"],
                        "rerun_seeds": second["seeds"], "rerun_readouts": _readouts(second),
                        "error": second.get("error", "")})
        rows.append(row)
    result = {"criterion": key, **summarise(rows), "constants": _constants(drawn), "rows": rows}
    if ratio:
        result["ratio_split"] = ratio_split(rows, ratio)
    return result


# --- the named ratio's scope (D26, Q14) -------------------------------------------------------------------------

def measure_run_length(key: str, phase_d: bool) -> int:
    """The fast ticks a criterion's longest arm runs: seed 0 of each arm at the central constants, with the engine's
    tick (``criteria.run_tick``, through which every arm's ``scenario`` steps) wrapped to keep the highest tick
    reached. Raises if no arm steps a tick, since then the run length is unknown."""
    from src.bowen.ensemble import criteria

    if phase_d:
        from src.bowen.ensemble import criteria_d2
        from src.bowen.ensemble.criteria_d import CRITERIA_D
        from src.bowen.ensemble.criteria_d2 import CRITERIA_D2
        criterion = {**CRITERIA_D, **CRITERIA_D2}[key]
        # a run cached in the process steps no tick, so a second key sharing it would read 0 or part of its length
        criteria_d2.life_run.cache_clear()
        criteria_d2.negative_run_values.cache_clear()
        criteria_d2.supplier_run.cache_clear()
    else:
        criterion = criteria.CRITERIA[key]
    real, longest = criteria.run_tick, 0

    def counted(state, *args, **kwargs):
        nonlocal longest
        real(state, *args, **kwargs)
        longest = max(longest, state.tick)

    criteria.run_tick = counted
    try:
        for arm in criterion.arms:
            criterion.arm(arm, 0, criterion.settings)
    finally:
        criteria.run_tick = real
    if not longest:
        raise SystemExit(f"{key}: no arm stepped a fast tick, so its run length is unknown")
    return longest


# The measurement's own source is in each length's key: the code hash covers the engine, not this file, so a changed
# way of measuring would otherwise read lengths measured the old way (P8).
MEASURED_BY = hashlib.sha256(inspect.getsource(measure_run_length).encode("utf-8")).hexdigest()


def run_length(cache: Cache, key: str, phase_d: bool, workers: int | None, code: str) -> int:
    """``key``'s run length from the cache, measured first when missing and ``workers`` is given; without, a missing
    one raises ``KeyError``, as a missing result does."""
    cache_key = result_key(code, {"run_length": "seed 0, the longest arm, central constants",
                                  "measured_by": MEASURED_BY}, key)
    cached = cache.get(cache_key)
    if cached is None:
        if workers is None:
            raise KeyError(f"{key}: no cached run length for the current code")
        cache.put(cache_key, {"run_length_of": key, "ticks": measure_run_length(key, phase_d)})
        cached = cache.get(cache_key)
    return int(cached["ticks"])


def ratio_scope(ratio: Ratio, ticks: int | None, period: int) -> dict:
    """Whether ``ratio`` enters a criterion whose run is ``ticks`` long: only when it is longer than ``period`` fast
    ticks (Q14). ``ticks`` None: a criterion declared, not run, whose run length was not measured."""
    return {"ratio": ratio.name, "run_ticks": ticks, "period": period,
            "entered": None if ticks is None else ticks > period}


def central_verdicts() -> dict[str, dict]:
    out = {}
    for path in ENSEMBLE_RECORDS:
        for row in record_json(path):
            out[row["criterion"]] = {"outcome": row["outcome"], "class": row["class"], "record": path.stem}
    return out


# --- rendering --------------------------------------------------------------------------------------------------

def _fraction(s: dict) -> str:
    if "not_run" in s:
        return "declared, not run"
    if "refused" in s:
        return "refused at the rerun"
    return f"{s['held']} of {s['counted']}" if s["counted"] else "no counted sample"


def _split_cell(s: dict, side: str) -> str:
    split = s.get("ratio_split")
    return f"{split[side]['held']} of {split[side]['counted']}" if split else "—"


def _undeclared_line(results: list[dict], centrals: dict[str, dict]) -> str:
    """The directional criteria of the ensemble records that the config declares no ranges for, so the record shows
    what was not swept (P2) and not only what was: `M17.E.1` asks for every directional criterion."""
    swept = {s["criterion"] for s in results}
    left = [f"`{key}` ({c['class']}, {c['outcome']})" for key, c in centrals.items()
            if c["class"] in DIRECTIONAL and key not in swept]
    if not left:
        return "Every directional criterion of the ensemble records has ranges declared in `config/sweep/sweep.md`."
    return ("Directional criteria of the ensemble records with no ranges declared in `config/sweep/sweep.md`, so not "
            f"swept: {', '.join(left)}.")


def _scope_lines(results: list[dict], ratios: list[Ratio]) -> list[str]:
    lines = []
    for ratio in ratios:
        scoped = [s for s in results if s.get("ratio_scope", {}).get("ratio") == ratio.name]
        period = scoped[0]["ratio_scope"]["period"] if scoped else None
        entered = [s for s in scoped if s["ratio_scope"]["entered"]]
        lines += ["", f"## The named ratio `{ratio.name}` (`M17.E.1`): where it entered", "",
                  f"`{ratio.name}` = `{ratio.numerator}` ÷ (`{ratio.period}` × `{ratio.denominator}`), {ratio.grade}: "
                  f"central value {ratio.central:.4g}, range {ratio.low:.4g}–{ratio.high:.4g} ({ratio.scale}). The units "
                  "differ: the numerator is a share per week (per slow tick), the denominator a share per contact, so "
                  "the ratio is per week ÷ per contact. It entered the set of every swept criterion whose run is longer "
                  f"than `{ratio.period}` ({period}) fast ticks, so that a slow tick fires before the run's last tick, "
                  "and of no other (Q14); in each entered criterion every sample drew the ratio and "
                  f"`{ratio.denominator}` and derived `{ratio.numerator}` from them. A run length is measured: seed 0 "
                  "of each arm at the central constants, the longest arm's fast ticks. "
                  f"{len(entered)} of {len(scoped)} criteria entered.", "",
                  "| Criterion | Run (fast ticks) | The ratio |", "|---|---|---|"]
        for s in scoped:
            scope = s["ratio_scope"]
            if scope["entered"] is None:
                why = "not entered: declared, not run, so no run length was measured"
            elif scope["entered"]:
                why = f"entered: longer than `{ratio.period}` ({period}), so a slow tick fires before its last tick"
            else:
                why = (f"not entered: not longer than `{ratio.period}` ({period}), so tie wear acts at no slow tick "
                       "before its last tick")
            run = "—" if scope["run_ticks"] is None else str(scope["run_ticks"])
            lines.append(f"| `{s['criterion']}` | {run} | {why} |")
    return lines


def render(results: list[dict], centrals: dict[str, dict], rules: dict, engine: str, phase_d_engine: str,
           ratios: list[Ratio] = ()) -> str:
    lines = [
        "# Version 2 sweep record (`M17.E.1`, the stage-end sweep)",
        "",
        "Generated by `tools/version_2_sweep.py`; do not edit. **Every number here is a measurement of a range, not a",
        "verdict.** For each criterion below, the `[I]` constants its mechanism reads were drawn jointly over the ranges",
        "declared in `config/sweep/sweep.md` and the criterion was run once per sample; *held* is the number of samples",
        "whose verdict was PASS, of the samples that gave a verdict. The gating verdict is the one in the criterion's",
        "ensemble record (*central verdict*); a fraction here changes no verdict and is never written as a pass or a",
        "fail. A premise passing is never a finding (`M11.5`), and no premise is swept. A criterion shown as *declared,",
        "not run* is listed under that heading in `config/sweep/sweep.md`: its ranges are declared, the cache holds no",
        "result of it, and no number is shown for it. A criterion shown as *refused at the rerun* had a sample that",
        "needed the rerun below while the criterion fixes fewer seeds of its own; the sweep refuses it at that sample",
        "(`M17.A.1`), so it has no fraction, and the samples that ran up to that one are shown, not counted.",
        "",
        f"The sweep's rules (`config/sweep/sweep.md`, each `[I]`): `sweep_samples` {rules['sweep_samples']} per criterion,",
        f"`sweep_seed` {rules['sweep_seed']}; the detection-limit rule (`M17.A.1`, plan D8): a sample whose first run left a",
        f"gating effect within {rules['detection_limit_multiple']} half-widths of zero was run again at a fixed",
        f"{rules['detection_limit_seeds']} seeds and its verdict is the second run's (*reruns*). *Undetermined* samples did",
        "not converge and do not count as holding; *errored* samples (the run raised, did not import or failed) are",
        "counted here and left out of the denominator, never dropped.",
        "",
        f"`sweep_samples` {rules['sweep_samples']} is the pilot's count (`docs/implementation_plan_version_2.md` D10), kept for the",
        "full sweeps: one sample is an eighth of a fraction, so no band is drawn round it and no *narrow* mark is read,",
        "which needs at least 32 samples (D14).",
        "",
        f"engine_hash: {engine}",
        f"phase_d_engine_hash: {phase_d_engine}",
        "",
        "A Phase C criterion is run by `tools/mutant_runner.py` and its results cached under `engine_hash`; a Phase D",
        "criterion by `tools/phase_d_mutant_child.py` under `phase_d_engine_hash`, which adds that child and the source of",
        "`apply` and `run_in_copy`. Both are kept in `docs/records_cache/sweep_v2.json`; this file is rendered from that",
        "cache.",
        "",
    ]
    split_head = "".join(f" Held below `{r.name}` {r.central:.3g} (per week ÷ per contact) | Held at or above it |"
                         for r in ratios[:1])
    lines += [f"| Criterion | Class | Central verdict | Constants swept (low–high) | Held |{split_head} Undetermined | "
              "Reruns at fixed count | Errored |",
              "|---|---|---|---|---|" + "---|---|" * len(ratios[:1]) + "---|---|---|"]
    for s in results:
        c = centrals[s["criterion"]]
        swept = "; ".join(f"`{x['constant']}` {x['low']:g}–{x['high']:g}" for x in s["constants"])
        if s.get("ratio_split") or (s.get("ratio_scope") or {}).get("entered"):
            swept += f"; `{ratios[0].numerator}` derived"
        split = "".join(f" {_split_cell(s, 'below')} | {_split_cell(s, 'above')} |" for _r in ratios[:1])
        if "not_run" in s or "refused" in s:
            lines.append(f"| `{s['criterion']}` | {c['class']} | {noted(s['criterion'], c['outcome'])} | {swept} | "
                         f"{_fraction(s)} |{' — | — |' * len(ratios[:1])} — | — | — |")
            continue
        lines.append(f"| `{s['criterion']}` | {c['class']} | {noted(s['criterion'], c['outcome'])} | {swept} | "
                     f"{_fraction(s)} |{split} {s['undetermined']} | "
                     f"{s['reruns']} | {s['errored']} |")
    lines += ["", _undeclared_line(results, centrals)]
    lines += _scope_lines(results, list(ratios))
    for s in results:
        if "not_run" in s:
            lines += ["", f"## `{s['criterion']}` — declared, not run", "", f"Not run: {s['not_run']}"]
            continue
        if "refused" in s:
            refused = s["refused"]
            lines += ["", f"## `{s['criterion']}` — refused at the rerun (`M17.A.1`)", "",
                      f"{refusal_text(refused['sample'], refused['seeds'], refused['own_seeds'])}. No fraction is "
                      "formed and no later sample was run; the samples below ran before the refusal and are shown, not "
                      "counted.", ""]
        else:
            lines += ["", f"## `{s['criterion']}` — {_fraction(s)} samples held", ""]
        if s["criterion"] in VERDICT_NOTES:
            lines += [f"Central verdict {centrals[s['criterion']]['outcome']}: {VERDICT_NOTES[s['criterion']]}.", ""]
        if s.get("ratio_split"):
            split = s["ratio_split"]
            lines += [f"`{split['ratio']}` (per week ÷ per contact) entered: held {split['below']['held']} of "
                      f"{split['below']['counted']} below its central value {split['central']:.4g} and "
                      f"{split['above']['held']} of {split['above']['counted']} at or above it.", ""]
        lines += ["| Sample | Values | Seeds | Rerun | Verdict | Gating readouts (mean difference ± half-width) |",
                  "|---|---|---|---|---|---|"]
        for r in s["rows"]:
            values = ", ".join(f"`{k}` {v}" for k, v in r["values"].items())
            if r.get("ratio") is not None:
                values += f"; ratio {r['ratio']:.4g} (per week ÷ per contact)"
            seeds = f"{r['seeds']} then {r['rerun_seeds']}" if r["rerun"] else str(r["seeds"])
            rerun = (f"yes (first {r['first_outcome']})" if r["rerun"] else
                     f"needed; refused (first {r['outcome']}; `M17.A.1`)" if r.get("refused") else "no")
            verdict = "—" if r.get("refused") else r["outcome"]  # a near-limit sample's verdict is its rerun's: none
            shown = r["rerun_readouts"] if r["rerun"] else r["readouts"]
            readouts = "; ".join(f"`{x['readout']}` {x['mean_difference']:+.3g} ± {abs(x['half_width']):.2g}" for x in shown)
            if r["error"]:
                readouts = f"*{r['error']}*"
            lines.append(f"| {r['index']} | {values} | {seeds} | {rerun} | {verdict} | {readouts} |")
    lines += ["", "## Machine-readable", "", "```json", json.dumps(results, indent=1, default=float), "```", ""]
    return "\n".join(lines)


def _checked(only: list[str] | None = None) -> tuple[dict, dict, list[Ratio]]:
    """The rules, the ranges to sweep and the named ratios, once every declared key has been checked (a central record,
    a directional class) and every key of ``only`` is found declared: nothing runs before all of it passes."""
    config = load_config()
    rules, ranges = config
    ratios = list(getattr(config, "ratios", ()))
    if len(ratios) > 1:
        raise SystemExit(f"{len(ratios)} named ratios declared; the tool sweeps one (M17.E.1 names one)")
    centrals = central_verdicts()
    for key in ranges:
        if key not in centrals:
            raise SystemExit(f"{key}: swept but in no ensemble record")
        if centrals[key]["class"] not in DIRECTIONAL:
            raise SystemExit(f"{key}: a {centrals[key]['class']} is not swept (M11.5; plan D10)")
    unknown = [key for key in only or () if key not in ranges]
    if unknown:
        raise SystemExit(f"{', '.join(unknown)}: not declared in config/sweep/sweep.md; nothing ran")
    return rules, {key: declared for key, declared in ranges.items() if only is None or key in only}, ratios


def _constants(ranges: list[Range]) -> list[dict]:
    return [{"constant": r.constant, "low": r.low, "high": r.high, "scale": r.scale, "grade": r.grade} for r in ranges]


def _not_run(cache: Cache, ranges: dict[str, list[Range]]) -> dict[str, str]:
    """The keys of ``ranges`` listed as declared, not run in the config, once none of them is found with a result in
    the cache: a key that has run is taken off the list before the record is rendered, never shown as not run."""
    listed = {key: why for key, why in not_run_keys().items() if key in ranges}
    ran = sorted({r.get("criterion") for r in cache.entries.values()} & set(listed))
    if ran:
        raise SystemExit(f"{', '.join(ran)}: listed under 'Declared, not run' in config/sweep/sweep.md but the cache "
                         "holds a result for it; take it off that list, then render the record")
    return listed


def sweep(cache: Cache, workers: int | None = None, only: list[str] | None = None,
          samples: frozenset[int] | None = None) -> list[dict]:
    """Each criterion's result, in the config's order; with ``only``, those criteria alone (a share of a run split
    across machines, docs/two_mac_sweep.md). With ``workers``, missing results are run first; without, a missing
    result raises ``KeyError``. Without ``only``, a key listed as declared, not run is shown as that and nothing of it
    runs; ``only`` runs such a key like any other (that is how it comes to be run)."""
    rules, ranges, ratios = _checked(only)
    if samples is not None and not samples <= set(range(int(rules["sweep_samples"]))):
        raise SystemExit(f"--samples {sorted(samples)}: a sample number is 0 to {int(rules['sweep_samples']) - 1}")
    central, centrals, engine, phase_d_engine = central_values(), central_verdicts(), engine_hash(), phase_d_engine_hash()
    not_run = {} if only else _not_run(cache, ranges)
    code = code_hash() if ratios else ""
    results = []
    for key, declared in ranges.items():
        phase_d = centrals[key]["record"] in PHASE_D_RECORDS
        scope = None
        if ratios:
            ticks = None if key in not_run else run_length(cache, key, phase_d, workers, code)
            scope = ratio_scope(ratios[0], ticks, int(central[ratios[0].period]))
        ratio = ratios[0] if scope and scope["entered"] else None
        if key in not_run:
            result = {"criterion": key, "not_run": not_run[key], "constants": _constants(declared), "rows": []}
        elif phase_d:
            result = sweep_criterion(cache, key, declared, rules, central, workers, phase_d_engine, PHASE_D_CHILD.name,
                                     ratio, samples)
        else:
            result = sweep_criterion(cache, key, declared, rules, central, workers, engine, ratio=ratio, samples=samples)
        if scope:
            result["ratio_scope"] = scope
        results.append(result)
    return results


def build(cache: Cache, workers: int | None = None) -> str:
    """The record, from the cache. With ``workers``, missing results are run first; without, a missing result raises
    ``KeyError``, so a test can check the committed record without running anything."""
    results = sweep(cache, workers)
    config = load_config()
    return render(results, central_verdicts(), config[0], engine_hash(), phase_d_engine_hash(),
                  list(getattr(config, "ratios", ())))


# --- the NumPy version ------------------------------------------------------------------------------------------

def sweep_numpy_pin() -> str:
    """The NumPy version the sweep machines run, from ``requirements-sweep.txt``'s one ``numpy==`` line."""
    pins = re.findall(r"^numpy==(\S+)\s*(?:#.*)?$", SWEEP_REQUIREMENTS.read_text(encoding="utf-8"), re.MULTILINE)
    if len(pins) != 1:
        raise SystemExit(f"{SWEEP_REQUIREMENTS.name}: {len(pins)} numpy== lines, not one")
    return pins[0]


def check_numpy(cache: Cache, version: str, pin: str) -> None:
    """Refuse a run under a NumPy other than the pin, or other than the one the cache's results were made under, and
    record the version in the cache's ``meta``, outside the result keys: a key that carried it would orphan every
    cached result. A cache that holds results and records no version is of unknown origin and is refused; only a new
    or empty cache takes the running version (the committed cache was stamped 1.26.4 on 2026-10-23, the version all
    its results were made under on davemini2)."""
    if version != pin:
        raise SystemExit(f"NumPy {version} is installed; the sweep machines run {pin} ({SWEEP_REQUIREMENTS.name}). "
                         "Nothing ran.")
    recorded = cache.meta.get("numpy")
    if recorded is None and cache.entries:
        raise SystemExit(f"{cache.path.name}: holds {len(cache.entries)} results and records no NumPy version, so "
                         "they cannot be shown to match this one. Nothing ran.")
    if recorded is not None and recorded != version:
        raise SystemExit(f"{cache.path.name}: its results were made under NumPy {recorded}, and NumPy {version} is "
                         "installed. Nothing ran.")
    cache.meta["numpy"] = version


def _shown(path: Path) -> Path:
    return path.relative_to(REPO) if path.is_relative_to(REPO) else path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--criteria", nargs="+", metavar="KEY",
                        help="run only these criteria and write only the cache, never the record (one machine's "
                             "share, docs/two_mac_sweep.md); every declared key is still checked first")
    parser.add_argument("--recompute", action="store_true",
                        help="with --criteria: drop those criteria's cached results first and run them again, so a "
                             "merge compares two machines' results for the same runs (docs/two_mac_sweep.md)")
    parser.add_argument("--samples", nargs="+", type=int, metavar="N",
                        help="with --criteria: run only these sample numbers of each, so two machines can share one "
                             "criterion (docs/two_mac_sweep.md)")
    parser.add_argument("--render-only", action="store_true",
                        help="run nothing: render the record from the cache, or stop if a result is missing")
    args = parser.parse_args(argv)
    if args.criteria and args.render_only:
        parser.error("--criteria runs a share and writes no record; --render-only runs nothing")
    if args.recompute and not args.criteria:
        parser.error("--recompute reruns the criteria named by --criteria, and needs them")
    if args.samples and not args.criteria:
        parser.error("--samples picks samples of the criteria named by --criteria, and needs them")
    cache = Cache(CACHE_NAME)
    if not args.render_only:
        check_numpy(cache, np.__version__, sweep_numpy_pin())
    if args.criteria:
        dropped: dict = {}
        if args.recompute:
            _checked(args.criteria)  # every key checked before any result is dropped
            dropped = {k: r for k, r in cache.entries.items() if r.get("criterion") in args.criteria}
            for k in dropped:
                del cache.entries[k]
            print(f"dropped {len(dropped)} cached result(s) of {', '.join(args.criteria)} to run them again")
        try:
            results = sweep(cache, args.workers, args.criteria, frozenset(args.samples) if args.samples else None)
        finally:
            # A result whose rerun failed, or that an interrupt or error stopped before it ran again, is not lost: the
            # earlier one is put back and counted, and the file is written whatever stopped the run (review MR-25).
            kept = {k: r for k, r in dropped.items() if k not in cache.entries}
            cache.entries.update(kept)
            if kept:
                print(f"{len(kept)} of {len(dropped)} result(s) not run again (failed or interrupted); the earlier "
                      "ones kept")
            cache.flush()  # every entry kept: the other share's results and earlier ones are not this run's to prune
        refused = [r["criterion"] for r in results if "refused" in r]  # said last: `status` shows the log's tail
        print(f"swept {len(results)} criteria into {_shown(cache.path)}"
              + (f", {len(refused)} of them refused at the rerun (`M17.A.1`): {', '.join(refused)}" if refused else "")
              + "; the record is not written until every share is merged (tools/merge_cache.py) and rendered "
              "(--render-only)")
        return exit_status()
    try:
        text = build(cache, None if args.render_only else args.workers)
    except KeyError as missing:
        raise SystemExit(f"{missing.args[0]}; the record is not written") from None
    cache.save()
    write_text_atomic(RECORD, text)
    print(f"wrote {_shown(RECORD)}")
    return exit_status()


if __name__ == "__main__":
    raise SystemExit(main())
