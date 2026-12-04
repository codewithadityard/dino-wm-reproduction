"""Analysis of the CEM diagnosis run (docs/cem_diagnosis_plan.md). NumPy only, so it is tested on the laptop.

Input: the official logs.json written by scripts/p2_cem_diag_plan.py (one JSON object per line: one per CEM step
with keys "plan_0/<name>" and "step", then one "final_eval/<name>" line).
"""
import json
import math
from pathlib import Path

import numpy as np

# Per-step success rates of the earlier run vla-p2-r3cem (results/p2_cem_investigation.md, results/p2_r3_cem.md)
EXPECTED_SUCCESS = {1: 0.0, 2: 0.02, 3: 0.24, 4: 0.48, 5: 0.46, 6: 0.44, 7: 0.48, 8: 0.52, 9: 0.58, 10: 0.54,
                    30: 0.28}
EARLIER_FINAL_STATE_DIST = 9.360461272284645  # final_eval/mean_state_dist of vla-p2-r3cem
N_PAIRS = 50
T95 = 2.0096  # two-sided 95 % quantile of Student's t with 49 degrees of freedom (n = 50 pairs)
STEP_A, STEP_B = 9, 30
QUANTITIES = {"P": "pred_obj_per_pair", "R": "real_obj_per_pair", "D": "state_dist_per_pair"}


def read_logs(path):
    """Returns ({step: {name: value}}, {name: value} of the final_eval line)."""
    steps, final = {}, {}
    for line in Path(path).read_text().splitlines():
        entry = json.loads(line)
        values = {k.split("/", 1)[1]: v for k, v in entry.items() if "/" in k}
        if "step" in entry:
            steps[entry["step"]] = values
        elif any(k.startswith("final_eval/") for k in entry):
            final = values
    return steps, final


def success_check(steps):
    """[(step, expected, measured or None, ok)] for the stop rule."""
    rows = []
    for s, expected in EXPECTED_SUCCESS.items():
        got = steps.get(s, {}).get("success_rate")
        rows.append((s, expected, got, got is not None and abs(got - expected) < 1e-9))
    return rows


def paired_change(before, after):
    """Mean of (after - before) over the pairs and its 95 % paired t-interval (low, high)."""
    d = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    assert len(d) == N_PAIRS, f"expected {N_PAIRS} pairs, got {len(d)}"
    half = T95 * d.std(ddof=1) / math.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half


def direction(low, high):
    return "down" if high < 0 else "up" if low > 0 else "flat"


def verdict(dirs, success_a, success_b):
    """The decision rule fixed in docs/cem_diagnosis_plan.md section 4."""
    if dirs["P"] == "down" and dirs["R"] == "up" and dirs["D"] == "up" and success_b < success_a:
        return "SUPPORTED"
    if dirs["P"] == dirs["R"] != "flat":
        return "NOT SUPPORTED"
    return "INCONCLUSIVE"


def analyse(steps):
    """Changes from STEP_A to STEP_B, directions, verdict and the descriptive pair count."""
    a, b = steps[STEP_A], steps[STEP_B]
    changes = {q: paired_change(a[key], b[key]) for q, key in QUANTITIES.items()}
    dirs = {q: direction(lo, hi) for q, (_, lo, hi) in changes.items()}
    p_fell_r_rose = sum(pb < pa and rb > ra for pa, pb, ra, rb in zip(
        a["pred_obj_per_pair"], b["pred_obj_per_pair"], a["real_obj_per_pair"], b["real_obj_per_pair"]))
    return {"changes": changes, "dirs": dirs, "p_fell_r_rose": p_fell_r_rose,
            "verdict": verdict(dirs, a["success_rate"], b["success_rate"])}


def step_table(steps):
    lines = ["| Step | Success | P: predicted objective | R: real embedding distance | R, visual term | "
             "D: real state distance |", "|---|---|---|---|---|---|"]
    for s in sorted(steps):
        v = steps[s]
        lines.append(f"| {s} | {v['success_rate']:.2f} | {v['pred_obj']:.4f} | {v['real_obj']:.4f} | "
                     f"{v['real_obj_visual']:.4f} | {v['mean_state_dist']:.3f} |")
    return lines


def steps_from_report(text):
    """{step: values} from the per-step table of results/p2_cem_diagnosis.md (4 decimals; state distance 3), for
    redrawing the plot without the raw logs."""
    keys = ("success_rate", "pred_obj", "real_obj", "real_obj_visual", "mean_state_dist")
    rows = [line.strip("|").split("|") for line in text.splitlines() if line.startswith("| ")]
    return {int(r[0]): dict(zip(keys, map(float, r[1:]))) for r in rows if r[0].strip().isdigit() and len(r) == 6}
