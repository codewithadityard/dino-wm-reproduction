"""p2/cem_diag.py on synthetic logs in the official logs.json format (no torch; runs on the laptop)."""
import json

import numpy as np
import pytest

from p2 import cem_diag as cd


def entry(step, success, pred, real, state):
    """One logs.json line as plan_0 writes it; pred/real/state are per-pair lists."""
    v = {"success_rate": success, "mean_state_dist": float(np.mean(state)), "pred_obj": float(np.mean(pred)),
         "pred_obj_visual": float(np.mean(pred)), "real_obj": float(np.mean(real)),
         "real_obj_visual": float(np.mean(real)), "pred_obj_per_pair": list(pred), "real_obj_per_pair": list(real),
         "state_dist_per_pair": list(state)}
    return {**{f"plan_0/{k}": x for k, x in v.items()}, "step": step}


def write_logs(tmp_path, p30, r30, d30, success=None):
    """Steps 1-30 with the expected success rates; steps 9 and 30 carry the given per-pair shifts."""
    rng = np.random.default_rng(0)  # test data only
    base = rng.uniform(1, 2, size=(3, cd.N_PAIRS))
    noise = lambda: rng.normal(0, 0.01, cd.N_PAIRS)
    lines = []
    for s in range(1, 31):
        sr = (success or {}).get(s, cd.EXPECTED_SUCCESS.get(s, 0.5))
        shift = (p30, r30, d30) if s == 30 else (0, 0, 0)
        lines.append(entry(s, sr, *(base[i] + shift[i] + noise() for i in range(3))))
    lines.append({"final_eval/success_rate": 0.28, "final_eval/mean_state_dist": 9.0})
    path = tmp_path / "logs.json"
    path.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    return path


def test_read_logs_and_success_check(tmp_path):
    steps, final = cd.read_logs(write_logs(tmp_path, 0, 0, 0))
    assert sorted(steps) == list(range(1, 31)) and final["mean_state_dist"] == 9.0
    assert all(ok for *_, ok in cd.success_check(steps))
    assert len(cd.step_table(steps)) == 32


def test_success_mismatch_is_caught(tmp_path):
    steps, _ = cd.read_logs(write_logs(tmp_path, 0, 0, 0, success={9: 0.56}))
    bad = [s for s, _, _, ok in cd.success_check(steps) if not ok]
    assert bad == [9]


@pytest.mark.parametrize("p30, r30, d30, expected", [
    (-0.5, 0.5, 0.5, "SUPPORTED"),        # prediction improves, reality gets worse
    (-0.5, -0.5, -0.5, "NOT SUPPORTED"),  # both improve
    (0.5, 0.5, 0.5, "NOT SUPPORTED"),     # both get worse
    (-0.5, 0.5, -0.5, "INCONCLUSIVE"),    # embedding and state distance disagree
    (-0.5, 0.0, 0.5, "INCONCLUSIVE"),     # real embedding distance flat
])
def test_verdict(tmp_path, p30, r30, d30, expected):
    steps, _ = cd.read_logs(write_logs(tmp_path, p30, r30, d30))
    assert cd.analyse(steps)["verdict"] == expected


def test_paired_interval_matches_formula():
    before, after = np.zeros(50), np.arange(50.0)
    mean, lo, hi = cd.paired_change(before, after)
    half = 2.0096 * np.std(after, ddof=1) / np.sqrt(50)
    assert mean == pytest.approx(24.5) and (lo, hi) == pytest.approx((24.5 - half, 24.5 + half))
    assert cd.direction(lo, hi) == "up" and cd.direction(-1, 1) == "flat" and cd.direction(-2, -1) == "down"


def test_success_must_fall_for_supported():
    assert cd.verdict({"P": "down", "R": "up", "D": "up"}, 0.58, 0.58) == "INCONCLUSIVE"


def test_steps_from_report_reads_the_table(tmp_path):
    steps, _ = cd.read_logs(write_logs(tmp_path, -0.5, 0.5, 0.5))
    parsed = cd.steps_from_report("\n".join(cd.step_table(steps)))
    assert sorted(parsed) == list(range(1, 31))
    assert parsed[30]["pred_obj"] == pytest.approx(steps[30]["pred_obj"], abs=1e-4)
    assert parsed[9]["success_rate"] == steps[9]["success_rate"]
