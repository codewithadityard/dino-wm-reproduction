# CEM diagnosis plan (branch `exp/cem-diagnosis`, draft for approval)

**Hypothesis.** Plain CEM's real success fell from 0.58 (step 9) to 0.28 (step 30) because the planner
exploits world-model errors: the model's predicted objective keeps improving while the real outcome gets worse.

## 1. Protocol (same as `vla-p2-r3cem`, results/p2_r3_cem.md)

- Official checkpoint (epoch 65), decoder off (same `has_decoder: false` copy), repo `0a9492f`.
- plan_wall.yaml + conf/planner/cem.yaml merged exactly as before (`PLANNERS["cem"]` in scripts/p2_run.py:
  300 samples, top-30, horizon 5, var_scale 1, 30 opt steps, `eval_every 1`), seed 99, the same 50 pairs.
- Kaggle T4, one GPU, one planning run.

## 2. What is logged at every CEM step 1–30 (means over the 50 pairs; per-pair values also kept)

At each step the official code already executes `mu` (the plan CEM would return if stopped there) in the
simulator via `PlanEvaluator.eval_actions` and logs success and state distance. We add two numbers there:

| Name | Definition | Source |
|---|---|---|
| a) Predicted objective `P` | CEM's own objective (`objectives.py`, alpha 1, mode last: visual MSE + proprio MSE) between the **model's predicted** final latent for `mu` and the goal latent | new (the rollout already exists in `eval_actions`) |
| b1) Real embedding distance `R` | the same formula between the **encoded real** final observation and the goal latent (visual term also reported alone) | new |
| b2) Real state distance `D` | `mean_state_dist` | already logged by the official code |
| b3) Success rate `S` | `success_rate` (final distance < 4.5) | already logged |

`P` and `R` use the same formula and scale, so they can be compared directly.

## 3. Logging only: how and how it is checked

- Code: a small launcher run in place of `plan.py`. It wraps `PlanEvaluator._compute_rollout_metrics`: it
  calls the original unchanged, then computes `P` and `R` under `torch.no_grad()` and `torch.random.fork_rng()`
  (CPU and CUDA RNG saved and restored), then starts `plan.py`'s own `main`. Official files are not edited.
- Why `fork_rng`: plan.py never calls `model.eval()`, and the checkpoint has `predictor.emb_dropout=0.1`, so CEM's
  rollouts draw from the CUDA RNG. Without restoring it, our extra encoder pass could change later samples.
- **Stop rule (as requested):** per-step success rates must equal the earlier run: steps 1–10 = 0.0, 0.02, 0.24,
  0.48, 0.46, 0.44, 0.48, 0.52, 0.58, 0.54 and step 30 = 0.28. Any mismatch: no verdict, report and stop.
- Also reported, not a stop rule: final `mean_state_dist` vs. the earlier 9.360461272284645.

## 4. Decision rule (fixed before the run)

For each of `P`, `R`, `D`: per-pair change Δ = value(step 30) − value(step 9), 95 % paired t-interval over the
50 pairs (no randomness). Direction = **down** if the interval is below 0, **up** if above 0, else **flat**.

- **SUPPORTED:** `P` down, `R` up, `D` up, and `S(30) < S(9)`.
- **NOT SUPPORTED:** `P` and `R` move together (both down or both up).
- **INCONCLUSIVE:** anything else (e.g. one of them flat, or `R` and `D` disagree).

`S(30) < S(9)` already holds if the stop rule passes (0.28 < 0.58). Also reported (descriptive, not part of
the rule): the number of pairs whose `P` fell while `R` rose from step 9 to 30.

## 5. Code and tests

- `scripts/p2_cem_diag_plan.py` (runs in the DINO-WM venv): the launcher above, ~30 lines.
- `p2/cem_diag.py` (numpy only): read logs.json, per-step table, stop-rule check, intervals, verdict, markdown.
- `scripts/p2_run.py cem_diag`: setup as before, run the launcher with the same overrides (300-min limit), then
  write `results/p2_cem_diagnosis.md` and one figure `results/p2_cem_diagnosis.png` (3 panels, shared x =
  step 1–30: `P` and `R`; `D`; `S`).
- `scripts/kaggle_run.py`: allow a commit on any pushed branch (now it requires origin/main).
- Tests: laptop pytest for `p2/cem_diag.py` (verdict cases, interval, stop rule). **Kaggle CPU** smoke test
  (no GPU quota): 2 pairs, 8 samples, 3 steps, run once with `plan.py` and once with the launcher; the
  official log entries must be identical and the new keys present. Smoke-test numbers are not results.

## 6. GPU estimate

The earlier CEM run planned for 190.8 min (session 198.1 min on the ledger). Added work per step: one
encoder pass on 50 goal and 50 final images, against 50 × 300 model rollouts per step: negligible.
**Estimate: ~200 T4-minutes** (one session; second GPU idle), plus the CPU smoke test (~20 min, no GPU quota).
Queue time not included. Entries go in docs/gpu_ledger.md and the launcher in docs/deviations.md.
