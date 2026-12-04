# Reproducing DINO-WM planning on the Wall environment

DINO-WM (ICML 2025) plans with a world model built on frozen DINOv2 features; I re-ran its planning evaluation with the official code and checkpoint on free Kaggle T4 GPUs.

## Results at a glance

<!-- BEGIN glance -->
- **MPC-CEM:** 46/50 = 92% (CI 81.2–96.8) vs. paper 0.96: consistent; stopped after 4 MPC iterations by our time limit.
- **Plain CEM:** 14/50 = 28% (CI 17.5–41.7) vs. paper 0.74: not reproduced; investigated in [results/p2_cem_investigation.md](results/p2_cem_investigation.md).
- **CEM success vs. optimisation steps:** peaked at 0.58 (step 9) and fell to 0.28 (step 30). Observed: more optimisation lowered real success. One possible reading: the planner exploits errors of the world model (tested in the next bullet).
- **Diagnosis** ([results/p2_cem_diagnosis.md](results/p2_cem_diagnosis.md)): from CEM step 9 to 30, the world model's predicted distance to goal fell (0.39 -> 0.10) while the real distance rose (0.34 -> 0.50) and success fell (58% -> 28%); 37/50 pairs show this. Consistent with the planner exploiting world-model errors (pre-registered test: SUPPORTED).

  ![Predicted vs. real distance to goal, state distance and success over 30 CEM steps](results/p2_cem_diagnosis.png)
- **Prediction error** (visual-feature MSE, [results/p2_r4.md](results/p2_r4.md)): 0.01547 at 1 model step and 0.05953 at 9 (45 simulator steps), vs. 0.3466 and 0.623 for a "nothing moves" baseline (about 22x lower at 1 step and 10x lower at 9 steps than the baseline).
<!-- END glance -->

**Scope:** evaluation and planning reproduced with the official checkpoint; training not reproduced (one epoch ≈ 2.5 h on a T4, an estimate: [why our own training was dropped](#why-our-own-training-was-dropped)).

Every number below is copied by a script (`scripts/make_readme.py`) from the result files that the Kaggle runs wrote. Every deviation from the paper or the official code is logged in [docs/deviations.md](docs/deviations.md), and every GPU minute is in [docs/gpu_ledger.md](docs/gpu_ledger.md).

## Results

<!-- BEGIN p2 -->
**MPC-CEM: 46/50 (92%, CI 81.2–96.8) after 4 MPC iterations, stopped by our time limit; the paper reports 0.96; the intervals are consistent.**

| Planner | Successes | Rate (%) | Wilson 95 % CI (%) | Paper | Stopped |
|---|---|---|---|---|---|
| MPC-CEM (plan_wall.yaml) | 46/50 | 92.0 | 81.2–96.8 | 0.96 (Table 1) | after 4 MPC iterations (our 300-min limit; ~75 min per iteration on a T4) |
| Plain CEM, open loop (conf/planner/cem.yaml) | 14/50 | 28.0 | 17.5–41.7 | 0.74 (Table 8) | after the 30 CEM optimisation steps (finished; 190.8 min) |

- Cumulative successes after MPC iterations 1–4: 27, 44, 46, 46 of 50. The paper's 0.96 lies inside our CI.
- The paper does not state its iteration limit (checked in `results/p2_r3.md`), so "after 4 iterations" is our stopping point, not the paper's.
- **Plain CEM does not reproduce (28% vs 0.74). The cause is not known.** Hypotheses from `results/p2_cem_investigation.md`, in its order; none is confirmed:
  1. Goal reachability: `random_state` goals may not be reachable in the 25 env steps an open-loop plan executes. In our MPC-CEM run, 27 of 50 pairs reached the goal within the first 25 steps. The paper does not state its goal source or horizon.
  2. More CEM optimisation steps lowered real success (0.58 at step 9, 0.28 at step 30). Measured, but even 0.58 is below 0.74, so it cannot explain the gap alone.
  3. The released checkpoint is from epoch 65, not 100. MPC's replanning can compensate for a weaker model; single-shot CEM cannot.
  4. Table 8's sample count and top-K are not stated; we ran the repo's 300 and 30.
  5. Success may be counted at any step in the paper, but only at the final step in the code.
- Plain CEM: 14/50 (28%, CI 17.5–41.7); the paper's 0.74 is outside our CI. CPU-only comparison of paper, repo and our run: `results/p2_cem_investigation.md`. Run `vla-p2-r3cem` (commit `d158e21`, fixed settings: cem.yaml merged as the official sweep does; `results/p2_r3_cem.md`). The official `final_eval/success_rate` is 0.28.
- The official code also evaluates after every CEM step (`eval_every: 1`). The rate was 0.0, 0.02, 0.24, 0.48, 0.46, 0.44, 0.48, 0.52, 0.58, 0.54 over steps 1–10, identical to MPC-CEM's first iteration (same pairs, same optimisation). It peaked at 0.58 (step 9) and fell to 0.28 by step 30: more optimisation steps lowered the real success rate. We report the final step, per the protocol, and do not pick a step by its result.
<!-- END p2 -->

Open-loop prediction error vs. horizon of the official checkpoint (1–9 model steps, 192 held-out trajectories, with a "nothing moves" baseline): [results/p2_r4.md](results/p2_r4.md).

## Setup

- Code and checkpoint: the official [DINO-WM](https://github.com/gaoyuezhou/dino_wm) repo (pinned commit) and its released Wall checkpoint (epoch 65).
- Setup: run in the repo's own Python 3.9 / torch 2.3 environment.
- What was compared: MPC-CEM (paper Table 1) and plain open-loop CEM (paper Table 8), each on the same 50 start/goal pairs with seed 99.
- Success rule: the final position is within 4.5 of the goal, computed from simulator states.
- The image decoder is not loaded. It only draws comparison plots and does not fit a 16 GB T4.

## Why our own training was dropped

Our own training was dropped: one epoch takes about 2.5 h on a T4, and the official validation loop runs out of memory at batch 128 ([results/p2_r2.md](results/p2_r2.md)).

The 2.5 h is an estimate, not a measured epoch, because validation crashed after its first iteration:
- Training part, measured: 116.8 min for the epoch's 554 steps (12.65 s/step), run `vla-p2-r2` v2 in [docs/gpu_ledger.md](docs/gpu_ledger.md).
- Validation, extrapolated: the log in [results/p2_r2.md](results/p2_r2.md) shows the validation bar at 1 of 62 iterations with 29.71 s/it, and still at 1 of 62 with 37.88 s/it just before the crash. At those rates, 62 iterations take 62 × 29.71–37.88 s ≈ 31–39 min.
- Together about 148–156 min, i.e. about 2.5 h.

## Limitations

- Our own training was not reproduced, the decoder plots are missing, MPC-CEM was stopped by our time limit after 4 MPC iterations, plain CEM did not reproduce the paper's 0.74, and 50 start/goal pairs give wide CIs.
- Hypothesis "the planner exploits world-model errors" (why plain CEM's success falls with more optimisation steps): tested with a pre-registered rule ([docs/cem_diagnosis_plan.md](docs/cem_diagnosis_plan.md)); result and verdict in [results/p2_cem_diagnosis.md](results/p2_cem_diagnosis.md) (branch `exp/cem-diagnosis`). It concerns the fall after step 9, not the gap to the paper's 0.74: success peaked below 0.74 before the fall. Not tested: the official planner keeps the predictor's dropout active during planning (no `model.eval()`), which may add to the model errors ([docs/deviations.md](docs/deviations.md)).

## Reproduce

All runs go through `notebooks/runner.ipynb` on Kaggle: it clones this repo at a commit, installs `requirements-kaggle.txt`, runs one script and prints a summary. `scripts/kaggle_run.py` pushes and reads these runs with the Kaggle CLI.

| Step | Command (on Kaggle) |
|---|---|
| Environment, data and checkpoint checks (R0) | `python -m scripts.p2_setup` |
| Probes (R1) | `python -m scripts.p2_run r1` |
| Training attempt (R2) | `python -m scripts.p2_run r2` |
| Planning: MPC-CEM and plain CEM (R3) | `python -m scripts.p2_run r3` |
| Prediction error vs. horizon (R4) | `python -m scripts.p2_run r4` |
| CEM diagnosis: predicted vs. real objective per CEM step | `python -m scripts.p2_run cem_diag` (plot redrawn on the laptop: `python -m scripts.p2_run cem_diag_plot`) |

On the laptop, `python -m scripts.make_readme` fills this README's generated block.

## Notes

**Why `results/p2_r3_v1.md` shows "Success rate: 0.94" while we report 0.92 after 4 MPC iterations.** Checked in the official code at the pinned commit:
- `Success rate:` is printed by `planning/evaluator.py` (line 166) on every `eval_actions` call.
- The MPC loop calls it once per MPC iteration (`planning/mpc.py`, lines 97–120). Only that call feeds the cumulative `is_success`, is followed by a `self.is_success:` line in the log, and is logged as `mpc/success_rate` (0.92 at step 4 in that file's `logs.json` entry).
- The CEM sub-planner calls it too, after every optimisation step (`planning/cem.py`, lines 123–129; `eval_every: 1`). It scores the current candidate plan on its own, not the cumulative MPC result.

The two 0.94 lines are the last lines of the log. They come after the step-4 entry, and neither is followed by `self.is_success:`, so they are CEM-step evaluations inside the 5th MPC iteration, which our 300-min limit cut off before it finished. They are not an MPC result, and 0.92 (46/50) after 4 iterations is the reported number.

## Links

- Paper: DINO-WM, [arXiv 2411.04983](https://arxiv.org/abs/2411.04983).
- Published at ICML 2025 (PMLR vol. 267): https://proceedings.mlr.press/v267/zhou25t.html
- Official code: [gaoyuezhou/dino_wm](https://github.com/gaoyuezhou/dino_wm).
- Spec: [docs/p2_spec.md](docs/p2_spec.md).
- Companion repo (Project 1 and its extension): [vla-two-embodiments](https://github.com/codewithadityard/vla-two-embodiments).
- Provenance: this repo is a plain copy of the Project 2 files of [vla-two-embodiments](https://github.com/codewithadityard/vla-two-embodiments) at commit `9bba548` (Project 2 of a one-week study).
