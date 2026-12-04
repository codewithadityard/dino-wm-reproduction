"""Official plan.py, unchanged, plus extra numbers in every evaluation (logging only; docs/cem_diagnosis_plan.md).

Run inside the DINO-WM venv with the official repo as the working directory, with plan.py's arguments:
  python /path/to/p2_cem_diag_plan.py --config-name plan_wall.yaml ...

At every CEM step the official evaluator executes the current plan `mu` (PlanEvaluator.eval_actions) and logs
success and state distance. We wrap its _compute_rollout_metrics to add, per pair and as means:
  pred_obj  CEM's objective (alpha 1, mode last) between the model's predicted final latent of `mu` and the goal latent
  real_obj  the same objective between the encoded real final observation and the goal latent
  *_visual  the visual term of each alone;  state_dist_per_pair  the official per-pair state distance
The extra encoder passes run inside torch.random.fork_rng, which restores the CPU and CUDA random states
afterwards: plan.py never calls model.eval(), so dropout draws random numbers during planning, and our passes
must not shift them.
"""
import os
import runpy
import sys

sys.path.insert(0, os.getcwd())  # the official repo

import torch  # noqa: E402

from planning.evaluator import PlanEvaluator  # noqa: E402
from planning.objectives import create_objective_fn  # noqa: E402
from utils import move_to_device  # noqa: E402

ALPHA = 1  # plan_wall.yaml objective.alpha (p2_run checks this before starting)
OBJECTIVE = create_objective_fn(alpha=ALPHA, base=2, mode="last")  # the planner's objective
VISUAL = create_objective_fn(alpha=0, base=2, mode="last")  # its visual term alone
official_metrics = PlanEvaluator._compute_rollout_metrics


def metrics_with_objectives(self, e_state, e_obs, i_z_obs):
    logs, successes = official_metrics(self, e_state, e_obs, i_z_obs)
    cuda = [self.device] if self.device.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=cuda):
        encode = lambda obs: self.wm.encode_obs(move_to_device(self.preprocessor.transform_obs(obs), self.device))
        z_goal, z_real = encode(self.obs_g), encode(e_obs)
        for name, z in (("pred", i_z_obs), ("real", z_real)):
            total, visual = OBJECTIVE(z, z_goal).cpu(), VISUAL(z, z_goal).cpu()
            logs[f"{name}_obj"], logs[f"{name}_obj_visual"] = total.mean().item(), visual.mean().item()
            logs[f"{name}_obj_per_pair"] = total.tolist()
    logs["state_dist_per_pair"] = [float(d) for d in self.env.eval_state(self.state_g, e_state)["state_dist"]]
    print(f"[cem_diag] patched metrics in use: pred_obj {logs['pred_obj']:.4f}, real_obj {logs['real_obj']:.4f}",
          flush=True)
    return logs, successes


PlanEvaluator._compute_rollout_metrics = metrics_with_objectives

if __name__ == "__main__":
    # The patch is applied above, before plan.py runs; plan.py's `from planning.evaluator import PlanEvaluator`
    # then gets this same, patched class. run_path runs it as `python plan.py`, so Hydra finds conf/ next to it
    # (importing plan and calling plan.main() made Hydra look for a Python package "conf": smoke test v1).
    print("[cem_diag] evaluator patched:", PlanEvaluator._compute_rollout_metrics is metrics_with_objectives, flush=True)
    runpy.run_path("plan.py", run_name="__main__")
