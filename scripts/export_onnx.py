"""Export a swing-up policy as one ONNX file, observation normalization included. No simulator.

  python scripts/export_onnx.py                                   # newest swingup run (or checkpoints/swingup.pt)
  python scripts/export_onnx.py --checkpoint swingup_final        # by experiment name
  python scripts/export_onnx.py --checkpoint logs/swingup_final/<run>/model_1999.pt

-> policy.onnx next to the checkpoint.
   input  obs [n, 6] = arm angle, sin, cos (pendulum angle from upright), arm speed, pendulum speed, last action
   output action [n, 1] in [-1, 1]
Run it: python scripts/swingup_play.py --real --onnx <policy.onnx> --headless --num_envs 20 --seconds 8
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn

from rl_shortcut import CHECKPOINT_DIR, LOG_DIR


def latest_checkpoint(experiment):
    """As rl_shortcut.ppo.latest_checkpoint, without importing Isaac Lab (this script runs without the simulator)."""
    runs = sorted((LOG_DIR / experiment).glob("*/model_*.pt"), key=lambda p: (p.parent.name, int(p.stem.split("_")[1])))
    if runs:
        return runs[-1]
    shipped = CHECKPOINT_DIR / f"{experiment}.pt"
    return shipped if shipped.exists() else None


p = argparse.ArgumentParser()
p.add_argument("--checkpoint", default="swingup", help="a .pt path or an experiment name")
args = p.parse_args()

ckpt = Path(args.checkpoint) if args.checkpoint.endswith(".pt") else latest_checkpoint(args.checkpoint)
if ckpt is None or not ckpt.is_file():
    raise SystemExit(f"no checkpoint for {args.checkpoint}  (run from ~/rl_shortcut; train first)")
state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]


class Policy(nn.Module):
    """The same computation as in training: normalize the observation, the actor network (6-64-64-1), clip to [-1, 1]."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", state["actor_obs_normalizer._mean"])
        self.register_buffer("std", state["actor_obs_normalizer._std"])
        self.net = nn.Sequential(nn.Linear(6, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1))
        self.net.load_state_dict({k[len("actor."):]: v for k, v in state.items() if k.startswith("actor.")})

    def forward(self, obs):
        return self.net((obs - self.mean) / (self.std + 0.01)).clamp(-1.0, 1.0)


policy = Policy().eval()
out = ckpt.parent / "policy.onnx"
torch.onnx.export(policy, torch.zeros(1, 6), str(out), input_names=["obs"], output_names=["action"], opset_version=17,
                  dynamic_axes={"obs": {0: "n"}, "action": {0: "n"}}, dynamo=False)
print(f"[export] {ckpt}")
print(f"[export] observation mean: {[round(float(v), 3) for v in state['actor_obs_normalizer._mean'][0]]}")
print(f"[export] observation std:  {[round(float(v), 3) for v in state['actor_obs_normalizer._std'][0]]}")
hanging = torch.tensor([[0.0, 0.0, -1.0, 0.0, 0.0, 0.0]])
print(f"[export] action for 'hanging and still': {float(policy(hanging)):+.3f}")
print(f"[export] saved {out}  ({out.stat().st_size / 1024:.0f} KB)")
