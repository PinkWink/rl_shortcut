"""Measure the "real" kit: two experiments that need no policy.

  python scripts/real_measure.py --test swing --headless    # lift the pendulum, let go, record until it stops (free swing)
  python scripts/real_measure.py --test step --headless     # full acceleration command for a moment (step response)

swing: the arm stays still; the pendulum encoder is read every 1/700 s. More friction = it stops sooner.
       -> outputs/sim2real/swing_real.csv (time, pendulum_deg; 0 = hanging)
step:  at 0.100 s action +1 for --push s, then -1 for the same time, then 0. The kit does not measure its arm
       (it only counts motor steps), so the arm angle stands for one read from a high-speed camera.
       -> outputs/sim2real/step_real.csv (time, action, arm_deg)
"""
import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--test", required=True, choices=["swing", "step"])
p.add_argument("--from_deg", type=float, default=120.0, help="swing: lift the pendulum this far from hanging [deg]")
p.add_argument("--seconds", type=float, default=12.0, help="swing: recording time")
p.add_argument("--push", type=float, default=0.15, help="step: how long the acceleration command lasts [s]")
p.add_argument("--out", default=None, help="CSV file (default outputs/sim2real/<test>_real.csv)")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from rl_shortcut import ROOT, shutdown  # noqa: E402
from rl_shortcut.real_pendulum import RealPendulum, RealPendulumCfg  # noqa: E402

START = 0.100                                 # step: when the command starts [s]


def make_real(start_angle=0.0):
    cfg = RealPendulumCfg()
    cfg.seed = 0
    cfg.scene.num_envs = 1
    cfg.decimation = 1                        # read every 1/700 s
    cfg.sim.render_interval = 12
    cfg.start_angle = start_angle
    cfg.viewer.eye = (0.55, 0.55, 0.36)
    real = RealPendulum(cfg)
    real.reset()
    return real


def swing(out):
    real = make_real(math.radians(args.from_deg))
    zero = torch.zeros(1, 1, device=real.device)
    rows, crossings, last = [], [], None
    with torch.inference_mode():
        for step in range(int(args.seconds * 700)):
            obs, _, _, _, _ = real.step(zero)
            sin, cos = float(obs["policy"][0, 1]), float(obs["policy"][0, 2])
            hang = math.degrees(math.atan2(-sin, -cos))          # encoder value with hanging = 0
            t = (step + 1) / 700.0
            rows.append((t, hang))
            if hang < -3.0:                                      # count a swing only from below -3 to above +3 deg (noise)
                last = "below"
            elif hang > 3.0 and last == "below":
                crossings.append(t)
                last = "above"
    with open(out, "w") as f:
        f.write("time,pendulum_deg\n")
        f.writelines(f"{t:.5f},{a:.3f}\n" for t, a in rows)
    print(f"[measure] real kit: pendulum lifted to {args.from_deg:.0f} deg, released, recorded for {args.seconds:.0f} s")
    if len(crossings) >= 3:
        period = (crossings[-1] - crossings[0]) / (len(crossings) - 1)
        print(f"[measure] swings: {len(crossings) - 1}, mean period {period:.3f} s")
    angles = [abs(a) for _, a in rows]
    still = len(rows)
    while still > 0 and angles[still - 1] < 1.0:
        still -= 1
    if still < len(rows):
        print(f"[measure] within 1 deg of hanging from {rows[still][0]:.1f} s on (stopped)")
    print(f"[measure] record: {out}  ({len(rows)} rows)")
    real.close()


def step_response(out):
    real = make_real()
    rows = []
    with torch.inference_mode():
        for step in range(int((START + 2.0 * args.push + 0.3) * 700)):
            t = step / 700.0
            action = 1.0 if START <= t < START + args.push else (-1.0 if START + args.push <= t < START + 2.0 * args.push else 0.0)
            real.step(torch.full((1, 1), action, device=real.device))
            camera = math.degrees(float(real.robot.data.joint_pos[0, real.arm])) + 0.05 * float(torch.randn(1))
            rows.append(((step + 1) / 700.0, action, camera))
    with open(out, "w") as f:
        f.write("time,action,arm_deg\n")
        f.writelines(f"{t:.5f},{u:.0f},{a:.3f}\n" for t, u, a in rows)
    moved = next((t for t, _, a in rows if abs(a) > 0.5), None)
    print(f"[measure] real kit: action +1 from {START:.3f} s for {args.push:.2f} s, then -1 for {args.push:.2f} s")
    if moved is not None:
        print(f"[measure] arm past 0.5 deg at {moved:.3f} s")
    print(f"[measure] arm went as far as {max(abs(a) for _, _, a in rows):.1f} deg")
    print(f"[measure] record: {out}  ({len(rows)} rows)")
    real.close()


if __name__ == "__main__":
    out = Path(args.out) if args.out else ROOT / f"outputs/sim2real/{args.test}_real.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    (swing if args.test == "swing" else step_response)(out)
    shutdown(app)
