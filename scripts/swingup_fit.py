"""Find the values of my simulation that reproduce a record measured on the "real" kit (scripts/real_measure.py).

  python scripts/swingup_fit.py --test swing --headless   # friction: 15 x 15 = 225 pendulums, one candidate each
  python scripts/swingup_fit.py --test step --headless    # delay and acceleration gain: 25 x 13 = 325 pendulums

Each pendulum gets a different candidate and all of them repeat the experiment at once;
the one that moves most like the record has the answer.
-> prints the best values, saves the overlay as outputs/sim2real/fit_<test>.png
"""
import argparse

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--test", required=True, choices=["swing", "step"])
p.add_argument("--real", default=None, help="the record (default outputs/sim2real/<test>_real.csv)")
p.add_argument("--low", type=float, default=0.5, help="swing: lowest friction scale tried")
p.add_argument("--high", type=float, default=4.0, help="swing: highest friction scale tried")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from rl_shortcut import ROOT, shutdown  # noqa: E402
from rl_shortcut.swingup_env import SwingupEnv, SwingupEnvCfg  # noqa: E402

PINK, GRAY, BLUE = "#D63384", "#8A94A6", "#0052CC"


def make_env(count):
    cfg = SwingupEnvCfg()
    cfg.seed = 0
    cfg.scene.num_envs = count
    cfg.decimation = 1                        # same interval as the record (1/700 s)
    cfg.sim.render_interval = 12
    cfg.episode_length_s = 3600.0
    cfg.start_hanging = True
    env = SwingupEnv(cfg)
    env.reset()
    return env


def rms(trace, record):
    target = torch.tensor(record, dtype=torch.float32, device=trace.device).unsqueeze(1)
    return torch.sqrt(((trace - target) ** 2).mean(dim=0))        # per pendulum: distance to the record [deg]


def fit_swing(record, out):
    n = 15
    values = torch.linspace(args.low, args.high, n)
    viscous, coulomb = (g.reshape(-1) for g in torch.meshgrid(values, values, indexing="ij"))
    start = math.radians(record[:20, 1].mean())                   # where the real pendulum was released
    env = make_env(n * n)
    env.viscous_scale[:] = viscous.to(env.device)
    env.coulomb_scale[:] = coulomb.to(env.device)
    position = torch.zeros(n * n, 2, device=env.device)
    position[:, env.pendulum] = start
    env.robot.write_joint_state_to_sim(position, torch.zeros_like(position))
    zero = torch.zeros(n * n, 1, device=env.device)
    trace = torch.zeros(len(record), n * n, device=env.device)
    with torch.inference_mode():
        for step in range(len(record)):
            env.step(zero)
            hang = env.robot.data.joint_pos[:, env.pendulum]
            trace[step] = torch.rad2deg(torch.atan2(torch.sin(hang), torch.cos(hang)))
    error = rms(trace, record[:, 1])
    best, now = int(error.argmin()), int(((viscous - 1.0).abs() + (coulomb - 1.0).abs()).argmin())
    print(f"[fit] candidates: {n * n} (viscous {n} x coulomb {n}, scale {args.low:g} ~ {args.high:g}), "
          f"released at {math.degrees(start):.0f} deg")
    print(f"[fit] my simulation now (viscous x{viscous[now]:.2f}, coulomb x{coulomb[now]:.2f}): off by {error[now]:.1f} deg")
    print(f"[fit] best: viscous x{viscous[best]:.2f}, coulomb x{coulomb[best]:.2f}  (off by {error[best]:.1f} deg)")
    print("[fit] best five: " + "  ".join(f"({viscous[i]:.2f}, {coulomb[i]:.2f}) {error[i]:.1f}" for i in error.argsort()[:5]))
    fig, ax = new_figure()
    ax.plot(record[:, 0], record[:, 1], color=PINK, lw=2.2, label="real")
    ax.plot(record[:, 0], trace[:, now].cpu().numpy(), color=GRAY, lw=1.4,
            label=f"my sim now ({viscous[now]:.2f}, {coulomb[now]:.2f})")
    ax.plot(record[:, 0], trace[:, best].cpu().numpy(), color=BLUE, lw=1.4, ls="--",
            label=f"best fit ({viscous[best]:.2f}, {coulomb[best]:.2f})")
    ax.set_ylabel("pendulum angle [deg], 0 = hanging")
    ax.legend()
    save(fig, out)
    env.close()


def fit_step(record, out):
    delays = torch.arange(0.0, 49.0, 2.0)                         # physics steps 0, 2, ... 48 (0 ~ 69 ms)
    gains = torch.linspace(0.5, 1.1, 13)
    delay, gain = (g.reshape(-1) for g in torch.meshgrid(delays, gains, indexing="ij"))
    count = delay.numel()
    env = make_env(count)
    env.delay_steps[:] = delay.long().to(env.device).clamp(max=47)
    env.accel_gain[:] = gain.to(env.device)
    actions = torch.tensor(record[:, 1], dtype=torch.float32, device=env.device)
    trace = torch.zeros(len(record), count, device=env.device)
    with torch.inference_mode():
        for step in range(len(record)):
            env.step(actions[step].expand(count, 1))
            trace[step] = torch.rad2deg(env.robot.data.joint_pos[:, env.arm])
    error = rms(trace, record[:, 2])
    best, now = int(error.argmin()), int((delay.abs() + (gain - 1.0).abs() * 100).argmin())
    ms = delay.clamp(max=47) / 700.0 * 1000.0
    print(f"[fit] candidates: {count} (delay {len(delays)} x acceleration gain {len(gains)})")
    print(f"[fit] my simulation now (delay 0 ms, accel x1.00): off by {error[now]:.2f} deg")
    print(f"[fit] best: delay {ms[best]:.0f} ms, accel x{gain[best]:.2f}  (off by {error[best]:.2f} deg)")
    print("[fit] best five: " + "  ".join(f"({ms[i]:.0f} ms, {gain[i]:.2f}) {error[i]:.2f}" for i in error.argsort()[:5]))
    fig, ax = new_figure()
    ax.plot(record[:, 0], record[:, 2], color=PINK, lw=2.2, label="real (camera)")
    ax.plot(record[:, 0], trace[:, now].cpu().numpy(), color=GRAY, lw=1.4, label="my sim now (0 ms, 1.00)")
    ax.plot(record[:, 0], trace[:, best].cpu().numpy(), color=BLUE, lw=1.4, ls="--",
            label=f"best fit ({ms[best]:.0f} ms, {gain[best]:.2f})")
    ax2 = ax.twinx()
    ax2.step(record[:, 0], record[:, 1], color="#F0A000", lw=1.0, alpha=0.7, where="post")
    ax2.set_ylabel("action")
    ax2.set_ylim(-1.5, 4.5)
    ax.set_ylabel("arm angle [deg]")
    ax.legend(loc="upper left")
    save(fig, out)
    env.close()


def new_figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    ax.set_xlabel("time [s]")
    ax.grid(alpha=0.3)
    return fig, ax


def save(fig, out):
    fig.tight_layout()
    fig.savefig(out)
    print(f"[fit] figure: {out}")


if __name__ == "__main__":
    path = Path(args.real) if args.real else ROOT / f"outputs/sim2real/{args.test}_real.csv"
    if not path.is_file():
        raise SystemExit(f"no such file: {path}  (first: python scripts/real_measure.py --test {args.test} --headless)")
    record = np.loadtxt(path, delimiter=",", skiprows=1)
    print(f"[fit] record: {path}  ({len(record)} rows)")
    (fit_swing if args.test == "swing" else fit_step)(record, path.parent / f"fit_{args.test}.png")
    shutdown(app)
