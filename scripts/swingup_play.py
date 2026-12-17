"""Swing-up: run a policy in my simulation or on the "real" kit, and count how often the pendulum stands.

  python scripts/swingup_play.py                                              # my simulation, 16 pendulums, window
  python scripts/swingup_play.py --headless --num_envs 256 --seconds 8        # numbers only
  python scripts/swingup_play.py --real                                       # the real kit, one pendulum, window
  python scripts/swingup_play.py --real --headless --num_envs 20 --seconds 8  # 20 tries on the real kit
  python scripts/swingup_play.py --real --onnx logs/swingup_final/<run>/policy.onnx --headless --num_envs 20 --seconds 8
  python scripts/swingup_play.py --real --headless --enable_cameras --video outputs/real.mp4 --seconds 8

--checkpoint: a .pt path or an experiment name (swingup, swingup_delay, ...): newest logs/<name>/*/model_*.pt,
              else the shipped checkpoints/<name>.pt. Default: swingup.
--trace file.csv: time, pendulum angle, arm angle and action of pendulum 0.
My simulation takes the gap options of train.py (--delay_ms 40 ...); the real kit takes none: it is what it is.
Every pendulum starts hanging. "Stood" = within 10 deg of upright for 1 s.
"""
import argparse

from isaaclab.app import AppLauncher

from rl_shortcut.gap_args import add_gap_args

p = argparse.ArgumentParser()
p.add_argument("--real", action="store_true", help='run on the "real" kit instead of my simulation')
p.add_argument("--checkpoint", default=None)
p.add_argument("--onnx", default=None, help="a policy exported by export_onnx.py (used instead of --checkpoint)")
p.add_argument("--num_envs", type=int, default=None, help="pendulums side by side (default 16, real kit 1)")
p.add_argument("--seconds", type=float, default=None, help="stop after this many seconds and print the result")
p.add_argument("--trace", default=None, help="write pendulum 0 to this CSV file")
p.add_argument("--video", default=None, help="save the view as mp4 (needs --enable_cameras)")
add_gap_args(p)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
app = AppLauncher(args).app

import math  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from rl_shortcut import shutdown, swingup_env  # noqa: E402
from rl_shortcut.ppo import latest_checkpoint  # noqa: E402


def main():
    count = args.num_envs or (1 if args.real else 16)
    if args.real:
        from rl_shortcut.real_pendulum import RealPendulum, RealPendulumCfg
        cfg = RealPendulumCfg()
        where = "real kit"
    else:
        cfg = swingup_env.make_env_cfg(args)
        cfg.start_hanging = True
        cfg.episode_length_s = 3600.0
        where = f"my simulation ({swingup_env.gap_text(cfg.gap)})"
    cfg.seed = 0                               # evaluation always with the same seed: same policy, same numbers
    cfg.scene.num_envs = count
    if count == 1:
        cfg.viewer.eye = (0.55, 0.55, 0.36)
    render_mode = "rgb_array" if args.video else None
    env = RealPendulum(cfg, render_mode=render_mode) if args.real else swingup_env.SwingupEnv(cfg, render_mode=render_mode)
    wrapped = RslRlVecEnvWrapper(env)

    if args.onnx:                              # one file and onnxruntime: no Isaac Lab training code
        import onnxruntime
        if not Path(args.onnx).is_file():
            raise SystemExit(f"no such file: {Path(args.onnx).resolve()}  (run from ~/rl_shortcut)")
        session = onnxruntime.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

        def policy(obs):
            action = session.run(["action"], {"obs": obs["policy"].cpu().numpy()})[0]
            return torch.as_tensor(action, device=env.device)
        print(f"[play] {args.onnx}")
    else:
        name = args.checkpoint or swingup_env.experiment(args)
        ckpt = Path(name) if name.endswith(".pt") else latest_checkpoint(name)
        if ckpt is None:
            raise SystemExit(f"no checkpoint for {name}: train first")
        if not ckpt.is_file():
            raise SystemExit(f"no such file: {ckpt.resolve()}  (run from ~/rl_shortcut)")
        runner = OnPolicyRunner(wrapped, swingup_env.make_runner_cfg(args).to_dict(), log_dir=None, device="cuda:0")
        runner.load(str(ckpt), load_optimizer=False)
        policy = runner.get_inference_policy(device="cuda:0")
        print(f"[play] {ckpt}")
    print(f"[play] on: {where}")

    dt = cfg.sim.dt * cfg.decimation
    steps = int(args.seconds / dt) if args.seconds else None
    inside = torch.zeros(count, device=env.device)                      # steps in a row within 10 deg of upright
    stood_at = torch.full((count,), float("nan"), device=env.device)
    arm_max = torch.zeros(count, device=env.device)
    for _ in range(60 if args.video else 0):                            # textures load in the background
        env.render()
    obs = wrapped.get_observations()
    trace, frames, step = [], [], 0
    with torch.inference_mode():
        while app.is_running() and (steps is None or step < steps):
            obs, _, _, _ = wrapped.step(policy(obs))
            step += 1
            theta = env.upright_angle().abs()
            arm = env.robot.data.joint_pos[:, env.arm]
            if args.trace:
                trace.append((step * dt, math.degrees(float(env.upright_angle()[0])), math.degrees(float(arm[0])),
                              float(env.action[0])))
            inside = torch.where(theta < math.radians(10.0), inside + 1, torch.zeros_like(inside))
            just_stood = (inside * dt >= 1.0) & torch.isnan(stood_at)
            stood_at[just_stood] = step * dt - 1.0                      # when it first came within 10 deg
            arm_max = torch.maximum(arm_max, arm.abs())
            if args.video:
                frames.append(env.render())
            if steps is None and step % round(1 / dt) == 0:
                print(f"[play] t={step * dt:5.1f} s  pendulum {math.degrees(float(theta[0])):5.1f} deg from upright"
                      f"  arm {math.degrees(float(arm[0])):+6.1f} deg")

    if args.trace:
        Path(args.trace).parent.mkdir(parents=True, exist_ok=True)
        with open(args.trace, "w") as f:
            f.write("time,pendulum_deg,arm_deg,action\n")
            f.writelines(f"{t:.4f},{a:.2f},{b:.2f},{u:.3f}\n" for t, a, b, u in trace)
        print(f"[play] trace: {args.trace}")
    if args.video:
        import imageio
        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.video, frames, fps=round(1 / dt))
        print(f"[play] saved {args.video} ({len(frames)} frames)")
    if steps is not None:
        stood = ~torch.isnan(stood_at)
        up_at_end = env.upright_angle().abs() < math.radians(10.0)
        print(f"[play] {'real kit' if args.real else 'my simulation'}: {count} pendulums x {args.seconds:.0f} s, from hanging")
        print(f"[play]   stood: {int(stood.sum())} of {count} ({100.0 * stood.float().mean():.0f} %)")
        if stood.any():
            print(f"[play]   time to stand: mean {stood_at[stood].mean():.2f} s, slowest {stood_at[stood].max():.2f} s")
        print(f"[play]   upright at the end: {int(up_at_end.sum())}")
        print(f"[play]   arm went as far as: mean {math.degrees(arm_max.mean()):.0f} deg, max {math.degrees(arm_max.max()):.0f} deg")
    env.close()


if __name__ == "__main__":
    main()
    shutdown(app)
