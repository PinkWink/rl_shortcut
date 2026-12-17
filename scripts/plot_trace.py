"""Overlay two traces written by swingup_play.py --trace (my simulation vs the real kit). No simulator.

  python scripts/plot_trace.py outputs/sim2real/sim.csv outputs/sim2real/real.csv
  python scripts/plot_trace.py outputs/sim2real/sim.csv outputs/sim2real/real.csv --zoom 0.4    # the first 0.4 s only

-> outputs/sim2real/trace.png (or --out). With --zoom it also prints when each arm first moved by 1 deg.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("sim")
p.add_argument("real")
p.add_argument("--zoom", type=float, default=0.0, help="plot only the first seconds; 0 = all")
p.add_argument("--out", default=None)
args = p.parse_args()

out = Path(args.out) if args.out else Path(args.sim).parent / ("trace_zoom.png" if args.zoom > 0 else "trace.png")
sim = np.loadtxt(args.sim, delimiter=",", skiprows=1)
real = np.loadtxt(args.real, delimiter=",", skiprows=1)
if args.zoom > 0:
    sim, real = sim[sim[:, 0] <= args.zoom], real[real[:, 0] <= args.zoom]
fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), dpi=120, sharex=True)
for ax, col, name in zip(axes, (1, 2, 3), ("pendulum [deg]  0 = upright", "arm [deg]", "action")):
    marker = "o" if args.zoom > 0 else None
    ax.plot(sim[:, 0], sim[:, col], color="#0052CC", lw=1.6, marker=marker, ms=3, label="sim")
    ax.plot(real[:, 0], real[:, col], color="#D63384", lw=1.6, marker=marker, ms=3, label="real")
    ax.set_ylabel(name)
    ax.grid(alpha=0.3)
axes[0].legend(loc="upper right")
axes[-1].set_xlabel("time [s]")
fig.tight_layout()
fig.savefig(out)
print(f"[plot] {out}")
if args.zoom > 0:
    def first_move(data):
        moved = data[np.abs(data[:, 2] - data[0, 2]) > 1.0]
        return float(moved[0, 0]) if len(moved) else float("nan")
    print(f"[plot] arm moved by 1 deg at: sim {first_move(sim):.3f} s, real {first_move(real):.3f} s")
