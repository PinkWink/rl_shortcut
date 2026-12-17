"""Data figures for the sim-to-real pages: l16_curves.png (three trainings) and l16_ckpts.png (saved policies on the real kit).

Run with the course venv (tensorboard):  .venv/bin/python docs/lecture/draw_sim2real_data.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curves import scalars  # noqa: E402
from figstyle import INK, OUT  # noqa: E402

RUNS = [("swingup_delay", "지연만 (⑭)", "#EF6C00"), ("swingup_measured", "측정한 값 (⑮)", "#00897B"),
        ("swingup_final", "센서 + 범위 (⑯)", "#2E7D32")]
# swingup_final: saved policy -> (stood of 20 on the real kit, mean time to stand [s]); from swingup_play.py --real
CKPTS = {200: (0, None), 400: (20, 3.21), 600: (20, 2.81), 800: (20, 3.04), 1000: (20, 1.63), 1200: (20, 2.04),
         1400: (20, 2.39), 1600: (20, 2.24), 1800: (20, 2.22), 1999: (20, 2.06)}


def curves():
    fig, ax = plt.subplots(figsize=(16, 4.4), dpi=150)
    for name, text, color in RUNS:
        steps, values = scalars(name)["Episode/upright"]
        ax.plot(steps, values, color=color, lw=1.8, label=text)
    ax.set_xlabel("iteration", fontsize=10)
    ax.set_title("upright 평균 (Mean episode upright)", fontsize=12, color=INK)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=11, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "l16_curves.png", facecolor="white")
    print("saved l16_curves.png")


def ckpts():
    fig, ax = plt.subplots(figsize=(16, 4.4), dpi=150)
    xs = list(CKPTS)
    bars = ax.bar(range(len(xs)), [CKPTS[x][0] for x in xs], color="#A5D6A7", edgecolor="#2E7D32", width=0.62)
    for i, x in enumerate(xs):
        stood, t = CKPTS[x]
        ax.text(i, stood + 0.5, f"{stood} / 20", ha="center", fontsize=11, color=INK, fontweight="bold")
        if t is not None:
            ax.text(i, stood / 2, f"{t:.2f}초", ha="center", va="center", fontsize=10.5, color="#1B5E20")
    ax.set_xticks(range(len(xs)), [f"model_{x}" for x in xs], fontsize=10)
    ax.set_ylim(0, 24)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_title("저장된 정책별 실물 성적: 20번 가운데 선 횟수 (막대 안 = 서는 데 걸린 평균 시간)", fontsize=12, color=INK)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "l16_ckpts.png", facecolor="white")
    print("saved l16_ckpts.png")


if __name__ == "__main__":
    curves()
    ckpts()
