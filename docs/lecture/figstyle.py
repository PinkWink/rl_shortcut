"""Shared drawing helpers for the lecture figures (same look as the mujoco + ROS2 lecture pages).

Run the draw_*.py scripts with the system python3 (matplotlib) from the repository root.
All arrows are vertical or horizontal; Korean text uses NanumGothic.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

for name in ("NanumGothic", "Noto Sans CJK KR", "NanumBarunGothic"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False

OUT = Path(__file__).resolve().parent
INK = "#2b2b2b"
C = {"blue": "#E3EEFF", "yellow": "#FFF3D6", "green": "#E6F7E6", "red": "#FFE0E0", "purple": "#EDE7F6",
     "grey": "#F1F2F4", "orange": "#FFE9B8", "teal": "#DDF3F0"}
RED, GREEN, BLUE, GREY = "#C62828", "#2E7D32", "#1565C0", "#9E9E9E"


def fig_ax(w, h):
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def rbox(ax, x0, y0, w, h, title, lines=(), fc="#EEF3FA", ec=INK, tfs=11.5, fs=9.2, lw=1.2, align="center", dy=0.3):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw, zorder=2))
    if lines:
        ax.text(x0 + w / 2, y0 + h - 0.22, title, ha="center", va="top", fontsize=tfs, fontweight="bold", color=INK, zorder=3)
        for i, t in enumerate(lines):
            x, ha = (x0 + 0.18, "left") if align == "left" else (x0 + w / 2, "center")
            ax.text(x, y0 + h - 0.22 - 0.42 - dy * i, t, ha=ha, va="top", fontsize=fs, color="#333333", zorder=3)
    else:
        ax.text(x0 + w / 2, y0 + h / 2, title, ha="center", va="center", fontsize=tfs, fontweight="bold", color=INK, zorder=3)


def arrow(ax, p, q, color=INK, lw=1.6, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=15, lw=lw, color=color, zorder=4,
                                 shrinkA=0, shrinkB=0))


def label(ax, x, y, text, color="#444444", fs=8.8, ha="center"):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, zorder=5,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def note(ax, x, y, text, color="#555555", fs=9.5, ha="left", bold=False):
    ax.text(x, y, text, ha=ha, va="center", fontsize=fs, color=color, fontweight="bold" if bold else "normal")


def chain(ax, items, y, h, x0=0.3, x1=None, gap=0.35, tfs=11, fs=9, colors=None, arrows=True):
    """Horizontal flow of boxes. items: title or (title, [lines]). Returns (x0, x1) per box."""
    x1 = x1 if x1 is not None else ax.get_xlim()[1] - 0.3
    n = len(items)
    w = (x1 - x0 - gap * (n - 1)) / n
    spans, x = [], x0
    for i, it in enumerate(items):
        title, lines = (it[0], it[1]) if isinstance(it, tuple) else (it, ())
        rbox(ax, x, y, w, h, title, lines, fc=colors[i % len(colors)] if colors else C["blue"], tfs=tfs, fs=fs)
        spans.append((x, x + w))
        if arrows and i < n - 1:
            arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
        x += w + gap
    return spans


def flow_rows(ax, items, per_row, y_top=None, h=1.35, gap=0.3, row_gap=0.75, colors=None, tfs=10.5, fs=8.8, x0=0.3):
    """Left-to-right flow split into rows; an orthogonal path links the end of a row to the next row."""
    W = ax.get_xlim()[1]
    y_top = y_top or ax.get_ylim()[1] - 0.3
    w = (W - 2 * x0 - gap * (per_row - 1)) / per_row
    rows = [items[i:i + per_row] for i in range(0, len(items), per_row)]
    for r, row in enumerate(rows):
        y = y_top - (r + 1) * h - r * row_gap
        for c, (title, sub) in enumerate(row):
            i = r * per_row + c
            x = x0 + c * (w + gap)
            rbox(ax, x, y, w, h, title, [sub] if sub else (), fc=colors[i % len(colors)] if colors else C["blue"],
                 tfs=tfs, fs=fs)
            if c < len(row) - 1:
                arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
        if r < len(rows) - 1:
            xr, xl, ym = x0 + (len(row) - 1) * (w + gap) + w / 2, x0 + w / 2, y - row_gap / 2
            ax.plot([xr, xr], [y, ym], color="#7a4b00", lw=1.3, zorder=4)
            ax.plot([xr, xl], [ym, ym], color="#7a4b00", lw=1.3, zorder=4)
            arrow(ax, (xl, ym), (xl, y - row_gap), color="#7a4b00", lw=1.3)


def tiles(ax, items, cols, x0=0.3, y_top=None, gap=0.3, h=1.9, tfs=11.5, fs=9):
    """Grid of cards. items: (title, [lines], color)."""
    W = ax.get_xlim()[1]
    y_top = y_top or ax.get_ylim()[1] - 0.3
    w = (W - 2 * x0 - gap * (cols - 1)) / cols
    for i, (title, lines, fc) in enumerate(items):
        r, c = divmod(i, cols)
        rbox(ax, x0 + c * (w + gap), y_top - (r + 1) * h - r * gap, w, h, title, lines, fc=fc, tfs=tfs, fs=fs,
             align="left")


def net(ax, x0, x1, yc, sizes, title="신경망 (actor)"):
    """An MLP as a row of bars: sizes = [inputs, hidden..., outputs]; the hidden layers are purple and use ELU."""
    import math
    rbox(ax, x0, yc - 1.4, x1 - x0, 3.0, "", fc="white")
    ax.text((x0 + x1) / 2, yc + 1.38, title, ha="center", va="top", fontsize=11.5, fontweight="bold", color=INK, zorder=3)
    bw, n = 0.72, len(sizes)
    xs = [x0 + 0.62 + k * (x1 - x0 - 1.24) / (n - 1) for k in range(n)]
    for k, (x, size) in enumerate(zip(xs, sizes)):
        hidden = 0 < k < n - 1
        h = min(1.8, max(0.6, 0.9 + 0.3 * math.log2(size / 32)))
        rbox(ax, x - bw / 2, yc - h / 2, bw, h, str(size), fc=C["purple"] if hidden else C["grey"], tfs=10.5, lw=1.0)
        ax.text(x, yc - 1.1, "ELU" if hidden else ("입력" if k == 0 else "출력"), ha="center", va="center",
                fontsize=9, color="#555555", zorder=3)
        if k < n - 1:
            arrow(ax, (x + bw / 2, yc), (xs[k + 1] - bw / 2, yc), lw=1.2)


def policy_figure(name, n_obs, obs_lines, hidden, n_act, act_lines, notes, obs_box=None):
    """One page per task, same frame: observations -> normalisation -> actor MLP -> actions, notes below.
    obs_box(ax, x0, x1, yc) draws the left part itself (page 10: the reference slot)."""
    fig, ax = fig_ax(16, 4.9)
    yc = 2.85
    if obs_box:
        obs_box(ax, 0.3, 3.9, yc)
    else:
        rbox(ax, 0.3, yc - 1.25, 3.6, 2.5, f"관측 {n_obs}개", obs_lines, fc=C["blue"], align="left", fs=9.6, dy=0.45)
    rbox(ax, 4.3, yc - 0.75, 1.5, 1.5, "정규화", ["값의 크기를", "고르게 맞춤"], fc=C["grey"], tfs=11, fs=9)
    net(ax, 6.2, 11.7, yc, [n_obs, *hidden, n_act])
    rbox(ax, 12.1, yc - 1.25, 3.6, 2.5, f"행동 {n_act}개", act_lines, fc=C["teal"], align="left", fs=9.6, dy=0.45)
    for a, b in ((3.9, 4.3), (5.8, 6.2), (11.7, 12.1)):
        arrow(ax, (a, yc), (b, yc))
    for k, t in enumerate(notes):
        note(ax, 0.3, 0.85 - 0.45 * k, t, fs=10.5)
    save(fig, name)


def policy_notes(hidden, std="1.0"):
    return [f"actor 의 출력 = 행동의 평균 · 학습 중에는 여기에 탐색 잡음을 더함 (std {std} 에서 시작)",
            f"critic = 같은 관측을 받는 같은 크기({' · '.join(map(str, hidden))})의 신경망 하나 더 → 점수(가치) 1개 · 학습에만 쓰임"]


def image(ax, path, x0, y0, w, h=None):
    """Place a PNG at (x0, y0) with width w (height from the aspect ratio unless given). Returns the height."""
    img = plt.imread(path)
    h = h or w * img.shape[0] / img.shape[1]
    ax.imshow(img, extent=(x0, x0 + w, y0, y0 + h), zorder=1)
    return h


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def grid2x2(items, name, crop_right=None):
    """Four screenshots in a 2 x 2 grid with a title above each. items: (png path, title).
    crop_right: keep only this many pixels from the left (drops the viewer's UI panel)."""
    from PIL import Image
    tmp = []
    for path, _ in items:
        im = Image.open(path)
        if crop_right:
            im = im.crop((0, 0, min(crop_right, im.width), im.height))
        p = OUT / f".tmp_{Path(path).name}"
        im.save(p)
        tmp.append(p)
    w = 7.6
    h = w * Image.open(tmp[0]).height / Image.open(tmp[0]).width
    fig, ax = fig_ax(16, 2 * (h + 0.65) + 0.1)
    for k, (p, (_, title)) in enumerate(zip(tmp, items)):
        r, c = divmod(k, 2)
        x, y = 0.3 + c * (w + 0.2), 0.1 + (1 - r) * (h + 0.65)
        image(ax, p, x, y, w)
        note(ax, x + w / 2, y + h + 0.3, title, ha="center", fs=12, bold=True, color=INK)
    save(fig, name)
    for p in tmp:
        p.unlink()
