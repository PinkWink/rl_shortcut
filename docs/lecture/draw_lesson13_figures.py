"""Figures for page ⑬ (Reality Gap and the swing-up policy). Output: docs/lecture/l13_*.png

  python3 docs/lecture/draw_lesson13_figures.py

Colour meaning shared by pages ⑬ ~ ⑯: blue = my simulation, pink = the "real" kit.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import BLUE, GREEN, GREY, INK, RED, C, arrow, fig_ax, label, note, rbox, save  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

# results printed by swingup_play.py for the policy of this page (stood: N of M)
SIM_STOOD = "256 / 256"
REAL_STOOD = "0 / 20"

PINK, PINK_FILL, PINK_SOFT = "#D63384", "#FBE3EF", "#f2a7c3"
BLUE_FILL = C["blue"]
MONO = "DejaVu Sans Mono"


def text(ax, x, y, s, fs=10, color=INK, ha="center", va="center", bold=False, family=None, z=5):
    kw = dict(family=family) if family else {}
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, fontweight="bold" if bold else "normal", zorder=z, **kw)


def card(ax, x0, y0, w, h, title, lines=(), fc="white", ec=INK, tcolor=INK, tfs=11.5, fs=9.8, dy=0.36, pad=0.25):
    """A box with a left-aligned bold title and left-aligned lines, vertically centred."""
    rbox(ax, x0, y0, w, h, "", fc=fc, ec=ec)
    total = 0.3 + dy * len(lines)
    top = y0 + h / 2 + total / 2
    text(ax, x0 + pad, top - 0.15, title, fs=tfs, color=tcolor, ha="left", bold=True)
    for i, t in enumerate(lines):
        text(ax, x0 + pad, top - 0.3 - dy * (i + 0.5), t, fs=fs, color="#333333", ha="left")


def kit(ax, x, pivot_y, angles, length=1.25, alphas=None, base_y=None, scale=1.0):
    """The kit seen along the arm: stand, arm tip (pivot) and the pendulum in front.
    angles: pendulum angles in degrees from upright (0 = upright, 180 = hanging); the last one is the solid one."""
    base_y = base_y if base_y is not None else pivot_y - length - 0.55 * scale
    ax.add_patch(Rectangle((x - 0.8 * scale, base_y), 1.6 * scale, 0.22 * scale, fc=C["grey"], ec=INK, lw=1.2, zorder=2))
    ax.add_patch(Rectangle((x - 0.5 * scale, base_y + 0.22 * scale), 1.0 * scale, pivot_y - base_y - 0.22 * scale,
                           fc="#FAFAFB", ec=INK, lw=1.2, zorder=2))
    alphas = alphas or [1.0] * len(angles)
    for a, alpha in zip(angles, alphas):
        r = math.radians(a)
        ex, ey = x + length * math.sin(r), pivot_y + length * math.cos(r)
        ax.plot([x, ex], [pivot_y, ey], color=PINK_SOFT, lw=6.5 * scale, solid_capstyle="round", alpha=alpha, zorder=3)
        ax.add_patch(Circle((ex, ey), 0.14 * scale, fc=PINK_SOFT, ec=INK if alpha == 1.0 else "none", lw=1.1,
                            alpha=alpha, zorder=3))
    ax.add_patch(Circle((x, pivot_y), 0.17 * scale, fc="#555555", ec=INK, lw=1.0, zorder=4))


def overview():
    fig, ax = fig_ax(16, 4.5)
    # left: everything so far happened inside one simulation
    rbox(ax, 0.3, 0.9, 6.3, 3.3, "", fc=BLUE_FILL)
    text(ax, 3.45, 3.85, "시뮬레이션 (Isaac Sim)", fs=12.5, bold=True)
    rbox(ax, 0.7, 2.0, 2.5, 1.3, "학습", ["train.py"], fc="white", tfs=11.5, fs=9.8, lw=1.0)
    rbox(ax, 3.7, 2.0, 2.5, 1.3, "평가", ["play.py"], fc="white", tfs=11.5, fs=9.8, lw=1.0)
    arrow(ax, (3.2, 2.65), (3.7, 2.65))
    text(ax, 3.45, 1.4, "지금까지: 연습한 세계에서만 시험", fs=10.5, color="#333333")
    # middle: the policy leaves the simulation
    rbox(ax, 7.4, 2.05, 1.9, 1.0, "정책", fc=C["purple"], tfs=12)
    arrow(ax, (6.6, 2.55), (7.4, 2.55))
    arrow(ax, (9.3, 2.55), (10.1, 2.55), color=PINK, lw=2.0)
    text(ax, 8.35, 3.5, "Sim-to-Real", fs=13, bold=True, color=PINK)
    text(ax, 8.35, 1.6, "그대로 올림", fs=10.5, color="#333333")
    # right: the real kit
    rbox(ax, 10.1, 0.9, 5.6, 3.3, "", fc=PINK_FILL, ec=PINK, lw=1.6)
    text(ax, 12.9, 3.85, "실물 키트", fs=12.5, bold=True)
    kit(ax, 11.4, 2.75, [180], length=0.95, base_y=1.25, scale=0.8)
    text(ax, 12.6, 2.9, "PinkLAB 회전형 역진자", fs=10.8, ha="left")
    text(ax, 12.6, 2.45, "④ · ⑤ 페이지의 키트", fs=10.2, ha="left", color="#333333")
    text(ax, 12.6, 1.75, "여기서도 동작?", fs=11.5, ha="left", bold=True, color=PINK)
    note(ax, 0.3, 0.4, "Sim-to-Real = 시뮬레이션에서 학습한 정책을 실물 로봇에 올려 그대로 동작하게 하는 일", fs=10.5)
    save(fig, "l13_overview.png")


def star(ax, x, y, fc, ec, size=17):
    ax.plot([x], [y], marker="*", ms=size, mfc=fc, mec=ec, mew=1.4, zorder=6, ls="none")


def gap():
    fig, ax = fig_ax(16, 5.2)
    rbox(ax, 0.3, 0.3, 7.6, 4.6, "", fc="white", ec="#9aa3b2")
    text(ax, 4.1, 4.55, "겹치지 않는 부분 = Reality Gap", fs=12.5, bold=True)
    sx, rx, cy, r = 3.05, 5.15, 2.45, 1.7
    ax.add_patch(Circle((sx, cy), r, fc=BLUE, ec="none", alpha=0.16, zorder=2))
    ax.add_patch(Circle((rx, cy), r, fc=PINK, ec="none", alpha=0.16, zorder=2))
    ax.add_patch(Circle((sx, cy), r, fc="none", ec=BLUE, lw=2.2, zorder=3))
    ax.add_patch(Circle((rx, cy), r, fc="none", ec=PINK, lw=2.2, zorder=3))
    text(ax, 2.2, cy + 0.15, "시뮬레이션", fs=11.5, bold=True, color=BLUE)
    text(ax, 2.2, cy - 0.25, "(연습한 조건)", fs=9.2, color=BLUE)
    text(ax, 6.05, cy + 0.75, "현실", fs=11.5, bold=True, color=PINK)
    star(ax, 4.1, cy, "#F2B200", INK)
    star(ax, 5.95, cy - 0.55, "white", RED)
    # right: what each part means
    x0, w = 8.4, 7.3
    card(ax, x0, 3.8, w, 1.1, "시뮬레이션 = 현실의 근사", ["정책이 연습한 조건의 모음"], fc=BLUE_FILL, tcolor=BLUE)
    card(ax, x0, 2.55, w, 1.1, "현실", ["실물은 이 공간의 한 점"], fc=PINK_FILL, ec=PINK, tcolor=PINK)
    rbox(ax, x0, 0.3, w, 2.1, "", fc="white")
    star(ax, x0 + 0.45, 1.8, "#F2B200", INK, size=15)
    text(ax, x0 + 0.85, 1.8, "실물이 겹친 곳 안 → 동작", fs=10.8, ha="left", bold=True, color=GREEN)
    star(ax, x0 + 0.45, 1.25, "white", RED, size=15)
    text(ax, x0 + 0.85, 1.25, "실물이 겹친 곳 밖 → 실패", fs=10.8, ha="left", bold=True, color=RED)
    text(ax, x0 + 0.85, 0.7, "시뮬레이션에서 100 % 성공 ≠ 실물에서 성공", fs=10.2, ha="left", color="#333333")
    save(fig, "l13_gap.png")


def sources():
    fig, ax = fig_ax(16, 4.7)
    y, h = 2.0, 1.75
    items = [("정책", ["내 컴퓨터"], C["purple"]),
             ("명령이 가는 길", ["계산 · 통신에 걸리는", "지연"], C["yellow"]),
             ("모터와 팔", ["명령한 만큼", "가속하지 못함"], C["yellow"]),
             ("진자", ["베어링 마찰이", "모델과 다름"], C["yellow"]),
             ("센서", ["눈금(resolution) · 잡음", "재지 못하는 값"], C["yellow"])]
    x0, gap_, n = 0.3, 0.5, 5
    w = (15.4 - gap_ * (n - 1)) / n
    xs = [x0 + k * (w + gap_) for k in range(n)]
    for k, (title, lines, fc) in enumerate(items):
        rbox(ax, xs[k], y, w, h, title, lines, fc=fc, tfs=12, fs=10, dy=0.36)
        if k < n - 1:
            arrow(ax, (xs[k] + w, y + h / 2), (xs[k + 1], y + h / 2))
        if k > 0:
            ax.add_patch(Circle((xs[k] + w / 2, y + h + 0.42), 0.24, fc="white", ec=RED, lw=1.6, zorder=3))
            text(ax, xs[k] + w / 2, y + h + 0.41, "?", fs=13, bold=True, color=RED)
    text(ax, xs[0] + w / 2, y + h + 0.42, "차이가 생기는 네 곳 →", fs=10.5, color=RED, bold=True)
    label(ax, xs[0] + w + gap_ / 2, y + h / 2 + 0.3, "행동", fs=9.5)
    # the measured values come back to the policy
    xr, xl, yb = xs[4] + w / 2, xs[0] + w / 2, 1.3
    ax.plot([xr, xr, xl], [y, yb, yb], color=INK, lw=1.6, zorder=4)
    arrow(ax, (xl, yb), (xl, y))
    label(ax, (xl + xr) / 2, yb, "관측 (센서 값)", fs=9.8)
    note(ax, 0.3, 0.5, "어느 것이 얼마나 큰지는 아직 모름 → 짐작이 아닌 기록과 측정으로 답함", fs=10.8)
    save(fig, "l13_sources.png")


def three():
    fig, ax = fig_ax(16, 5.3)
    w, gap_ = 4.93, 0.3
    heads = [("① 시뮬레이션을 넓힘", C["blue"]), ("② 현실 데이터를 가져옴", C["green"]), ("③ 정책을 robust 하게", C["yellow"])]
    names = ["Domain Randomization", "Real-to-Sim (system identification)", "penalty · 관측 잡음"]
    whats = ["물리 값을 환경마다 다르게 뽑아 연습 범위를 키움", "실물을 재서 시뮬레이션을 실물 쪽으로 옮김",
             "Go2 (⑨ 페이지)의 action_rate 가 이 갈래"]
    cy = 2.85
    for k in range(3):
        x0 = 0.3 + k * (w + gap_)
        cx = x0 + w / 2
        rbox(ax, x0, 0.3, w, 4.0, "", fc="white")
        rbox(ax, x0, 4.4, w, 0.6, heads[k][0], fc=heads[k][1], tfs=12)
        text(ax, cx, 1.2, names[k], fs=11.2, bold=True)
        text(ax, cx, 0.72, whats[k], fs=9.6, color="#333333")

        def sim(x, r, dashed=False):
            if not dashed:
                ax.add_patch(Circle((x, cy), r, fc=BLUE, ec="none", alpha=0.14, zorder=2))
            ax.add_patch(Circle((x, cy), r, fc="none", ec=BLUE, lw=1.3 if dashed else 2.0, ls=(0, (4, 3)) if dashed else "-",
                                zorder=3))

        def real(x, y, right=False):
            ax.add_patch(Circle((x, y), 0.11, fc=PINK, ec=INK, lw=0.9, zorder=6))
            if right:
                text(ax, x + 0.2, y, "실물", fs=9.5, bold=True, color=PINK, ha="left")
            else:
                text(ax, x, y + 0.3, "실물", fs=9.5, bold=True, color=PINK)

        if k == 0:      # the practised range grows until the real point is inside
            c = cx - 0.35
            sim(c, 1.25); sim(c, 0.5, dashed=True)
            arrow(ax, (c + 0.5, cy), (c + 1.2, cy), color=BLUE, lw=1.4)
            arrow(ax, (c - 0.5, cy), (c - 1.2, cy), color=BLUE, lw=1.4)
            real(c + 0.1, cy + 0.78, right=True)
            text(ax, c, cy - 0.82, "시뮬레이션", fs=8.8, color=BLUE)
        elif k == 1:    # the simulation moves onto the real point
            sim(cx - 1.25, 0.6, dashed=True); sim(cx + 0.75, 0.6)
            arrow(ax, (cx - 0.6, cy), (cx + 0.1, cy), color=BLUE, lw=1.4)
            real(cx + 0.75, cy)
            text(ax, cx - 1.25, cy, "시뮬레이션", fs=8.8, color=BLUE)
        else:           # the policy also holds a little outside what it practised
            c = cx - 0.45
            ax.add_patch(Circle((c, cy), 1.2, fc="#F2B200", ec="none", alpha=0.16, zorder=1))
            ax.add_patch(Circle((c, cy), 1.2, fc="none", ec="#B8860B", lw=1.4, ls=(0, (4, 3)), zorder=3))
            sim(c, 0.62)
            real(c + 0.9, cy - 0.12)
            text(ax, c, cy, "시뮬레이션", fs=8.8, color=BLUE)
            text(ax, c, cy - 0.9, "정책이 버티는 범위", fs=8.8, color="#7a5a00")
    save(fig, "l13_three.png")


def plan():
    fig, ax = fig_ax(16, 4.6)
    pages = [("⑬ Reality Gap 과 swing-up 정책", "가정 없이 학습 → 실패부터 확인", PINK_FILL),
             ("⑭ 기록 겹쳐 보기와 지연", "두 세계의 기록을 겹쳐 봄 · 지연을 넣음", C["yellow"]),
             ("⑮ 측정으로 시뮬레이션 맞추기", "실물을 재서 마찰 · 지연 · 가속을 맞춤", C["green"]),
             ("⑯ 센서 · Domain Randomization · ONNX", "센서를 실물처럼 · 값을 범위로 · 내보내기", C["blue"])]
    x0, gap_, n = 0.3, 0.4, 4
    w = (15.4 - gap_ * (n - 1)) / n
    xs = [x0 + k * (w + gap_) for k in range(n)]
    y, h = 2.0, 1.3
    for k, (title, what, fc) in enumerate(pages):
        rbox(ax, xs[k], y, w, h, title, [what], fc=fc, tfs=9.6, fs=9.2)
        if k < n - 1:
            arrow(ax, (xs[k] + w, y + h / 2), (xs[k + 1], y + h / 2))
        # every page ends with the same check
        arrow(ax, (xs[k] + w / 2, y), (xs[k] + w / 2, y - 0.5), lw=1.3)
        rbox(ax, xs[k] + 0.35, y - 1.05, w - 0.7, 0.55, "학습 → 실물에 올리기", fc="white", tfs=10, lw=1.0)
    # order: look, measure, then widen
    for (a, b, t, col) in ((0, 1, "관찰", "#555555"), (2, 2, "측정 = ② Real-to-Sim", GREEN),
                           (3, 3, "범위 = ① Domain Randomization", BLUE)):
        xa, xb = xs[a], xs[b] + w
        ax.plot([xa, xa, xb, xb], [y + h + 0.12, y + h + 0.26, y + h + 0.26, y + h + 0.12], color=col, lw=1.3)
        text(ax, (xa + xb) / 2, y + h + 0.52, t, fs=10, bold=True, color=col)
    note(ax, 0.3, 0.45, "한 가지를 더할 때마다 학습 → 실물에 올리기로 결과 확인 · 근거가 생긴 뒤에 범위를 더함", fs=10.5)
    save(fig, "l13_plan.png")


def real():
    fig, ax = fig_ax(16, 4.7)
    rbox(ax, 0.3, 1.1, 4.6, 3.2, "", fc=C["grey"])
    text(ax, 2.6, 3.95, "내 컴퓨터", fs=12.5, bold=True)
    for k, t in enumerate(["행동 보내기", "센서 값 읽기", "측정 실험"]):
        rbox(ax, 0.9, 3.05 - 0.58 * k, 3.4, 0.46, t, fc="white", tfs=10.5, lw=1.0)
    text(ax, 2.6, 1.45, "할 수 있는 일 = 실제 키트와 같음", fs=9.8, color="#333333")
    # the closed box
    bx, bw = 9.3, 6.4
    rbox(ax, bx, 1.1, bw, 3.2, "", fc=PINK_FILL, ec=PINK, lw=2.6)
    text(ax, bx + bw / 2, 3.95, "실물", fs=12.5, bold=True)
    text(ax, bx + bw / 2, 3.55, "real_pendulum.pyc", fs=10, family=MONO, color="#333333")
    cw = (bw - 0.6 - 3 * 0.2) / 4
    for k, t in enumerate(["지연", "마찰", "가속", "센서"]):
        x = bx + 0.3 + k * (cw + 0.2)
        ax.add_patch(Rectangle((x, 1.95), cw, 1.15, fc="#8a8f98", ec=INK, lw=1.0, hatch="///", zorder=3))
        ax.add_patch(Rectangle((x + 0.12, 2.12), cw - 0.24, 0.81, fc="white", ec="none", zorder=4))
        text(ax, x + cw / 2, 2.72, t, fs=10.5, bold=True)
        text(ax, x + cw / 2, 2.32, "?", fs=13, bold=True, color=RED)
    text(ax, bx + bw / 2, 1.5, "컴파일된 파일 · 소스 없음 → 안의 값은 볼 수 없음", fs=9.8, color="#333333")
    arrow(ax, (4.9, 3.25), (bx, 3.25), lw=1.8)
    label(ax, (4.9 + bx) / 2, 3.25, "행동", fs=11.5, color=INK)
    arrow(ax, (bx, 2.15), (4.9, 2.15), lw=1.8)
    label(ax, (4.9 + bx) / 2, 2.15, "센서 값", fs=11.5, color=INK)
    note(ax, 0.3, 0.5, "이 페이지들의 \"실물\" = Isaac Sim 안의 두 번째 키트 · 키트가 없는 자리에서도 같은 순서로 진행", fs=10.5)
    save(fig, "l13_real.png")


def knobs(ax, x0, y0, w, names, positions=None, color=BLUE):
    """A row of sliders: with positions they can be moved, without they are hidden and locked."""
    cw = w / len(names)
    for k, name in enumerate(names):
        cx = x0 + (k + 0.5) * cw
        text(ax, cx, y0 + 0.62, name, fs=10, bold=True)
        xa, xb = cx - cw / 2 + 0.2, cx + cw / 2 - 0.2
        if positions:
            ax.plot([xa, xb], [y0, y0], color="#7f8a99", lw=3, solid_capstyle="round", zorder=3)
            ax.add_patch(Circle((xa + positions[k] * (xb - xa), y0), 0.13, fc=color, ec=INK, lw=1.0, zorder=4))
        else:
            ax.plot([xa, xb], [y0, y0], color="#c9ccd1", lw=3, solid_capstyle="round", zorder=3)
            text(ax, cx, y0, "?", fs=12.5, bold=True, color=RED)


def two():
    fig, ax = fig_ax(16, 4.9)
    names = ["지연", "마찰", "가속", "센서"]
    # my simulation
    rbox(ax, 0.3, 1.1, 6.4, 3.5, "", fc=BLUE_FILL, ec=BLUE, lw=1.6)
    text(ax, 3.5, 4.25, "내 시뮬레이션", fs=12.5, bold=True)
    text(ax, 3.5, 3.85, "rl_shortcut/swingup_env.py", fs=9.8, family=MONO, color="#333333")
    rbox(ax, 0.6, 2.0, 5.8, 1.35, "", fc="white", lw=1.0)
    knobs(ax, 0.6, 2.42, 5.8, names, positions=[0.2, 0.55, 0.75, 0.35])
    text(ax, 3.5, 1.55, "학습에 쓰는 환경 · 값을 바꿀 수 있음", fs=10.5, bold=True, color=BLUE)
    # the real kit
    rbox(ax, 9.3, 1.1, 6.4, 3.5, "", fc=PINK_FILL, ec=PINK, lw=2.6)
    text(ax, 12.5, 4.25, "실물", fs=12.5, bold=True)
    text(ax, 12.5, 3.85, "real_pendulum", fs=9.8, family=MONO, color="#333333")
    rbox(ax, 9.6, 2.0, 5.8, 1.35, "", fc="#EDEEF0", lw=1.0)
    knobs(ax, 9.6, 2.42, 5.8, names)
    text(ax, 12.5, 1.55, "정책을 올려 보는 곳 · 값을 바꿀 수 없음", fs=10.5, bold=True, color=PINK)
    # the policy goes from one to the other
    rbox(ax, 7.2, 2.5, 1.6, 0.8, "정책", fc=C["purple"], tfs=11.5)
    arrow(ax, (6.7, 2.9), (7.2, 2.9)); arrow(ax, (8.8, 2.9), (9.3, 2.9))
    text(ax, 8.0, 3.6, "학습한 뒤 올림", fs=9.8, color="#333333")
    note(ax, 0.3, 0.5, "목표 = 내 시뮬레이션을 고쳐 가며 학습한 정책이 실물에서 진자를 세우는 것", fs=11, bold=True, color=INK)
    save(fig, "l13_two.png")


def task():
    fig, ax = fig_ax(16, 5.3)
    py, xs = 3.25, [2.7, 8.0, 13.3]
    kit(ax, xs[0], py, [180])
    kit(ax, xs[1], py, [150, -120, 80, -35], alphas=[0.22, 0.4, 0.62, 1.0])
    kit(ax, xs[2], py, [0])
    for x in xs:    # where upright is
        ax.plot([x, x], [py + 0.25, py + 1.6], color="#999999", lw=1, ls="--", zorder=1)
    # the arm moves the pivot left and right
    arrow(ax, (xs[1] - 0.95, py - 2.02), (xs[1] + 0.95, py - 2.02), color=RED, lw=1.8, style="<|-|>")
    text(ax, xs[1] + 1.1, py - 2.02, "팔을 좌우로", fs=10, color=RED, ha="left")
    arrow(ax, (4.4, py), (6.1, py), lw=1.8)
    arrow(ax, (9.9, py), (11.6, py), lw=1.8)
    titles = ["① 매달림", "② 흔들어 올림 (swing-up)", "③ 세워 버팀 (upright)"]
    subs = ["시작 자세 · 실제 키트를 켰을 때의 모습", "한 번에 올릴 힘은 없음 → 흔들어 에너지를 쌓음", "④ · ⑤ 페이지에서 한 일 (버티기)"]
    for x, t, s in zip(xs, titles, subs):
        text(ax, x, 0.72, t, fs=12, bold=True)
        text(ax, x, 0.3, s, fs=9.8, color="#333333")
    save(fig, "l13_task.png")


def vs():
    fig, ax = fig_ax(16, 5.3)
    rows = [("", "④ 페이지의 역진자 (버티기)", "이번 swing-up 환경"),
            ("행동", "팔 토크 (최대 0.14 Nm)", "팔 각가속도 (행동 1 = 150 rad/s$^{2}$ · 스텝모터)"),
            ("관측", "4개", "6개"),
            ("시작 자세", "거의 선 채 (±11°)", "매달린 채 (학습 때는 한 바퀴 어디서든)"),
            ("진자", "동전 포함 16 g", "동전 없음 6.94 g"),
            ("주기", "물리 200 Hz · 정책 100 Hz", "물리 700 Hz · 정책 58.33 Hz"),
            ("에피소드", "5초", "8초"),
            ("환경 방식", "ManagerBasedRLEnv", "DirectRLEnv")]
    x, w = [0.3, 3.1, 8.2], [2.6, 4.9, 7.5]
    for i, r in enumerate(rows):
        y = 4.65 - i * 0.62
        for j, t in enumerate(r):
            if i == 0 and j == 0:
                continue
            fc = [C["grey"], C["yellow"], BLUE_FILL][j] if i == 0 or j == 0 else "white"
            rbox(ax, x[j], y, w[j], 0.52, t, fc=fc, tfs=10.5, lw=1.0)
    save(fig, "l13_vs.png")


def obs():
    fig, ax = fig_ax(16, 3.7)
    cells = [("팔 각도", "rad", C["blue"]), ("sin θ", "진자 각도", C["blue"]), ("cos θ", "진자 각도", C["blue"]),
             ("팔 속도", "rad/s", C["teal"]), ("진자 속도", "rad/s", C["teal"]), ("직전 행동", "방금 낸 명령", C["purple"])]
    w = 15.4 / 6
    for k, (name, what, fc) in enumerate(cells):
        rbox(ax, 0.3 + k * w, 1.0, w - 0.06, 1.2, name, [what], fc=fc, tfs=12, fs=9.8, lw=1.0)
    groups = [(1, 3, "진자 각도 θ → 두 값 · 한 바퀴를 돌아도 끊기지 않음"), (3, 5, "속도 (2)"),
              (5, 6, "정책의 유일한 기억")]
    for a, b, t in groups:
        x0, x1 = 0.3 + a * w, 0.3 + b * w - 0.06
        ax.plot([x0, x0, x1, x1], [2.3, 2.42, 2.42, 2.3], color="#777777", lw=1.2)
        text(ax, (x0 + x1) / 2, 2.64, t, fs=10)
    note(ax, 0.3, 3.3, "관측 6 = 각도 3 + 속도 2 + 직전 행동 1", bold=True, color=INK, fs=11)
    note(ax, 0.3, 0.5, "θ = 똑바로 선 자세에서 잰 진자 각도 · 0 = 섬 · ±π = 매달림 (각도 그대로면 ±180° 에서 값이 건너뜀)", fs=10.5)
    save(fig, "l13_obs.png")


def reward():
    import numpy as np
    W, H = 16, 5.4
    fig, ax = fig_ax(W, H)
    # left: upright against the angle lifted from hanging
    rbox(ax, 0.3, 4.6, 7.5, 0.6, "upright = (1 + cos θ) / 2 → 세운 뒤의 목표", fc=C["green"], tfs=11.5)
    p = ax.inset_axes([1.25, 0.95, 6.3, 3.3], transform=ax.transData)
    a = np.linspace(0, 180, 181)
    up = (1 - np.cos(np.radians(a))) / 2
    p.axvspan(0, 30, color=C["red"], zorder=0)
    p.plot(a, up, color=GREEN, lw=2.6, zorder=3)
    p.plot([30], [0.07], "o", ms=7, mfc="white", mec=RED, mew=1.8, zorder=4)
    p.plot([0, 180], [0, 1], "o", ms=7, color=GREEN, zorder=4)
    p.text(37, 0.035, "30° 들어도 0.07", fontsize=10.5, color=RED, fontweight="bold", va="center")
    p.text(8, 0.9, "매달림 근처:\n점수가 거의 그대로\n→ 올라가는 길을 못 찾음", fontsize=9.8, color="#333333", va="top", linespacing=1.5)
    p.text(174, 0.9, "섬 = 1", fontsize=10.5, color=GREEN, fontweight="bold", ha="right", va="center")
    p.text(5, 0.16, "매달림 = 0", fontsize=10.5, color=GREEN, fontweight="bold", ha="left", va="center", zorder=5)
    p.set_xlim(0, 180); p.set_ylim(-0.04, 1.06)
    p.set_xticks([0, 30, 60, 90, 120, 150, 180]); p.set_yticks([0, 0.5, 1.0])
    p.set_xlabel("매달린 자세에서 들어 올린 각도 (°)", fontsize=10, color=INK)
    p.set_ylabel("upright", fontsize=10, color=INK)
    p.tick_params(labelsize=9, colors="#444444")
    for s in ("top", "right"):
        p.spines[s].set_visible(False)
    p.grid(axis="y", color="#dddddd", lw=0.8)
    # right: the energy term as a level that rises while swinging
    x0 = 8.3
    rbox(ax, x0, 4.6, 7.4, 0.6, "energy → 올라가는 길의 안내", fc=C["orange"], tfs=11.5)
    gx, gw, y0, y1 = x0 + 0.5, 0.55, 0.95, 4.05
    n = 40
    for i in range(n):      # light at the bottom, strong at the top
        t = i / (n - 1)
        col = tuple(1 - t * (1 - c) for c in (0.96, 0.62, 0.04))
        ax.add_patch(Rectangle((gx, y0 + (y1 - y0) * i / n), gw, (y1 - y0) / n + 0.01, fc=col, ec="none", zorder=2))
    ax.add_patch(Rectangle((gx, y0), gw, y1 - y0, fc="none", ec=INK, lw=1.2, zorder=3))
    levels = [(0.0, "-1", "매달려 멈춤", INK), (0.38, "", "조금 흔듦", "#555555"), (0.72, "", "크게 흔듦", "#555555"),
              (1.0, "0", "서서 멈춘 상태의 에너지", INK)]
    for t, val, what, col in levels:
        yy = y0 + (y1 - y0) * t
        ax.plot([gx + gw, gx + gw + 0.2], [yy, yy], color=INK, lw=1.2, zorder=3)
        s = f"{val} · {what}" if val else what
        text(ax, gx + gw + 0.32, yy, s, fs=10.5, ha="left", color=col, bold=bool(val))
    xa = x0 + 4.15
    arrow(ax, (xa, y0 + 0.25), (xa, y1 - 0.25), color="#B26A00", lw=2.2)
    text(ax, xa + 0.3, 3.05, "흔들수록", fs=11, ha="left", bold=True, color="#8a5200")
    text(ax, xa + 0.3, 2.65, "0 에 가까워짐", fs=11, ha="left", bold=True, color="#8a5200")
    text(ax, xa + 0.3, 2.0, "매달림 근처에서도", fs=9.8, ha="left", color="#333333")
    text(ax, xa + 0.3, 1.65, "흔들면 점수가 달라짐", fs=9.8, ha="left", color="#333333")
    note(ax, x0, 0.4, "energy = 진자의 에너지가 \"서서 멈춘 상태\"와 다른 정도", fs=10.2)
    save(fig, "l13_reward.png")


def result():
    fig, ax = fig_ax(16, 4.7)

    def world(x0, w, name, how, stood, fc, ec, col, lw):
        rbox(ax, x0, 1.1, w, 3.3, "", fc=fc, ec=ec, lw=lw)
        text(ax, x0 + w / 2, 4.05, name, fs=12.5, bold=True)
        text(ax, x0 + w / 2, 3.65, how, fs=9.6, family=MONO, color="#333333")
        text(ax, x0 + w / 2, 2.75, stood, fs=30, bold=True, color=col)
        done, total = (int(v) for v in stood.split("/"))
        bx, bw = x0 + 0.6, w - 1.2
        ax.add_patch(Rectangle((bx, 1.85), bw, 0.2, fc="white", ec=INK, lw=1.0, zorder=3))
        if done:
            ax.add_patch(Rectangle((bx, 1.85), bw * done / total, 0.2, fc=col, ec=INK, lw=1.0, zorder=4))
        text(ax, x0 + w / 2, 1.45, "섬 (stood)" if done else "한 번도 서지 못함", fs=10.5, color="#333333")

    world(0.3, 5.8, "내 시뮬레이션", "swingup_play.py", SIM_STOOD, BLUE_FILL, BLUE, BLUE, 1.6)
    world(9.9, 5.8, "실물", "swingup_play.py --real", REAL_STOOD, PINK_FILL, PINK, RED, 2.6)
    rbox(ax, 6.9, 2.2, 2.2, 1.1, "같은 정책", ["같은 기준"], fc=C["purple"], tfs=12, fs=9.8)
    arrow(ax, (6.9, 2.75), (6.1, 2.75), lw=1.8)
    arrow(ax, (9.1, 2.75), (9.9, 2.75), lw=1.8)
    note(ax, 8.0, 0.5, "연습한 세계 ≠ 시험 본 세계 = Reality Gap", fs=11.5, ha="center", bold=True, color=INK)
    save(fig, "l13_result.png")


if __name__ == "__main__":
    for f in (overview, gap, sources, three, plan, real, two, task, vs, obs, reward, result):
        f()
