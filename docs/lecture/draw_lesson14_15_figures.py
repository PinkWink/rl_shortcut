"""Figures for pages ⑭ ⑮ (Sim-to-Real: delay, measurement). Output: docs/lecture/l14_*.png, l15_*.png

  python3 docs/lecture/draw_lesson14_15_figures.py
"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import GREY, INK, RED, C, arrow, fig_ax, note, rbox, save  # noqa: E402

# results on the real kit, out of 20 (page ⑭ ladder)
IDEAL = "0 / 20"        # nothing added (page ⑬)
DELAY = "0 / 20"        # delay 40 ms only (page ⑭)

# the four measured values (page ⑮)
VISCOUS = 2.0           # free swing: viscous scale
COULOMB = 2.0           # free swing: Coulomb scale
DELAY_MS = 40           # step response: delay [ms]
ACCEL = 0.80            # step response: acceleration gain

SIM, REAL, REAL_FILL, CMD = "#0052CC", "#D63384", "#FBE3EF", "#F0A000"
SIM_FILL, CMD_FILL = C["blue"], C["orange"]


def text(ax, x, y, s, fs=10, color=INK, ha="center", va="center", bold=False, rot=0, white=False):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, fontweight="bold" if bold else "normal",
            rotation=rot, zorder=6, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none") if white else None)


def dbox(ax, x0, y0, w, h, fc="white", ec=GREY, lw=1.3):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=ec, lw=lw,
                                ls=(0, (5, 3)), zorder=2))


def line(ax, xs, ys, color=INK, lw=1.4, ls="-", z=4):
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


def both(ax, p, q, color=INK, lw=1.4):
    arrow(ax, p, q, color=color, lw=lw, style="<|-|>")


# ---------------------------------------------------------------- page ⑭

def two_traces():
    fig, ax = fig_ax(16, 4.9)
    rbox(ax, 0.3, 1.8, 2.6, 1.9, "정책 파일 하나", ["같은 checkpoint", "같은 seed"], fc=C["purple"], fs=9.8, dy=0.42)
    line(ax, [2.9, 3.3], [2.75, 2.75]); line(ax, [3.3, 3.3], [1.55, 3.95])
    rows = [(3.95, "내 시뮬레이션", "swingup_play.py --trace sim.csv", "sim.csv", SIM, SIM_FILL),
            (1.55, "실물", "swingup_play.py --real --trace real.csv", "real.csv", REAL, REAL_FILL)]
    for y, name, cmd, csv, ec, fc in rows:
        arrow(ax, (3.3, y), (3.7, y))
        rbox(ax, 3.7, y - 0.7, 5.0, 1.4, name, [cmd], fc=fc, ec=ec, lw=1.8, tfs=12, fs=10)
        arrow(ax, (8.7, y), (9.1, y))
        rbox(ax, 9.1, y - 0.5, 2.0, 1.0, csv, ["기록"], fc="white", ec=ec, lw=1.8, tfs=11.5, fs=9.5)
        line(ax, [11.1, 11.5], [y, y])
    line(ax, [11.5, 11.5], [1.55, 3.95])
    arrow(ax, (11.5, 2.75), (11.9, 2.75))
    rbox(ax, 11.9, 1.0, 3.8, 3.5, "", fc="white")
    text(ax, 13.8, 4.22, "plot_trace.py", fs=12, bold=True)
    s = np.linspace(0, 1, 300)
    up = np.clip(s / 0.6, 0, 1) ** 2 * (3 - 2 * np.clip(s / 0.6, 0, 1))
    blue = -1 + 2 * up + 0.55 * np.sin(2 * np.pi * 3.5 * s) * (1 - up) * np.clip(s / 0.1, 0, 1)
    pink = -1 + 0.75 * np.clip(s / 0.25, 0, 1) * (1 - np.cos(2 * np.pi * 3.2 * (s - 0.03).clip(0))) * 0.75
    xs = 12.3 + 3.0 * s
    line(ax, [12.3, 15.3], [2.0, 2.0], color="#BBBBBB", lw=1.0, z=3)
    line(ax, xs, 2.75 + 0.75 * pink, color=REAL, lw=2.0)
    line(ax, xs, 2.75 + 0.75 * blue, color=SIM, lw=2.0)
    text(ax, 13.8, 1.38, "두 기록을 한 그림에 겹침", fs=10, color="#333333")
    note(ax, 0.3, 0.4, "기록(CSV)의 열 = time · pendulum_deg · arm_deg · action   ·   정책 스텝(1/58초)마다 한 줄", fs=10.5)
    save(fig, "l14_two_traces.png")


def suspects():
    fig, ax = fig_ax(16, 4.9)
    ox, oy, wx = 1.0, 1.1, 5.4

    def f(u):                                         # short bend, then a straight line (the speed limit)
        u = np.clip(u, 0, None)
        return u * u / (u + 0.15)

    t = np.linspace(0, 1, 300)
    t_sim, t_real = 0.15, 0.37
    y_sim, y_real = oy + 4.6 * f(t - t_sim), oy + 4.6 * f(t - t_real)        # same slope, shifted
    line(ax, [ox, ox], [oy, 4.45], color="#777777", lw=1.2); line(ax, [ox, ox + wx + 0.1], [oy, oy], color="#777777", lw=1.2)
    keep = y_sim <= 4.4
    line(ax, ox + wx * t[keep], y_sim[keep], color=SIM, lw=2.6)
    line(ax, ox + wx * t, y_real, color=REAL, lw=2.6)
    text(ax, ox - 0.15, 4.45, "팔 각도", fs=10, ha="right", color="#444444")
    text(ax, ox + wx + 0.1, oy - 0.25, "시간", fs=10, ha="right", color="#444444")
    text(ax, 5.2, 4.05, "내 시뮬레이션", fs=11, color=SIM, ha="right", bold=True)
    text(ax, 6.35, 2.62, "실물", fs=11, color=REAL, ha="right", bold=True)
    xa, xb = ox + wx * t_sim, ox + wx * t_real
    for x in (xa, xb):
        line(ax, [x, x], [oy - 0.55, oy], color="#999999", lw=1.0, ls="--")
    both(ax, (xa, oy - 0.42), (xb, oy - 0.42), color=RED)
    text(ax, (xa + xb) / 2, oy - 0.8, "늦게 출발 · 약 35 ms", fs=10.5, color=RED, bold=True)
    text(ax, 5.5, 1.85, "기울기는 같음", fs=10.5, color="#444444", bold=True)
    text(ax, 5.5, 1.5, "(속도 한계 5 rad/s)", fs=9.8, color="#444444")
    x0, w = 7.4, 8.3
    rbox(ax, x0, 2.45, w, 2.0, "뚜렷한 용의자: 지연",
         ["명령이 팔에 늦게 닿음 → 실물의 팔이 약 35 ms 늦게 출발", "출발한 뒤의 기울기는 두 세계가 같음 (둘 다 곧 속도 한계 5 rad/s)",
          "보이는 것부터 넣어 봄 → 지연"], fc=C["orange"], ec=CMD, lw=2.0, fs=10.2, tfs=13, dy=0.42)
    dbox(ax, x0, 0.65, w, 1.4, fc=C["grey"])
    text(ax, x0 + w / 2, 1.6, "이 그림으로는 모름", fs=12, bold=True)
    text(ax, x0 + w / 2, 1.1, "팔의 가속 · 진자 마찰 · 센서", fs=10.5, color="#333333")
    save(fig, "l14_suspects.png")


def buffer():
    fig, ax = fig_ax(16, 5.9)
    x0, cw, ch = 2.5, 1.2, 0.62
    slots = [0, 1, 2, 3, None, 27, 28, 29, None, 47]
    now = 100                                        # the physics step being written (example numbers)
    note(ax, 0.3, 5.6, "accel_history · 환경 하나의 줄 = 48칸 · 한 칸 = 물리 스텝 한 번 = 1/700초", fs=11, bold=True, color=INK)
    ago = {0: "지금", 28: "40 ms 전", 47: "67 ms 전"}
    for i, k in enumerate(slots):
        xc = x0 + i * cw + cw / 2
        if k is None:
            continue
        text(ax, xc, 5.05, f"{k}칸", fs=10.5, bold=k in ago, color=INK if k in ago else "#666666")
        if k in ago:
            text(ax, xc, 4.75, ago[k], fs=9.5, color="#555555")

    def row(y, newest, label, sub):
        text(ax, 0.3, y + ch / 2 + 0.14, label, fs=11, ha="left", bold=True)
        text(ax, 0.3, y + ch / 2 - 0.2, sub, fs=9.3, ha="left", color="#555555")
        for i, k in enumerate(slots):
            x = x0 + i * cw
            if k is None:
                text(ax, x + cw / 2, y + ch / 2, "…", fs=15, color="#777777")
                continue
            n = newest - k
            fc, ec, lw = "white", "#8A94A6", 1.1
            if n == now:
                fc, ec, lw = CMD_FILL, CMD, 2.4
            elif n == now - 28:
                fc, ec, lw = "#FFF6DC", "#B87A00", 2.4
            ax.add_patch(Rectangle((x + 0.04, y), cw - 0.08, ch, fc=fc, ec=ec, lw=lw, zorder=3))
            text(ax, x + cw / 2, y + ch / 2, f"#{n}", fs=10.5, bold=n in (now, now - 28))

    y_a, y_b = 3.85, 2.45
    row(y_a, now - 1, "밀기 전", "명령 #99 까지 적힘")
    row(y_b, now, "1/700초 뒤", "명령 #100 을 냄")
    arrow(ax, (x0 + 0.2, 3.45), (x0 + 4 * cw - 0.1, 3.45), color="#555555")
    text(ax, x0 + 4 * cw + 0.1, 3.45, "① 적어 둔 명령을 한 칸씩 뒤로 밂", fs=10.5, ha="left", color="#333333", bold=True)
    arrow(ax, (x0 + 10 * cw, y_b + ch / 2), (x0 + 10 * cw + 0.45, y_b + ch / 2), color="#777777", lw=1.3)
    text(ax, x0 + 10 * cw + 0.55, y_b + ch / 2, "#52 버림", fs=9.5, ha="left", color="#777777")
    c0, c28 = x0 + cw / 2, x0 + 6 * cw + cw / 2
    rbox(ax, c0 - 1.9, 1.3, 4.3, 0.6, "② 맨 앞에 지금 명령을 적음", fc=CMD_FILL, ec=CMD, tfs=10.5, lw=1.5)
    arrow(ax, (c0, 1.9), (c0, y_b), color=CMD, lw=2.0)
    rbox(ax, c28 - 3.3, 1.3, 6.6, 0.6, "③ delay_steps = 28칸 뒤의 것을 꺼냄 → 팔", fc="#FFF6DC", ec="#B87A00", tfs=10.5, lw=1.5)
    arrow(ax, (c28, y_b), (c28, 1.9), color="#B87A00", lw=2.0)
    for x, w, s in ((0.3, 4.9, "40 ms × 700 = 28칸"), (5.5, 4.9, "48칸 = 최대 69 ms"),
                    (10.7, 5.0, "지연 0 → delay_steps = 0 → 지금 명령")):
        rbox(ax, x, 0.3, w, 0.6, s, fc=C["grey"], tfs=10.5, lw=1.0)
    save(fig, "l14_buffer.png")


def result():
    fig, ax = fig_ax(16, 4.3)
    note(ax, 0.3, 4.0, "실물에서 선 횟수 (20번 가운데)", fs=11.5, bold=True, color=INK)
    cards = [("⑬ 아무것도 안 넣음", "지연 0 ms · 배율 모두 1", IDEAL, C["grey"], REAL),
             ("⑭ 지연 40 ms", "보이는 것 하나만 넣음", DELAY, C["orange"], REAL),
             ("⑮ 실물을 측정", "지연 · 가속 · 마찰의 값", "?", "white", GREY)]
    w, gap, y, h = 4.6, 0.8, 0.95, 2.65
    for i, (title, sub, big, fc, col) in enumerate(cards):
        x = 0.3 + i * (w + gap)
        if i == 2:
            dbox(ax, x, y, w, h, fc=fc)
        else:
            rbox(ax, x, y, w, h, "", fc=fc)
        text(ax, x + w / 2, y + h - 0.38, title, fs=12.5, bold=True)
        text(ax, x + w / 2, y + h - 0.82, sub, fs=10, color="#333333")
        text(ax, x + w / 2, y + 0.8, big, fs=30, bold=True, color=col)
        if i < 2:
            arrow(ax, (x + w, y + h / 2), (x + w + gap, y + h / 2))
    note(ax, 0.3, 0.4, "지연만 넣은 세계: 내 시뮬레이션에서도 0 / 256 · 실물과 닮지 않음 · 40 ms 도 어림한 값 → 짐작을 멈추고 측정", fs=10.5)
    save(fig, "l14_result.png")


# ---------------------------------------------------------------- page ⑮

def swing_idea():
    fig, ax = fig_ax(16, 4.9)
    px, py, L = 2.5, 3.1, 1.6
    a = math.radians(120)
    ex, ey = px + L * math.sin(a), py - L * math.cos(a)
    ax.add_patch(FancyBboxPatch((0.4, py - 0.32), 1.75, 0.64, boxstyle="round,pad=0.03", fc=C["grey"], ec=INK, lw=1.2, zorder=2))
    text(ax, 1.27, py, "팔: 가만히", fs=10.5)
    line(ax, [2.15, px], [py, py], color="#555555", lw=5, z=2)
    line(ax, [px, px], [py, py - L], color="#D8D8D8", lw=6, z=2)
    ax.add_patch(Circle((px, py - L), 0.17, fc="#E4E4E4", ec="#AAAAAA", lw=1.0, zorder=3))
    line(ax, [px, ex], [py, ey], color="#f2a7c3", lw=7, z=3)
    ax.add_patch(Circle((ex, ey), 0.19, fc="#f2a7c3", ec=INK, lw=1.2, zorder=4))
    ax.add_patch(Circle((px, py), 0.2, fc="#555555", ec=INK, zorder=5))
    ax.add_patch(Arc((px, py), 1.7, 1.7, theta1=-90, theta2=30, color=RED, lw=1.6, zorder=4))
    text(ax, px + 1.2, py - 0.62, "120°", fs=12, color=RED, bold=True)
    text(ax, px, py - L - 0.42, "매달림 (0°)", fs=9.5, color="#777777")
    text(ax, ex - 0.1, ey + 0.45, "들어 올렸다 놓음", fs=10.5, color=REAL, bold=True)
    text(ax, 2.4, 0.45, "팔 방향에서 본 모습", fs=10.5)
    arrow(ax, (4.75, 2.6), (5.3, 2.6))
    ox, oy, wx, amp = 5.9, 2.6, 5.0, 1.3
    t = np.linspace(0, 1, 1400)
    env = np.clip(np.exp(-3.4 * t) - 0.04, 0, None) / 0.96
    y = oy + amp * env * np.cos(2 * np.pi * 7.5 * t)
    line(ax, [ox, ox], [oy - amp - 0.1, oy + amp + 0.25], color="#777777", lw=1.2)
    line(ax, [ox, ox + wx], [oy, oy], color="#BBBBBB", lw=1.0, z=3)
    line(ax, ox + wx * t, y, color=REAL, lw=2.0)
    k = np.arange(0, 190, 14)
    ax.plot(ox + wx * t[k], y[k], "o", ms=4.5, color=REAL, mec="white", mew=0.6, zorder=5)
    text(ax, ox - 0.12, oy + amp, "120°", fs=9.5, ha="right", color="#444444")
    text(ax, ox - 0.12, oy, "0", fs=9.5, ha="right", color="#444444")
    text(ax, ox, oy + amp + 0.55, "진자 각도 (0 = 매달림)", fs=10.5, ha="left", bold=True)
    text(ax, 6.75, 3.95, "점 = 엔코더 값 · 1/700초마다", fs=10, ha="left", color="#444444")
    text(ax, ox + wx, oy - 0.25, "시간", fs=10, ha="right", color="#444444")
    text(ax, ox + wx - 0.55, oy + 0.3, "멈춤", fs=10.5, color=REAL, bold=True)
    text(ax, ox + wx / 2, 0.45, "멈출 때까지 기록 (12초) → swing_real.csv", fs=10.5)
    rbox(ax, 11.6, 1.45, 4.1, 2.3, "진자의 마찰만 드러남", ["모터 · 지연과 무관", "마찰이 클수록 빨리 멈춤", "필요한 것 = 손 + 엔코더"],
         fc=C["yellow"], align="left", fs=10.5, dy=0.6, tfs=12)
    save(fig, "l15_swing_idea.png")


def friction():
    fig, ax = fig_ax(16, 5.0)
    teal, purple = "#00897B", "#6A4BC4"
    n = 6.0                                           # swings across the panel
    panels = [(0.3, "viscous · 속도에 비례", "진폭이 매번 같은 비율로 줄어듦 · 빠를 때 크게 작용", teal, C["teal"],
               lambda c: 0.68 ** c, "× r"),
              (8.15, "Coulomb · 방향만 따름", "진폭이 매번 같은 양만큼 줄어듦 · 속도와 무관하게 일정", purple, C["purple"],
               lambda c: np.clip(1 - 0.25 * c, 0, None), "- d")]
    for p, title, foot, col, fc, amp_of, mark in panels:
        w = 7.55
        rbox(ax, p, 0.95, w, 3.8, "", fc="white")
        ax.add_patch(FancyBboxPatch((p, 4.15), w, 0.6, boxstyle="round,pad=0,rounding_size=0.12", fc=fc, ec=INK, lw=1.2, zorder=2))
        text(ax, p + w / 2, 4.45, title, fs=12.5, bold=True)
        ox, oy, wx, amp = p + 0.55, 2.65, w - 1.1, 1.05
        c = np.linspace(0, n, 1500)
        a = amp_of(c)
        line(ax, [ox, ox + wx], [oy, oy], color="#BBBBBB", lw=1.0, z=3)
        line(ax, ox + wx * c / n, oy + amp * a, color=col, lw=1.6, ls="--")
        line(ax, ox + wx * c / n, oy - amp * a, color=col, lw=1.6, ls="--")
        line(ax, ox + wx * c / n, oy + amp * a * np.cos(2 * np.pi * c), color="#444444", lw=2.0)
        for k in range(5):
            ak = float(amp_of(k))
            if ak <= 0:
                break
            ax.plot([ox + wx * k / n], [oy + amp * ak], "o", ms=6, color=col, zorder=6)
            if float(amp_of(k + 1)) > 0 or mark == "- d":
                if k < 4:
                    text(ax, ox + wx * (k + 0.5) / n, oy + amp * float(amp_of(k + 0.5)) + 0.3, mark, fs=11, color=col, bold=True)
        if mark == "- d":
            xs = ox + wx * 4 / n
            arrow(ax, (xs, oy - 0.75), (xs, oy - 0.08), color=purple, lw=1.5)
            text(ax, xs, oy - 0.95, "뚝 멈춤", fs=10.5, color=purple, bold=True)
        text(ax, p + w / 2, 1.25, foot, fs=10.5, color="#333333")
    note(ax, 0.3, 0.45, "내 시뮬레이션의 마찰 = viscous + Coulomb   ·   물음 = 실물은 각각 몇 배인가", fs=10.5)
    save(fig, "l15_friction.png")


def fit_idea():
    fig, ax = fig_ax(16, 5.9)
    y0, h = 0.9, 4.7
    rbox(ax, 0.3, y0, 3.7, h, "", fc=REAL_FILL, ec=REAL, lw=1.8)
    text(ax, 2.15, y0 + h - 0.38, "실물의 기록 하나", fs=12.5, bold=True)
    text(ax, 2.15, y0 + h - 0.8, "swing_real.csv", fs=10, color="#333333")
    t = np.linspace(0, 1, 800)
    env = np.clip(np.exp(-3.6 * t) - 0.05, 0, None) / 0.95
    line(ax, [0.65, 3.65], [2.75, 2.75], color="#C9A3B6", lw=1.0, z=3)
    line(ax, 0.65 + 3.0 * t, 2.75 + 1.25 * env * np.cos(2 * np.pi * 5.5 * t), color=REAL, lw=2.0)
    text(ax, 2.15, 1.25, "진자 각도 · 시간", fs=9.5, color="#555555")
    arrow(ax, (4.0, 3.25), (4.6, 3.25))
    rbox(ax, 4.6, y0, 6.8, h, "", fc=SIM_FILL, ec=SIM, lw=1.8)
    text(ax, 8.0, y0 + h - 0.38, "내 시뮬레이션의 환경 225개", fs=12.5, bold=True)
    n, gx, gy, pitch = 15, 5.85, 1.75, 0.2
    values = np.linspace(0.5, 4.0, n)
    bi, bj = int(np.argmin(abs(values - VISCOUS))), int(np.argmin(abs(values - COULOMB)))
    for i in range(n):
        for j in range(n):
            best = (i, j) == (bi, bj)
            ax.add_patch(Rectangle((gx + i * pitch + 0.02, gy + j * pitch + 0.02), pitch - 0.04, pitch - 0.04,
                                   fc=SIM if best else "#A9C1EE", ec=REAL if best else "none", lw=2.2, zorder=5 if best else 3))
    for v in (0.5, 2.0, 4.0):
        k = int(np.argmin(abs(values - v)))
        text(ax, gx + k * pitch + pitch / 2, gy - 0.2, f"{v:.1f}", fs=9.5, color="#333333")
        text(ax, gx - 0.1, gy + k * pitch + pitch / 2, f"{v:.1f}", fs=9.5, color="#333333", ha="right")
    text(ax, gx + n * pitch / 2, gy - 0.52, "viscous 배율 (15칸)", fs=10)
    text(ax, gx - 0.75, gy + n * pitch / 2, "Coulomb 배율 (15칸)", fs=10, rot=90)
    for k, (s, b) in enumerate([("15 × 15 = 225", True), ("환경 하나 = 후보 하나", False), ("같은 각도에서", False),
                                ("동시에 놓음", False)]):
        text(ax, 9.2, 4.3 - 0.52 * k, s, fs=12 if b else 10.5, ha="left", bold=b, color=SIM if b else "#333333")
    arrow(ax, (11.4, 3.25), (12.0, 3.25))
    rbox(ax, 12.0, y0, 3.7, h, "", fc=C["yellow"])
    text(ax, 13.85, y0 + h - 0.38, "가장 비슷한 환경 = 답", fs=12.5, bold=True)
    text(ax, 12.25, 4.4, "비슷함 = 각도 차이의 RMS [deg]", fs=10, ha="left", color="#333333")
    text(ax, 12.25, 3.9, "RMS 가 가장 작은 칸을 고름", fs=10, ha="left", color="#333333")
    ax.add_patch(Rectangle((12.3, 2.72), 0.3, 0.3, fc=SIM, ec=REAL, lw=2.2, zorder=4))
    text(ax, 12.8, 2.87, "가장 잘 맞는 칸", fs=10.5, ha="left", bold=True)
    text(ax, 12.25, 2.25, f"viscous × {VISCOUS:.1f}", fs=12.5, ha="left", bold=True, color=SIM)
    text(ax, 12.25, 1.75, f"Coulomb × {COULOMB:.1f}", fs=12.5, ha="left", bold=True, color=SIM)
    note(ax, 0.3, 0.4, "GPU 병렬 (③ 페이지)을 측정에 사용 · 후보를 하나씩 225번 돌리지 않고 한 번에 놓음", fs=10.5)
    save(fig, "l15_fit_idea.png")


def step_idea():
    fig, ax = fig_ax(16, 5.7)
    ox, wx, t_end = 1.5, 8.3, 0.7
    X = lambda t: ox + wx * np.asarray(t) / t_end                      # noqa: E731
    # command
    cy, ca = 4.45, 0.6
    line(ax, [ox, ox + wx], [cy, cy], color="#CCCCCC", lw=1.0, z=3)
    ts = [0, 0.1, 0.1, 0.25, 0.25, 0.4, 0.4, t_end]
    us = [0, 0, 1, 1, -1, -1, 0, 0]
    line(ax, X(ts), [cy + ca * u for u in us], color=CMD, lw=3.0)
    for u, s in ((1, "+1"), (0, "0"), (-1, "-1")):
        text(ax, ox - 0.15, cy + ca * u, s, fs=10, ha="right", color="#444444")
    text(ax, 0.3, cy, "행동", fs=11.5, ha="left", bold=True, color="#9A6400")
    text(ax, float(X(0.175)), cy + ca - 0.28, "+1 · 0.15초", fs=10, color="#9A6400", bold=True)
    text(ax, float(X(0.325)), cy - ca + 0.28, "-1 · 0.15초", fs=10, color="#9A6400", bold=True)
    text(ax, float(X(0.55)), cy + 0.28, "0", fs=10, color="#9A6400", bold=True)
    # arm angle of the kit: delay, gain, speed limit (the env's rule; a sketch, not a record)
    dt, speed, angle, arm = 1 / 700.0, 0.0, 0.0, []
    tt = np.arange(0, t_end, dt)
    for t in tt:
        td = t - DELAY_MS / 1000.0
        u = 1.0 if 0.1 <= td < 0.25 else (-1.0 if 0.25 <= td < 0.4 else 0.0)
        speed = max(-5.0, min(5.0, speed + ACCEL * 150.0 * u * dt))
        angle += speed * dt
        arm.append(math.degrees(angle))
    arm = np.array(arm)
    ay, sc = 2.1, 0.02
    line(ax, [ox, ox + wx], [ay, ay], color="#CCCCCC", lw=1.0, z=3)
    line(ax, X(tt), ay + sc * arm, color=REAL, lw=2.6)
    text(ax, 0.3, ay, "팔 각도", fs=11.5, ha="left", bold=True, color=REAL)
    for tv in (0.1, 0.25, 0.4):
        line(ax, [float(X(tv))] * 2, [0.85, cy + ca + 0.15], color="#AAAAAA", lw=1.0, ls="--", z=2)
    for tv, s in ((0.0, "0"), (0.1, "0.100초"), (0.25, "0.250초"), (0.4, "0.400초"), (0.7, "0.7초")):
        text(ax, float(X(tv)), 0.6, s, fs=9.5, color="#444444")
    xa, xb = float(X(0.1)), float(X(0.1 + DELAY_MS / 1000.0))
    both(ax, (xa, ay + 0.3), (xb, ay + 0.3), color=RED, lw=1.3)
    text(ax, xa - 0.1, ay + 0.62, "평평한 구간 = 지연", fs=10.5, color=RED, bold=True, white=True)
    xc = float(X(0.165))
    arrow(ax, (xc, ay - 0.6), (xc, ay - 0.02), color=RED, lw=1.3)
    text(ax, xc + 0.15, ay - 0.6, "휘어 올라가는 정도 = 가속 배율", fs=10.5, color=RED, bold=True, ha="left", white=True)
    text(ax, float(X(0.56)), ay + 0.62, "명령 0 → 그때 속도로 계속 감", fs=9.5, color="#666666")
    rbox(ax, 10.6, 3.35, 5.1, 1.75, "팔 각도에서 읽는 것", ["언제 움직이기 시작하나 → 지연", "얼마나 빨리 가속하나 → 가속 배율"],
         fc=C["yellow"], align="left", fs=10.5, dy=0.55, tfs=12)
    rbox(ax, 10.6, 1.0, 5.1, 1.75, "팔 각도 = 고속 카메라", ["키트는 팔 각도를 재지 않음 (스텝 수만 셈)", "→ 카메라로 찍어 잰 값으로 가정"],
         fc=REAL_FILL, ec=REAL, lw=1.6, align="left", fs=10.5, dy=0.55, tfs=12)
    save(fig, "l15_step_idea.png")


def values():
    fig, ax = fig_ax(16, 5.0)
    heads = [(0.3, 3.4, "측정 (실물)"), (4.3, 3.8, "잰 값"), (8.7, 3.0, "train.py 옵션")]
    for x, w, s in heads:
        text(ax, x + w / 2, 4.72, s, fs=10.5, color="#555555", bold=True)
    rows = [(3.6, f"viscous × {VISCOUS:.1f}", f"--viscous {VISCOUS:g}"), (2.7, f"Coulomb × {COULOMB:.1f}", f"--coulomb {COULOMB:g}"),
            (1.4, f"지연 {DELAY_MS:g} ms", f"--delay_ms {DELAY_MS:g}"), (0.5, f"가속 × {ACCEL:.2f}", f"--accel {ACCEL:g}")]
    rbox(ax, 0.3, 2.7, 3.4, 1.65, "① 자유진동", ["진자를 놓고 멈출 때까지", "→ 진자의 마찰"], fc=REAL_FILL, ec=REAL, lw=1.6, fs=9.8, dy=0.38)
    rbox(ax, 0.3, 0.5, 3.4, 1.65, "② step response", ["명령을 계단처럼 바꿈", "→ 팔의 반응"], fc=REAL_FILL, ec=REAL, lw=1.6, fs=9.8, dy=0.38)
    for y, val, opt in rows:
        yc = y + 0.375
        arrow(ax, (3.7, yc), (4.3, yc))
        rbox(ax, 4.3, y, 3.8, 0.75, val, fc=C["yellow"], tfs=12.5)
        arrow(ax, (8.1, yc), (8.7, yc))
        rbox(ax, 8.7, y, 3.0, 0.75, opt, fc=C["grey"], tfs=11)
        arrow(ax, (11.7, yc), (12.3, yc))
    rbox(ax, 12.3, 0.5, 3.4, 3.85, "", fc=SIM_FILL, ec=SIM, lw=1.8)
    text(ax, 14.0, 3.3, "내 시뮬레이션", fs=12.5, bold=True)
    text(ax, 14.0, 2.75, "넷 모두 넣고 학습", fs=10.5, color="#333333")
    text(ax, 14.0, 1.95, "실물 쪽으로 옮김", fs=11.5, bold=True, color=SIM)
    text(ax, 14.0, 1.5, "(⑬ 페이지의 갈래 ②)", fs=10, color="#333333")
    save(fig, "l15_values.png")


def left():
    fig, ax = fig_ax(16, 4.7)
    xr, wr = 0.3, 11.2
    # row 1: sensors
    y, h = 2.5, 1.9
    rbox(ax, xr, y, wr, h, "", fc="white")
    text(ax, xr + 0.25, y + h / 2 + 0.22, "센서", fs=13, bold=True, ha="left")
    text(ax, xr + 0.25, y + h / 2 - 0.25, "아직 완벽하다고 가정", fs=10, ha="left", color="#333333")
    rbox(ax, 3.7, y + 0.4, 3.6, 1.1, "내 시뮬레이션", ["참 각도 · 참 속도"], fc=SIM_FILL, ec=SIM, lw=1.6, fs=10.5, tfs=11.5, dy=0.4)
    rbox(ax, 7.6, y + 0.4, 3.6, 1.1, "실물", ["눈금 · 잡음 · 속도 센서 없음"], fc=REAL_FILL, ec=REAL, lw=1.6, fs=10.5, tfs=11.5, dy=0.4)
    # row 2: one measurement
    y2 = 0.3
    rbox(ax, xr, y2, wr, h, "", fc="white")
    text(ax, xr + 0.25, y2 + h / 2 + 0.22, "잰 값", fs=13, bold=True, ha="left")
    text(ax, xr + 0.25, y2 + h / 2 - 0.25, "한 번의 측정 결과", fs=10, ha="left", color="#333333")
    ly = y2 + 0.75
    arrow(ax, (3.8, ly), (7.3, ly), color="#888888", lw=1.2)
    ax.plot([5.2], [ly], "o", ms=11, color=SIM, zorder=6)
    ax.plot([5.75], [ly], "o", ms=11, color=REAL, zorder=6)
    text(ax, 5.15, ly + 0.45, "잰 값", fs=10.5, color=SIM, bold=True, ha="right")
    text(ax, 5.8, ly + 0.45, "실물 ?", fs=10.5, color=REAL, bold=True, ha="left")
    text(ax, 5.5, ly - 0.42, "딱 맞는 값은 아님", fs=9.8, color="#444444")
    rbox(ax, 7.6, y2 + 0.4, 3.6, 1.1, "값 하나에 맞춘 정책", ["조금만 달라도 깨지기 쉬움"], fc=C["red"], fs=10.5, tfs=11.5, dy=0.4)
    for yy in (y + h / 2, y2 + h / 2):
        arrow(ax, (xr + wr, yy), (12.1, yy))
    rbox(ax, 12.1, 0.3, 3.6, 4.1, "", fc=C["green"])
    text(ax, 13.9, 3.45, "다음 ⑯ 페이지", fs=13, bold=True)
    text(ax, 13.9, 2.7, "센서의 눈금 · 잡음", fs=10.5, color="#333333")
    text(ax, 13.9, 2.2, "값 하나 → 범위", fs=10.5, color="#333333")
    text(ax, 13.9, 1.7, "(Domain Randomization)", fs=10, color="#333333")
    save(fig, "l15_left.png")


if __name__ == "__main__":
    for f in (two_traces, suspects, buffer, result, swing_idea, friction, fit_idea, step_idea, values, left):
        f()
