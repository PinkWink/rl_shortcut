"""Figures for page ⑯ (sim-to-real: sensors, Domain Randomization, ONNX). Output: docs/lecture/l16_*.png

  python3 docs/lecture/draw_lesson16_figures.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import GREEN, GREY, INK, RED, C, arrow, chain, fig_ax, note, rbox, save  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402

# real-kit result of each rung of the ladder (stood, out of 20 tries): fill in the measured numbers
LADDER = ["0 / 20", "0 / 20", "15 / 20", "20 / 20"]

SIM, REAL, REAL_FILL = "#0052CC", "#D63384", "#FBE3EF"   # blue = my simulation, pink = the "real" kit
RATE = 58.33                                             # control rate (Hz)
ENCODER_STEP, ENCODER_NOISE = 2 * math.pi / 4096, 0.004  # rad
MOTOR_STEPS = 1600


def text(ax, x, y, s, fs=10.5, color=INK, ha="center", va="center", bold=False, **kw):
    ax.text(x, y, s, ha=ha, va=va, fontsize=fs, color=color, fontweight="bold" if bold else "normal", zorder=5, **kw)


def sensor():
    fig, ax = fig_ax(16, 5.5)
    xs, w, y0, h = [0.3, 5.5, 10.7], 5.0, 1.3, 3.95
    titles = ["진자 각도: 엔코더", "진자 속도: 센서 없음", "팔 각도 · 팔 속도: 재지 않음"]
    lines = [["12비트 = 한 바퀴 4096칸 (한 칸 0.088°)", "여기에 잡음 0.004 rad (0.23°)"],
             ["(지금 각도 - 직전 각도) ÷ (1/58.33 s)", "각도의 잡음이 속도에서 크게 증폭"],
             [f"팔 각도 = 보낸 스텝 수 (한 바퀴 {MOTOR_STEPS}스텝 · 한 스텝 0.225°)", "팔 속도 = 보낸 속도 명령"]]
    chips = ["관측의 sin · cos", "관측의 진자 속도", "관측의 팔 각도 · 팔 속도"]
    for x, t, ls, chip in zip(xs, titles, lines, chips):
        rbox(ax, x, y0, w, h, "", fc="white", ec=REAL, lw=1.4)
        text(ax, x + w / 2, y0 + h - 0.35, t, fs=12, bold=True)
        for k, s in enumerate(ls):
            text(ax, x + w / 2, y0 + 0.82 - 0.42 * k, s, fs=10 if len(s) < 34 else 9.2, color="#333333")
        arrow(ax, (x + w / 2, y0), (x + w / 2, 0.85))
        rbox(ax, x + 0.9, 0.3, w - 1.8, 0.55, chip, fc=REAL_FILL, ec=REAL, tfs=10.5, lw=1.0)
    # 1) encoder: the true angle is a line, the reading is a staircase
    x, y, sw, sh = 1.0, 2.95, 0.5, 0.26
    ax.plot([x, x + 5 * sw], [y - sh / 2, y + 4.5 * sh], color=GREY, lw=1.4, ls="--", zorder=3)
    sx, sy = [], []
    for k in range(5):
        sx += [x + k * sw, x + (k + 1) * sw]; sy += [y + k * sh, y + k * sh]
    ax.plot(sx, sy, color=REAL, lw=2.2, zorder=4)
    text(ax, x + 0.35, y + 4.2 * sh + 0.05, "참 각도", fs=9.5, color="#666666")
    text(ax, x + 5 * sw + 0.12, y + 4 * sh, "읽은 각도", fs=9.5, color=REAL, ha="left")
    xb = x + 2 * sw + 1.25
    ax.plot([xb - 0.08, xb, xb, xb - 0.08], [y + sh, y + sh, y + 2 * sh, y + 2 * sh], color=INK, lw=1.1, zorder=4)
    ax.plot([x + 2 * sw, xb - 0.12], [y + sh, y + sh], color=INK, lw=0.7, ls=":", zorder=3)
    text(ax, xb + 0.12, y + 1.5 * sh, "한 칸 0.088°", fs=9.5, ha="left")
    # 2) speed: two readings, their difference over one control step
    xa, xb2, ya, yb, yt = 6.9, 8.9, 3.15, 4.05, 2.9
    ax.plot([xa - 0.5, xb2 + 0.6], [yt, yt], color=GREY, lw=1.0, zorder=3)
    ax.plot([xa, xb2], [ya, ya], color=INK, lw=0.9, ls=":", zorder=3)
    ax.plot([xb2, xb2], [ya, yb], color=RED, lw=1.8, zorder=4)
    ax.plot([xa, xb2], [ya, yb], color=REAL, lw=1.6, zorder=4)
    for px, py in ((xa, ya), (xb2, yb)):
        ax.add_patch(Circle((px, py), 0.09, fc=REAL, ec=INK, lw=0.8, zorder=5))
    text(ax, xa - 0.1, ya + 0.3, "직전 각도", fs=9.5, color=REAL)
    text(ax, xb2 - 0.1, yb + 0.28, "지금 각도", fs=9.5, color=REAL)
    text(ax, xb2 + 0.12, (ya + yb) / 2, "각도 차이", fs=9.5, color=RED, ha="left")
    text(ax, (xa + xb2) / 2, yt - 0.22, "1/58.33 s", fs=9.5)
    for px in (xa, xb2):
        ax.plot([px, px], [yt - 0.06, yt + 0.06], color=INK, lw=1.0, zorder=4)
    # 3) arm: nobody measures it, the controller counts the steps it sent
    px, py, pw = 11.3, 3.1, 0.3
    qx, qy = [px], [py]
    for k in range(7):
        qx += [px + k * pw + 0.05, px + k * pw + 0.05, px + k * pw + 0.2, px + k * pw + 0.2, px + (k + 1) * pw]
        qy += [py, py + 0.5, py + 0.5, py, py]
    ax.plot(qx, qy, color=INK, lw=1.4, zorder=4)
    text(ax, px + 3.5 * pw, py + 0.82, "모터에 보낸 스텝", fs=9.5)
    arrow(ax, (px + 7 * pw + 0.1, py + 0.25), (px + 7 * pw + 0.65, py + 0.25), lw=1.3)
    rbox(ax, px + 7 * pw + 0.65, py - 0.1, 1.25, 0.7, "세어 둠", fc=C["grey"], tfs=10, lw=1.0)
    text(ax, px + 3.5 * pw, py - 0.3, "한 스텝 0.225°", fs=9.5)
    save(fig, "l16_sensor.png")


def noise():
    rng = np.random.default_rng(0)
    dt = 1.0 / RATE
    t = np.arange(0.0, 3.0, dt)
    amp, om = 0.15, 2 * math.pi * 0.7
    true = amp * np.sin(om * t)
    true_speed = amp * om * np.cos(om * t)
    read = np.round(true / ENCODER_STEP) * ENCODER_STEP + ENCODER_NOISE * rng.standard_normal(t.size)
    speed = np.diff(read) / dt                                   # the speed at t[1:], from two readings
    angle_rms = math.degrees(float(np.sqrt(np.mean((read - true) ** 2))))
    speed_rms = float(np.sqrt(np.mean((speed - true_speed[1:]) ** 2)))
    print(f"l16_noise: angle error rms {angle_rms:.3f} deg, speed error rms {speed_rms:.3f} rad/s "
          f"(theory {ENCODER_NOISE * math.sqrt(2) * RATE:.3f})")

    fig, ax = fig_ax(16, 4.9)
    ax.set_position([0, 0, 1, 1])
    fig.set_size_inches(12.6, 12.6 * 4.9 / 16)             # same pixel width as the other figures after cropping
    left = fig.add_axes([0.065, 0.32, 0.355, 0.50])
    right = fig.add_axes([0.60, 0.32, 0.355, 0.50])
    left.plot(t, np.degrees(true), color=SIM, lw=2.0, label="참 각도")
    left.plot(t, np.degrees(read), ls="none", marker="o", ms=3.2, color=REAL, label="엔코더가 읽은 각도")
    left.set_ylabel("진자 각도 (°)", fontsize=10.5)
    left.set_ylim(-11.5, 14.5)
    right.plot(t, true_speed, color=SIM, lw=2.0, label="참 속도", zorder=3)
    right.plot(t[1:], speed, color=REAL, lw=1.1, marker="o", ms=2.6, label="각도 차이로 구한 속도", zorder=2)
    right.set_ylabel("진자 속도 (rad/s)", fontsize=10.5)
    right.set_ylim(-1.9, 2.4)
    for a in (left, right):
        a.set_xlabel("시간 (s)", fontsize=10.5)
        a.set_xlim(0, 3)
        a.tick_params(labelsize=9.5, colors=INK)
        a.grid(color="#e3e3e3", lw=0.7)
        a.legend(loc="upper right", fontsize=9.5, ncol=2, frameon=False, columnspacing=1.2, handlelength=1.6)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    text(ax, 16 * 0.2425, 4.45, "각도: 눈금 0.088° + 잡음 0.004 rad", fs=12, bold=True)
    text(ax, 16 * 0.7775, 4.45, "속도: 각도 차이 ÷ 시간", fs=12, bold=True)
    arrow(ax, (7.0, 2.8), (8.55, 2.8), lw=1.8)
    text(ax, 7.77, 3.2, "직전 각도와의 차이", fs=10)
    text(ax, 7.77, 2.4, "÷ (1/58.33 s)", fs=10.5, bold=True)
    rbox(ax, 16 * 0.2425 - 2.6, 0.12, 5.2, 0.5, f"각도 오차 {angle_rms:.1f}° 수준 · 거의 안 보임", fc=C["green"], tfs=10.5, lw=1.0)
    rbox(ax, 16 * 0.7775 - 2.6, 0.12, 5.2, 0.5, f"속도 오차 {speed_rms:.1f} rad/s 수준 · 크게 증폭", fc=C["red"], tfs=10.5, lw=1.0)
    save(fig, "l16_noise.png")


def number_line(ax, x0, x1, y, lo=20, hi=60):
    """A delay axis in ms; returns the function value -> x."""
    def to_x(v):
        return x0 + (x1 - x0) * (v - lo) / (hi - lo)
    ax.plot([x0, x1], [y, y], color=INK, lw=1.3, zorder=3)
    for v in range(lo, hi + 1, 10):
        ax.plot([to_x(v), to_x(v)], [y - 0.08, y + 0.08], color=INK, lw=1.1, zorder=3)
        text(ax, to_x(v), y - 0.3, f"{v}", fs=9.5, color="#555555")
    text(ax, x1 + 0.22, y - 0.3, "ms", fs=9.5, color="#555555", ha="left")
    return to_x


def range_():
    fig, ax = fig_ax(16, 4.9)
    rng = np.random.default_rng(1)
    true = 44
    # left: one measured value
    rbox(ax, 0.3, 0.3, 6.7, 4.3, "", fc="white")
    text(ax, 3.65, 4.25, "잰 값 한 점", fs=12, bold=True)
    to_x = number_line(ax, 0.9, 6.2, 2.2)
    ax.add_patch(Circle((to_x(40), 2.2), 0.13, fc=SIM, ec=INK, lw=0.9, zorder=6))
    ax.plot([to_x(40), to_x(40)], [2.33, 3.15], color=SIM, lw=1.0, zorder=4)
    text(ax, to_x(40), 3.38, "잰 값 40 ms", fs=10.5, color=SIM, bold=True)
    text(ax, to_x(40), 3.72, "환경 4096개가 모두 같은 값", fs=9.5, color="#444444")
    ax.plot([to_x(true)], [2.2], marker="D", ms=8, color=REAL, mec=INK, mew=0.8, zorder=6)
    ax.plot([to_x(true), to_x(true)], [1.55, 2.08], color=REAL, lw=1.0, zorder=4)
    text(ax, to_x(true) + 0.75, 1.38, "실물의 참값 (정확히는 모름)", fs=10, color=REAL)
    text(ax, 3.65, 0.68, "그 값에서만 연습 → 조금만 달라도 처음 보는 세계", fs=10.5)
    # right: a range around it
    rbox(ax, 9.0, 0.3, 6.7, 4.3, "", fc="white")
    text(ax, 12.35, 4.25, "그 둘레의 범위", fs=12, bold=True)
    to_x = number_line(ax, 9.6, 14.9, 2.2)
    ax.add_patch(Rectangle((to_x(30), 2.2), to_x(50) - to_x(30), 1.0, fc=C["blue"], ec=SIM, lw=1.2, zorder=2))
    values = rng.uniform(30, 50, 70)
    ax.plot(to_x(values), rng.uniform(2.42, 3.08, values.size), ls="none", marker="o", ms=4, color=SIM, alpha=0.75, zorder=4)
    ax.add_patch(Circle((to_x(40), 2.2), 0.13, fc=SIM, ec=INK, lw=0.9, zorder=6))
    text(ax, to_x(40), 3.45, "30 ~ 50 ms", fs=10.5, color=SIM, bold=True)
    text(ax, to_x(40), 3.79, "점 하나 = 환경 하나가 뽑은 값", fs=9.5, color="#444444")
    ax.plot([to_x(true)], [2.2], marker="D", ms=8, color=REAL, mec=INK, mew=0.8, zorder=7)
    ax.plot([to_x(true), to_x(true)], [1.55, 2.08], color=REAL, lw=1.0, zorder=4)
    text(ax, to_x(true) + 0.75, 1.38, "실물의 참값도 범위 안", fs=10, color=REAL)
    text(ax, 12.35, 0.68, "환경 4096개 · 리셋마다 저마다 하나씩 뽑음", fs=10.5)
    arrow(ax, (7.2, 2.45), (8.8, 2.45), lw=2.0)
    text(ax, 8.0, 2.95, "Domain", fs=10, bold=True)
    text(ax, 8.0, 2.68, "Randomization", fs=10, bold=True)
    save(fig, "l16_range.png")


def values():
    fig, ax = fig_ax(16, 5.5)
    rows = [("지연", "40 ms", 40, 30, 50, "30 ~ 50 ms", "--delay_ms 30 50"),
            ("가속", "×0.80", 0.8, 0.7, 0.9, "0.7 ~ 0.9", "--accel 0.7 0.9"),
            ("viscous", "×2.0", 2.0, 1.5, 2.5, "1.5 ~ 2.5", "--viscous 1.5 2.5"),
            ("Coulomb", "×2.0", 2.0, 1.5, 2.5, "1.5 ~ 2.5", "--coulomb 1.5 2.5")]
    x, w = [0.3, 2.6, 5.3, 12.2], [2.1, 2.5, 6.7, 3.5]
    for j, t in enumerate(["항목", "⑮ 잰 값 (값 하나)", "⑯ 범위 (환경마다 이 안에서 하나씩)", "train.py 옵션"]):
        rbox(ax, x[j], 4.72, w[j], 0.56, t, fc=C["grey"], tfs=11, lw=1.0)
    bx0, bx1 = x[2] + 0.35, x[2] + 4.0                     # the bar shows value / measured value from 0.6 to 1.4

    def to_x(ratio):
        return bx0 + (bx1 - bx0) * (ratio - 0.6) / 0.8
    for i, (name, one, mid, lo, hi, span, option) in enumerate(rows):
        y = 4.02 - i * 0.66
        rbox(ax, x[0], y, w[0], 0.54, name, fc=C["blue"], tfs=11, lw=1.0)
        rbox(ax, x[1], y, w[1], 0.54, one, fc="white", tfs=11, lw=1.0)
        rbox(ax, x[2], y, w[2], 0.54, "", fc="white", lw=1.0)
        rbox(ax, x[3], y, w[3], 0.54, option, fc=C["yellow"], tfs=10.5, lw=1.0)
        yc = y + 0.27
        ax.plot([bx0, bx1], [yc, yc], color=GREY, lw=1.0, zorder=3)
        ax.add_patch(Rectangle((to_x(lo / mid), yc - 0.12), to_x(hi / mid) - to_x(lo / mid), 0.24, fc=C["blue"], ec=SIM, lw=1.2, zorder=4))
        ax.add_patch(Circle((to_x(1.0), yc), 0.07, fc=SIM, ec=INK, lw=0.7, zorder=5))
        text(ax, x[2] + 5.4, yc, span, fs=11, bold=True, color=SIM)
    y = 4.02 - 4 * 0.66
    rbox(ax, x[0], y, w[0], 0.54, "센서 모델", fc=REAL_FILL, tfs=11, lw=1.0)
    rbox(ax, x[1], y, w[1], 0.54, "끔", fc="white", tfs=11, lw=1.0)
    rbox(ax, x[2], y, w[2], 0.54, "켬 · 관측을 실물의 센서가 주는 방식으로", fc="white", tfs=10.5, lw=1.0)
    rbox(ax, x[3], y, w[3], 0.54, "--sensor", fc=C["yellow"], tfs=10.5, lw=1.0)
    note(ax, bx0, 0.98, "막대 = 범위 · 점 = 잰 값 (범위의 가운데) · 막대의 길이는 잰 값에 대한 비율", fs=9.8)
    rbox(ax, 0.3, 0.15, 15.4, 0.55, "--delay_ms 30 50 --accel 0.7 0.9 --viscous 1.5 2.5 --coulomb 1.5 2.5 --sensor",
         fc=C["grey"], tfs=11, lw=1.0)
    save(fig, "l16_values.png")


def tradeoff():
    fig, ax = fig_ax(16, 5.3)
    xs, w = [0.3, 5.55, 10.8], 4.9
    cy = 2.95
    titles = ["먼저 옮김 · Real-to-Sim (⑮)", "근거만큼 넓힘 · Domain Randomization (⑯)", "근거 없이 더 넓히면"]
    gains = ["겹침: 실물이 연습한 세계의 가장자리에", "겹침: 측정 오차 · 실물의 차이까지 덮음", "겹침: 더 커지지만"]
    costs = ["대가: 측정에 드는 수고", "대가: 맡을 조건이 조금 늘어남", "대가: 긴 학습 · 조심스러운(느린) 정책"]
    edge = [SIM, SIM, RED]
    for k, x in enumerate(xs):
        rbox(ax, x, 0.3, w, 4.7, "", fc="white", ec=edge[k], lw=1.4)
        text(ax, x + w / 2, 4.68, titles[k], fs=11.5 if k != 1 else 10.8, bold=True)
        text(ax, x + w / 2, 1.0, gains[k], fs=10.2)
        text(ax, x + w / 2, 0.62, costs[k], fs=10.2, color=RED if k == 2 else "#333333", bold=k == 2)
    arrow(ax, (xs[0] + w, cy), (xs[1], cy), lw=2.0)
    arrow(ax, (xs[1] + w, cy), (xs[2], cy), lw=2.0, color=RED)

    def circle(cx, r, dashed=False, fill=True):
        ax.add_patch(Circle((cx, cy), r, fc=C["blue"] if fill else "none", ec=SIM, lw=1.2 if dashed else 2.0,
                            ls="--" if dashed else "-", alpha=1.0, zorder=3 if fill else 4))

    def real(px, py):
        ax.plot([px], [py], marker="D", ms=9, color=REAL, mec=INK, mew=0.8, zorder=6)
        text(ax, px - 0.2, py, "실물", fs=10, color=REAL, bold=True, ha="right")
    # 1) the circle moves towards the real kit
    c = xs[0] + w / 2
    circle(c - 1.05, 0.75, dashed=True, fill=False)
    circle(c + 0.55, 0.75)
    arrow(ax, (c - 1.05, cy), (c + 0.55, cy), color=SIM, lw=1.6)
    text(ax, c - 1.05, cy + 0.98, "전", fs=9.5, color=SIM)
    text(ax, c + 0.55, cy + 0.98, "내 시뮬레이션", fs=9.5, color=SIM)
    real(c + 1.1, cy - 0.5)
    # 2) a little wider: the real kit is well inside
    c = xs[1] + w / 2
    circle(c, 1.05)
    circle(c, 0.75, dashed=True, fill=False)
    real(c + 0.55, cy - 0.5)
    text(ax, c, cy + 1.25, "범위를 준 내 시뮬레이션", fs=9.5, color=SIM)
    # 3) much wider: more overlap, many more conditions to cover
    c = xs[2] + w / 2
    circle(c, 1.45)
    circle(c, 1.05, dashed=True, fill=False)
    real(c + 0.55, cy - 0.5)
    text(ax, c - 0.05, cy + 0.25, "맡을 조건 증가", fs=9.8, color=RED, bold=True)
    save(fig, "l16_tradeoff.png")


def ladder():
    fig, ax = fig_ax(16, 6.2)
    rungs = [("⑬", "아무것도 안 넣음", "(없음)", C["grey"]),
             ("⑭", "지연 40 ms", "기록 겹쳐 보기", C["yellow"]),
             ("⑮", "측정한 값", "자유진동 · step response", C["teal"]),
             ("⑯", "센서 + 범위", "센서 사양 · 측정 오차", C["green"])]
    subs = ["", "", "지연 · 가속 · 마찰", ""]
    w, base = 3.6, 1.0
    for i, ((page, title, evidence, fc), result) in enumerate(zip(rungs, LADDER)):
        x, h = 0.3 + i * 3.93, 2.2 + 0.5 * i
        top = base + h
        rbox(ax, x, base, w, h, "", fc=fc)
        text(ax, x + w / 2, top - 0.32, page, fs=11, color="#666666")
        text(ax, x + w / 2, top - 0.72, title, fs=12.5, bold=True)
        if subs[i]:
            text(ax, x + w / 2, top - 1.1, subs[i], fs=10, color="#333333")
        text(ax, x + w / 2, base + 0.62, "근거", fs=9.2, color="#666666")
        text(ax, x + w / 2, base + 0.3, evidence, fs=10.2, color="#333333")
        ax.plot([x + 0.3, x + w - 0.3], [base + 0.85, base + 0.85], color="#999999", lw=0.8, ls=":", zorder=3)
        stood = result.split("/")[0].strip()
        color = GREEN if stood == "20" else ("#777777" if stood == "0" else INK)
        text(ax, x + w / 2, top + 0.55, result, fs=27, bold=True, color=color)
    note(ax, 0.3, 0.6, "큰 숫자 = 실물에서 선 횟수 (20번 가운데)", fs=10.5, bold=True, color=INK)
    note(ax, 0.3, 0.22, "같은 실물 · 같은 PPO · 같은 보상 · 바뀐 것은 연습한 세계뿐", fs=10.5)
    save(fig, "l16_ladder.png")


def onnx():
    fig, ax = fig_ax(16, 4.9)
    yc = 3.0
    rbox(ax, 0.3, yc - 1.2, 3.1, 2.4, "model_1999.pt", ["학습이 저장한 정책", "Isaac Lab + RSL-RL 필요"], fc=C["blue"], ec=SIM,
         tfs=12, fs=10, dy=0.45)
    rbox(ax, 3.9, yc - 0.45, 2.3, 0.9, "export_onnx.py", fc=C["grey"], tfs=11)
    rbox(ax, 6.7, yc - 1.2, 5.6, 2.4, "", fc="white")
    text(ax, 9.5, yc + 0.9, "policy.onnx", fs=12, bold=True)
    parts = [(6.95, 1.55, "관측 정규화", "평균 · 표준편차", C["grey"]), (8.8, 1.9, "actor", "6 → 64 → 64 → 1", C["purple"]),
             (11.0, 1.05, "clip", "-1 ~ 1", C["grey"])]
    for x, w, t, s, fc in parts:
        rbox(ax, x, yc - 0.85, w, 1.3, t, [s], fc=fc, tfs=10.5, fs=9.3, lw=1.0)
    arrow(ax, (8.5, yc - 0.2), (8.8, yc - 0.2), lw=1.3)
    arrow(ax, (10.7, yc - 0.2), (11.0, yc - 0.2), lw=1.3)
    rbox(ax, 12.8, yc - 1.2, 2.9, 2.4, "실물의 제어기", ["작은 컴퓨터", "onnxruntime 만 필요"], fc=REAL_FILL, ec=REAL, tfs=12, fs=10,
         dy=0.45)
    for a, b in ((3.4, 3.9), (6.2, 6.7), (12.3, 12.8)):
        arrow(ax, (a, yc), (b, yc))
    # what goes in and what comes out
    arrow(ax, (7.725, 0.95), (7.725, yc - 0.85))
    rbox(ax, 6.7, 0.4, 2.05, 0.55, "입력 obs [n, 6]", fc=C["yellow"], tfs=10.2, lw=1.0)
    arrow(ax, (11.525, yc - 0.85), (11.525, 0.95))
    rbox(ax, 10.25, 0.4, 2.55, 0.55, "출력 action [n, 1]", fc=C["teal"], tfs=10.2, lw=1.0)
    note(ax, 0.3, 0.67, "critic 은 넣지 않음 (학습에만 쓰임)", fs=10)
    save(fig, "l16_onnx.png")


def summary():
    fig, ax = fig_ax(16, 4.7)
    items = [("관찰", ["기록 겹침", "팔이 늦게 출발"]), ("지연", ["40 ms 를 넣음", "아직 모자람"]),
             ("측정", ["자유진동 → 마찰", "step response → 지연 · 가속"]), ("센서", ["엔코더의 눈금 · 잡음", "각도 차이로 구한 속도"]),
             ("범위", ["잰 값의 둘레", "환경마다 하나씩"]), ("내보내기", ["policy.onnx", "실물의 제어기로"])]
    colors = [C["grey"], C["blue"], C["blue"], C["blue"], C["purple"], REAL_FILL]
    spans = chain(ax, items, 2.15, 1.55, gap=0.3, tfs=12, fs=8.8, colors=colors)
    for (x0, x1), page in zip(spans, ["⑭", "⑭", "⑮", "⑯", "⑯", "⑯"]):
        text(ax, (x0 + x1) / 2, 3.98, page, fs=12, color="#555555")

    def bracket(a, b, s, color):
        ax.plot([a, a, b, b], [1.98, 1.8, 1.8, 1.98], color=color, lw=1.6, zorder=4)
        text(ax, (a + b) / 2, 1.45, s, fs=11, color=color, bold=True)
    bracket(spans[0][0], spans[0][1], "근거를 찾음", "#666666")
    bracket(spans[1][0], spans[3][1], "Real-to-Sim = 옮김 (내 시뮬레이션을 실물 쪽으로)", SIM)
    bracket(spans[4][0], spans[4][1], "", "#6A3FB5")
    text(ax, (spans[4][0] + spans[4][1]) / 2, 1.45, "Domain Randomization", fs=10.2, color="#6A3FB5", bold=True)
    text(ax, (spans[4][0] + spans[4][1]) / 2, 1.13, "= 넓힘", fs=10.2, color="#6A3FB5", bold=True)
    bracket(spans[5][0], spans[5][1], "실물로", REAL)
    note(ax, 0.3, 0.45, "하나를 더할 때마다 학습 → 실물에 올려 확인 · 재서 옮기고 · 근거만큼 넓힘", fs=10.5)
    save(fig, "l16_summary.png")


def tips():
    fig, ax = fig_ax(16, 2.9)
    items = [("시스템을 잘 앎", ["모터 방식 · 센서 사양 · 제어 주기", "이번: 스텝모터 · 엔코더 · 58 Hz", "→ 모델을 여기에 먼저 맞춤"], C["blue"]),
             ("가정하지 않음", ['"아마 지연일 것" 에서 멈추지 않음', "기록과 측정으로 확인", "→ 값마다 근거"], C["yellow"]),
             ("바닥부터 쌓음", ["한 번에 하나씩 넣음", "넣을 때마다 실물에서 확인", "→ 무엇이 효과였는지 남음"], C["teal"]),
             ("첫 배치는 조심", ["속도 · 범위 제한 같은 안전장치", "이 키트: 팔 ±125° 브레이크", "→ 실패해도 실물이 안전"], REAL_FILL)]
    w = (16 - 0.6 - 0.9) / 4
    for k, (title, lines, fc) in enumerate(items):
        x = 0.3 + k * (w + 0.3)
        rbox(ax, x, 0.3, w, 2.3, title, lines, fc=fc, tfs=12.5, fs=10.5, align="left", dy=0.47)
        text(ax, x + 0.38, 2.6 - 0.37, "①②③④"[k], fs=13, color="#555555")
    save(fig, "l16_tips.png")


if __name__ == "__main__":
    for f in (sensor, noise, range_, values, tradeoff, ladder, onnx, summary, tips):
        f()
