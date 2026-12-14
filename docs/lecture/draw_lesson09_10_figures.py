"""Concept figures for pages ⑪ ⑫ (G1 motion imitation). Output: docs/lecture/l09_*.png, l10_*.png

  python3 docs/lecture/draw_lesson09_10_figures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figstyle import (BLUE, INK, OUT, RED, C, arrow, chain, fig_ax, note, policy_figure, policy_notes,  # noqa: E402
                      rbox, save)


def why_mimic():
    fig, ax = fig_ax(16, 4.4)
    rows = [("", "Go2 (4족)", "G1 (휴머노이드)"),
            ("정책이 움직이는 관절", "12", "23"),
            ("땅에 닿는 곳", "발 4개 (넓은 지지면)", "발바닥 2개 (좁다, 늘 균형을 잡아야)"),
            ("무게 중심", "낮다 (약 0.3 m)", "높다 (pelvis 약 0.8 m)"),
            ("보상만으로 학습하면", "자연스러운 걸음이 잘 나온다", "걷기는 하지만 사람답지 않은 동작이 나오기 쉽다")]
    x, w = [0.3, 4.6, 8.7], [4.1, 3.9, 7.0]
    for i, r in enumerate(rows):
        y = 3.6 - i * 0.72
        for j, t in enumerate(r):
            if i == 0 and j == 0:
                continue
            fc = [C["grey"], C["teal"], C["red"]][j] if i == 0 or j == 0 else "white"
            rbox(ax, x[j], y, w[j], 0.6, t, fc=fc, tfs=10.5, lw=1.0)
    save(fig, "l09_why_mimic.png")


def mimic():
    fig, ax = fig_ax(16, 3.6)
    chain(ax, [("사람 모션 캡처", ["관절 위치 (SMPL)", "ACCAD · LAFAN1 · 쿵푸"]),
               ("retargeting", ["G1 관절 23개 각도로", "(데이터셋에서 이미 됨)"]),
               ("reference", ["프레임마다 목표 자세", "· 높이 · 방향 · 속도"]),
               ("강화학습", ["reference 에 가까울수록 보상", "모터 명령은 정책이 찾는다"]),
               ("정책", ["관측 107 → 행동 23", "넘어지지 않고 따라 하기"])],
          1.0, 2.1, colors=[C["grey"], C["grey"], C["yellow"], C["purple"], C["green"]], tfs=11.5, fs=9.5)
    note(ax, 0.3, 0.45, "reference 에는 자세만 있고 모터 명령(행동)은 없음 → 모방학습(ACT)처럼 지도 학습 불가 · 강화학습 필요", fs=10.5)
    save(fig, "l09_mimic.png")


def motions():
    fig, ax = fig_ax(16, 3.6)
    rbox(ax, 0.3, 0.6, 7.5, 2.7, "motions/walk.npz", ["원본: ACCAD B3 walk1 (사람 걷기)", "프레임 42~155 만 사용: 113 프레임 = 3.77초",
                                                     "시작과 끝이 이어져 무한 반복 가능", "3.77초에 3.98 m 앞으로 (약 1.06 m/s)"],
         fc=C["teal"], align="left", dy=0.48)
    rbox(ax, 8.2, 0.6, 7.5, 2.7, "motions/bruce_lee.npz", ["원본: kungfu Bruce_Lee_pose (무술 동작)", "330 프레임 = 11초 전체",
                                                          "자세를 낮췄다 일어서기 (pelvis 0.31 ~ 0.93 m)", "제자리에서 몸통 회전 · 발차기 (이동 0.13 m)"],
         fc=C["red"], align="left", dy=0.48)
    save(fig, "l09_motions.png")


def obs():
    fig, ax = fig_ax(16, 3.0)
    parts = [("선속도", 3, C["blue"]), ("각속도", 3, C["blue"]), ("중력", 3, C["blue"]), ("관절 각", 23, C["teal"]),
             ("관절 속도", 23, C["teal"]), ("직전 행동", 23, C["purple"]), ("목표 자세", 23, C["red"]),
             ("위상", 2, C["red"]), ("방향 오차", 2, C["red"]), ("목표 속도", 2, C["red"])]
    x, scale = 0.3, 15.4 / 107
    for name, n, fc in parts:
        rbox(ax, x, 1.0, n * scale - 0.03, 1.1, f"{n}", fc=fc, tfs=11 if n > 2 else 9, lw=1.0)
        if n > 2:
            ax.text(x + n * scale / 2, 0.8, name, ha="center", va="top", fontsize=10 if n > 3 else 9, color=INK,
                    rotation=0 if n > 3 else 35)
        x += n * scale
    ax.text(15.7, 0.8, "위상 · 방향 오차 · 목표 속도 (각 2)", ha="right", va="top", fontsize=10, color=INK)
    note(ax, 0.3, 2.55, "관측 107 = 내 몸 상태 77  +  reference 가 지금 원하는 것 30 (빨강)", bold=True, color=INK, fs=11)
    save(fig, "l09_obs.png")


def rewards():
    fig, ax = fig_ax(16, 5.6)
    rows = [("joints", "+5.0", "전신 23관절이 목표 자세에 가까울수록 exp(-오차²)", C["green"]),
            ("arms", "+2.0", "팔 10관절을 한 번 더 (더 엄격하게, 오차 × 3)", C["green"]),
            ("velocity", "+2.0", "pelvis 이동 속도(벡터)가 목표에 가까울수록", C["green"]),
            ("yaw", "+2.0", "pelvis 방향이 reference 방향에 가까울수록", C["green"]),
            ("height", "+2.0", "pelvis 높이가 reference 높이에 가까울수록", C["green"]),
            ("alive", "+1.0", "넘어지지 않은 매 스텝", C["green"]),
            ("penalty 5가지", "-", "기울기 0.2 · 발 미끄러짐 0.1 · 관절 속도 0.005 · 행동 변화 0.05 · 관절 한계 1.0", C["red"])]
    for i, (k, wgt, m, fc) in enumerate(rows):
        y = 4.75 - i * 0.66
        rbox(ax, 0.3, y, 2.8, 0.54, k, fc="white", tfs=10.5, lw=1.0)
        rbox(ax, 3.3, y, 1.6, 0.54, wgt, fc=fc, tfs=10.5, lw=1.0)
        rbox(ax, 5.1, y, 10.6, 0.54, m, fc="white", tfs=10.5, lw=1.0)
    save(fig, "l09_rewards.png")


def rsi():
    fig, ax = fig_ax(16, 3.8)
    ax.plot([0.8, 15.2], [2.6, 2.6], color=INK, lw=2)
    for k in range(8):
        x = 0.8 + k * (14.4 / 7)
        ax.plot([x, x], [2.45, 2.75], color=INK, lw=1.4)
    note(ax, 0.8, 3.15, "reference 클립 (끝 → 처음으로 이어짐)", bold=True, color=INK, fs=11)
    starts = [1.6, 5.2, 8.9, 12.6]
    for k, sx in enumerate(starts):
        arrow(ax, (sx, 1.3), (sx, 2.4), color=RED)
        rbox(ax, sx - 1.2, 0.5, 2.4, 0.75, f"env {k}: 여기서 시작", fc=C["red"], tfs=10, lw=1.0)
    note(ax, 0.8, 0.15, "리셋마다 무작위 프레임 f 를 골라 그 순간의 관절 각 · 관절 속도 · pelvis 높이 · 방향 · 이동 속도로 로봇을 놓음", fs=10.5)
    save(fig, "l09_rsi.png")


def flow10():
    fig, ax = fig_ax(16, 3.4)
    chain(ax, [("① 걷기 정책 (⑪)", ["g1_walk.pt", "걷기 reference 로 학습"]),
               ("② 걷기 정책 + 쿵푸 reference", ["학습 없이 바로 실행", "어떻게 될까?"]),
               ("③ 쿵푸 학습", ["코드 그대로, --motion 만", "bruce_lee, 3000 it"]),
               ("④ 쿵푸 정책 + 쿵푸 reference", ["g1_bruce_lee.pt", "추론 · 비교"])],
          0.9, 2.1, colors=[C["teal"], C["yellow"], C["purple"], C["red"]], tfs=11.5, fs=10)
    note(ax, 0.3, 0.4, "네 단계 모두 같은 환경 코드(rl_shortcut/g1_env.py), 같은 관측 107 · 행동 23 · 바뀌는 것은 reference 와 정책뿐", fs=10.5)
    save(fig, "l10_flow.png")


# play.py --task g1 --motion walk --seconds 12 --num_envs 64 --checkpoint model_<it>.pt (falls were 0 for all)
WALK_PROGRESS = [(100, 0.275), (200, 0.110), (300, 0.096), (500, 0.085), (1000, 0.080), (1999, 0.074)]


def walk_progress():
    import numpy as np
    fig, ax = fig_ax(16, 4.2)
    ax2 = fig.add_axes([0.07, 0.2, 0.55, 0.7])
    its, err = zip(*WALK_PROGRESS)
    ax2.plot(its, err, "o-", color="#1565C0", lw=2)
    for a, b in WALK_PROGRESS:
        ax2.annotate(f"{b:.3f}", (a, b), xytext=(6, 6), textcoords="offset points", fontsize=10)
    ax2.set_xlabel("iteration (체크포인트)"); ax2.set_ylabel("관절 오차 RMS (rad)")
    ax2.set_ylim(0, 0.32); ax2.grid(alpha=0.3); ax2.spines[["top", "right"]].set_visible(False)
    rbox(ax, 10.6, 0.9, 5.1, 2.6, "같은 reference, 다른 체크포인트", ["64대 · 12초, 모두 넘어짐 0",
                                                                f"300 it (약 4분): {np.rad2deg(0.096):.1f}°",
                                                                f"1999 it (29분): {np.rad2deg(0.074):.1f}°"],
         fc=C["blue"], align="left", dy=0.5)
    save(fig, "l09_progress.png")


# play.py --seconds 12 --num_envs 64: (policy, clip) -> (falls, joint error rad)
COMPARE = {("walk", "walk"): (0, 0.074), ("walk", "bruce_lee"): (930, 0.441),
           ("bruce_lee", "bruce_lee"): (0, 0.198), ("bruce_lee", "walk"): (967, 0.259)}
BRUCE_PROGRESS = [(300, 21, 0.427), (500, 2, 0.393), (1000, 3, 0.307), (2000, 0, 0.250), (2999, 0, 0.198)]


def compare():
    fig, ax = fig_ax(16, 4.4)
    rbox(ax, 0.3, 3.0, 4.2, 0.7, "정책 ↓   reference →", fc=C["grey"], tfs=11)
    rbox(ax, 4.7, 3.0, 5.3, 0.7, "걷기 (walk)", fc=C["teal"], tfs=11.5)
    rbox(ax, 10.2, 3.0, 5.5, 0.7, "쿵푸 (bruce_lee)", fc=C["red"], tfs=11.5)
    for i, pol in enumerate(["walk", "bruce_lee"]):
        y = 1.95 - i * 1.0
        rbox(ax, 0.3, y, 4.2, 0.85, {"walk": "걷기 정책 (⑪)", "bruce_lee": "쿵푸 정책 (⑫)"}[pol], fc=C["grey"], tfs=11)
        for j, clip in enumerate(["walk", "bruce_lee"]):
            falls, err = COMPARE[(pol, clip)]
            ok = falls == 0
            rbox(ax, [4.7, 10.2][j], y, [5.3, 5.5][j], 0.85,
                 f"넘어짐 {falls}회  ·  관절 오차 {err:.3f} rad ({err * 57.3:.0f}°)",
                 fc=C["green"] if ok else C["red"], tfs=10.5, lw=1.0)
    note(ax, 0.3, 0.45, "play.py: 64 대 × 12초, 매 에피소드는 reference 의 무작위 순간에서 시작 (RSI).", fs=10.5)
    save(fig, "l10_compare.png")


def bruce_progress():
    fig, ax = fig_ax(16, 4.2)
    ax2 = fig.add_axes([0.07, 0.2, 0.55, 0.7])
    its = [a for a, _, _ in BRUCE_PROGRESS]
    ax2.plot(its, [c for _, _, c in BRUCE_PROGRESS], "o-", color="#C62828", lw=2)
    for a, f, e in BRUCE_PROGRESS:
        ax2.annotate(f"{e:.3f}  (넘어짐 {f})", (a, e), xytext=(6, 6), textcoords="offset points", fontsize=9.5)
    ax2.set_xlabel("iteration (체크포인트)"); ax2.set_ylabel("관절 오차 RMS (rad)")
    ax2.set_ylim(0, 0.5); ax2.grid(alpha=0.3); ax2.spines[["top", "right"]].set_visible(False)
    rbox(ax, 10.6, 0.9, 5.1, 2.6, "쿵푸: 체크포인트별", ["64대 · 12초", "500 it 부터 거의 넘어지지 않음",
                                                      "자세는 3000 it 까지 계속 좋아짐"], fc=C["red"], align="left", dy=0.5)
    save(fig, "l10_progress.png")


def policy():
    """g1_env.py: ObservationsCfg 107 (77 + 30), ActionsCfg 23 (scale 0.25), make_runner_cfg hidden=(256, 128, 64), noise 0.5."""
    policy_figure("l09_policy.png", 107, ["내 몸 상태  77", "(속도 · 중력 · 관절 · 직전 행동)", "reference 가 지금 원하는 것  30"],
                  (256, 128, 64), 23, ["관절 23개의 목표 각", "= 기본 자세 + 0.25 × 행동"],
                  policy_notes((256, 128, 64), std="0.5"))


def policy10():
    """Page 12: the same network; only the 30 reference numbers of the input come from another clip."""
    def obs_box(ax, x0, x1, yc):
        w = x1 - x0
        rbox(ax, x0, yc + 0.55, w, 0.9, "내 몸 상태 77", fc=C["blue"], tfs=11)
        rbox(ax, x0, yc - 1.45, w, 1.8, "reference 30", [""], fc="white", tfs=11)
        rbox(ax, x0 + 0.15, yc - 1.3, 1.5, 0.95, "걷기", ["walk.npz"], fc=C["grey"], ec="#9E9E9E", tfs=10, fs=8.8, lw=1.0)
        rbox(ax, x0 + w - 1.65, yc - 1.3, 1.5, 0.95, "쿵푸", ["bruce_lee.npz"], fc=C["red"], ec=RED, tfs=10, fs=8.8, lw=1.6)
        arrow(ax, (x0 + 1.65, yc - 0.82), (x0 + w - 1.65, yc - 0.82), color=RED, lw=1.4)

    policy_figure("l10_policy.png", 107, (), (256, 128, 64), 23, ["관절 23개의 목표 각", "= 기본 자세 + 0.25 × 행동"],
                  ["신경망의 모양은 걷기 때와 같음 · --motion bruce_lee 가 바꾸는 것은 입력의 reference 30개뿐",
                   "걷기 정책(g1_walk)은 걷기 reference 만 받아 봄 → 쿵푸 reference 는 처음 보는 입력"], obs_box=obs_box)


def refs():
    """motions/walk.npz vs motions/bruce_lee.npz: pelvis height, path seen from above, joint range."""
    import numpy as np
    clips = {n: np.load(OUT.parents[1] / "motions" / f"{n}.npz") for n in ("walk", "bruce_lee")}
    color, name = {"walk": BLUE, "bruce_lee": RED}, {"walk": "walk (걷기)", "bruce_lee": "bruce_lee (쿵푸)"}
    fig, ax = fig_ax(16, 4.6)
    a1 = fig.add_axes([0.05, 0.17, 0.43, 0.68])
    a2 = fig.add_axes([0.55, 0.17, 0.24, 0.68])
    a3 = fig.add_axes([0.85, 0.17, 0.13, 0.68])
    end = clips["bruce_lee"]["dof"].shape[0] / float(clips["bruce_lee"]["fps"])
    for n, d in clips.items():
        z, fps = d["root_pos"][:, 2], float(d["fps"])
        t = np.arange(len(z)) / fps
        a1.plot(t, z, color=color[n], lw=2.2)
        if n == "walk":                                   # the walk loops: show the repeats faintly
            k = 1
            while k * len(z) / fps < end:
                tt = t + k * len(z) / fps
                a1.plot(tt[tt <= end], z[tt <= end], color=color[n], lw=1.2, alpha=0.35)
                k += 1
            a1.text(0.1, z.max() + 0.07, f"{name[n]} {len(z) / fps:.2f}초 · 반복  {z.min():.2f} ~ {z.max():.2f} m",
                    color=color[n], fontsize=10, va="bottom")
        else:
            a1.annotate(f"{name[n]} {len(z) / fps:.0f}초 · 가장 낮을 때 {z.min():.2f} m", (t[z.argmin()], z.min()),
                        xytext=(5.6, 0.28), color=color[n], fontsize=10, va="center",
                        arrowprops=dict(arrowstyle="-", color=color[n], lw=1.0))
        xy = d["root_pos"][:, :2] - d["root_pos"][0, :2]
        a2.plot(xy[:, 0], xy[:, 1], color=color[n], lw=2.2)
        a2.plot(xy[0, 0], xy[0, 1], "o", color=color[n], ms=5)
    a1.set_xlim(0, end); a1.set_ylim(0.2, 1.02)
    a1.set_xlabel("시간 (초)"); a1.set_title("pelvis 높이 (m)", fontsize=11, color=INK)
    walk_xy = clips["walk"]["root_pos"][:, :2] - clips["walk"]["root_pos"][0, :2]
    far = np.linalg.norm(walk_xy[-1])
    a2.set_xlim(-3.9, 1.25); a2.set_ylim(-3.0, 1.2); a2.set_aspect("equal")
    a2.set_xlabel("x (m)"); a2.set_ylabel("y (m)")
    a2.set_title("위에서 본 pelvis 의 길 (● = 처음)", fontsize=11, color=INK)
    a2.text(-3.75, -0.6, f"걷기: 처음 → 끝 {far:.2f} m", color=BLUE, fontsize=10)
    bruce = clips["bruce_lee"]["root_pos"]
    a2.text(-1.45, -2.4, f"쿵푸: 처음 → 끝 {np.linalg.norm(bruce[-1, :2] - bruce[0, :2]):.2f} m", color=RED, fontsize=10)
    width = [float((d["dof"].max(0) - d["dof"].min(0)).mean()) for d in clips.values()]
    bars = a3.bar(["걷기", "쿵푸"], width, color=[BLUE, RED], width=0.6)
    for b, v in zip(bars, width):
        a3.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10)
    a3.set_ylim(0, max(width) * 1.18); a3.set_title("관절이 움직인 폭\n(23개 평균, rad)", fontsize=11, color=INK)
    for a in (a1, a2, a3):
        a.grid(alpha=0.3); a.spines[["top", "right"]].set_visible(False)
    save(fig, "l10_refs.png")


def track():
    """RewardsCfg of g1_env.py: five terms compare the robot now with the clip's current frame; alive does not."""
    fig, ax = fig_ax(16, 6.0)
    rbox(ax, 0.3, 1.55, 3.6, 3.75, "reference 의 지금 프레임", ["", "", "", "bruce_lee.npz · 30 fps", "시간이 가면 f 도 앞으로",
                                                              "끝에 닿으면 처음으로"], fc=C["yellow"], fs=9.6, dy=0.42)
    ax.plot([0.7, 3.5], [4.15, 4.15], color=INK, lw=1.6, zorder=3)
    for k in range(8):
        ax.plot([0.7 + k * 0.4] * 2, [4.07, 4.23], color=INK, lw=1.0, zorder=3)
    ax.plot([2.5], [4.15], "o", color=RED, ms=9, zorder=4)
    ax.text(2.5, 3.78, "프레임 f", ha="center", va="center", fontsize=9.6, color=RED, zorder=4)
    rbox(ax, 12.1, 1.55, 3.6, 3.75, "로봇의 지금", ["", "시뮬레이션 속 G1", "매 step 잰 값"], fc=C["blue"], fs=9.6, dy=0.42)
    rows = [("joints", "× 5", "관절 23개의 각도"), ("arms", "× 2", "팔 관절 10개만 한 번 더 (3배 엄격)"),
            ("velocity", "× 2", "pelvis 의 수평 속도"), ("yaw", "× 2", "몸이 향한 방향"), ("height", "× 2", "pelvis 의 높이")]
    for i, (k, wgt, what) in enumerate(rows):
        y = 4.74 - i * 0.76
        rbox(ax, 4.5, y, 1.7, 0.56, k, fc="white", tfs=10.5, lw=1.0)
        rbox(ax, 6.3, y, 0.9, 0.56, wgt, fc=C["green"], tfs=10.5, lw=1.0)
        rbox(ax, 7.3, y, 4.2, 0.56, what, fc="white", tfs=10.5, lw=1.0)
        arrow(ax, (3.9, y + 0.28), (4.5, y + 0.28), lw=1.2)
        arrow(ax, (12.1, y + 0.28), (11.5, y + 0.28), lw=1.2)
    note(ax, 8.0, 5.65, "두 값을 견줌: 같으면 1 · 벗어날수록 0  →  가중치를 곱해 더함", ha="center", bold=True, color=INK, fs=11)
    rbox(ax, 4.5, 0.82, 1.7, 0.56, "alive", fc="white", tfs=10.5, lw=1.0)
    rbox(ax, 6.3, 0.82, 0.9, 0.56, "× 1", fc=C["green"], tfs=10.5, lw=1.0)
    rbox(ax, 7.3, 0.82, 4.2, 0.56, "넘어지지 않은 매 step (견주지 않음)", fc=C["grey"], tfs=10.5, lw=1.0)
    note(ax, 0.3, 0.3, "한 step 의 만점 = 5 + 2 + 2 + 2 + 2 + 1 = 14 · 식에 \"쿵푸\"는 없음 → reference 파일을 바꾸면 그 동작의 보상", fs=10.5)
    save(fig, "l10_track.png")


# last log of train.py (render_terminals.py: l09_t_train, l10_t_train): Episode_Reward/<term>, and the term's weight
TERM_MAX = {"joints": 5, "arms": 2, "velocity": 2, "yaw": 2, "height": 2}
WALK_LOG = {"joints": 4.3967, "arms": 1.9727, "velocity": 1.9203, "yaw": 1.9827, "height": 1.3371}      # iteration 1999
BRUCE_LOG = {"joints": 3.1277, "arms": 1.0370, "velocity": 1.8272, "yaw": 1.9582, "height": 1.2019}     # iteration 2999


def scores():
    import numpy as np
    fig, ax = fig_ax(16, 4.8)
    ax2 = fig.add_axes([0.11, 0.15, 0.5, 0.74])
    terms = list(TERM_MAX)
    y = np.arange(len(terms))[::-1]
    for log, off, color, who in ((WALK_LOG, 0.2, BLUE, "걷기 2000 it"), (BRUCE_LOG, -0.2, RED, "쿵푸 3000 it")):
        share = [100 * log[t] / TERM_MAX[t] for t in terms]
        ax2.barh(y + off, [100] * len(terms), height=0.34, color="#F1F2F4")
        ax2.barh(y + off, share, height=0.34, color=color, label=who)
        for yy, t, s in zip(y + off, terms, share):
            ax2.text(102, yy, f"{log[t]:.2f} / {TERM_MAX[t]}  ({s:.0f} %)", va="center", fontsize=9.5, color=color)
    ax2.set_yticks(y); ax2.set_yticklabels([f"{t}  (만점 {TERM_MAX[t]})" for t in terms], fontsize=10.5)
    ax2.set_xlim(0, 100); ax2.set_xticks([0, 25, 50, 75, 100]); ax2.set_xlabel("만점(가중치)에 대한 비율 (%)")
    ax2.spines[["top", "right"]].set_visible(False); ax2.grid(axis="x", alpha=0.3)
    ax2.legend(fontsize=10, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False)
    rbox(ax, 11.9, 1.1, 3.8, 2.6, "읽는 법", ["막대 = 로그 값 ÷ 가중치", "쿵푸: joints 63 % · arms 52 %",
                                             "velocity · yaw: 둘 다 90 % 넘음"], fc=C["yellow"], align="left", dy=0.5)
    save(fig, "l10_scores.png")


if __name__ == "__main__":
    for f in (why_mimic, mimic, motions, obs, rewards, rsi, flow10, walk_progress, compare, bruce_progress,
              policy, policy10, refs, track, scores):
        f()
