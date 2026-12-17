"""Terminal captures for the lecture pages. Outputs copied from the real runs on the course PC (long lines cut).

  python3 docs/lecture/render_terminals.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_terminal import render  # noqa: E402

V = "(.venv) pw@laptop:~/rl_shortcut$ "
LAB = "(.venv) pw@laptop:~/rl_shortcut/IsaacLab$ "


def setup():
    render([("prompt", "sudo apt update && sudo apt install -y git"),
            ("out", "  ..."),
            ("prompt", "git clone https://github.com/PinkWink/rl_shortcut.git"),
            ("out", "Cloning into 'rl_shortcut'..."),
            ("prompt", "cd rl_shortcut"),
            ("prompt", "ls", "pw@laptop:~/rl_shortcut$ "),
            ("out", "assets  checkpoints  constraints.txt  docs  motions  pyproject.toml  README.md  rl_shortcut  scripts  tools")],
           "l02_t_clone.png", prompt="pw@laptop:~$ ", title="pw@laptop: ~ — bash", highlight=("checkpoints",))
    render([("prompt", "./scripts/install.sh"),
            ("out", ""),
            ("out", "== 시스템 확인"),
            ("out", "  GPU: NVIDIA GeForce RTX 5060 Ti, 580.196.07"),
            ("out", ""),
            ("out", "== apt 패키지 (Python 3.11)"),
            ("out", "  설치합니다: python3.11 python3.11-venv python3.11-dev cmake build-essential  (sudo 비밀번호를 물을 수 있습니다)"),
            ("out", "  ... (가상환경 · PyTorch · Isaac Sim · Isaac Lab · 이 과정의 패키지) ..."),
            ("out", ""),
            ("out", "== 버전 확인"),
            ("out", "  torch        2.7.0"),
            ("out", "  numpy        1.26.0"),
            ("out", "  tensordict   0.14.3"),
            ("out", "  rsl-rl-lib   3.1.2"),
            ("out", "  isaacsim     5.1.0.0"),
            ("out", "  ultralytics  8.4.218"),
            ("out", ""),
            ("out", "설치 완료. 이어서 확인합니다:"),
            ("out", "  cd /home/pw/rl_shortcut"),
            ("out", "  source scripts/env.sh"),
            ("out", "  python scripts/check_install.py --headless      # course code ... import OK 가 나오면 준비 끝")],
           "l02_t_install.png", prompt="pw@laptop:~/rl_shortcut$ ", title="pw@laptop: ~/rl_shortcut — bash",
           highlight=("== ", "설치 완료"))
    render([("prompt", "cd ~/rl_shortcut"),
            ("prompt", "source scripts/env.sh", "pw@laptop:~/rl_shortcut$ "),
            ("out", "rl_shortcut 환경: Python 3.11.18 · torch 2.7.0+cu128"),
            ("out", "GPU: NVIDIA GeForce RTX 5060 Ti, 580.196.07"),
            ("out", "작업 폴더: /home/pw/rl_shortcut  (명령은 모두 이 폴더에서 실행합니다)"),
            ("prompt", "python scripts/check_install.py --headless", V)],
           "l02_t_env.png", prompt="pw@laptop:~$ ", title="pw@laptop: ~ — bash", highlight=("rl_shortcut 환경", "GPU:", "작업 폴더"))
    render([("prompt", "python scripts/check_install.py --headless"),
            ("out", "Do you accept the EULA? (Yes/No): Yes"),
            ("out", "  ... (Isaac Sim 시작 로그) ..."),
            ("out", "isaacsim     5.1.0.0"),
            ("out", "isaaclab     0.54.2"),
            ("out", "rsl-rl-lib   3.1.2"),
            ("out", "tensordict   0.14.3"),
            ("out", "torch        2.7.0+cu128"),
            ("out", "ultralytics  8.4.218"),
            ("out", "GPU          NVIDIA GeForce RTX 5060 Ti, cuda True"),
            ("out", "course code  pendulum, pinky, go2, g1: import OK"),
            ("out", "physics: 100 steps of 0.01 s on cuda:0")],
           "l02_t_check.png", prompt=V, highlight=("Do you accept", "cuda True", "import OK", "physics:"))


def physics():
    render([("prompt", "python scripts/physics_drop.py"),
            ("out", "dt = 0.005 s, drop height 1.0 m, theory: fall 0.452 s"),
            ("out", "restitution 0.0: fall 0.440 s, bounce 0.000 m (theory 0.000 m)"),
            ("out", "restitution 0.5: fall 0.440 s, bounce 0.252 m (theory 0.250 m)"),
            ("out", "restitution 0.9: fall 0.440 s, bounce 0.811 m (theory 0.810 m)")],
           "l03_t_drop.png", prompt=V, highlight=("bounce",))
    render([("prompt", "python scripts/physics_drop.py --headless --dt 0.02"),
            ("out", "dt = 0.02 s, drop height 1.0 m, theory: fall 0.452 s"),
            ("out", "restitution 0.0: fall 0.420 s, bounce 0.000 m (theory 0.000 m)"),
            ("out", "restitution 0.5: fall 0.420 s, bounce 0.241 m (theory 0.250 m)"),
            ("out", "restitution 0.9: fall 0.420 s, bounce 0.807 m (theory 0.810 m)")],
           "l03_t_drop_dt.png", prompt=V, highlight=("fall 0.420", "0.241"))


def pendulum_check():
    render([("prompt", "python scripts/pendulum_check.py --headless"),
            ("out", "joints: ['base_to_arm', 'arm_to_pendulum']"),
            ("out", "links: base 500.0 g, arm 36.0 g, pendulum 16.0 g"),
            ("out", "joint limits (rad): [(-2.36, 2.36), (-3.4028234663852886e+38, 3.4028234663852886e+38)]"),
            ("out", "arm held, swing from 30 deg: period 0.607 s (theory with the arm held 0.597 s), arm moved up to 0.0 deg"),
            ("prompt", "python scripts/pendulum_check.py --headless --free_arm"),
            ("out", "arm free, swing from 30 deg: period 0.491 s (theory with the arm held 0.597 s), arm moved up to 24.7 deg")],
           "l04_t_check.png", prompt=V, highlight=("period 0.607", "period 0.491"))


def pendulum():
    render([("out", "                      Learning iteration 149/150"),
            ("out", "                       Computation: 665389 steps/s (collection: 0.066s, learning 0.032s)"),
            ("out", "             Mean action noise std: 0.00"),
            ("out", "                       Mean reward: 4.98"),
            ("out", "               Mean episode length: 500.00"),
            ("out", "              Episode_Reward/alive: 1.0000"),
            ("out", "       Episode_Reward/pole_upright: -0.0008"),
            ("out", "         Episode_Reward/arm_center: -0.0012"),
            ("out", "      Episode_Termination/time_out: 1.0000"),
            ("out", "     Episode_Termination/pole_fell: 0.0000"),
            ("out", "                    Iteration time: 0.10s"),
            ("out", "                      Time elapsed: 00:00:15"),
            ("out", "[train] done in 0.3 min -> /home/pw/rl_shortcut/logs/pendulum/2026-10-15_19-44-27")],
           "l05_t_train.png", prompt=V, highlight=("Mean episode length", "time_out", "[train] done"))
    render([("prompt", "python scripts/play.py --task pendulum --headless --seconds 5"),
            ("out", "[play] /home/pw/rl_shortcut/logs/pendulum/2026-10-15_19-44-27/model_149.pt"),
            ("out", "[play] t=  1 s  fails=  0  pendulum angle from upright 0.027 rad"),
            ("out", "[play] t=  2 s  fails=  0  pendulum angle from upright 0.003 rad"),
            ("out", "[play] t=  3 s  fails=  0  pendulum angle from upright 0.000 rad"),
            ("out", "[play] t=  4 s  fails=  0  pendulum angle from upright 0.000 rad"),
            ("out", "[play] t=  5 s  fails=  0  pendulum angle from upright 0.001 rad"),
            ("out", "[play] 5 s x 16 envs: fails=0, pendulum angle from upright 0.006 rad")],
           "l05_t_play.png", prompt=V, highlight=("5 s x 16 envs",))


def pinky():
    render([("prompt", "python scripts/pinky_dataset.py --headless --enable_cameras"),
            ("out", "  ... (Isaac Sim 시작 로그) ..."),
            ("out", "[dataset] 400 images -> /home/pw/rl_shortcut/datasets/pinky_road"),
            ("out", "[dataset] 16 / 400"),
            ("out", "  ..."),
            ("out", "[dataset] 400 / 400"),
            ("out", "[dataset] pixels: background 41.6 %, road 43.0 %, sidewalk 15.4 %"),
            ("out", "[dataset] road view from the map vs from the camera labels: mean difference 0.010 (0 = same)")],
           "l11_t_dataset.png", prompt=V, highlight=("400 / 400", "mean difference"))
    render([("prompt", "python scripts/pinky_yolo.py"),
            ("out", "  ..."),
            ("out", "      Epoch    GPU_mem   box_loss   seg_loss   cls_loss   dfl_loss  Instances       Size"),
            ("out", "      40/40      3.22G     0.3961      0.475     0.3136     0.8695         17        640: 100% 23/23 16.9it/s 1.4s"),
            ("out", "40 epochs completed in 0.019 hours."),
            ("out", "YOLO11n-seg summary (fused): 114 layers, 2,849,710 parameters, 0 gradients, 9.7 GFLOPs"),
            ("out", "                   all         40        128      0.938      0.924      0.977      0.879       0.95      0.925       0.98      0.835"),
            ("out", "Results saved to /home/pw/rl_shortcut/logs/pinky_yolo/2026-11-24_12-13-15"),
            ("out", "[yolo] mask mAP50 0.977, mAP50-95 0.835"),
            ("out", "[yolo] weights: /home/pw/rl_shortcut/logs/pinky_yolo/2026-11-24_12-13-15/weights/best.pt")],
           "l11_t_yolo.png", prompt=V, highlight=("40 epochs completed", "[yolo] mask"))
    render([("prompt", "python scripts/pinky_yolo.py --check"),
            ("out", "[yolo] /home/pw/rl_shortcut/logs/pinky_yolo/2026-11-24_12-13-15/weights/best.pt"),
            ("out", "[yolo] road IoU on 6 validation images: 0.980"),
            ("out", "[yolo] saved /home/pw/rl_shortcut/outputs/pinky_yolo_check.jpg  (camera | road mask | road view 8 x 16)")],
           "l11_t_check.png", prompt=V, highlight=("road IoU",))
    render([("out", "[train] pinky: 1024 envs, observation 130, action 2"),
            ("out", "  ..."),
            ("out", "                      Learning iteration 299/300"),
            ("out", "                       Computation: 55804 steps/s (collection: 0.552s, learning 0.035s)"),
            ("out", "             Mean action noise std: 0.30"),
            ("out", "                       Mean reward: 82.93"),
            ("out", "               Mean episode length: 600.00"),
            ("out", "           Episode_Reward/progress: 1.9164"),
            ("out", "            Episode_Reward/in_lane: 0.8752"),
            ("out", "        Episode_Reward/action_rate: -0.0271"),
            ("out", "        Episode_Reward/terminating: 0.0000"),
            ("out", "      Episode_Termination/time_out: 0.9973"),
            ("out", "      Episode_Termination/off_road: 0.0027"),
            ("out", "                    Iteration time: 0.59s"),
            ("out", "                      Time elapsed: 00:02:55"),
            ("out", "[train] done in 2.9 min -> /home/pw/rl_shortcut/logs/pinky/2026-11-24_12-21-44")],
           "l12_t_train.png", prompt=V, highlight=("Mean episode length", "progress", "[train] done"))
    render([("prompt", "python scripts/play.py --task pinky --headless --seconds 30"),
            ("out", "[play] /home/pw/rl_shortcut/logs/pinky/2026-11-24_12-21-44/model_299.pt"),
            ("out", "[play] t=  1 s  fails=  0  speed 0.201 m/s  lane error 1.5 cm"),
            ("out", "[play] t=  2 s  fails=  0  speed 0.238 m/s  lane error 1.3 cm"),
            ("out", "[play] t=  3 s  fails=  0  speed 0.246 m/s  lane error 2.3 cm"),
            ("out", "  ..."),
            ("out", "[play] t= 30 s  fails=  0  speed 0.234 m/s  lane error 2.9 cm"),
            ("out", "[play] 30 s x 16 envs: fails=0, speed 0.240 m/s  lane error 2.4 cm")],
           "l12_t_play.png", prompt=V, highlight=("30 s x 16 envs",))
    render([("prompt", "python scripts/play.py --task pinky --perception yolo --enable_cameras --headless --seconds 30"),
            ("out", "[yolo] /home/pw/rl_shortcut/logs/pinky_yolo/2026-11-24_12-13-15/weights/best.pt"),
            ("out", "[play] /home/pw/rl_shortcut/logs/pinky/2026-11-24_12-21-44/model_299.pt"),
            ("out", "[play] t=  1 s  fails=  0  speed 0.165 m/s  lane error 1.4 cm"),
            ("out", "[play] t=  2 s  fails=  0  speed 0.233 m/s  lane error 1.1 cm"),
            ("out", "[play] t=  3 s  fails=  0  speed 0.241 m/s  lane error 2.0 cm"),
            ("out", "  ..."),
            ("out", "[play] t= 30 s  fails=  0  speed 0.230 m/s  lane error 2.5 cm"),
            ("out", "[play] 30 s x 16 envs: fails=0, speed 0.238 m/s  lane error 2.6 cm")],
           "l12_t_play_yolo.png", prompt=V, highlight=("[yolo]", "30 s x 16 envs"))


def go2():
    render([("prompt", "python scripts/go2_inspect.py --headless"),
            ("out", "USD: https://omniverse-content-production.s3-us-west-2.amazonaws.com/.../IsaacLab/Robots/Unitree/Go2/go2.usd"),
            ("out", ""),
            ("out", "19 links, total 15.02 kg"),
            ("out", "  base              6.921 kg"),
            ("out", "  FL_hip            0.678 kg"),
            ("out", "  FL_thigh          1.152 kg"),
            ("out", "  FL_calf           0.154 kg"),
            ("out", "  FL_foot           0.040 kg"),
            ("out", "  FR_hip            0.678 kg"),
            ("out", "  ...  (FR · RL · RR 다리도 같음)"),
            ("out", "  Head_upper        0.001 kg"),
            ("out", "  Head_lower        0.001 kg")],
           "l06_t_links.png", prompt=V, highlight=("19 links", "base "))
    render([("out", "12 revolute joints (limits in degrees, from the USD)"),
            ("out", "  FL_hip_joint       -60.0 ..   60.0"),
            ("out", "  FR_hip_joint       -60.0 ..   60.0"),
            ("out", "  RL_hip_joint       -60.0 ..   60.0"),
            ("out", "  RR_hip_joint       -60.0 ..   60.0"),
            ("out", "  FL_thigh_joint     -90.0 ..  200.0"),
            ("out", "  FL_calf_joint     -156.0 ..  -48.0"),
            ("out", "  FR_thigh_joint     -90.0 ..  200.0"),
            ("out", "  FR_calf_joint     -156.0 ..  -48.0"),
            ("out", "  RL_thigh_joint     -30.0 ..  260.0"),
            ("out", "  RL_calf_joint     -156.0 ..  -48.0"),
            ("out", "  RR_thigh_joint     -30.0 ..  260.0"),
            ("out", "  RR_calf_joint     -156.0 ..  -48.0")],
           "l06_t_joints.png", prompt=V, highlight=("thigh_joint",))
    order = [("FL_hip_joint", "+0.10"), ("FR_hip_joint", "-0.10"), ("RL_hip_joint", "+0.10"), ("RR_hip_joint", "-0.10"),
             ("FL_thigh_joint", "+0.80"), ("FR_thigh_joint", "+0.80"), ("RL_thigh_joint", "+1.00"),
             ("RR_thigh_joint", "+1.00"), ("FL_calf_joint", "-1.50"), ("FR_calf_joint", "-1.50"),
             ("RL_calf_joint", "-1.50"), ("RR_calf_joint", "-1.50")]
    render([("out", "Isaac Lab joint order (actions and observations use this order) and the standing pose:")]
           + [("out", f"  {i:2d} {n:16s} {q} rad") for i, (n, q) in enumerate(order)],
           "l06_t_order.png", prompt=V, highlight=("Isaac Lab joint order",))
    render([("prompt", "python scripts/go2_stand.py"),
            ("out", "kp 25.0, kd 0.5"),
            ("out", "t=0.5 s  body height 0.246 m  max joint error 0.613 rad  max torque  14.0 Nm"),
            ("out", "t=1.0 s  body height 0.273 m  max joint error 0.338 rad  max torque   8.4 Nm"),
            ("out", "t=1.5 s  body height 0.284 m  max joint error 0.226 rad  max torque   5.6 Nm"),
            ("out", "t=2.0 s  body height 0.283 m  max joint error 0.239 rad  max torque   6.1 Nm"),
            ("out", "t=2.5 s  body height 0.276 m  max joint error 0.303 rad  max torque   7.5 Nm"),
            ("out", "t=3.0 s  body height 0.283 m  max joint error 0.236 rad  max torque   6.0 Nm")],
           "l06_t_stand.png", prompt=V, highlight=("t=3.0",))
    render([("out", "                      Learning iteration 499/500"),
            ("out", "                       Computation: 188421 steps/s (collection: 0.442s, learning 0.080s)"),
            ("out", "                       Mean reward: 34.57"),
            ("out", "               Mean episode length: 995.57"),
            ("out", "   Episode_Reward/track_lin_vel_xy: 1.4421"),
            ("out", "    Episode_Reward/track_ang_vel_z: 0.6688"),
            ("out", "      Episode_Reward/feet_air_time: -0.0287"),
            ("out", "      Episode_Reward/joint_torques: -0.0749"),
            ("out", "Metrics/base_velocity/error_vel_xy: 0.1615"),
            ("out", "      Episode_Termination/time_out: 0.9859"),
            ("out", "  Episode_Termination/base_contact: 0.0141"),
            ("out", "                    Iteration time: 0.52s"),
            ("out", "                      Time elapsed: 00:04:26")],
           "l08_t_train.png", prompt=V, highlight=("track_lin_vel_xy", "error_vel_xy", "base_contact"))


def g1_motion():
    render([("prompt", "python scripts/g1_motion.py --motion walk"),
            ("out", "walk: 113 frames @ 30 fps = 3.77 s, pelvis height 0.75..0.84 m, travel 3.98 m"),
            ("prompt", "python scripts/g1_motion.py --motion bruce_lee"),
            ("out", "bruce_lee: 330 frames @ 30 fps = 11.00 s, pelvis height 0.31..0.93 m, travel 0.13 m")],
           "l09_t_motion.png", prompt=V, highlight=("walk:", "bruce_lee:"))


def g1_walk():
    render([("out", "                     Learning iteration 1999/2000"),
            ("out", "                       Mean reward: 140.27"),
            ("out", "               Mean episode length: 600.00"),
            ("out", "             Episode_Reward/joints: 4.3967"),
            ("out", "               Episode_Reward/arms: 1.9727"),
            ("out", "           Episode_Reward/velocity: 1.9203"),
            ("out", "                Episode_Reward/yaw: 1.9827"),
            ("out", "             Episode_Reward/height: 1.3371"),
            ("out", "       Episode_Reward/joint_limits: -0.5911"),
            ("out", "      Episode_Termination/time_out: 1.0000"),
            ("out", "                    Iteration time: 0.78s"),
            ("out", "[train] done in 28.9 min -> /home/pw/rl_shortcut/logs/g1_walk/2026-10-15_16-15-17")],
           "l09_t_train.png", prompt=V, highlight=("joints", "time_out", "[train] done"))
    render([("prompt", "python scripts/play.py --task g1 --motion walk --headless --seconds 12 --num_envs 64"),
            ("out", "[play] /home/pw/rl_shortcut/logs/g1_walk/2026-10-15_16-15-17/model_1999.pt"),
            ("out", "[play] t=  1 s  fails=  0  joint error 0.078 rad"),
            ("out", "[play] t=  2 s  fails=  0  joint error 0.074 rad"),
            ("out", "  ..."),
            ("out", "[play] t= 12 s  fails=  0  joint error 0.073 rad"),
            ("out", "[play] 12 s x 64 envs: fails=0, joint error 0.074 rad")],
           "l09_t_play.png", prompt=V, highlight=("12 s x 64 envs",))
    render([("prompt", "python scripts/play.py --task g1 --motion bruce_lee --checkpoint g1_walk --headless --seconds 12 --num_envs 64"),
            ("out", "[play] /home/pw/rl_shortcut/logs/g1_walk/2026-10-15_16-15-17/model_1999.pt"),
            ("out", "[play] t=  1 s  fails= 62  joint error 0.437 rad"),
            ("out", "[play] t=  2 s  fails=137  joint error 0.449 rad"),
            ("out", "[play] t=  3 s  fails=216  joint error 0.450 rad"),
            ("out", "  ..."),
            ("out", "[play] t= 12 s  fails=930  joint error 0.436 rad"),
            ("out", "[play] 12 s x 64 envs: fails=930, joint error 0.441 rad")],
           "l10_t_walk_on_bruce.png", prompt=V, highlight=("12 s x 64 envs",))


def g1_bruce():
    render([("out", "                     Learning iteration 2999/3000"),
            ("out", "                       Mean reward: 106.88"),
            ("out", "               Mean episode length: 597.63"),
            ("out", "             Episode_Reward/joints: 3.1277"),
            ("out", "               Episode_Reward/arms: 1.0370"),
            ("out", "           Episode_Reward/velocity: 1.8272"),
            ("out", "                Episode_Reward/yaw: 1.9582"),
            ("out", "             Episode_Reward/height: 1.2019"),
            ("out", "      Episode_Termination/time_out: 0.9898"),
            ("out", "        Episode_Termination/tilted: 0.0078"),
            ("out", "                    Iteration time: 0.79s"),
            ("out", "[train] done in 43.6 min -> /home/pw/rl_shortcut/logs/g1_bruce_lee/2026-10-15_16-44-17")],
           "l10_t_train.png", prompt=V, highlight=("joints", "time_out", "[train] done"))
    render([("prompt", "python scripts/play.py --task g1 --motion bruce_lee --headless --seconds 12 --num_envs 64"),
            ("out", "[play] /home/pw/rl_shortcut/logs/g1_bruce_lee/2026-10-15_16-44-17/model_2999.pt"),
            ("out", "[play] t=  1 s  fails=  0  joint error 0.191 rad"),
            ("out", "[play] t=  2 s  fails=  0  joint error 0.175 rad"),
            ("out", "[play] t=  3 s  fails=  0  joint error 0.182 rad"),
            ("out", "  ..."),
            ("out", "[play] 12 s x 64 envs: fails=0, joint error 0.198 rad"),
            ("prompt", "python scripts/play.py --task g1 --motion walk --checkpoint g1_bruce_lee --headless --seconds 12 --num_envs 64"),
            ("out", "  ..."),
            ("out", "[play] 12 s x 64 envs: fails=967, joint error 0.259 rad")],
           "l10_t_play_bruce.png", prompt=V, highlight=("12 s x 64 envs",))


def models():
    """scripts/get_model.sh: a model received from the instructor, then play.py / pinky_yolo.py with it."""
    def got(name, size):
        return [("prompt", f"./scripts/get_model.sh {name}"),
                ("out", f"가져왔습니다: /home/pw/Downloads/{name}"),
                ("out", f"        →  /home/pw/rl_shortcut/models/{name}  ({size})"),
                ("out", "  ...")]
    pages = [("l05_t_model.png", got("pendulum.pt", "48K"),
              "python scripts/play.py --task pendulum --checkpoint models/pendulum.pt", "[play] models/pendulum.pt"),
             ("l11_t_model.png", got("pinky_road_seg.pt", "5.8M"),
              "python scripts/pinky_yolo.py --check --weights models/pinky_road_seg.pt", "[yolo] models/pinky_road_seg.pt"),
             ("l12_t_model.png", got("pinky.pt", "612K"),
              "python scripts/play.py --task pinky --checkpoint models/pinky.pt", "[play] models/pinky.pt"),
             ("l08_t_model.png", got("go2.pt", "968K"),
              "python scripts/play.py --task go2 --checkpoint models/go2.pt", "[play] models/go2.pt"),
             ("l09_t_model.png", got("g1_walk.pt", "1.7M"),
              "python scripts/play.py --task g1 --motion walk --checkpoint models/g1_walk.pt", "[play] models/g1_walk.pt"),
             ("l10_t_model.png", got("g1_walk.pt", "1.7M") + got("g1_bruce_lee.pt", "1.7M"),
              "python scripts/play.py --task g1 --motion bruce_lee --checkpoint models/g1_bruce_lee.pt",
              "[play] models/g1_bruce_lee.pt")]
    for name, lines, command, first in pages:
        render(lines + [("prompt", command), ("out", "  ... (Isaac Sim 시작 로그) ..." if "play.py" in command else "  ..."),
                        ("out", first)],
               name, prompt=V, highlight=("가져왔습니다", "→", "[play]", "[yolo]"))


def sim2real():
    """Pages 13-16 (sim-to-real): outputs of the runs of 2026-12-17."""
    render([        ("prompt", 'python scripts/train.py --task swingup --headless', V),
        ("out", '[train] swingup: 4096 envs, observation 6, action 1'),
        ("out", '[train] gap: delay 0 ms, accel x1, viscous x1, coulomb x1, sensor perfect'),
        ("out", '  ...'),
        ("out", '                       Learning iteration 599/600                       '),
        ("out", '             Mean action noise std: 0.11'),
        ("out", '                       Mean reward: 431.72'),
        ("out", '               Mean episode length: 466.00'),
        ("out", '              Mean episode upright: 0.9386'),
        ("out", '         Mean episode energy_error: 0.0328'),
        ("out", '[train] done in 9.5 min -> /home/pw/rl_shortcut/logs/swingup/2026-12-17_14-32-05'),
    ], "l13_t_train.png", highlight=('gap:', 'upright', 'done in'))
    render([        ("prompt", 'python scripts/swingup_play.py --headless --num_envs 256 --seconds 8', V),
        ("out", '[play] /home/pw/rl_shortcut/logs/swingup/2026-12-17_14-32-05/model_599.pt'),
        ("out", '[play] on: my simulation (delay 0 ms, accel x1, viscous x1, coulomb x1, sensor perfect)'),
        ("out", '[play] my simulation: 256 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 256 of 256 (100 %)'),
        ("out", '[play]   time to stand: mean 1.39 s, slowest 1.47 s'),
        ("out", '[play]   upright at the end: 256'),
        ("out", '[play]   arm went as far as: mean 67 deg, max 71 deg'),
    ], "l13_t_play.png", highlight=('stood', 'on:'))
    render([        ("prompt", 'python scripts/swingup_play.py --real --headless --num_envs 20 --seconds 8', V),
        ("out", '[play] /home/pw/rl_shortcut/logs/swingup/2026-12-17_14-32-05/model_599.pt'),
        ("out", '[play] on: real kit'),
        ("out", '[play] real kit: 20 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 0 of 20 (0 %)'),
        ("out", '[play]   upright at the end: 0'),
        ("out", '[play]   arm went as far as: mean 79 deg, max 80 deg'),
    ], "l13_t_real.png", highlight=('stood', 'on:'))
    render([        ("prompt", 'python scripts/swingup_play.py --headless --num_envs 256 --seconds 8', V),
        ("prompt", '--trace outputs/sim2real/sim.csv', "        "),
        ("out", '  ...'),
        ("out", '[play] trace: outputs/sim2real/sim.csv'),
        ("out", '[play] my simulation: 256 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 256 of 256 (100 %)'),
        ("prompt", 'python scripts/swingup_play.py --real --headless --num_envs 20 --seconds 8', V),
        ("prompt", '--trace outputs/sim2real/real.csv', "        "),
        ("out", '  ...'),
        ("out", '[play] trace: outputs/sim2real/real.csv'),
        ("out", '[play] real kit: 20 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 0 of 20 (0 %)'),
    ], "l14_t_trace.png", highlight=('trace:', 'stood'))
    render([        ("prompt", 'python scripts/train.py --task swingup --headless --name delay --delay_ms 40 --max_iterations 1000', V),
        ("out", '[train] swingup_delay: 4096 envs, observation 6, action 1'),
        ("out", '[train] gap: delay 40 ms, accel x1, viscous x1, coulomb x1, sensor perfect'),
        ("out", '  ...'),
        ("out", '                      Learning iteration 999/1000                       '),
        ("out", '             Mean action noise std: 0.00'),
        ("out", '                       Mean reward: 322.16'),
        ("out", '               Mean episode length: 466.00'),
        ("out", '              Mean episode upright: 0.7404'),
        ("out", '         Mean episode energy_error: 0.0757'),
    ], "l14_t_train.png", highlight=('gap:', 'upright'))
    render([        ("prompt", 'python scripts/swingup_play.py --checkpoint swingup_delay --delay_ms 40 --headless --num_envs 256', V),
        ("prompt", '--seconds 8', "        "),
        ("out", '[play] /home/pw/rl_shortcut/logs/swingup_delay/2026-12-17_14-32-51/model_999.pt'),
        ("out", '[play] on: my simulation (delay 40 ms, accel x1, viscous x1, coulomb x1, sensor perfect)'),
        ("out", '[play] my simulation: 256 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 0 of 256 (0 %)'),
        ("out", '[play]   upright at the end: 53'),
        ("out", '[play]   arm went as far as: mean 85 deg, max 95 deg'),
    ], "l14_t_play.png", highlight=('stood', 'on:'))
    render([        ("prompt", 'python scripts/swingup_play.py --checkpoint swingup_delay --real --headless --num_envs 20', V),
        ("prompt", '--seconds 8', "        "),
        ("out", '[play] logs/swingup_delay/2026-12-17_14-32-51/model_999.pt'),
        ("out", '[play] on: real kit'),
        ("out", '[play] real kit: 20 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 0 of 20 (0 %)'),
        ("out", '[play]   upright at the end: 0'),
        ("out", '[play]   arm went as far as: mean 76 deg, max 77 deg'),
    ], "l14_t_real.png", highlight=('stood', 'on:'))
    render([        ("prompt", 'python scripts/real_measure.py --test swing --headless', V),
        ("out", '[measure] real kit: pendulum lifted to 120 deg, released, recorded for 12 s'),
        ("out", '[measure] swings: 2, mean period 0.614 s'),
        ("out", '[measure] within 1 deg of hanging from 4.2 s on (stopped)'),
        ("out", '[measure] record: /home/pw/rl_shortcut/outputs/sim2real/swing_real.csv  (8400 rows)'),
    ], "l15_t_swing.png", highlight=('period', 'stopped'))
    render([        ("prompt", 'python scripts/swingup_fit.py --test swing --headless', V),
        ("out", '[fit] record: /home/pw/rl_shortcut/outputs/sim2real/swing_real.csv  (8400 rows)'),
        ("out", '[fit] candidates: 225 (viscous 15 x coulomb 15, scale 0.5 ~ 4), released at 119 deg'),
        ("out", '[fit] my simulation now (viscous x1.00, coulomb x1.00): off by 11.9 deg'),
        ("out", '[fit] best: viscous x2.00, coulomb x2.00  (off by 0.4 deg)'),
        ("out", '[fit] best five: (2.00, 2.00) 0.4  (1.75, 2.25) 0.6  (2.00, 1.75) 0.7  (1.75, 2.50) 0.7  (2.25, 1.50) 0.7'),
        ("out", '[fit] figure: /home/pw/rl_shortcut/outputs/sim2real/fit_swing.png'),
    ], "l15_t_fit_swing.png", highlight=('best:', 'now'))
    render([        ("prompt", 'python scripts/real_measure.py --test step --headless', V),
        ("out", '[measure] real kit: action +1 from 0.100 s for 0.15 s, then -1 for 0.15 s'),
        ("out", '[measure] arm past 0.5 deg at 0.151 s'),
        ("out", '[measure] arm went as far as 56.4 deg'),
        ("out", '[measure] record: /home/pw/rl_shortcut/outputs/sim2real/step_real.csv  (489 rows)'),
    ], "l15_t_step.png", highlight=('past 0.5',))
    render([        ("prompt", 'python scripts/swingup_fit.py --test step --headless', V),
        ("out", '[fit] record: /home/pw/rl_shortcut/outputs/sim2real/step_real.csv  (489 rows)'),
        ("out", '[fit] candidates: 325 (delay 25 x acceleration gain 13)'),
        ("out", '[fit] my simulation now (delay 0 ms, accel x1.00): off by 12.13 deg'),
        ("out", '[fit] best: delay 40 ms, accel x0.80  (off by 0.05 deg)'),
        ("out", '[fit] best five: (40 ms, 0.80) 0.05  (43 ms, 0.85) 0.27  (37 ms, 0.75) 0.32  (46 ms, 0.90) 0.50  (34 ms, 0.75) 0.63'),
        ("out", '[fit] figure: /home/pw/rl_shortcut/outputs/sim2real/fit_step.png'),
    ], "l15_t_fit_step.png", highlight=('best:', 'now'))
    render([        ("prompt", 'python scripts/train.py --task swingup --headless --name measured --delay_ms 40 --accel 0.8', V),
        ("prompt", '--viscous 2 --coulomb 2 --max_iterations 1000', "        "),
        ("out", '[train] swingup_measured: 4096 envs, observation 6, action 1'),
        ("out", '[train] gap: delay 40 ms, accel x0.8, viscous x2, coulomb x2, sensor perfect'),
        ("out", '  ...'),
        ("out", '                      Learning iteration 999/1000                       '),
        ("out", '             Mean action noise std: 0.10'),
        ("out", '                       Mean reward: 419.89'),
        ("out", '               Mean episode length: 466.00'),
        ("out", '              Mean episode upright: 0.9213'),
        ("out", '         Mean episode energy_error: 0.0432'),
    ], "l15_t_train.png", highlight=('gap:', 'upright'))
    render([        ("prompt", 'python scripts/swingup_play.py --checkpoint swingup_measured --real --headless --num_envs 20', V),
        ("prompt", '--seconds 8 --trace outputs/sim2real/real_measured.csv', "        "),
        ("out", '[play] /home/pw/rl_shortcut/logs/swingup_measured/2026-12-17_14-56-29/model_999.pt'),
        ("out", '[play] on: real kit'),
        ("out", '[play] trace: outputs/sim2real/real_measured.csv'),
        ("out", '[play] real kit: 20 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 15 of 20 (75 %)'),
        ("out", '[play]   time to stand: mean 3.24 s, slowest 6.11 s'),
        ("out", '[play]   upright at the end: 18'),
        ("out", '[play]   arm went as far as: mean 115 deg, max 129 deg'),
    ], "l15_t_real.png", highlight=('stood', 'on:'))
    render([        ("prompt", 'python scripts/train.py --task swingup --headless --name final --delay_ms 30 50 --accel 0.7 0.9', V),
        ("prompt", '--viscous 1.5 2.5 --coulomb 1.5 2.5 --sensor --max_iterations 2000', "        "),
        ("out", '[train] swingup_final: 4096 envs, observation 6, action 1'),
        ("out", '[train] gap: delay 30~50 ms, accel x0.7~0.9, viscous x1.5~2.5, coulomb x1.5~2.5, sensor real-like'),
        ("out", '  ...'),
        ("out", '                      Learning iteration 1999/2000                      '),
        ("out", '             Mean action noise std: 0.11'),
        ("out", '                       Mean reward: 405.37'),
        ("out", '               Mean episode length: 466.00'),
        ("out", '              Mean episode upright: 0.9061'),
        ("out", '         Mean episode energy_error: 0.0447'),
    ], "l16_t_train.png", highlight=('gap:', 'upright'))
    render([        ("prompt", 'python scripts/swingup_play.py --checkpoint swingup_final --real --headless --num_envs 20', V),
        ("prompt", '--seconds 8', "        "),
        ("out", '[play] /home/pw/rl_shortcut/logs/swingup_final/2026-12-17_14-57-20/model_1999.pt'),
        ("out", '[play] on: real kit'),
        ("out", '[play] real kit: 20 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 20 of 20 (100 %)'),
        ("out", '[play]   time to stand: mean 2.06 s, slowest 2.15 s'),
        ("out", '[play]   upright at the end: 20'),
        ("out", '[play]   arm went as far as: mean 66 deg, max 74 deg'),
    ], "l16_t_real.png", highlight=('stood', 'on:'))
    render([        ("prompt", 'python scripts/export_onnx.py --checkpoint swingup_final', V),
        ("out", '[export] /home/pw/rl_shortcut/logs/swingup_final/2026-12-17_14-57-20/model_1999.pt'),
        ("out", '[export] observation mean: [0.057, 0.001, 0.646, 0.001, -0.494, 0.02]'),
        ("out", '[export] observation std:  [0.725, 0.446, 0.62, 2.935, 8.052, 0.544]'),
        ("out", "[export] action for 'hanging and still': -0.366"),
        ("out", '[export] saved /home/pw/rl_shortcut/logs/swingup_final/2026-12-17_14-57-20/policy.onnx  (19 KB)'),
    ], "l16_t_export.png", highlight=('mean', 'std', 'saved'))
    render([        ("prompt", 'python scripts/swingup_play.py --real --onnx logs/swingup_final/2026-12-17_14-57-20/policy.onnx', V),
        ("prompt", '--headless --num_envs 20 --seconds 8', "        "),
        ("out", '[play] logs/swingup_final/2026-12-17_14-57-20/policy.onnx'),
        ("out", '[play] on: real kit'),
        ("out", '[play] real kit: 20 pendulums x 8 s, from hanging'),
        ("out", '[play]   stood: 20 of 20 (100 %)'),
        ("out", '[play]   time to stand: mean 2.05 s, slowest 2.12 s'),
        ("out", '[play]   upright at the end: 20'),
        ("out", '[play]   arm went as far as: mean 64 deg, max 72 deg'),
    ], "l16_t_onnx.png", highlight=('stood', 'policy.onnx'))


if __name__ == "__main__":
    for f in (setup, physics, pendulum_check, pendulum, pinky, go2, g1_motion, g1_walk, g1_bruce, models, sim2real):
        f()
