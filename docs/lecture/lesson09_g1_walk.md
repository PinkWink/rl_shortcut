## 1. 휴머노이드는 무엇이 어려운가

### Unitree G1

![Unitree G1 과 이 과정에서 쓰는 관절 23개](l09_g1.png){width=1000}

- 키 약 1.3 m 의 휴머노이드
- 정책이 움직이는 관절: 다리 12 · 허리 1 · 팔 10 = **23개** (손가락 14개는 기본 자세로 고정)
- Isaac Lab 의 `G1_MINIMAL_CFG` (충돌 모양을 줄인 `g1_minimal.usd` + 모터 설정)를 그대로 사용

### Go2 처럼 하면 안 되나

![4족과 휴머노이드의 차이](l09_why_mimic.png){width=1000}

- 두 발 로봇: 발바닥 두 개로 균형 · 관절이 많아(23개) 가능한 움직임이 훨씬 많음
- Go2 처럼 "속도만 맞추면 점수"로 학습 → 걷기는 하지만 사람답지 않은 걸음이 나오기 쉬움
- 원하는 동작을 보상만으로 적어 내기 어려움

### 모션 모방 (Motion Imitation)

![사람 동작 → G1 관절 → tracking 보상](l09_mimic.png){width=1000}

- **reference** = 사람의 모션 캡처를 G1 의 관절 각도로 바꾼(retargeting) 동작
- 보상: 매 순간 reference 와 같은 자세 · 같은 속도 · 같은 방향이면 높음 → gait 를 식으로 적는 대신 reference 를 보여 줌
- 모방학습(앞 과정)과의 차이: reference 에는 **행동(모터 명령)이 없고 자세만** 있음 → 넘어지지 않으면서 그 자세를 만드는 모터 명령은 강화학습으로 찾음

## 2. reference 동작 보기

### 모션 파일

![motions/ 의 두 동작](l09_motions.png){width=1000}

- 출처: `openhe/g1-retargeted-motions` (Hugging Face, MIT 라이선스)의 동작 두 개
- `tools/convert_motion.py` 로 작은 `.npz` 로 바꿔 저장소에 포함
- `walk.npz` = 사람 걷기 클립에서 시작과 끝이 자연스럽게 이어지는 구간(3.77초, 세 걸음) → 끝없이 반복 가능

### 터미널: reference 재생

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/g1_motion.py --motion walk
```

- 물리 없이 reference 의 자세를 매 프레임 그대로 G1 에 적용
- 정책이 따라 해야 할 "reference 동작"

### 실행 결과: 화면

![reference: 걷기](l09_ref_walk.png){width=1000}

### 실행 결과: 터미널

![g1_motion.py 출력](l09_t_motion.png){width=1000}

- 걷기: 3.77초에 3.98 m · 평균 약 1.06 m/s 로 전진
- pelvis 높이는 0.75 ~ 0.84 m 사이에서 오르내림

## 3. 코드: rl_shortcut/g1_env.py

### 관측: 107개 - g1_env.py 발췌

```python
# rl_shortcut/g1_env.py  (발췌)
base_lin_vel = ObsTerm(func=mdp.base_lin_vel)                            # 3
base_ang_vel = ObsTerm(func=mdp.base_ang_vel)                            # 3
projected_gravity = ObsTerm(func=mdp.projected_gravity)                  # 3
joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": BODY})  # 23
joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": BODY})  # 23
actions = ObsTerm(func=mdp.last_action)                                  # 23
ref_joint_pos = ObsTerm(func=ref_joint_pos)                              # 23
ref_phase = ObsTerm(func=ref_phase)                                      # 2
yaw_error = ObsTerm(func=yaw_error)                                      # 2
ref_velocity = ObsTerm(func=ref_velocity)                                # 2
```

### 관측: 몸 상태 77 + reference 30

![관측 107개의 구성](l09_obs.png){width=1000}

- 앞의 6개(77개) = Go2 와 같은 "내 몸 상태"
- 뒤의 4개(30개) = **reference 가 지금 원하는 것**: 목표 자세 23 · 동작의 어디쯤인지 2 · 방향 오차 2 · 목표 이동 속도 2
- 정책은 이 30개를 보고 다음 자세를 결정 → reference 를 바꾸면 같은 정책에도 다른 목표가 들어감 (⑫ 페이지에서 이용)

### reference tracking 보상 - track_joints 함수

```python
# rl_shortcut/g1_env.py  (발췌)
def track_joints(env, scale=1.0, arms_only=False):
    r = ref(env)
    target = r.motion.dof[r.frame(env)]
    q = env.scene["robot"].data.joint_pos[:, r.ids]
    if arms_only:
        target, q = target[:, ARM_SLICE], q[:, ARM_SLICE]
    return torch.exp(-scale * torch.sum(torch.square(q - target), dim=1))
```

- `r.frame(env)` = 환경마다 지금 따라가야 할 reference 프레임 번호
- 에피소드 시작 프레임 + 지난 시간 × 30 fps · 클립 끝에 닿으면 처음으로
- 23개 관절 오차 제곱합이 0 이면 1 · 커질수록 0 (⑨ 페이지의 속도 tracking 과 같은 exp 모양)

### 보상 항목 - g1_env.py 발췌

```python
# rl_shortcut/g1_env.py  (발췌)
alive = RewTerm(func=mdp.is_alive, weight=1.0)
joints = RewTerm(func=track_joints, weight=5.0)                                     # whole-body pose
arms = RewTerm(func=track_joints, weight=2.0, params={"scale": 3.0, "arms_only": True})
velocity = RewTerm(func=track_velocity, weight=2.0)
yaw = RewTerm(func=track_yaw, weight=2.0)
height = RewTerm(func=track_height, weight=2.0)
```

### 보상 항목: 가중치

![보상: 자세 · 팔 · 속도 · 방향 · 높이](l09_rewards.png){width=1000}

- 가장 큰 가중치(5) = 전신 자세
- 팔은 다리보다 균형에 덜 중요해 쉽게 무시됨 → 따로 한 번 더(2)
- 그 밖에 몸 기울기 · 발 미끄러짐 · 관절 속도 · 행동 변화 · 관절 한계에 작은 penalty (Go2 와 같은 역할)

### 시작 자세: RSI (앞부분) - g1_env.py 발췌

```python
# rl_shortcut/g1_env.py  (발췌)
def reset_to_clip(env, env_ids):
    """Reference State Initialization: start each episode at a random frame of the clip."""
    r, robot, m = ref(env), env.scene["robot"], ref(env).motion
    f = torch.randint(0, m.T, (len(env_ids),), device=env.device)
    r.start[env_ids] = f
    joint_pos = robot.data.default_joint_pos[env_ids].clone()
    joint_vel = robot.data.default_joint_vel[env_ids].clone()
    joint_pos[:, r.ids] = m.dof[f]
    joint_vel[:, r.ids] = m.dof_vel[f]
    robot.write_joint_state_to_sim(joint_pos, joint_vel, env_ids=env_ids)
```

### 시작 자세: RSI 의 효과

![RSI: 동작의 아무 순간에서나 시작](l09_rsi.png){width=1000}

- **RSI(Reference State Initialization)** = 리셋할 때 클립의 무작위 프레임을 골라 그 순간의 자세 · 관절 속도 · pelvis 높이 · 방향 · 이동 속도로 로봇을 놓음
- 항상 차렷 자세에서 시작하면: 첫 걸음에서 넘어지기만 반복 · 클립의 뒷부분은 연습할 기회 없음
- RSI → 2048 대가 클립의 모든 순간을 고르게 연습

### 종료 - TerminationsCfg 발췌

```python
# rl_shortcut/g1_env.py  (발췌)
time_out = DoneTerm(func=mdp.time_out, time_out=True)
tilted = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
height_off = DoneTerm(func=height_off, params={"limit": 0.3})
```

- 몸이 46°(0.8 rad) 넘게 기울면 종료
- pelvis 높이가 reference 와 0.3 m 넘게 다르면(넘어짐) 종료
- 에피소드는 최대 12초

## 4. 학습: 앞으로 걷기

### 학습할 정책: 관측 107 → 행동 23

![관측 107개 → 신경망 256 · 128 · 64 → 관절 목표 각 23개](l09_policy.png){width=1000}

- 관측 107개(내 몸 상태 77 + reference 30) → 은닉층 256 · 128 · 64 → 관절 23개의 목표 각
- 목표 각 = 기본 자세 + 0.25 × 행동 (Go2 와 같은 방식) · 손가락 14개는 행동에 없음
- 탐색 잡음은 0.5 에서 시작(`init_noise_std=0.5`) · 역진자 · Pinky Pro · Go2 는 1.0

### 터미널: 학습 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/train.py --task g1 --motion walk --headless
```

- 2048 대 · 2000 iteration · 이 PC 에서 **29분** (iteration 당 0.78초)
- 수업 시간이 빠듯하면 `--max_iterations 300` 으로 약 4분만 학습해도 넘어지지 않고 걸음 (아래 5절 그래프)
- 저장소의 `checkpoints/g1_walk.pt` = 2000 iteration 결과

### 실행 결과: 마지막 iteration

![train.py --task g1 --motion walk 마지막 로그](l09_t_train.png){width=1000}

### 학습 곡선

![자세 · 속도 보상과 에피소드 길이](l09_curve.png){width=1000}

- 처음 100 iteration 쯤까지: 대부분 곧 넘어짐
- 100 ~ 250 iteration: 에피소드가 12초(600 스텝)를 채움 · 자세 · 속도 점수가 함께 상승
- 500 iteration 이후: 자세 점수가 아주 천천히 오르는 다듬기 단계

## 5. 평가: 앞으로 걷기

### 터미널: 평가 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/play.py --task g1 --motion walk
```

### 실행 결과: 화면

![학습한 G1 이 reference 를 따라 걷는다](l09_play.png){width=1000}

### 실행 결과: 터미널

![play.py 출력: 넘어짐 · 관절 오차](l09_t_play.png){width=1000}

- `fails` = 넘어져서 끝난 에피소드 수 · 64 대가 12초 동안 한 번도 넘어지지 않음
- `joint error` = 23개 관절이 reference 와 평균 몇 rad 다른지(RMS) · 0.074 rad ≈ 4.2°

### 학습을 짧게 하면

![iteration 별 관절 오차](l09_progress.png){width=1000}

- 100 iteration 정책: 넘어지지는 않지만 자세가 reference 와 꽤 다름 (0.275 rad ≈ 16°)
- 300 iteration: 5.5° → 눈으로 보기에 이미 사람처럼 걸음

## 6. 학습을 못 했다면

### 강사가 배포한 모델 받기

- 학습이 중간에 끊기면 덜 학습된 모델이 `logs/` 에 남고 다음 단계가 그것을 사용 → 강사가 배포한 `g1_walk.pt` 로 진행 (이 페이지 아래 댓글의 첨부 파일)
- 브라우저로 내려받으면 다운로드 폴더에 저장됨 (`~/Downloads` · 한글 Ubuntu 는 `~/다운로드`)
- 내려받을 수 없을 때: 저장소에 같은 모델 포함 → `--checkpoint checkpoints/g1_walk.pt`

### 터미널: 받은 모델로 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
./scripts/get_model.sh g1_walk.pt
python scripts/play.py --task g1 --motion walk --checkpoint models/g1_walk.pt
```

- `get_model.sh` = 다운로드 폴더의 파일을 작업 폴더의 `models/` 로 복사 (`~/rl_shortcut/models/g1_walk.pt`)
- `--checkpoint models/g1_walk.pt` = 이 파일의 정책으로 실행 · 출력의 `[play] models/g1_walk.pt` 로 확인
- ⑫ 페이지의 걷기 정책 + 쿵푸 reference: `--checkpoint g1_walk` 대신 `--checkpoint models/g1_walk.pt`

### 실행 결과: 받은 모델

![get_model.sh 와 받은 모델로 실행](l09_t_model.png){width=1000}

## 7. 해 볼 것

- `--max_iterations 300` 으로 짧게 학습한 정책과 2000 iteration 정책을 `play.py` 로 비교
- `RewardsCfg` 의 `arms` 가중치를 0 으로 바꾸면 팔 흔들기가 어떻게 되는지 확인
