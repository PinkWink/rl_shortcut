## 1. 시작 전에

### 터미널: 저장소 갱신

```bash
cd ~/rl_shortcut
source scripts/env.sh
git pull
pip install onnxruntime==1.32.0 flatbuffers==26.12.11
python scripts/check_install.py
```

- ⑬ ~ ⑯ 페이지의 코드 · 진자 모델 · 학습된 정책은 2026-12-17 에 저장소에 추가됨 → 그 전에 clone 한 PC 는 `git pull` 로 받음
- `pip install` 줄 = ⑯ 페이지의 ONNX 실행에 쓰는 패키지 · 새로 설치(`install.sh`)한 PC 는 이미 들어 있음
- `check_install.py` 가 오류 없이 끝나면 준비 완료

## 2. Sim-to-Real

### 시뮬레이션에서 배운 정책을 실물로

![시뮬레이션에서 학습한 정책을 실물 키트에 올림](l13_overview.png){width=1000}

- 지금까지: 학습도 평가(`play.py`)도 **같은 시뮬레이션** 안 · 정책은 연습한 세계에서만 시험을 봄
- Sim-to-Real = 시뮬레이션에서 학습한 정책을 실물 로봇에 올려 그대로 동작하게 하는 일
- 이 네 페이지(⑬ ~ ⑯)의 재료 = ④ · ⑤ 페이지의 PinkLAB 회전형 역진자 키트

### Reality Gap

![시뮬레이션 영역과 현실 영역 · 겹치지 않는 부분이 Reality Gap](l13_gap.png){width=1000}

- 시뮬레이션은 현실의 근사 · 두 영역은 일부만 겹침 → 겹치지 않는 부분 = **Reality Gap**
- 실물은 이 공간의 **한 점** · 그 점이 정책이 연습한 영역 안에 있어야 동작
- 시뮬레이션에서 100 % 성공 ≠ 실물에서 성공

### 키트에서 차이가 생기는 네 곳

![명령이 가는 길 · 모터와 팔 · 진자 · 센서](l13_sources.png){width=1000}

- 명령이 가는 길: 계산 · 통신에 걸리는 **지연** · 모터와 팔: 명령한 만큼 가속하지 못함
- 진자: 베어링 **마찰**이 모델과 다름 · 센서: 눈금(resolution) · 잡음 · 재지 못하는 값
- 어느 것이 얼마나 큰지는 아직 모름 → 짐작이 아닌 **기록과 측정**으로 답함

### 줄이는 세 갈래

![시뮬레이션을 넓힘 · 현실 데이터를 가져옴 · 정책을 robust 하게](l13_three.png){width=1000}

- ① 시뮬레이션을 **넓힘**: Domain Randomization · 물리 값을 환경마다 다르게 뽑아 연습 범위를 키움
- ② 현실 데이터를 **가져옴**: Real-to-Sim (system identification) · 실물을 재서 시뮬레이션을 실물 쪽으로 옮김
- ③ 정책을 **robust 하게**: 급한 행동에 penalty · 관측 잡음 · Go2 (⑨ 페이지)의 `action_rate` 가 이 갈래

### 네 페이지의 흐름

![⑬ 실패 확인 → ⑭ 기록과 지연 → ⑮ 측정 → ⑯ 센서 · 범위 · ONNX](l13_plan.png){width=1000}

- 한 가지를 더할 때마다 **학습 → 실물에 올리기**로 결과 확인
- 순서 = 관찰 → 측정 → 근거가 생긴 뒤 범위를 더함 · ② 를 먼저 하고 ① 을 더함
- 이 페이지(⑬): swing-up 정책을 학습해 실물에 올림 → 실패부터 확인

## 3. 이 과정의 "실물"

### 열어 볼 수 없는 두 번째 키트

![내 컴퓨터는 실물에 행동을 보내고 센서 값을 읽음 · 안은 볼 수 없음](l13_real.png){width=1000}

- 이 페이지들의 "실물" = Isaac Sim 안의 **두 번째 키트** `rl_shortcut/real_pendulum.pyc` · 키트가 없는 자리에서도 같은 순서로 진행
- 컴파일된 파일만 있고 소스 없음 → 안의 값(지연 · 마찰 · …)을 열어 볼 수 없음
- 할 수 있는 일 = 실제 키트와 같음: **행동 보내기 · 센서 값 읽기 · 측정 실험**

### 내 시뮬레이션과 실물

![고칠 수 있는 swingup_env.py 와 고칠 수 없는 real_pendulum](l13_two.png){width=1000}

- **내 시뮬레이션** `rl_shortcut/swingup_env.py`: 학습에 쓰는 환경 · 값을 바꿀 수 있음
- **실물** `real_pendulum`: 정책을 올려 보는 곳 · 값을 바꿀 수 없음
- 목표 = 내 시뮬레이션을 고쳐 가며 학습한 정책이 실물에서 진자를 세우는 것

## 4. swing-up 환경

### task: 매달린 진자를 흔들어 올려 세움

![매달린 진자 → 흔들어 올림 → 세워 버팀](l13_task.png){width=1000}

- ④ · ⑤ 페이지: 거의 선 채로 시작해 **버티기** · 이번: 아래로 매달린 채 시작해 **흔들어 올리고(swing-up)** 버티기
- 실제 키트를 켜면 진자는 매달려 있음 → 실물에 올리려면 swing-up 이 필요
- 한 번에 올릴 힘은 없음 → 팔을 좌우로 흔들어 에너지를 쌓아야 함

### ④ 페이지의 역진자와 다른 점

![행동 · 관측 · 시작 자세 · 주기 · 환경 방식의 비교](l13_vs.png){width=1000}

- 행동: 토크 → **팔 각가속도** · 키트의 모터는 스텝모터 = 주어진 속도를 그대로 따라가는 모터
- 진자: 끝의 동전을 뺀 진자(6.94 g) · 물리 700 Hz · 정책 58.33 Hz(물리 12번에 한 번)
- 환경: `ManagerBasedRLEnv` 대신 `DirectRLEnv` · 다섯 부분을 클래스 하나의 함수로 직접 작성

### 행동: 각가속도 → 속도 명령 (코드) - _apply_action 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        self.arm_speed_command = (self.arm_speed_command + accel * self.physics_dt).clamp(-MAX_ARM_SPEED, MAX_ARM_SPEED)
        self.arm_angle_command = self.arm_angle_command + self.arm_speed_command * self.physics_dt
        self.robot.set_joint_velocity_target(self.arm_speed_command.unsqueeze(-1), joint_ids=[self.arm])
        speed = self.robot.data.joint_vel[:, self.pendulum]
        friction = -self.viscous_scale * VISCOUS * speed - self.coulomb_scale * COULOMB * torch.tanh(speed / 0.05)
        self.robot.set_joint_effort_target(friction.unsqueeze(-1), joint_ids=[self.pendulum])
```

- 행동 1 = 각가속도 150 rad/s² · 물리 스텝마다 속도로 쌓음 · ±5 rad/s 에서 자름
- 팔은 그 속도를 따라감 (`set_joint_velocity_target`) · 팔이 ±125° 를 넘으면 명령 대신 반대쪽 최대 가속(브레이크)
- 진자 마찰 = 속도에 비례하는 마찰(viscous) + 방향만 따르는 마찰(Coulomb) · 토크로 직접 넣음

### 관측: 6개

![팔 각도 · sin · cos · 팔 속도 · 진자 속도 · 직전 행동](l13_obs.png){width=1000}

- 진자 각도는 `sin` · `cos` 두 값으로 · 한 바퀴를 돌아도 값이 끊기지 않음 (각도는 ±180° 에서 건너뜀)
- 직전 행동 = 방금 낸 명령을 정책이 기억하는 유일한 방법

### 관측 (코드) - _get_observations 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        observation = torch.stack([
            arm_angle,                                       # arm angle [rad]
            torch.sin(theta), torch.cos(theta),              # pendulum angle (continuous over a full turn)
            arm_speed,                                       # arm speed [rad/s]
            pendulum_speed,                                  # pendulum speed [rad/s]
            self.action,                                     # last action
        ], dim=-1)
        return {"policy": observation}
```

- `theta` = 똑바로 선 자세에서 잰 진자 각도 · 0 = 섬 · ±π = 매달림
- Direct 방식: 관측 묶음을 함수 안에서 직접 만들어 돌려줌 · Manager 방식의 `ObservationsCfg` 가 하던 일

### 보상: upright 와 에너지

![upright 는 세운 뒤의 목표 · 에너지는 올라가는 길의 안내](l13_reward.png){width=1000}

- `upright` = (1 + cos θ) / 2 · 섰으면 1 · 매달렸으면 0
- `upright` 만으로는 부족: 조금 들어 올려도 점수가 거의 그대로(30° 에서 0.07) → 올라가는 길을 못 찾음
- `energy` = 진자의 에너지가 "서서 멈춘 상태"와 다른 정도 · 흔들수록 0 에 가까워짐 → 흔들어 올리는 길을 안내

### 보상 (코드) - _get_rewards 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        return (upright
                - self.cfg.energy_weight * energy_error.abs().clamp(max=2.0)
                - self.cfg.arm_center_weight * arm_angle ** 2
                - self.cfg.arm_speed_weight * arm_speed ** 2
                - self.cfg.action_rate_weight * (self.action - self.previous_action) ** 2)
```

- 첫 두 줄 = 목표(세움)와 안내(에너지) · 나머지 세 줄 = penalty: 팔이 가운데를 벗어남 · 팔이 빠름 · 행동이 급하게 바뀜
- 종료 조건은 시간(8초)뿐 · 팔 한계는 브레이크가 막음
- 시작 자세: 학습 때는 진자를 한 바퀴 어디서든 · 평가 때는 늘 매달린 채

## 5. 학습

### 터미널: 학습 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/train.py --task swingup --headless
```

- 600 iteration · 4096개 환경 · 이 PC(RTX 5060 Ti)에서 학습 9.5분
- 정책 신경망 64 · 64 · 관측 6 → 행동 1 · 결과는 `logs/swingup/<날짜_시각>/`
- seed 고정(기본 1) → 같은 PC · 같은 명령 = 같은 결과

### 실행 결과: 마지막 iteration

![train.py 의 gap 줄과 마지막 로그](l13_t_train.png){width=1000}

- `[train] gap:` 줄 = 내 시뮬레이션이 지금 가정하는 것: 지연 0 ms · 배율 모두 1 · 완벽한 센서
- `Mean episode upright` = 8초 동안의 `upright` 평균 · 흔들어 올리는 시간이 있어 1 이 되지는 않음

### 학습 곡선

![upright 평균과 보상](l13_curve.png){width=1000}

- 처음 200 iteration: `upright` 0.27 → 0.75 · 흔들어 올리지만 세워 버티지는 못하는 단계 (`model_200.pt` 는 256대 가운데 0대)
- 200 ~ 250 iteration: 0.91 로 뛰어오름 = 세워 버티는 법을 찾은 구간 · 그 뒤 0.94 (`model_300.pt` 부터 256대 모두)
- TensorBoard: `tensorboard --logdir logs/swingup` → 브라우저 `http://localhost:6006`

### 터미널: 내 시뮬레이션에서 평가

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py
python scripts/swingup_play.py --headless --num_envs 256 --seconds 8
```

- 첫 명령: 창에서 16대를 봄 · 창을 닫으면 종료
- 둘째 명령: 창 없이 256대를 8초 동안 돌리고 숫자로 출력
- 모두 매달린 채 시작 · "섰다(stood)" = 똑바른 자세의 ±10° 안에 1초 동안 머묾

### 실행 결과: 화면

![내 시뮬레이션에서 진자를 흔들어 올려 세움](l13_sim.gif){width=1000}

### 실행 결과: 터미널

![256대 모두 섬](l13_t_play.png){width=1000}

- `stood: 256 of 256` · 서는 데 평균 1.39초
- `[play] on: my simulation (...)` = 어느 세계에서 돌렸는지 · 괄호 안은 그 세계의 가정

## 6. 실물에 올리기

### 터미널: 실물에서 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --real
python scripts/swingup_play.py --real --headless --num_envs 20 --seconds 8
```

- `--real` = 같은 정책을 내 시뮬레이션 대신 실물에 올림 · 옵션 하나만 다름
- 첫 명령: 창에서 한 대를 봄 · 둘째 명령: 20번 해 보고 숫자로

### 실행 결과: 화면

![실물에서는 흔들기만 하고 세우지 못함](l13_real.gif){width=1000}

### 실행 결과: 터미널

![실물에서는 20번 가운데 0번](l13_t_real.png){width=1000}

- `stood: 0 of 20` · 같은 정책 · 같은 기준인데 한 번도 서지 못함
- 팔은 크게 움직임(최대 80°) = 흔들기는 하지만 세우는 순간을 맞추지 못함

### 같은 정책 · 다른 결과

![내 시뮬레이션 256/256 · 실물 0/20](l13_result.png){width=1000}

- 정책은 잘못이 없음 · 연습한 세계와 시험 본 세계가 다름 = Reality Gap
- 실물의 값을 열어 볼 수 없음 → 무엇이 다른지 **기록**으로 찾아야 함
- 다음 ⑭ 페이지: 두 세계의 기록을 겹쳐 봄

## 7. 학습을 못 했다면

### 터미널: 저장소의 정책으로 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --checkpoint checkpoints/swingup.pt --headless --num_envs 256 --seconds 8
python scripts/swingup_play.py --checkpoint checkpoints/swingup.pt --real --headless --num_envs 20 --seconds 8
```

- `checkpoints/swingup.pt` = 이 페이지의 학습 결과 · `logs/swingup/` 이 없으면 `swingup_play.py` 가 자동으로 사용
- 학습이 중간에 끊겼다면 덜 학습된 모델이 `logs/` 에 남음 → `--checkpoint` 로 경로를 직접 지정
- ⑭ ~ ⑯ 페이지의 정책도 같은 폴더에 있음: `swingup_delay.pt` · `swingup_measured.pt` · `swingup_final.pt`
