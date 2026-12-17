## 1. 실물의 센서

### 정책이 실물에서 받는 값

![엔코더의 눈금과 잡음 · 각도 차이로 구한 속도 · 스텝 수로 센 팔 각도](l16_sensor.png){width=1000}

- 진자 각도: 엔코더 12비트 = 한 바퀴 4096칸(0.088°) · 여기에 잡음
- 진자 속도: 속도 센서 없음 → **직전 각도와의 차이 ÷ 시간** · 각도의 잡음이 속도에서는 크게 증폭됨
- 팔 각도 · 팔 속도: 재지 않음 → 모터에 **보낸 스텝 수**(한 바퀴 1600스텝)와 보낸 속도 명령

### 눈금과 잡음이 만드는 것

![참 각도 · 엔코더가 읽은 각도 · 차이로 구한 속도](l16_noise.png){width=1000}

- 각도의 오차는 작음(0.2° 수준) · 그러나 1/58초로 나누면 속도 오차는 0.3 rad/s 수준
- 내 시뮬레이션의 정책은 지금까지 **참 속도**만 보고 연습함 → 실물의 거친 속도 값은 처음 보는 입력

### 관측을 실물처럼 만듦 (코드) - _get_observations 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        if self.cfg.gap.sensor:                              # as the real sensors give them
            theta = encoder(theta, ENCODER_STEP, ENCODER_NOISE)
            difference = theta - self.measured_angle         # no speed sensor: angle difference / time
            difference = torch.atan2(torch.sin(difference), torch.cos(difference))
            pendulum_speed = difference / self.step_dt
            self.measured_angle = theta
            arm_angle = torch.floor(self.arm_angle_command / MOTOR_STEP) * MOTOR_STEP   # the arm is not measured: steps sent
            arm_speed = self.arm_speed_command
```

- `train.py --sensor` → `gap.sensor = True` → 관측 6개를 실물의 센서가 주는 방식으로 만듦
- `atan2(sin, cos)` = ±180° 를 넘는 순간의 각도 차이를 바로잡음
- 물리(진자의 실제 움직임)는 그대로 · 바뀌는 것은 **정책이 보는 값**뿐

### 엔코더 (코드) - encoder 함수

```python
# rl_shortcut/swingup_env.py  (발췌)
def encoder(theta, step, noise):
    """What the pendulum angle sensor reads: rounded to its resolution, plus noise."""
    return torch.round(theta / step) * step + noise * torch.randn_like(theta)
```

- `round(theta / step) * step` = 눈금에 맞춰 반올림 · `randn_like` = 평균 0 · 표준편차 1 의 무작위 값
- `ENCODER_STEP` = 2π / 4096 · `ENCODER_NOISE` = 0.004 rad (키트 센서의 사양)

## 2. 값을 범위로: Domain Randomization

### 잰 값은 딱 맞는 값이 아님

![잰 값 한 점 대신 그 둘레의 범위에서 환경마다 하나씩 뽑음](l16_range.png){width=1000}

- 측정에는 오차가 있음 · 실물도 온도 · 마모 · 개체마다 조금씩 다름
- 값 하나에 맞춘 정책 = 그 값에서만 연습한 정책
- Domain Randomization = 잰 값의 **둘레로 범위**를 주고 환경마다 다른 값을 뽑아 연습 (⑬ 페이지의 갈래 ①)

### 값 하나 → 범위

![지연 30 ~ 50 ms · 가속 0.7 ~ 0.9 · viscous 1.5 ~ 2.5 · Coulomb 1.5 ~ 2.5](l16_values.png){width=1000}

- 옵션에 값을 두 개 적으면 (가장 작은 값, 가장 큰 값) → 환경마다 그 사이에서 하나씩
- 범위의 가운데 = ⑮ 페이지에서 잰 값 · 폭 = 잰 값의 ±12 ~ 25 %
- 4096개 환경이 서로 조금씩 다른 키트가 됨

### 리셋 때 환경마다 뽑음 (코드) - _reset_idx 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        gap = self.cfg.gap
        low, high = gap.delay_ms
        delay = torch.empty(count, device=self.device).uniform_(low / 1000.0, high / 1000.0)
        self.delay_steps[env_ids] = (delay / self.physics_dt).round().long().clamp(0, MAX_DELAY_STEPS - 1)
        for name, (low, high) in (("accel_gain", gap.accel), ("viscous_scale", gap.viscous), ("coulomb_scale", gap.coulomb)):
            getattr(self, name)[env_ids] = torch.empty(count, device=self.device).uniform_(low, high)
```

- 에피소드가 끝나 리셋되는 환경(`env_ids`)마다 네 값을 새로 뽑음 · 뽑은 값은 그 에피소드 8초 동안 그대로
- ⑭ · ⑮ 페이지에서도 같은 코드가 돌았음 · 두 값이 같아 늘 같은 값이 뽑혔을 뿐
- Go2 (⑨ 페이지)의 시작 자세 · 명령 무작위와 같은 생각: 다양한 연습 문제

### 넓힐수록 좋은 것은 아님

![범위를 넓히면 겹치는 곳이 커지지만 정책이 맡을 조건도 늘어남](l16_tradeoff.png){width=1000}

- "Domain Randomization 은 항상 실물 성능을 높인다" → 거짓
- 범위를 넓힐수록 정책이 맡을 조건이 늘어남 → 학습이 길어지고 · 어느 조건에서도 조심스러운(느린) 정책이 됨
- 순서 = 먼저 재서 옮기고(⑮) · 근거가 있는 만큼만 넓힘(⑯)

## 3. 학습

### 터미널: 센서 + 범위로 학습

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/train.py --task swingup --headless --name final --delay_ms 30 50 --accel 0.7 0.9 --viscous 1.5 2.5 --coulomb 1.5 2.5 --sensor --max_iterations 2000
```

- experiment 이름 `swingup_final` · 조건이 많아진 만큼 2000 iteration · 약 32분
- `model_<iteration>.pt` 를 100 iteration 마다 저장 → 뒤에서 여러 개를 실물에 올려 고름

### 실행 결과: gap 줄과 마지막 iteration

![gap: delay 30~50 ms, accel x0.7~0.9, viscous x1.5~2.5, coulomb x1.5~2.5, sensor real-like](l16_t_train.png){width=1000}

### 세 학습의 곡선

![지연만 · 측정한 값 · 센서 + 범위의 upright 평균](l16_curves.png){width=1000}

- 세로축 = `Mean episode upright` · 가로축 = iteration
- 지연만(주황): 0.76 근처에서 멈춤 · 측정한 값(청록): 400 iteration 에 0.88 · 끝 0.92
- 센서 + 범위(초록): 더 천천히 올라 끝 0.91 · 1480 iteration 근처처럼 잠깐 무너졌다 회복하기도 함 → 저장 시점마다 성적이 다를 수 있음

## 4. 실물에서 고름

### 터미널: 저장된 정책을 실물에 20번씩

```bash
cd ~/rl_shortcut
source scripts/env.sh
ls logs/swingup_final/*/
python scripts/swingup_play.py --checkpoint logs/swingup_final/<날짜_시각>/model_1000.pt --real --headless --num_envs 20 --seconds 8
python scripts/swingup_play.py --checkpoint swingup_final --real --headless --num_envs 20 --seconds 8
```

- `<날짜_시각>` 은 `ls` 로 확인한 폴더 이름으로 바꿈
- 둘째 명령: 저장된 정책 하나(1000번째)를 지정 · 셋째 명령: 마지막 정책(`model_1999.pt`)

### 실행 결과: 마지막 정책

![센서 + 범위로 학습한 정책: 실물에서 20번 가운데 20번](l16_t_real.png){width=1000}

- `stood: 20 of 20` · 서는 데 평균 2.06초(가장 느린 것 2.15초) · 끝날 때도 20번 모두 서 있음

### 저장된 정책들의 실물 성적

![iteration 별 실물에서 선 횟수](l16_ckpts.png){width=1000}

- `model_200.pt` 0번 · `model_400.pt` 부터 20번 모두 · 서는 데 걸리는 시간은 1.6 ~ 3.2초로 정책마다 다름
- 학습 곡선이 비슷해 보여도 실물 성적은 다를 수 있음 → 정책은 **실물에 올려 보고** 고름
- 고른 정책: 마지막 `model_1999.pt` (= 저장소의 `checkpoints/swingup_final.pt`)

### 실행 결과: 화면

![실물에서 진자를 흔들어 올려 세우고 버팀](l16_real.gif){width=1000}

### sim-to-real 사다리

![아무것도 안 넣음 → 지연 → 측정한 값 → 센서 + 범위](l16_ladder.png){width=1000}

- 실물에서 선 횟수(20번 가운데): 0 → 0 → 15 → 20
- 한 칸마다 근거가 있었음: 기록(지연) → 측정(마찰 · 가속) → 센서 사양과 측정 오차(범위)
- 같은 실물 · 같은 PPO · 같은 보상 · 바뀐 것은 **연습한 세계**뿐

## 5. 정책 내보내기: ONNX

### 정책을 학습 환경 밖으로

![model.pt → policy.onnx → 실물의 제어기](l16_onnx.png){width=1000}

- 실물의 제어기(작은 컴퓨터)에는 Isaac Lab · RSL-RL 이 없음 → 정책만 파일 하나로 꺼내야 함
- ONNX = 신경망을 프레임워크와 무관하게 적는 형식 · `onnxruntime` 만 있으면 계산 가능
- 파일 안에 든 것 = 관측 정규화(평균 · 표준편차) + actor 신경망(6 → 64 → 64 → 1) + 범위 자르기

### 내보낼 계산 (코드) - export_onnx.py 발췌

```python
# scripts/export_onnx.py  (발췌)
        self.register_buffer("mean", state["actor_obs_normalizer._mean"])
        self.register_buffer("std", state["actor_obs_normalizer._std"])
        self.net = nn.Sequential(nn.Linear(6, 64), nn.ELU(), nn.Linear(64, 64), nn.ELU(), nn.Linear(64, 1))
        self.net.load_state_dict({k[len("actor."):]: v for k, v in state.items() if k.startswith("actor.")})

    def forward(self, obs):
        return self.net((obs - self.mean) / (self.std + 0.01)).clamp(-1.0, 1.0)
```

- 학습 때 관측 정규화를 켰음 (⑤ 페이지 `actor_obs_normalization=True`) → 신경망은 **정규화된 관측**으로 연습함
- 평균 · 표준편차를 함께 넣지 않으면 신경망이 처음 보는 크기의 숫자를 받음 → 실물에서 동작하지 않음
- critic 은 넣지 않음 · 학습에만 쓰임 (⑤ 페이지)

### 터미널: 내보내기와 실물 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/export_onnx.py --checkpoint swingup_final
python scripts/swingup_play.py --real --onnx logs/swingup_final/<날짜_시각>/policy.onnx --headless --num_envs 20 --seconds 8
```

- `export_onnx.py` 는 시뮬레이터를 켜지 않음 · 정책 옆에 `policy.onnx` 저장 · 출력의 `saved ...` 줄에 경로
- `--onnx` = `.pt` 와 학습 코드 대신 ONNX 파일 + `onnxruntime` 으로 행동 계산
- 2026-12-17 이전에 설치한 PC: 가상환경을 켠 채 `pip install onnxruntime==1.32.0 flatbuffers==26.12.11` 을 한 번 실행

### 실행 결과: 내보내기

![관측의 평균 · 표준편차와 저장된 파일](l16_t_export.png){width=1000}

- 평균 · 표준편차 6개 = 관측 6개(팔 각도 · sin · cos · 팔 속도 · 진자 속도 · 직전 행동)의 크기
- 진자 속도의 표준편차 8.05 · sin · cos 는 1 아래 → 크기가 제각각이라 정규화가 필요
- 파일 크기 19 KB · 매달려 멈춘 관측을 넣으면 행동 -0.366 (한쪽으로 흔들기 시작)

### 실행 결과: ONNX 로 실물 실행

![ONNX 정책: 실물에서 20번 가운데 20번](l16_t_onnx.png){width=1000}

- `stood: 20 of 20` · 서는 데 평균 2.05초 · 내보내기 전(`.pt` 2.06초)과 같은 결과 = 계산이 그대로 옮겨짐
- 실제 키트의 제어기도 같은 파일을 읽어 같은 계산을 함

### ONNX 로 행동 계산 (코드) - swingup_play.py 발췌

```python
# scripts/swingup_play.py  (발췌)
        session = onnxruntime.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])

        def policy(obs):
            action = session.run(["action"], {"obs": obs["policy"].cpu().numpy()})[0]
            return torch.as_tensor(action, device=env.device)
```

- 입력 이름 `obs` [n, 6] · 출력 이름 `action` [n, 1] · CPU 만으로 계산
- 이 세 줄이 실물 제어기에서 하는 일의 전부: 관측 6개를 넣고 행동 1개를 받음

## 6. 정리

### 네 페이지에서 한 것

![관찰 → 지연 → 측정 → 센서와 범위 → 내보내기](l16_summary.png){width=1000}

- Reality Gap 은 짐작이 아니라 **기록과 측정**으로 좁힘 · 재서 옮기고(Real-to-Sim) · 근거만큼 넓힘(Domain Randomization)
- 시뮬레이터는 학습 도구이자 **측정 도구** · 후보 수백 개를 한꺼번에 돌려 실물에 맞는 값을 찾음
- 정책은 연습한 것만 잘함 (⑫ 페이지의 정리) → 실물에서 잘하게 하려면 **연습할 세계**를 실물에 맞춤

### 실천할 때

![시스템을 잘 앎 · 가정하지 않음 · 바닥부터 쌓음 · 첫 배치는 조심](l16_tips.png){width=1000}

- 시스템을 잘 앎: 모터 방식 · 센서 사양 · 제어 주기부터 모델에 맞춤 (이번에는 스텝모터 · 엔코더 · 58 Hz)
- 가정하지 않음: "아마 지연일 것" 에서 멈추지 않고 측정으로 확인
- 첫 배치는 조심: 실물에 처음 올릴 때는 속도 · 범위 제한(이 키트의 팔 ±125° 브레이크) 같은 안전장치를 둠

### 해 볼 것

- 범위를 두 배로 넓혀 학습(`--delay_ms 20 60 --viscous 1 3 …`) → 실물 성적과 서는 데 걸리는 시간 비교
- `--sensor` 만 빼고 같은 범위로 학습 → 실물에서 어떻게 되는지 확인 (센서 모델의 몫)
- `scripts/real_measure.py --test swing --from_deg 60` 처럼 다른 각도에서 측정 → `swingup_fit.py` 가 같은 값을 찾는지 확인
