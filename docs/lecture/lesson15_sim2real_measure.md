## 1. 측정 ①: 자유진동 → 마찰

### 모터 없이 진자만 봄

![진자를 들어 올렸다 놓고 멈출 때까지 기록](l15_swing_idea.png){width=1000}

- 자유진동(free swing) = 팔은 가만히 두고 진자를 들어 올렸다 놓음 → 모터 · 지연과 무관하게 **진자의 마찰만** 드러남
- 마찰이 클수록 빨리 멈춤 · 실제 키트에서도 손과 엔코더만 있으면 되는 실험
- 읽는 값 = 진자 각도 센서(엔코더) · 1/700초마다

### 마찰 두 가지가 남기는 흔적

![viscous 는 진폭이 비율로 줄고 · Coulomb 은 일정한 양씩 줄어듦](l15_friction.png){width=1000}

- **viscous** (속도에 비례): 빠를 때 크게 작용 · 진폭이 매번 같은 **비율**로 줄어듦
- **Coulomb** (방향만 따름): 속도와 무관하게 일정 · 진폭이 매번 같은 **양**만큼 줄고 마지막에 뚝 멈춤
- 내 시뮬레이션의 마찰 = 두 값의 합 (⑬ 페이지 `_apply_action`) · 실물은 각각 몇 배인지가 물음

### 터미널: 실물에서 자유진동 측정

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/real_measure.py --test swing --headless
```

- 실물의 진자를 120° 들어 올렸다 놓고 12초 기록 → `outputs/sim2real/swing_real.csv`
- `--headless` 를 빼면 창에서 흔들리는 모습 확인

### 실행 결과: 측정이 찍은 줄

![real_measure.py --test swing 의 출력](l15_t_swing.png){width=1000}

- 주기 0.614초 · 4.2초 뒤로는 ±1° 안 = 멈춤
- 기록 8400줄 = 12초 × 700 Hz · 두 열(시간 · 진자 각도, 0 = 매달림)

### 후보 225개를 한꺼번에 놓아 봄

![viscous 15 × Coulomb 15 = 225개 환경이 같은 각도에서 동시에 출발](l15_fit_idea.png){width=1000}

- 마찰 배율의 후보: viscous 0.5 ~ 4.0 을 15칸 · Coulomb 15칸 → 225개 조합
- 내 시뮬레이션의 환경 225개에 후보를 하나씩 넣고 실물과 **같은 각도에서 동시에** 놓음 = ③ 페이지의 GPU 병렬을 측정에 사용
- 실물의 기록과 가장 비슷하게 흔들린 환경의 값이 답 · "비슷함" = 각도 차이의 RMS [deg]

### 터미널: 마찰 맞추기

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_fit.py --test swing --headless
```

### 실행 결과: 가장 잘 맞는 값

![swingup_fit.py --test swing 의 출력](l15_t_fit_swing.png){width=1000}

- 지금의 내 시뮬레이션(배율 1 · 1): 실물과 11.9° 차이
- 가장 잘 맞는 값: **viscous 2.00배 · Coulomb 2.00배** (차이 0.4°)
- 실물의 베어링 마찰은 내 모델의 두 배

### 실행 결과: 겹쳐 그린 그림

![실물 · 지금의 내 시뮬레이션 · 가장 잘 맞는 후보](l15_fit_swing.png){width=1000}

- 분홍 = 실물 · 회색 = 지금의 내 시뮬레이션(더 오래 흔들림) · 파란 점선 = 가장 잘 맞는 후보(실물과 겹침)
- 그림은 `outputs/sim2real/fit_swing.png` 로 저장됨

### 후보마다 다른 마찰 (코드) - fit_swing 발췌

```python
# scripts/swingup_fit.py  (발췌)
    values = torch.linspace(args.low, args.high, n)
    viscous, coulomb = (g.reshape(-1) for g in torch.meshgrid(values, values, indexing="ij"))
    start = math.radians(record[:20, 1].mean())                   # where the real pendulum was released
    env = make_env(n * n)
    env.viscous_scale[:] = viscous.to(env.device)
    env.coulomb_scale[:] = coulomb.to(env.device)
```

- `meshgrid` = 15 × 15 조합 225개 · 환경 i 가 i 번째 조합을 받음
- `viscous_scale` · `coulomb_scale` = 환경마다 하나씩 있는 배율 · ⑬ 페이지의 마찰 식에 곱해지는 값
- 학습에 쓰는 환경을 그대로 측정 도구로 사용

## 2. 측정 ②: step response → 지연 · 가속

### 명령을 계단처럼 바꾸고 팔을 봄

![행동 +1 을 0.15초 · -1 을 0.15초 · 그 사이 팔 각도를 기록](l15_step_idea.png){width=1000}

- step response = 명령을 갑자기 바꾸고 반응을 기록 · 0.100초에 행동 +1(최대 가속) 0.15초 → -1(감속) 0.15초 → 0
- 팔이 **언제** 움직이기 시작하나 → 지연 · **얼마나 빨리** 가속하나 → 가속 배율
- 키트는 팔 각도를 재지 않음(스텝 수만 셈) → 고속 카메라로 찍어 잰 값으로 가정

### 터미널: 실물에서 step response 측정

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/real_measure.py --test step --headless
```

### 실행 결과: 측정이 찍은 줄

![real_measure.py --test step 의 출력](l15_t_step.png){width=1000}

- 명령은 0.100초 · 팔이 0.5° 넘게 움직인 때는 0.151초
- 기록은 `outputs/sim2real/step_real.csv` · 489줄(시간 · 행동 · 팔 각도)

### 터미널: 지연 · 가속 맞추기

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_fit.py --test step --headless
```

- 후보 325개 = 지연 25칸(0 ~ 69 ms) × 가속 배율 13칸(0.5 ~ 1.1)
- 환경 325개에 실물과 **같은 명령**을 주고 팔 각도를 비교

### 실행 결과: 가장 잘 맞는 값

![swingup_fit.py --test step 의 출력](l15_t_fit_step.png){width=1000}

- 지금의 내 시뮬레이션(0 ms · 1.00배): 실물과 12.13° 차이
- 가장 잘 맞는 값: **지연 40 ms · 가속 0.80배** (차이 0.05°)
- ⑭ 페이지의 어림(40 ms)은 맞았음 · 가속 배율은 측정하기 전에는 알 수 없던 값

### 실행 결과: 겹쳐 그린 그림

![실물(카메라) · 지금의 내 시뮬레이션 · 가장 잘 맞는 후보 · 명령](l15_fit_step.png){width=1000}

- 주황 계단 = 명령 · 분홍 = 실물의 팔 · 회색 = 지금의 내 시뮬레이션(0.05초 먼저 출발)
- 평평한 구간의 길이 = 지연 · 휘어 올라가는 정도 = 가속 배율

### 같은 명령 · 후보마다 다른 지연과 가속 (코드) - fit_step 발췌

```python
# scripts/swingup_fit.py  (발췌)
    env.delay_steps[:] = delay.long().to(env.device).clamp(max=47)
    env.accel_gain[:] = gain.to(env.device)
    actions = torch.tensor(record[:, 1], dtype=torch.float32, device=env.device)
    trace = torch.zeros(len(record), count, device=env.device)
    with torch.inference_mode():
        for step in range(len(record)):
            env.step(actions[step].expand(count, 1))
            trace[step] = torch.rad2deg(env.robot.data.joint_pos[:, env.arm])
```

- `delay_steps` = ⑭ 페이지의 buffer 에서 꺼낼 칸 · `accel_gain` = 명령에 곱하는 배율
- 기록의 행동 열을 그대로 다시 줌 (`actions[step]`) → 실물과 같은 실험의 재현

## 3. 잰 값을 넣고 학습

### 잰 값 네 개

![지연 40 ms · 가속 0.8배 · viscous 2배 · Coulomb 2배](l15_values.png){width=1000}

- 자유진동 → viscous 2.00배 · Coulomb 2.00배
- step response → 지연 40 ms · 가속 0.80배
- 넷 모두 `train.py` 의 옵션으로 넣음 · 내 시뮬레이션을 실물 쪽으로 **옮기는** 일 (⑬ 페이지의 갈래 ②)

### 터미널: 학습 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/train.py --task swingup --headless --name measured --delay_ms 40 --accel 0.8 --viscous 2 --coulomb 2 --max_iterations 1000
```

- experiment 이름 `swingup_measured` · 1000 iteration · 약 16분

### 실행 결과: gap 줄과 마지막 iteration

![gap: delay 40 ms, accel x0.8, viscous x2, coulomb x2](l15_t_train.png){width=1000}

### 배율이 물리에 닿는 곳 (코드) - _apply_action 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        self.accel_history[:, 0] = self.action * MAX_ACCEL * self.accel_gain    # the newest command in front
        ...
        friction = -self.viscous_scale * VISCOUS * speed - self.coulomb_scale * COULOMB * torch.tanh(speed / 0.05)
```

- `accel_gain` 0.8 → 행동 1 이 150 이 아닌 120 rad/s² · `viscous_scale` · `coulomb_scale` 2 → 마찰 두 배
- `tanh(speed / 0.05)` = 방향(±1)을 부드럽게 표현 · 속도 0 근처에서 값이 튀지 않게 함

### 터미널: 실물에서 20번

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --checkpoint swingup_measured --real --headless --num_envs 20 --seconds 8 --trace outputs/sim2real/real_measured.csv
```

### 실행 결과: 실물

![측정한 값을 넣은 정책: 실물에서 20번 가운데 15번](l15_t_real.png){width=1000}

- `stood: 15 of 20` · 0번이던 것이 15번 · 끝날 때 서 있는 것은 18번
- 서는 데 평균 3.24초 · 저장 시점에 따라 다름: `model_600.pt` 14번 · `model_800.pt` 18번

### 실행 결과: 화면

![측정한 값을 넣은 정책이 실물에서 진자를 세움](l15_real.gif){width=1000}

## 4. 왜 섰나: 모델을 확인

### 터미널: 다시 기록을 겹침

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --checkpoint swingup_measured --delay_ms 40 --accel 0.8 --viscous 2 --coulomb 2 --headless --num_envs 256 --seconds 8 --trace outputs/sim2real/sim_measured.csv
python scripts/plot_trace.py outputs/sim2real/sim_measured.csv outputs/sim2real/real_measured.csv --zoom 0.4
```

- 첫 명령: 측정한 값을 넣은 내 시뮬레이션에서 같은 정책의 기록
- 둘째 명령: ⑭ 페이지와 같은 방법으로 처음 0.4초를 겹침

### 실행 결과: 처음 0.4초

![측정한 값을 넣은 뒤: 두 세계의 팔이 거의 겹침](l15_trace_zoom.png){width=1000}

- 팔이 1° 넘게 움직인 때: 내 시뮬레이션 0.086초 · 실물 0.086초 → ⑭ 페이지의 35 ms 차이가 사라짐
- 정책이 좋아진 것이 아니라 **연습한 세계가 시험 볼 세계와 가까워진 것**

### 아직 남은 것

![값을 맞췄지만 센서는 아직 완벽하다고 가정 · 잰 값도 딱 맞는 값은 아님](l15_left.png){width=1000}

- 내 시뮬레이션에서는 256대 모두 1.71초에 섬 · 실물에서는 15번 · 평균 3.24초 → 아직 같은 세계가 아님
- 내 시뮬레이션의 센서는 아직 **완벽** (참 각도 · 참 속도) · 실물의 센서는 눈금과 잡음이 있고 속도는 재지 못함
- 잰 값도 측정 한 번의 결과 · 딱 그 값에만 맞춘 정책은 조금만 달라도 깨지기 쉬움 → 다음 ⑯ 페이지
