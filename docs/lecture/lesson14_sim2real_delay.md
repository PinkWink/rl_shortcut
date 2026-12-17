## 1. 고치기 전에 봄

### 같은 정책 · 두 세계 · 기록 두 개

![같은 정책을 내 시뮬레이션과 실물에서 돌려 기록을 남김](l14_two_traces.png){width=1000}

- ⑬ 페이지의 결과: 같은 정책이 내 시뮬레이션에서는 256대 모두 · 실물에서는 0번
- 실물의 값을 열어 볼 수 없음 → 먼저 **무엇이 다르게 움직이는지** 기록으로 확인
- 기록 = 시간 · 진자 각도 · 팔 각도 · 행동을 정책 스텝(1/58초)마다 적은 CSV

### 터미널: 기록 남기기

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --headless --num_envs 256 --seconds 8 --trace outputs/sim2real/sim.csv
python scripts/swingup_play.py --real --headless --num_envs 20 --seconds 8 --trace outputs/sim2real/real.csv
```

- `--trace 파일.csv` = 0번 진자의 기록을 파일로 저장
- 평가는 늘 같은 seed · 같은 정책이면 다시 해도 같은 숫자 · 같은 기록

### 실행 결과: 기록 두 개

![두 명령의 출력과 trace 줄](l14_t_trace.png){width=1000}

### 터미널: 두 기록을 한 그림에

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/plot_trace.py outputs/sim2real/sim.csv outputs/sim2real/real.csv
python scripts/plot_trace.py outputs/sim2real/sim.csv outputs/sim2real/real.csv --zoom 0.4
```

- 첫 명령: 8초 전체 → `outputs/sim2real/trace.png`
- 둘째 명령: 처음 0.4초만 크게 → `outputs/sim2real/trace_zoom.png` · 팔이 1° 넘게 움직인 때도 출력
- `plot_trace.py` 는 시뮬레이터를 켜지 않음 · CSV 두 개만 읽음

### 실행 결과: 8초 전체

![진자 각도 · 팔 각도 · 행동, 파랑 = 내 시뮬레이션 · 분홍 = 실물](l14_trace.png){width=1000}

- 세 칸 = 진자 각도(0 = 섬) · 팔 각도 · 행동 · 파랑 = 내 시뮬레이션 · 분홍 = 실물
- 내 시뮬레이션: 두 번 흔든 뒤 1.4초쯤 진자를 세우고 끝까지 유지 · 행동은 0 근처로 잦아듦
- 실물: 진자가 끝까지 계속 돎(각도가 ±180° 를 오감) · 행동은 +1 과 -1 사이를 오가며 한계에 붙음

### 실행 결과: 처음 0.4초

![처음 0.4초: 실물의 팔이 늦게 출발함](l14_trace_zoom.png){width=1000}

- 시작 자세가 같고 첫 스텝의 행동도 같음(0.55) → 같은 명령에 대한 반응을 비교할 수 있는 구간
- 팔이 1° 넘게 움직인 때: 내 시뮬레이션 0.034초 · 실물 0.069초 → 실물이 **약 35 ms(두 스텝) 늦게 출발**
- 둘째 스텝부터는 관측이 달라져 명령도 달라짐 → 뒤쪽은 같은 조건의 비교가 아님

### 이 그림이 가리키는 것

![뚜렷한 용의자는 지연 · 가속과 마찰과 센서는 이 그림으로는 알 수 없음](l14_suspects.png){width=1000}

- 뚜렷한 용의자 = **지연**: 명령이 팔에 늦게 닿음 · 출발한 뒤의 기울기는 두 세계가 같음(둘 다 곧 속도 한계 5 rad/s)
- 이 그림으로는 알 수 없는 것: 팔의 가속 · 진자의 마찰 · 센서
- 보이는 것부터 넣어 봄 → 지연

## 2. 지연을 내 시뮬레이션에 넣기

### 최근 명령을 적어 두고 옛 명령을 꺼냄

![명령 48칸의 buffer: 한 칸씩 밀고 · 맨 앞에 적고 · 지연만큼 뒤의 칸을 꺼냄](l14_buffer.png){width=1000}

- 지연 = "지금 낸 명령이 아니라 조금 전에 낸 명령이 팔에 닿음"
- 물리 스텝(1/700초)마다: 적어 둔 명령을 한 칸씩 뒤로 밀고 · 맨 앞에 지금 명령을 적고 · `delay_steps` 칸 뒤의 것을 꺼냄
- 48칸 = 최대 69 ms · 40 ms = 28칸

### 밀고 · 적고 · 꺼냄 (코드) - _apply_action 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
        self.accel_history = torch.roll(self.accel_history, 1, dims=1)          # push the commands back by one
        self.accel_history[:, 0] = self.action * MAX_ACCEL * self.accel_gain    # the newest command in front
        accel = delayed_command(self.accel_history, self.rows, self.delay_steps)
```

- `accel_history` = [환경 수, 48] · 환경마다 최근 명령 48개
- 지연이 0 이면 `delay_steps = 0` → 맨 앞 칸 = 지금 명령 (⑬ 페이지의 상태)

### 환경마다 자기 칸 (코드) - delayed_command 함수

```python
# rl_shortcut/swingup_env.py  (발췌)
def delayed_command(history, rows, delay_steps):
    """history[:, k] = the command k physics steps ago; each pendulum gets the one delay_steps ago."""
    return history[rows, delay_steps]
```

- `history[rows, delay_steps]` = 환경 i 는 i 번째 줄의 `delay_steps[i]` 번째 칸
- 환경마다 지연이 달라도 한 줄로 처리 → ⑯ 페이지에서 지연을 환경마다 다르게 뽑을 때 그대로 사용

### 지연 값이 들어오는 길 (코드) - Gap 과 _reset_idx 발췌

```python
# rl_shortcut/swingup_env.py  (발췌)
class Gap:
    """What the real kit does differently. (low, high): one value per pendulum, drawn at every reset."""
    delay_ms = (0.0, 0.0)             # time until a command reaches the arm [ms]
    ...
        delay = torch.empty(count, device=self.device).uniform_(low / 1000.0, high / 1000.0)
        self.delay_steps[env_ids] = (delay / self.physics_dt).round().long().clamp(0, MAX_DELAY_STEPS - 1)
```

- `Gap` = 실물과의 차이를 모아 둔 설정 · 값은 모두 (가장 작은 값, 가장 큰 값)
- `train.py --delay_ms 40` → `(40, 40)` → 모든 환경이 28칸 지연
- 리셋 때마다 환경별로 다시 뽑음 · 지금은 두 값이 같아 늘 40 ms

## 3. 지연을 넣고 학습

### 터미널: 학습 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/train.py --task swingup --headless --name delay --delay_ms 40 --max_iterations 1000
```

- `--delay_ms 40` = 처음 0.4초 그림에서 어림한 값 · 기록 간격이 17 ms 라 35 ms 는 정확한 값이 아님 → 40 ms 로 어림
- `--name delay` → experiment 이름 `swingup_delay` · 결과는 `logs/swingup_delay/<날짜_시각>/`
- 지연이 있으면 더 어려운 task → 1000 iteration · 약 16분

### 실행 결과: gap 줄과 마지막 iteration

![gap: delay 40 ms](l14_t_train.png){width=1000}

- `[train] gap: delay 40 ms, ...` 로 지연이 들어갔는지 확인
- `Mean episode upright` 0.74 · 지연이 없을 때(⑬ 페이지 0.94)보다 낮음 · 곡선이 0.76 근처에서 더 오르지 않음

### 터미널: 지연이 있는 내 시뮬레이션에서 평가

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --checkpoint swingup_delay --delay_ms 40 --headless --num_envs 256 --seconds 8
```

- `--checkpoint swingup_delay` = 그 experiment 의 가장 최근 학습 · 없으면 `checkpoints/swingup_delay.pt`
- 내 시뮬레이션에서 평가할 때는 학습 때와 같은 gap 옵션을 줌 (`--delay_ms 40`)

### 실행 결과: 내 시뮬레이션

![지연 40 ms 의 내 시뮬레이션에서 256대 가운데 0대](l14_t_play.png){width=1000}

- `stood: 0 of 256` · 끝날 때 위에 있던 것은 53대 = 흔들어 올리지만 ±10° 안에서 1초를 버티지 못함
- 지연 하나만 넣었는데 **내 시뮬레이션에서도** 세우지 못하게 됨 · 2000 iteration 으로 늘려도 0대
- 같은 PPO · 같은 보상 · 지연만 있는 세계는 정책이 버티는 법을 찾기 어려운 세계

## 4. 실물에 올림

### 터미널: 실물에서 20번

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/swingup_play.py --checkpoint swingup_delay --real --headless --num_envs 20 --seconds 8
```

- 실물에는 gap 옵션을 주지 않음 · 실물은 있는 그대로

### 실행 결과: 실물

![지연만 넣은 정책: 실물에서 20번 가운데 0번](l14_t_real.png){width=1000}

- `stood: 0 of 20` · 끝날 때 서 있는 것도 0번
- 중간에 저장된 정책(`model_600.pt` · `model_800.pt`)도 0번

### 짐작 하나로는 모자람

![지연을 넣었지만 내 시뮬레이션에서도 실물에서도 서지 못함](l14_result.png){width=1000}

- 지연은 실제로 있는 차이 · 그러나 **지연만 넣은 세계**는 실물과 닮지도 않았고 학습도 더 어려워짐
- 어림한 값(40 ms)이 맞는지도 아직 모름 · 가속 · 마찰 · 센서는 있는지조차 모름
- 다음 ⑮ 페이지: 짐작을 멈추고 실물을 **측정**함
