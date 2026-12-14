## 1. 이 과정의 마지막 실험

### 네 단계

![걷기 정책 → 쿵푸 reference → 쿵푸 학습 → 쿵푸 추론](l10_flow.png){width=1000}

- 질문: ⑪ 페이지에서 걷기를 익힌 G1 에게 이소룡의 쿵푸 동작을 보여 주면 따라 할 수 있을까?
- 환경 코드는 그대로
- `--motion` 으로 reference 만 변경 · `--checkpoint` 로 어느 정책을 쓸지 선택

### 터미널: reference 재생 (이소룡 쿵푸)

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/g1_motion.py --motion bruce_lee
```

### 실행 결과: reference bruce_lee

![reference: bruce_lee (11초)](l10_ref_bruce_lee.png){width=1000}

- 낮게 앉는 자세(pelvis 0.31 m) · 몸통 회전 · 발차기 포함
- 걷기(pelvis 0.75 ~ 0.84 m, 앞으로 이동)와는 전혀 다른 동작

## 2. 걷기 정책에게 쿵푸를 시키면

### 터미널: 걷기 정책 + 쿵푸 reference

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/play.py --task g1 --motion bruce_lee --checkpoint g1_walk
```

- `--motion bruce_lee` = 관측의 reference 30개가 쿵푸 동작으로 바뀜
- `--checkpoint g1_walk` = 정책은 ⑪ 페이지의 걷기 정책 (`logs/g1_walk/` 의 최신, 없으면 `checkpoints/g1_walk.pt`)

### 실행 결과: 화면

![걷기 정책 + 쿵푸 reference](l10_walk_on_bruce_lee.png){width=1000}

- 시작은 쿵푸 reference 의 자세(RSI) → 1초도 안 되어 균형을 잃고 넘어짐
- 64 대가 12초 동안 **930 번** 넘어짐 · 시작해서 넘어지기까지 평균 약 0.8초

### 실행 결과: 터미널

![play.py 출력](l10_t_walk_on_bruce.png){width=1000}

- 관절 오차 0.44 rad(25°) = 걷기 reference 를 따라갈 때(0.074 rad)의 6배
- 관측에는 쿵푸 자세가 들어가지만 정책은 그런 목표를 받아 본 적이 없음
- 걷기 정책이 아는 것 = **걷기 reference 를 받았을 때 넘어지지 않고 따라가는 법**뿐

## 3. 쿵푸를 따라 하게 하는 보상

### reference 두 개를 견줌

```text
                      walk (걷기)          bruce_lee (쿵푸)
길이                  3.77초 · 113 프레임    11.0초 · 330 프레임
pelvis 높이           0.75 ~ 0.84 m        0.31 ~ 0.93 m
처음에서 끝까지 이동   3.98 m               0.13 m
수평 속도 (평균)       1.07 m/s             0.33 m/s
관절이 움직인 폭 (평균) 0.32 rad             1.12 rad
```

- 쿵푸 = 거의 제자리 · 높이가 0.6 m 나 오르내림 · 관절이 걷기의 3.5배 넓게 움직임
- 두 파일 모두 30 fps · 프레임마다 관절 23개의 각도와 pelvis 의 위치 · 방향이 들어 있음

### 보상은 "지금 프레임과 얼마나 같은가"

```text
항        가중치   reference 의 지금 프레임과 견주는 것     쿵푸에서 하는 일
alive       1     (넘어지지 않고 버틴 시간)
joints      5     관절 23개의 각도                        낮게 앉기 · 발차기 자세
arms        2     팔 관절만 한 번 더 · 3배 엄격하게        지르기 · 막기
velocity    2     pelvis 의 수평 속도                     제자리에 머물기
yaw         2     몸이 향한 방향                          몸을 돌리는 동작
height      2     pelvis 의 높이                          0.31 m 까지 내려앉기
```

- 보상 식 어디에도 "쿵푸"는 없음 · 매 step "reference 의 지금 프레임과 얼마나 같은가"만 봄
- `--motion bruce_lee` 가 바꾸는 것은 reference 파일 하나 → 같은 식이 쿵푸를 따라 하라는 보상이 됨
- 항마다 같으면 1 · 벗어날수록 0 → 가중치를 곱해 더함 · 한 step 의 만점은 14

### 항마다 얼마나 엄격한가 - g1_env.py 발췌

```python
# rl_shortcut/g1_env.py  (발췌 · 가운데 줄임)
def track_joints(env, scale=1.0, arms_only=False):
    return torch.exp(-scale * torch.sum(torch.square(q - target), dim=1))

def track_velocity(env):
    return torch.exp(-4.0 * torch.sum(torch.square(v - r.motion.root_vel[r.frame(env), :2]), dim=1))

def track_height(env):
    return torch.exp(-torch.square(z - r.motion.root_pos[r.frame(env), 2]) / 0.01)
```

- `joints`: 관절 23개가 저마다 0.21 rad(12°)씩 어긋나면 0.37 · `arms` 는 `scale=3.0` 이라 더 빨리 0 에 가까워짐
- `velocity`: 0.5 m/s 어긋나면 0.37 · `yaw` 도 같은 꼴(0.5 rad 에 0.37)
- `height`: 10 cm 어긋나면 0.37 · 20 cm 면 0.02 → 낮게 앉는 장면에서 서 있으면 거의 0 점

### 넘어짐의 기준도 reference 를 따라감 - TerminationsCfg 발췌

```python
# rl_shortcut/g1_env.py  (발췌)
time_out = DoneTerm(func=mdp.time_out, time_out=True)
tilted = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 0.8})
height_off = DoneTerm(func=height_off, params={"limit": 0.3})
```

- `height_off` = pelvis 가 **reference 보다** 0.3 m 넘게 높거나 낮으면 종료 · 높이를 고정해 두지 않음
- 그래서 0.31 m 까지 내려앉는 프레임에서는 낮은 것이 정상 · 그때 서 있으면 오히려 종료됨
- `tilted` = 몸이 0.8 rad(46°) 넘게 기울면 종료 · 시작은 RSI(클립의 아무 프레임 자세)라 앉은 자세도 처음부터 연습

### 보상 로그 읽는 법

```text
항 (만점)          걷기 2000 iteration    쿵푸 3000 iteration
joints   (5)       4.40                   3.13
arms     (2)       1.97                   1.04
velocity (2)       1.92                   1.83
yaw      (2)       1.98                   1.96
height   (2)       1.34                   1.20
```

- 학습 로그의 `Episode_Reward/joints` 등 = 항별 점수 × 가중치의 평균 → 가중치가 만점
- 쿵푸에서 많이 깎인 것 = `joints`(5 중 3.13) · `arms`(2 중 1.04): 자세를 끝까지 따라 하지는 못함
- `velocity` · `yaw` 는 거의 만점: 제자리에서 방향을 지키는 것은 쉬움 → 다음 절의 "3.13 / 5" 가 이 `joints` 값

## 4. 쿵푸 학습

### 터미널: 학습 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/train.py --task g1 --motion bruce_lee --headless
```

- 코드는 한 줄도 바꾸지 않음 · 3절의 보상 · 같은 관측 · 같은 PPO 설정에 reference 만 쿵푸
- 3000 iteration · 이 PC 에서 **43.6분** · 걷기(2000 it)보다 동작이 길고 다양해 더 오래 학습
- 수업에서는 학습을 시작해 두고 처음 몇 분의 로그 변화를 본 뒤 중단 → 다음 절은 받은 모델로 진행 (6절: `--checkpoint models/g1_bruce_lee.pt`)

### 실행 결과: 마지막 iteration

![train.py --task g1 --motion bruce_lee 마지막 로그](l10_t_train.png){width=1000}

- 걷기(자세 점수 4.40 / 5)보다 낮은 점수(3.13 / 5)
- 이유: 낮게 앉기 · 발차기처럼 균형을 잡기 어려운 자세가 많음

### 학습 곡선

![쿵푸 학습: 자세 보상과 에피소드 길이](l10_curve.png){width=1000}

- 250 iteration 쯤: 에피소드가 12초를 채움 (넘어지지 않게 됨)
- 그 뒤 3000 iteration 까지 자세 점수가 천천히 계속 상승
- 걷기보다 다듬기가 훨씬 긺

### 학습을 짧게 하면

![iteration 별 넘어짐과 관절 오차](l10_progress.png){width=1000}

- 500 iteration(약 7분)부터 거의 넘어지지 않음 · 자세 오차는 0.39 rad(23°)로 아직 큼
- 오차: 1000 it 0.31 → 2000 it 0.25 → 3000 it 0.20 rad 로 계속 감소

## 5. 쿵푸 정책으로 추론

### 터미널: 쿵푸 정책 + 쿵푸 reference

```bash
cd ~/rl_shortcut
source scripts/env.sh
python scripts/play.py --task g1 --motion bruce_lee
```

### 실행 결과: 화면

![쿵푸 정책 + 쿵푸 reference](l10_play_bruce_lee.png){width=1000}

### 실행 결과: 터미널

![play.py 출력: 쿵푸 reference, 그리고 걷기 reference](l10_t_play_bruce.png){width=1000}

- 쿵푸 reference: 64 대가 12초 동안 한 번도 넘어지지 않음
- 관절 오차 0.198 rad(11°)로 따라 함

### 네 경우 비교

![정책 × reference: 넘어짐과 관절 오차](l10_compare.png){width=1000}

- 각 정책은 **자기가 연습한 reference 에서만** 넘어지지 않음
- 쿵푸 정책도 걷기 reference 를 주면 12초 동안 967 번 넘어짐

### 네 경우 비교: 해석

- 관측의 reference 30개는 "무엇을 하라"는 명령처럼 보임 · 정책이 그 명령을 이해하는 범위는 학습 때 받아 본 명령까지
- 쿵푸 정책의 오차(0.198 rad) > 걷기 정책(0.074 rad)
- 더 어려운 동작은 더 오래 학습해도 완벽히 따라 하지는 못함

## 6. 학습을 못 했다면

### 강사가 배포한 모델 받기

- 학습이 중간에 끊기면 덜 학습된 모델이 `logs/` 에 남고 다음 단계가 그것을 사용 → 강사가 배포한 `g1_walk.pt` · `g1_bruce_lee.pt` 로 진행 (이 페이지 아래 댓글의 첨부 파일)
- 브라우저로 내려받으면 다운로드 폴더에 저장됨 (`~/Downloads` · 한글 Ubuntu 는 `~/다운로드`)
- 내려받을 수 없을 때: 저장소에 같은 모델 포함 → `--checkpoint checkpoints/g1_walk.pt` · `checkpoints/g1_bruce_lee.pt`

### 터미널: 받은 모델로 실행

```bash
cd ~/rl_shortcut
source scripts/env.sh
./scripts/get_model.sh g1_walk.pt
./scripts/get_model.sh g1_bruce_lee.pt
python scripts/play.py --task g1 --motion bruce_lee --checkpoint models/g1_walk.pt
python scripts/play.py --task g1 --motion bruce_lee --checkpoint models/g1_bruce_lee.pt
```

- `get_model.sh` = 다운로드 폴더의 파일을 작업 폴더의 `models/` 로 복사 (`~/rl_shortcut/models/g1_walk.pt`)
- 첫 명령 = 걷기 정책 + 쿵푸 reference (2절) · 둘째 명령 = 쿵푸 정책 + 쿵푸 reference (5절)
- 출력의 `[play] models/...` 로 어느 모델인지 확인

### 실행 결과: 받은 모델

![get_model.sh 와 받은 모델로 실행](l10_t_model.png){width=1000}

## 7. 정리

### 이 과정에서 한 것

![과정의 흐름 다시 보기](l10_summary.png){width=1000}

- 강화학습 환경은 언제나 같은 다섯 부분(행동 · 관측 · 이벤트 · 보상 · 종료) · 로봇이 바뀌어도 학습 코드(`train.py` · `play.py`)는 그대로
- GPU 물리로 로봇 수천 대를 동시에 → 실제 시간으로 며칠 걸릴 연습을 몇 분 ~ 수십 분에 끝냄
- 정책은 **연습한 것만 잘함** · 앞 과정의 "시연이 다양해야 처음 보는 큐브 자리에서도 성공"과 같이, 연습한 동작 · 상황의 범위 = 정책의 능력

### 더 해 볼 것

- `tools/convert_motion.py` 로 `openhe/g1-retargeted-motions` 의 다른 동작(춤 · 달리기 등)을 `.npz` 로 바꿔 `--motion` 으로 학습
- `convert_motion.py` 는 `joblib` 이 필요함 · 2026-12-12 이전에 설치한 PC 는 가상환경을 켠 채 `pip install joblib==1.6.0` 을 한 번 실행 (그 뒤의 `install.sh` 는 함께 설치함)
- Go2 에 거친 지형(Isaac Lab 의 `TerrainGeneratorCfg`)을 넣고 높이 지도 관측을 추가해 계단 오르기
- Isaac Lab 의 다른 예제: `python IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-Unitree-Go2-v0 --headless`
