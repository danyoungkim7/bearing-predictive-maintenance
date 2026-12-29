# Bearing Predictive Maintenance System

> 진동 센서 기반 설비 상태 모니터링, 이상 경보 및
> 잔여수명(RUL) 예측 시스템

FEMTO-ST 베어링 진동 데이터를 활용한 제조 AI 예지보전 프로젝트입니다.

수명 전체를 예측하는 기존 접근법의 한계를 분석하고,
이상 경보 이후에 잔여수명을 예측하는 조건부 추론 구조를 설계했습니다.

데이터 전처리, 모델 개발 및 검증부터
실시간 추론 엔진, FastAPI 백엔드,
Streamlit 산업용 모니터링 대시보드까지 구현했습니다.

이후 "경보를 기다리지 않고, 다음 정비까지 교체를 미뤄도 되는지"를
판단하는 후속 연구를 진행했습니다(3.7절).

## 1. Project Overview

| 항목 | 내용 |
|---|---|
| 데이터 | FEMTO-ST / IEEE PHM 2012 |
| 대상 설비 | 베어링 17개, 운전 조건 3종 |
| 원본 데이터 | 진동 측정 파일 24,889개 |
| 샘플링 주파수 | 25.6 kHz |
| 측정 간격 | 10초 |
| 상태 모니터링 | SAE 기반 Health Indicator |
| 이상 탐지 | 지속 조건 기반 RMS 경보 |
| 잔여수명 예측 | Histogram Gradient Boosting |
| 검증 방식 | Leave-One-Bearing-Out, XJTU-SY 독립 테스트 |
| 서비스 | FastAPI + Streamlit + Plotly, Docker Compose |
| 자동화 테스트 | 시스템·실험 75개, 정비 판단 연구 27개 통과 |

## 2. System Architecture

```mermaid
flowchart TD
    A[Raw Vibration CSV] --> B[Sensor Replay Simulator]
    B --> C[Signal Preprocessing]
    C --> D[Histogram and FFT]
    D --> E[SAE Health Indicator]
    D --> F[13 Vibration Features]
    F --> G[Baseline Normalization]
    G --> H[RMS Alarm Monitor]
    H --> I{Alarm Detected}
    I -->|No| J[Monitoring - RUL Unavailable]
    I -->|Yes| K[40-dimensional Features]
    K --> L[GBM RUL Prediction]
    E --> M[FastAPI]
    J --> M
    L --> M
    M --> N[Streamlit Dashboard]
```

과거 센서 데이터를 시간 순서대로 공급하는 재생형
프로토타입입니다. 실제 제조 설비와 연결된 서비스는 아닙니다.

## 3. Key Results

### 3.1 이상 경보 성능

| 지표 | 결과 |
|---|---:|
| 경보 탐지 | 12/17 (70.6%) |
| 기록 종료 10분 이상 전 경보 | 5/17 |
| 경보 선행 시간 중앙값 | 5.2분 |
| 미탐지 | 5/17 |

미탐지 베어링 5개는 모두 운전 조건 2에 해당합니다.

### 3.2 경보 이후 RUL 예측

경보가 발생한 동일한 12개 베어링의 경보 이후 구간을
대상으로 비교했습니다.

주 지표는 12개 베어링의 경보 이후 2,132개 시점 전체에 대한
평균 절대오차(Micro MAE)입니다. 경보가 발생하지 않은 5개 베어링은
RUL을 예측하지 않으므로 포함되지 않습니다.

| 모델 | 12개 Micro MAE | 10분 초과 과대예측 시점 비율 | 12개 Macro MAE (참고) |
|---|---:|---:|---:|
| 기존 수명 전체 예측 방식 | 29.9분 | 48.5% | 51.3분 |
| Alarm-age 기준선 | 41.4분 | 0% | 16.0분 |
| 항상 0 출력 | 41.5분 | 0% | 14.7분 |
| **최종 GBM** | **27.3분** | **3.2%** | 13.8분 |

- 최종 GBM은 Alarm-age 기준선 대비 Micro MAE를 33.9%, 기존 방식 대비 8.7% 줄였습니다.
- Alarm-age 기준선: 학습 베어링의 경보 후 수명 중앙값 − 경보 후 경과 시간 (진동 미사용)
- 기존 수명 전체 예측 방식: 수명 전체에 선형 RUL 정답, 운전 조건 혼합 정규화, 같은 경보 후 구간에서 재채점
- 12개 Macro MAE는 경보 후 2분 미만인 베어링 5개의 영향이 커서 "항상 0"과도 차이가 작으므로 주 지표로 쓰지 않습니다.
- 세부 분석: 경보 후 기록이 10분 이상 남은 5개 베어링에서는 Macro MAE가
  최종 GBM 24.2분, Alarm-age 33.5분, 기존 방식 35.5분이었습니다.
  이 집단은 실제 종료 시점을 알아야 고를 수 있으므로 사후 분석으로만 봅니다.
- 경보 후 구간이 긴 베어링에서 GBM은 남은 시간을 크게 짧게 예측하는 경향이 있습니다.
  과소예측도 지나치면 불필요한 설비 정지와 이른 교체 비용으로 이어집니다.

Macro MAE는 베어링별 MAE의 평균,
Micro MAE는 전체 측정 샘플의 MAE입니다.

경보 규칙 선정과 모델 개발 과정에서 17개 베어링의
결과를 참고했으므로 독립된 최종 테스트 결과는 아닙니다.

### 3.3 PHM 2012 Score

공식 학습 베어링 6개와 잘린 테스트 베어링 11개의
평가 구조를 적용했습니다.

| 모델 | 공식 RUL 기준 Score |
|---|---:|
| 경보 + GBM | 0.048 |
| Age-only | 0.043 |

11개 테스트 베어링 중 잘린 시점까지 경보가 발생한
베어링은 2개뿐이었습니다.

나머지는 평가를 위해 별도로 정의한 기본값을 사용했습니다.
최종 서비스에서는 경보 이전 RUL을 출력하지 않습니다.

Bearing1_4의 공식 RUL과 파일 수 기반 RUL 간 차이는
14번 노트북에서 별도로 비교했습니다.

### 3.4 연구 실험: CNN-LSTM, 특징 ablation, 운전조건 일반화 (17~20번)

배포 모델(GBM)과 별도로, 원본 CSV 양축 28개 특징으로 경보 이후 CNN-LSTM을 실험했습니다.
모든 실험은 평가 규칙을 실행 전에 노트북 첫 셀에 사전 등록하고, 테스트는 한 번만 실행했습니다.
평가는 경보가 울린 12개 베어링의 경보 이후 2,133개 시점, seed 3개 평균입니다.

| 실험 | 모델 | Micro MAE | 10분 초과 과대예측 |
|---|---|---:|---:|
| 17 | FPT 라벨 CNN-LSTM | 26.7분 | 20.8% |
| 18 | + 경보 후 경과 시간 입력, 분위수 출력 | **21.4분** | 11.3% |
| 참고 | 같은 28개 특징 GBM | 29.8분 | 2.7% |
| 참고 | 항상 50 출력 | 34.8분 | 0% |

18번은 사전 기준(과대예측 < 10%, 10~90% 구간 포함률 80%)을 충족하지 못해 **실패로 기록**했고,
배포 모델은 바꾸지 않았습니다. 짧게 끝나는 베어링 7개에서는 17번보다 나빠졌습니다(Macro 14.2분 → 24.6분).

**특징 그룹 ablation (19번, 18번 모델 기준, 판정 폭 ±2.5분)**

| 뺀 그룹 | Micro MAE | Δ | 판정 | Δ 베어링 bootstrap 95% |
|---|---:|---:|---|---|
| 없음 (28개) | 21.4분 | – | – | – |
| 시간 영역 (8개) | 21.1분 | −0.3 | 구분 불가 | [−11.7, +8.7] |
| 대역 에너지 (16개) | 30.5분 | +9.1 | 기여함 | [−1.7, +15.8] |
| 수직축 (14개) | 14.9분 | −6.5 | 빼는 편이 나았음 | [−16.2, +2.1] |
| 진동 특징 전부 (경과 시간만) | 34.4분 | +13.0 | 기여함 | [+3.5, +19.4] |

- 진동 특징은 경보 후 경과 시간 위에 정보를 더합니다. 그중 대역 에너지가 핵심입니다.
  대역 에너지를 빼면 경보 시점 예측과 실제 잔여수명의 순위 상관이 0.44에서 −0.07로 사라집니다.
- 수직축을 빼면 Micro MAE는 좋아졌지만 12개 중 7개 베어링은 나빠졌습니다. 경보 후 기록이 긴 2개 베어링의 개선이 시점 가중 평균을 지배한 결과입니다.
- 같은 seed로 다시 돌려도 CPU TensorFlow가 결정적이지 않아 Micro MAE가 0.8분 달라졌습니다. 베어링별 차이는 이보다 훨씬 큽니다.

**운전조건 간 일반화 (20번, 운전조건 하나를 통째로 빼는 LOCO)**

| 평가 | 28개 특징 | 수평축 14개 | 항상 50 | Alarm-age |
|---|---:|---:|---:|---:|
| LOBO (같은 조건 베어링이 학습에 있음) | 21.4분 | 14.9분 | 34.8분 | 41.3분 |
| LOCO (평가 조건을 학습에서 제외) | **39.0분** | 39.5분 | 34.8분 | 41.5분 |

- 사전 등록 판정: **일반화 저하**(+17.6분), **새 조건에서는 항상 50보다 나쁨**. 수평축만 쓰는 가설은 구분 불가(+0.5분)라 지지되지 않았습니다.
- 격차는 대부분 조건 1을 뺀 폴드에서 나옵니다. 이 폴드의 학습 베어링은 5개뿐이고, 경보 후 수명이 긴 베어링은 1개뿐입니다.
  그래서 모델이 조건 1의 긴 베어링(실제 100분 이상)에도 16분 이하를 예측합니다.
  격차에는 운전조건 차이와 학습 궤적 수 감소가 섞여 있습니다. 학습 베어링이 9~10개인 조건 2·3 폴드의 격차는 약 3분이었습니다.
- 운전조건 2는 경보가 2/7개 베어링에서만 울렸습니다. LOCO 결과는 경보가 울린 뒤만 평가하므로, 경보 없이 고장난 5개는 이 수치에 들어 있지 않습니다.

17~20번을 종합하면 오차의 큰 부분은 모델 구조보다 **서로 다른 고장 궤적 수, 특히 경보 후 수명이 긴 궤적 수**에서 오는 것으로 추정합니다.

### 3.5 독립 테스트: XJTU-SY (21번)

FEMTO에서 만든 경보 규칙과 모델을 하나도 바꾸지 않고, 다른 연구실의 XJTU-SY 15개 베어링(1분 간격, 운전조건 3종)에 한 번만 적용했습니다.
판정 기준은 데이터를 받기 전에 사전 등록했습니다. 각 측정은 FEMTO와 같은 길이(앞 0.1초)만 쓰고, 경과 시간과 RUL만 분 단위로 맞췄습니다.

| 항목 | 결과 |
|---|---|
| 경보 | 평가 가능 13개 중 **11개 경보**, 선행 시간 중앙값 50분 (측정이 짧은 2개는 평가 불가) |
| 배포 GBM RUL | Micro MAE 77.4분, "항상 8.3분" 기준선 75.4분 → **실패** |
| 18번 CNN-LSTM RUL | Micro MAE 72.1분 (기준선보다 4.3% 낮음, 사전 기준 10% 미달) → **실패** |

- 경보 규칙은 측정 간격이 6배 긴 다른 시험기 데이터에서도 동작했습니다.
- RUL은 일반화되지 않았습니다. XJTU-SY의 경보 후 수명은 0~263분(중앙값 50분)으로, FEMTO 학습 범위(중앙값 5분, 최대 110분)보다 깁니다.
  배포 GBM은 XJTU 전체에서 최대 36분까지만 예측해 긴 꼬리 3개에서 오차가 75~129분이었고, 짧은 꼬리 베어링에서는 오차 2~3분으로 맞았습니다.
- 두 모델 모두 경보 시점 예측과 실제 경보 후 수명의 순위 상관이 0에 가까웠습니다(GBM 0.10, CNN-LSTM −0.07).

README의 RUL 수치(27.3분, 21.4분)는 FEMTO 안에서만 성립합니다. 17~21번 결과를 종합하면, 다음 개선은 모델 구조보다 학습 데이터의 경보 후 수명 범위를 넓히는 것입니다.

### 3.6 경보 임계값 민감도 (22번, 사후 분석)

채택한 RMS 경보 규칙(이동 중앙값 10회, 10회 연속)에서 임계값만 1.2~4.0으로 바꿔 FEMTO와 XJTU-SY에서 다시 계산했습니다.
경보 규칙은 바꾸지 않았습니다. 정상·열화 정답이 없으므로 오경보는 대리 지표로 봅니다.
하나는 정상 기준 직후 110~169번째 측정에서 울린 경보(뒤에 60회 이상 기록이 남은 베어링만)이고, 다른 하나는 수명 30% 이전 경보입니다.
탐지 지연도 열화 시작 시점을 몰라 직접 잴 수 없어서, 경보 후 기록 종료까지의 선행 시간으로 대신합니다.

| 임계값 | FEMTO 탐지 | FEMTO 수명 30% 이전 경보 | XJTU-SY 탐지 | XJTU-SY 초기 구간 경보 |
|---:|---:|---:|---:|---:|
| 1.5 | 14/17 | 2 | 11/13 | 0/7 |
| **2.0 (채택)** | **12/17** | **0** | **11/13** | **0/7** |
| 2.5 | 8/17 | 0 | 10/13 | 0/7 |
| 3.0 | 5/17 | 0 | 10/13 | 0/7 |

- FEMTO에서는 1.6~2.3 사이에서 탐지 12~13개가 유지되고 이른 경보가 없습니다. 2.4부터 탐지가 빠르게 줄어듭니다. 채택한 2.0은 이 안정 구간 안에 있습니다.
- XJTU-SY는 1.4~3.0에서 탐지 10~11개로 임계값에 덜 민감합니다. 초기 구간 경보는 1.2~1.3에서 2건, 1.4에서 1건 생깁니다.
- 선행 시간 중앙값은 탐지된 베어링 구성에 따라 크게 출렁여서(FEMTO 2.4 → 2.5에서 5.1분 → 29.8분), "10분 이상 전 경보" 개수와 함께 읽어야 합니다.
- 초기 구간 경보를 "뒤에 60회 이상 기록이 남은 베어링"에서만 세는 조건은 첫 실행 결과를 본 뒤 추가했습니다. 수명이 170분보다 짧은 XJTU 베어링 4개에서는 이 구간이 곧 고장 직전이라, 정상 경보가 오경보로 세어졌기 때문입니다.

![alarm sweep](results/22_alarm_sweep/alarm_sweep.png)

### 3.7 정비 판단 연구: 다음 정비까지 미뤄도 되는가 (23번)

RMS 경보는 17개 중 12개에서만 울렸고, 그중 7개는 고장 10분 전을 넘겨 울렸습니다.
그래서 "고장까지 몇 분 남았는가" 대신 "10분 뒤 정비까지 미뤄도 되는가"를 매 시점 판단하는 문제로 바꿨습니다.
배포 시스템에는 넣지 않은 오프라인 실험입니다.

- 정비 연기율: 전체 시점 중 "미룸"으로 판단한 비율
- 고장 위험: 미룬 시점 중 10분 안에 고장 난 비율
- 성공 기준: 연기율 50% 이상이면서, 고장 위험이 항상 미룰 때의 절반 이하
- 모든 비율은 베어링마다 같은 비중으로 평균합니다.

**FEMTO 17개 (베어링을 하나씩 빼고 평가, 항상 미룰 때 위험 9.2%)**

| 방법 | 정비 연기율 | 고장 위험 |
|---|---:|---:|
| 기존 시스템 (RMS 경보 + GBM) | 96% | 8.1% |
| Logistic Regression (특징 38개) | 6% | 48.5% |
| FFT 특징 하나 (가장 크게 늘어난 대역) | 85% | 5.7% |

성공 기준(4.6% 이하)을 넘은 방법은 없었습니다. FFT 특징과 임계값은 평가 베어링을 뺀 16개에서 골랐습니다.

**학습하면 AUC가 떨어진 이유**

FFT 특징 하나로 Logistic Regression을 학습하자, 17개 베어링을 합친 AUC가 0.792에서 0.415로 떨어졌습니다.
베어링 하나씩 뺀 모델 17개는 학습 데이터의 고장 비율이 서로 달라 점수 기준도 달랐는데, 그 점수를 그대로 합친 것이 원인이었습니다.

| 점수 기준을 맞춘 방법 | 합친 AUC |
|---|---:|
| 보정 전 | 0.415 |
| 비교할 두 베어링을 모두 뺀 같은 모델로 채점 | 0.770 |
| 점수에서 학습 고장 비율의 영향을 제거 | 0.780 |
| 고장·정상을 반반으로 맞춰 재학습 | 0.566 |

0.780은 평가 방법을 바로잡은 값이며 모델 성능이 오른 것은 아닙니다.
특징 38개 모델에서는 같은 보정으로 하락분의 37%만 회복되어 다른 원인이 남아 있습니다.

**고장 10분 전에 신호가 있었는가**

7개 베어링은 고장 10분 전까지 RMS와 FFT에 뚜렷한 변화가 없었습니다.
특징을 만들면서 초기 충격 신호를 버렸는지 원본 파형의 포락선으로 확인했습니다.

- 고장 10~20분 전에 새로 잡힌 베어링은 7개 중 0개였습니다.
- 같은 파형에 인공 결함 충격을 넣으면 RMS가 5% 커지는 크기에서 5개, 10%에서 7개 모두 잡혔습니다.
- 10초마다 0.1초만 측정한 데이터이므로, 신호가 없었다고 확정할 수는 없습니다.

**외부 검증: XJTU-SY 13개 (항상 미룰 때 위험 27.6%)**

FEMTO에서 규칙과 임계값을 고정하고 XJTU-SY에 한 번만 적용했습니다.

| 방법 | 정비 연기율 | 고장 위험 | 위험비 |
|---|---:|---:|---:|
| 가동 시간 | 54% | 48.9% | 1.77 |
| **FFT 특징 하나 (주 검증)** | **40%** | **8.0%** | **0.29** |
| GBM (증가량 특징 19개) | 36% | 5.4% | 0.19 |

위험은 낮아졌지만 연기율이 50%에 못 미쳐 **실패**로 기록했습니다.
베어링이 13개뿐이고 FFT 위험비의 95% 구간도 0~0.79로 넓습니다.

규칙은 각 스크립트 맨 위에, 전체 수치는 `results/23_maintenance_decision/`에 있습니다.
결과를 본 뒤 추가한 분석은 파일 이름에 `posthoc`을 붙이거나 스크립트 설명에 적었습니다.

## 4. Engineering Challenges

### Challenge 01. 학습하지 않은 설비에서의 일반화 실패

CNN, LSTM, CNN-LSTM 및 DANN을 적용했지만,
새로운 베어링의 수명 예측 성능이 안정적으로 개선되지 않았습니다.
DANN 구현과 결과는 `09_domain_adaptation.ipynb`에 있습니다.

정상 구간의 진동 특징이 유사하더라도 실제 기록 수명은
베어링마다 크게 다르다는 문제를 확인했습니다.

이를 바탕으로 전체 수명 예측에서
이상 경보 이후의 조건부 RUL 예측으로 문제를 재정의했습니다.

### Challenge 02. 운전 조건별 정상 진동 수준 차이

서로 다른 회전속도와 하중에서 측정된 진동 특징을
통합 정규화하면 설비별 정상 상태 차이가
열화 신호로 해석될 수 있습니다.

각 베어링의 초기 측정 인덱스 10~109를
정상 추정 기준으로 사용하도록 변경했습니다.

추론 시 미래 측정값을 사용하지 않습니다.

### Challenge 03. 이상 경보와 상태 지표의 역할 분리

SAE, BOCPD, SPA 기반 열화 구간 분석 및
이상 경보 방식을 실험했습니다.

초기 구간에서 SAE 경보는 17개 베어링 중 2개(11.8%)가 울려
미리 정한 기준(10% 이하)을 넘었고, RMS 경보는 하나도 울리지 않았습니다.

그래서 경보는 RMS 지속 조건으로 하고,
SAE는 보조 상태 지표로만 남겼습니다.

### Challenge 04. 추가 정보와 모델 복잡도의 효과 검증

수평축과 수직축을 모두 사용하는 28개 특징 및
과거 베어링 수명 기반 사전 추정을 실험했습니다.

| 방식 | Macro MAE | Micro MAE |
|---|---:|---:|
| 기존 단축 특징 GBM | 13.8분 | 27.3분 |
| 양축 특징 GBM | 12.7분 | 29.4분 |
| 수명 사전 추정 | 108.7분 | 62.3분 |
| 사전 추정 + GBM 잔차 학습 | 41.6분 | 53.6분 |

양축 특징은 일부 지표를 개선했지만
전체 샘플 기준 오차가 증가했습니다.

수명 사전 추정은 경보 이후 구간에서
체계적인 과대예측을 발생시켰습니다.

모델 복잡도 증가가 안정적인 성능 향상으로 이어지지 않아
기존 GBM을 최종 배포 모델로 선정했습니다.

### Challenge 05. Training-Serving Skew 해결

배치 학습 환경과 실시간 추론 환경에서
동일한 특징을 사용했음에도 RUL 예측값이
일부 측정 시점에서 일치하지 않는 문제를 발견했습니다.

- 불일치: 660개 예측 중 48개
- 최대 예측 차이: 약 49.6초

입력 특징을 비교하여 이동평균 계산 과정에서 발생한
미세한 부동소수점 차이를 원인으로 확인했습니다.

실시간 추론의 이동평균 계산을
학습 환경과 동일한 pandas rolling 방식으로 통일했습니다.

수정 후 배치 및 실시간 추론 결과의 일치를 검증했습니다.

## 5. Final Inference Pipeline

### Signal Preprocessing

- 수평축 진동 신호 2,560개
- +/-20g clipping 및 200-bin histogram
- FFT 및 샘플별 스펙트럼 정규화

### Feature Engineering

- RMS, Kurtosis, Peak, Crest Factor
- Spectral Centroid
- 8개 주파수 대역 비율
- 총 13개 특징

최종 RMS는 원본 신호의 직접 계산값이 아니라
히스토그램 기반 근사값입니다.

### Health Monitoring

Stacked Autoencoder로 정상 추정 패턴을 학습하고,
히스토그램 복원 오차를 Health Indicator로 사용합니다.

HI는 보조 상태 지표이며 고장 확률이나
보정된 위험도를 의미하지 않습니다.

### Alarm Detection

초기 RMS 중앙값을 기준으로 정규화하고,
10개 측정값의 이동 중앙값이 임계값 2.0을
10회 연속 초과하면 경보를 발생시킵니다.

### RUL Prediction

경보 이후에만 40차원 특징으로 GBM 추론을 수행합니다.

- 현재 특징: 13개
- 최근 이동평균: 13개
- 최근 변화량: 13개
- 경보 이후 경과 시간: 1개

학습 타깃에는 log1p 변환을 적용했습니다.
잔여수명은 데이터 기록 종료까지 남은 시간으로 정의합니다.

## 6. Monitoring Dashboard

산업용 설비 모니터링을 고려한 다크 테마 대시보드입니다.

- 17개 설비 선택 및 독립적인 추론 세션 관리
- RPM 및 하중 정보 표시
- 진동 RMS, RMS Ratio, SAE HI(정상 구간 대비 배율) 실시간 시각화
- 경보 발생 시 RUL 예측 활성화, 재생 데이터 기준 실제 RUL을 함께 표시
- **RUL 모델 선택**: 검증 모드(시연 설비를 학습에서 뺀 LOBO 모델, 기본값) / 배포 모델
- **급등 감지(표시 전용)**: 순간 RMS가 정상의 4배 이상을 2회 연속 기록하면 주의 상태 표시
- 센서 데이터 자동 재생, 일시정지, 초기화
- FPT 및 주요 이벤트 이력 표시
- 경보 미발생 상태의 RUL 미출력
- 경보 없이 기록 종료 시 주의 메시지 표시

경보가 발생하지 않았다는 사실을
설비가 정상이라는 의미로 표시하지 않습니다.

급등 감지는 지속 조건 경보가 놓치는 급격한 고장(Bearing2_7 등)을
화면에서 "정상"처럼 보이지 않게 하려는 규칙입니다. 경보 확정·RUL 활성화·평가에는 쓰지 않습니다.
17개 베어링을 본 뒤 정한 탐색적 기준이며, 정상 구간 오탐 0건, 경보 미탐지 5개 중 4개를
기록 종료 0~1.2분 전에 표시합니다(정비 시간을 확보하는 조기 경보는 아님).

배포 모델은 시연 베어링을 학습에 사용했으므로, 기본 시연은 해당 베어링을 뺀
LOBO 모델로 추론합니다(`scripts/train_lobo_models.py`).
SAE HI는 보조 지표이며 LOBO 대상이 아닙니다.

## 7. Software Validation

### Automated Test Results

**시스템·실험(01~22번): 75 passed, 0 failed, 0 skipped**

| 검증 항목 | 테스트 수 |
|---|---:|
| RMS 경보 규칙 및 배치/온라인 일치 | 20 |
| 급등 감지 규칙 및 배치/온라인 일치 | 19 |
| 원본 CSV 및 전처리 일치 | 17 |
| API 기본 기능 · 잘못된 모델 모드 거부 | 2 |
| 추론 세션 독립성 | 1 |
| End-to-End 추론 (배포 모델) | 2 |
| End-to-End 추론 (LOBO 검증 모드) | 1 |
| PHM 평가 지표 | 3 |
| 특징 ablation · 운전조건 분리 실험 (19·20번) | 5 |
| XJTU-SY 독립 테스트 실험 (21번) | 3 |
| 경보 임계값 sweep (22번) | 2 |
| 합계 | 75 |

**정비 판단 연구(23번): 27 passed** (원본 데이터 없이 실행 가능)

- 17개 베어링에서 총 51개 원본 측정값의
  전처리 결과 일치 확인
- Bearing1_1 및 Bearing2_7의 전체 3,033개
  측정 시점에 대한 배치/실시간 추론 일치 확인
  (RMS·RUL 허용 오차 1e-8 이하, HI 상대 오차 1e-4 이하)
- LOBO 검증 모드의 실시간 RUL이 배치 LOBO 예측과 일치하는지 확인
- 경보 발생 및 미발생 시나리오 검증
- API 세션 생성, 삭제 및 독립성 검증

75개 테스트 환경: Windows, Python 3.11.9, pytest 9.2.0
(테스트를 5개 묶음으로 나눠 동시 실행, 약 3분 15초)

테스트 통과는 소프트웨어 동작의 검증이며,
예측 정확도 또는 실제 산업 현장 신뢰성을 보장하지 않습니다.

## 8. Repository Structure

```text
bearing-predictive-maintenance/
├── 01~07_*.ipynb
├── 08~09_*.ipynb              # 초기 탐색: CNN 사전학습, DANN (최종 모델 미채택)
├── 10~15_*.ipynb
├── 16_deployment_preparation.ipynb
├── 17~21_*.ipynb              # 연구 실험 (사전 등록, 3.4~3.5절)
├── src/
│   ├── config.py
│   ├── features.py
│   ├── alarm.py
│   ├── rul.py
│   ├── metrics.py
│   ├── preprocessing.py
│   ├── inference.py
│   ├── simulator.py
│   └── api.py
├── scripts/
│   ├── train_lobo_models.py
│   ├── fpt_cnn_lstm_lobo.py       # 17번
│   ├── fpt_cnn_lstm_quantile.py   # 18번
│   ├── feature_ablation.py        # 19번
│   ├── condition_split.py         # 20번
│   ├── xjtu.py                    # 21번
│   ├── alarm_threshold_sweep.py   # 22번
│   ├── maintenance_decision*.py   # 23번 정비 판단 연구
│   └── envelope_check.py          # 23번 포락선 분석
├── results/                       # 17~23번 결과
├── tests/
│   ├── test_alarm.py
│   ├── test_metrics.py
│   ├── test_feature_ablation.py
│   ├── test_xjtu.py
│   ├── test_alarm_sweep.py
│   ├── test_maintenance_*.py
│   ├── test_envelope_check.py
│   └── test_integration.py
├── dashboard.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-serve.txt         # Docker 서비스 이미지용
└── README.md
```

### Notebook Roadmap

| 번호 | 내용 |
|---|---|
| 01 | 데이터 탐색 및 RMS 분석 |
| 02 | 통계 기반 FPT 탐지 |
| 03~04 | 다중 특징 추출 및 열화 추세 분석 |
| 05 | FPT 기반 CNN-LSTM |
| 06 | Histogram 및 FFT 전처리 |
| 07 | SAE, BOCPD, SPA 열화 분석 |
| 08 | CNN 기반 RUL 사전학습 (초기 탐색, 최종 모델 미채택) |
| 09 | DANN 도메인 적응 및 온라인 증분학습 (초기 탐색, 최종 모델 미채택) |
| 10 | 열화 단계 분류 |
| 11 | RMS CNN-LSTM |
| 12 | 조건부 RUL 문제 재정의 및 GBM |
| 13 | SAE 기반 경보 검증 |
| 14 | PHM 2012 Score |
| 15 | 양축 특징 및 과거 수명 결합 실험 |
| 16 | 최종 모델 저장, 실시간 추론 및 서비스 구현 |
| 17 | FPT 라벨 CNN-LSTM vs MAX_RUL=50 |
| 18 | 경보 후 경과 시간 입력 + 분위수 CNN-LSTM |
| 19 | 특징 그룹 ablation |
| 20 | 운전조건 간 일반화 (LOCO) |
| 21 | XJTU-SY 독립 테스트 |
| 22 | 경보 임계값 민감도 (스크립트, 사후 분석) |
| 23 | 정비 판단 연구: 고장 위험 예측, 평가 방법 점검, 포락선 분석, XJTU-SY 검증 (스크립트) |

## 9. Getting Started

### Environment

Python 3.11 / Windows 기준

```cmd
git clone https://github.com/danyoungkim7/bearing-predictive-maintenance.git
cd bearing-predictive-maintenance
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Dataset and Model Preparation

원본 FEMTO-ST 데이터는 `data/FEMTOBearingDataSet/`에
배치합니다. 상세 데이터 경로는 `src/config.py`를 따릅니다.

1. 06번 노트북에서 학습용 Histogram 및 FFT 데이터 생성
2. 12번 노트북에서 최종 RUL 구조 및 평가 결과 확인
3. 16번 노트북의 최종 GBM 및 SAE 학습 셀 실행
4. 대시보드 검증 모드용 LOBO 모델 생성: `python -m scripts.train_lobo_models`

배포 모델 파일:

```text
checkpoints/final/
├── final_rul_gbm.joblib
├── lobo_rul_gbm.joblib   # 선택: 없으면 대시보드는 배포 모델만 표시
└── final_sae.pt
```

원본 데이터와 학습된 모델은 Git 저장소에 포함되지 않습니다.

16번 노트북에는 `src/`와 `dashboard.py`를 작성하는 셀이 포함되어
있으므로 전체 셀을 일괄 실행하지 않습니다.

### Reproduce Experiments

17~23번 실험은 먼저 15번 노트북의 34-2절까지 실행해
양축 특징(`data/processed/raw_dual_axis_v1/`)을 만들어야 합니다.
모든 명령은 프로젝트 루트에서 실행합니다.

| 번호 | 명령 | 추가로 필요한 것 |
|---|---|---|
| 17 | `python -m scripts.fpt_cnn_lstm_lobo {fpt\|max50} {seed}` | |
| 18 | `python -m scripts.fpt_cnn_lstm_quantile {seed}` | |
| 19 | `python -m scripts.feature_ablation {variant} {seed}` | |
| 20 | `python -m scripts.condition_split {full\|h14} {seed}` | |
| 21 | `python -m scripts.xjtu features` → `gbm` → `cnn {seed}` | XJTU-SY 원본, 배포 GBM |
| 22 | `python -m scripts.alarm_threshold_sweep` | 06번 산출물, 21번 특징(선택) |
| 23 | `python -m scripts.maintenance_decision exp01` → `exp02` | 06번 산출물 |

XJTU-SY는 [공식 저장소](https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets)의 안내에 따라 받아
`data/XJTU-SY_Bearing_Datasets/`에 풉니다.
23번의 나머지 스크립트는 `exp01`, `exp02`의 중간 결과를 사용하며, 실행 방법은 각 파일 맨 위에 있습니다.

### Run with Docker Compose

`data/FEMTOBearingDataSet/`와 `checkpoints/final/`이 준비되어 있으면 한 줄로 API와 대시보드를 함께 띄웁니다.
코드만 이미지에 들어가고, 데이터와 모델은 읽기 전용으로 연결됩니다 (이미지 약 2.4GB, 첫 빌드 약 4분).

```cmd
docker compose up --build
```

- Dashboard: http://localhost:8501
- API Documentation: http://localhost:8000/docs
- 8000번이나 8501번 포트를 다른 컨테이너가 쓰고 있으면 API가 시작되지 않습니다. 그 컨테이너를 멈추거나 `docker-compose.yml`의 `ports` 왼쪽 숫자(호스트 포트)를 바꾸면 됩니다.
- 종료: `docker compose down`

### Run FastAPI

첫 번째 터미널:

```cmd
.venv\Scripts\activate
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

API Documentation: http://127.0.0.1:8000/docs

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | 모델 상태 확인 |
| GET | /bearings | 설비 목록 |
| POST | /sessions | 추론 세션 생성 |
| POST | /sessions/{id}/step | 순차 추론 |
| DELETE | /sessions/{id} | 세션 삭제 |

### Run Dashboard

두 번째 터미널:

```cmd
.venv\Scripts\activate
python -m streamlit run dashboard.py --theme.base dark --theme.primaryColor "#38BDF8" --theme.backgroundColor "#0B1120" --theme.secondaryBackgroundColor "#111827" --theme.textColor "#E2E8F0"
```

Dashboard: http://localhost:8501

### Run Tests

```cmd
python -m pytest tests -v -rs
```

데이터 및 모델이 없는 환경에서는 일부 테스트가
건너뛰어질 수 있습니다.

## 10. Limitations and Future Work

- XJTU-SY 독립 테스트(21번)에서 경보는 13개 중 11개가 울렸지만, RUL은 두 모델 모두 기준선을 넘지 못했습니다.
  추정 원인은 학습 데이터(FEMTO)와 외부 데이터의 경보 후 수명 분포 차이입니다.
- 학습에 없던 운전조건에서는 경보 이후 RUL 예측이 "항상 50" 기준선보다 나빴습니다(20번 LOCO 39.0분 vs 34.8분).
- 17개 중 5개 베어링에서 RMS 경보가 발생하지 않았습니다.
- 탐지된 12개 중 7개는 기록 종료 10분 이내에 경보가 발생했습니다.
- 경보 후 구간이 긴 베어링에서 RUL을 크게 짧게 예측하고 감소가 정체되는 문제가 남아 있습니다.
- 일부 베어링은 기록 종료가 실제 물리적 고장인지 불분명합니다.
- 최종 모델은 수평축 히스토그램 및 정규화 FFT를 사용합니다.
- 추론 세션은 메모리에 저장되며 영구 저장 구조는 없습니다.
- 정비 판단 연구의 FFT 규칙은 외부 데이터에서 연기율 40%로 목표(50%)에 못 미쳐 배포하지 않았습니다.
- 실시간 추론의 이력 기반 이동평균 연산 최적화가 필요합니다.
- Docker Compose로 로컬 실행은 확인했습니다. 실제 센서 연동과 운영 환경 검증은 후속 과제입니다.

본 프로젝트는 제조 AI 예지보전의 연구 및
서비스 구현을 위한 프로토타입이며,
실제 산업 설비의 정비 판단에 사용할 수준으로
검증된 시스템은 아닙니다.

## 11. Tech Stack

- Language: Python
- Data Processing: NumPy, pandas, SciPy
- Machine Learning: scikit-learn
- Deep Learning: PyTorch, TensorFlow/Keras
- Backend: FastAPI, Uvicorn
- Deployment: Docker, Docker Compose
- Dashboard: Streamlit, Plotly
- Testing: pytest
- Development: Jupyter, Git, GitHub
