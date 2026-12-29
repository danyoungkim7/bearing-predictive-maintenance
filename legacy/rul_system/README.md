# 예전 시스템: 경보 이후 잔여수명 예측

2026년 12월까지 쓰던 시스템입니다. "고장까지 몇 분 남았는가"를 보여주는 화면은 외부 데이터(XJTU-SY)에서 맞지 않아
더 쓰지 않습니다. 지금 시스템은 저장소 첫 화면의 README에 있습니다.

지우지 않고 남긴 이유는 배치·실시간 불일치를 발견하고 고친 기록이기 때문입니다.

- 발견과 원인 확인: `16_deployment_preparation.ipynb`
- 고친 뒤의 코드: `inference.py`, 일치 테스트: `test_integration.py`
- 다시 만들어 보기: `python -m scripts.legacy_skew_repro`

실행 (프로젝트 루트, `checkpoints/final/` 모델 필요):

```cmd
docker compose -f legacy/rul_system/docker-compose.yml up --build
python -m pytest legacy/rul_system
```

아래는 당시 README의 설명입니다.

## 구조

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

## 추론 과정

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

## 화면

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

## 당시 테스트 결과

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

