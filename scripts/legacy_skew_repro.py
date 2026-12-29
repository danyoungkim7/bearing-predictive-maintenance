"""예전 잔여수명 시스템의 배치·실시간 불일치를 다시 만들어 본다 (재현. 새 시스템에서 생긴 문제가 아니다).

2026년 12월에 처음 발견했을 때: Bearing1_1의 경보 이후 예측 660개 중 48개가 다르고 최대 차이는 49.6초 (16번 노트북, Windows).
원인: 입력 40개 중 "최근 10회 평균"을 배치는 pandas rolling, 실시간은 NumPy mean으로 계산했다.
여기서는 같은 배포 GBM과 같은 특징에 두 계산법을 각각 넣어 비교한다. 다른 개수는 실행 환경에 따라 조금 달라질 수 있다.

실행: python -m scripts.legacy_skew_repro   (checkpoints/final/final_rul_gbm.joblib, 06번 산출물 필요)
결과: results/24_decision_system/legacy_skew.json, legacy_skew.csv
"""
import json
import platform

import joblib
import numpy as np
import pandas as pd

from src.alarm import detect_fpt_rms
from src.config import INTERVAL_MIN, RESULTS_PATH, ROOT
from src.features import extract_features, normalize_by_own_baseline
from src.rul import build_post_features, predict_gbm

OUT = RESULTS_PATH / '24_decision_system'
GROUPS = {'현재값 13개': slice(0, 13), '최근 10회 평균 13개': slice(13, 26), '최근 10회 변화량 13개': slice(26, 39),
          '경보 후 시간 1개': slice(39, 40)}


def numpy_inputs(norm, fpt):
    """수정 전 실시간 코드의 계산법: 최근 10개를 잘라 NumPy로 평균을 낸다."""
    a = norm.to_numpy()
    return np.array([np.concatenate([a[t], a[t - 9:t + 1].mean(axis=0), (a[t] - a[t - 10]) / 10, [t - fpt]])
                     for t in range(fpt, len(a))])


def reproduce(bearing='Bearing1_1'):
    gbm = joblib.load(ROOT / 'checkpoints' / 'final' / 'final_rul_gbm.joblib')['model']
    df = extract_features(bearing)
    fpt = detect_fpt_rms(df['rms'])
    norm = normalize_by_own_baseline(df)
    batch, _, _ = build_post_features(norm, fpt)
    online = numpy_inputs(norm, fpt)
    t = pd.DataFrame({'index': np.arange(fpt, len(df)), 'batch_min': predict_gbm(gbm, batch) * INTERVAL_MIN,
                      'online_min': predict_gbm(gbm, online) * INTERVAL_MIN})
    t['diff_sec'] = (t['online_min'] - t['batch_min']) * 60
    gap = np.abs(batch - online)
    summary = {'bearing': bearing, 'system': platform.system(), 'predictions': len(t),
               'mismatched': int((t['diff_sec'] != 0).sum()), 'max_diff_sec': float(t['diff_sec'].abs().max()),
               'original_run': {'system': 'Windows', 'predictions': 660, 'mismatched': 48, 'max_diff_sec': 49.6},
               'inputs': {k: {'max_diff': float(gap[:, s].max()), 'mismatched_values': int((gap[:, s] > 0).sum())}
                          for k, s in GROUPS.items()}}
    return summary, t


if __name__ == '__main__':
    summary, table = reproduce()
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / 'legacy_skew.csv', index=False)
    json.dump(summary, open(OUT / 'legacy_skew.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
