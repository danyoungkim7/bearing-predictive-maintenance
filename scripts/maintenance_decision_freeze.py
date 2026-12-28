"""23번 실험: 외부 검증(EXP 06)에 쓸 최종 규칙 세 가지를 FEMTO 17개로 고정한다. XJTU의 특징 파일은 읽지 않는다.

공통: 점수가 클수록 안전, 점수 >= 임계값이면 미룸. T=10분. 임계값은 FEMTO에서 "미룸의 위험 <= 원래 위험의 0.5배"를
지키며 가장 많이 미루는 값(EXP 02와 같은 pick_threshold).
- 가동 시간 : 점수 = -(측정 횟수). 진동을 보지 않는 기준선.
- FFT 규칙  : 점수 = -growth_band_max. 후보 6개 중 FEMTO 17개에서 통합 AUC가 가장 높은 신호(EXP 07의 select_signal과 같은 방법).
- 증가량 GBM: 증가량 입력 19개로 17개 전체를 학습. 임계값은 LOBO 점수(16개 모델)를 최종 17개 모델의 눈금으로
              옮긴 뒤(EXP 08 수식) 고른다.
XJTU의 고장 비율은 어디에도 쓰지 않는다.

실행: python -m scripts.maintenance_decision_freeze
결과: results/23_maintenance_decision/exp06_frozen_rules.json, exp06_design_numbers.csv
"""
import json
import pickle

import numpy as np
import pandas as pd

from scripts.maintenance_decision import LIMITS, OUT, RAW28, load_all, pick_threshold
from scripts.maintenance_decision_diagnose import fft_candidates, select_signal
from scripts.maintenance_decision_loss import CACHE
from scripts.maintenance_decision_prior import failure_share, logit, prior
from src.config import BASE_END, BEARINGS, ROOT

T, LIMIT = 10, LIMITS[0]


def threshold(score, left):
    s = np.concatenate([score[b] for b in BEARINGS])
    y = np.concatenate([left[b] <= T for b in BEARINGS]).astype(float)
    w = np.concatenate([np.full(len(left[b]), 1 / len(left[b])) for b in BEARINGS])
    t = pick_threshold(s, y, w, LIMIT)
    post = s >= t
    return float(t), {'postponed': float(np.average(post, weights=w)), 'risk': float(np.average(y[post], weights=w[post])) if post.any() else None}


def femto_rules():
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    share = failure_share(left, T)
    name = select_signal({b: fft_candidates(pd.read_csv(RAW28 / f'{b}.csv')) for b in BEARINGS}, left, ())[0]
    e7 = pickle.load(open(CACHE / 'exp07.pkl', 'rb'))['scores']['3 GBM, 증가']
    gbm = {b: e7[(b,)][b] + logit(prior(share, (b,))) - logit(prior(share, ())) for b in BEARINGS}
    scores = {'가동 시간': {b: -(BASE_END + np.arange(len(left[b]))).astype(float) for b in BEARINGS},
              'FFT 규칙': {b: -data[b]['X']['growth_band_max'].to_numpy() for b in BEARINGS}, '증가량 GBM': gbm}
    out = {'selected_fft_signal': name, 'femto_failure_share_17': prior(share, ())}
    for n, s in scores.items():
        t, fit = threshold(s, left)
        out[n] = {'postpone_if_score_at_least': t, 'femto_fit_not_performance': fit}
    out['FFT 규칙']['band_growth_ratio_at_threshold'] = float(np.exp(-out['FFT 규칙']['postpone_if_score_at_least']))
    return out


def lengths_only():
    """이미 공개한 21번 결과에 적힌 측정 횟수만으로 판단 시점과 원래 위험을 센다. 신호값은 읽지 않는다."""
    g = json.load(open(ROOT / 'results' / '21_xjtu' / 'gbm.json'))
    rows = []
    for b, v in g.items():
        if v['evaluable']:
            left = np.arange(v['n'] - BASE_END)[::-1]                 # 1분 간격
            rows.append({'bearing': b, 'measurements': v['n'], 'decisions': len(left), 'baseline_share_of_life': 100 / v['n'],
                         **{f'failure_share_T{t}': (left <= t).mean() for t in (10, 30, 60)}})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    r, d = femto_rules(), lengths_only()
    json.dump(r, open(OUT / 'exp06_frozen_rules.json', 'w'), ensure_ascii=False, indent=2)
    d.to_csv(OUT / 'exp06_design_numbers.csv', index=False)
    print(json.dumps(r, ensure_ascii=False, indent=2))
    print(d.round(3).to_string(), '\n', d.mean(numeric_only=True).round(3).to_string())
