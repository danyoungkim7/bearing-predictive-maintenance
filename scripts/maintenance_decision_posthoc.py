"""23번 실험의 사후 원인 분석 (탐색용). 주 결과를 본 뒤 만들었으므로 가설 판정에는 쓰지 않는다.

질문: 학습 모델이 거의 미루지 못한 이유가 "가동 시간" 입력과 수명이 짧은 Bearing2_7 때문인가?
- 가동 시간을 뺀 입력 37개로 01-C 선형과 02 선형을 다시 학습한다.
- 가동 시간은 그대로 두고 Bearing2_7을 학습과 평가에서 모두 빼 본다.

EXP 03 사후 분석 (exp03): 임계값을 미리 정해 두면 Bearing2_7 하나에 덜 끌려가는가?
- C(일반 학습 + 고정 임계값)를 17개로 했을 때와 Bearing2_7을 뺐을 때 비교하고, 고장 확률의 분포를 본다.

실행: python -m scripts.maintenance_decision_posthoc [exp03]
결과: results/23_maintenance_decision/posthoc_T10.csv, posthoc_exp03_T10.csv
"""
import sys

import numpy as np
import pandas as pd

from scripts.maintenance_decision import (ALPHAS, OUT, auc, bootstrap, choose_alpha, decide, load_all, make_linear,
                                          nested_oof, per_bearing, signal_scores, simulate, summarize)

T, LIMIT = 10, 0.5


def main():
    full = load_all()
    no_age = {b: {'X': d['X'].drop(columns='age'), 'left': d['left']} for b, d in full.items()}
    variants = {'원래 입력': full, '가동 시간 제외': no_age,
                'Bearing2_7 제외': {b: d for b, d in full.items() if b != 'Bearing2_7'},
                '둘 다 제외': {b: d for b, d in no_age.items() if b != 'Bearing2_7'}}
    rows = []
    for v, data in variants.items():
        scores = {'FFT 최대 대역 증가': signal_scores(data, 'growth_band_max')}
        for name, target in (('01-C 새 RUL (선형)', 'rul'), ('02 위험 직접 (선형)', T)):
            preds = {a: nested_oof(make_linear(data, target, a), list(data), n_jobs=3) for a in ALPHAS}
            scores[name] = choose_alpha(preds, data, target)[:2]
        Ms = {}
        for name, (o, i) in scores.items():
            post, _ = decide(o, i, data, T, LIMIT)
            Ms[name] = per_bearing(post, data, T)
            ci = bootstrap(Ms[name])
            rows.append({'variant': v, 'model': name, 'auc': auc(o, data, T), **summarize(Ms[name]),
                         **simulate(post, data, T), 'risk_ratio_ci': ci['risk_ratio'], 'cost_ci': ci['cost']})
        d = bootstrap(Ms['02 위험 직접 (선형)'], Ms['01-C 새 RUL (선형)'])
        rows[-1]['postponed_minus_01C_ci'], rows[-1]['cost_minus_01C_ci'] = d['postponed'], d['cost']
        d = bootstrap(Ms['02 위험 직접 (선형)'], Ms['FFT 최대 대역 증가'])
        rows[-1]['cost_minus_fft_ci'] = d['cost']
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'posthoc_T10.csv', index=False)
    print(out[['variant', 'model', 'auc', 'postponed', 'risk', 'risk_ratio', 'cost', 'missed', 'late', 'wasted_life']]
          .round(3).to_string())
    print(out.filter(like='minus').dropna().to_string())


def exp03():
    from scripts.maintenance_decision_loss import safe_cut, weighted_gbm, weighted_linear
    full = load_all()
    rows = []
    for v, data in {'17개': full, 'Bearing2_7 제외': {b: d for b, d in full.items() if b != 'Bearing2_7'}}.items():
        for kind, s in (('선형', weighted_linear(data, T, 1, 3)[0]), ('GBM', weighted_gbm(data, T, 1, 3))):
            far = np.concatenate([1 / (1 + np.exp(s[b][data[b]['left'] > 60])) for b in s])   # 고장이 60분 넘게 남은 시점
            for w in (20, 10):
                post = {b: s[b] >= safe_cut(w) for b in s}
                rows.append({'variant': v, 'model': f'C 임계값 {w}배 ({kind})', **summarize(per_bearing(post, data, T)),
                             **simulate(post, data, T), 'p_far_q10': np.quantile(far, .1),
                             'p_far_median': np.median(far), 'p_far_q90': np.quantile(far, .9)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / 'posthoc_exp03_T10.csv', index=False)
    print(out.round(3).drop(columns=['false_alarm', 'prevented']).to_string())


if __name__ == '__main__':
    exp03() if sys.argv[1:] == ['exp03'] else main()
