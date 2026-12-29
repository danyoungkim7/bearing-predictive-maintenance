"""23번 실험 EXP 05: 확률 보정과 판단 보류. EXP 04(SAE)보다 먼저 한다.

순서를 바꾼 이유: EXP 03에서 모델의 고장 확률이 실제와 달라 고정 임계값이 제대로 작동하지 않았다.
아래 규칙은 실행 전에 고정했다. 문제, 입력, 채점, 17개 베어링은 scripts/maintenance_decision.py와 같다.
모델은 새로 학습하지 않고 EXP 02의 저장된 예측(선형 = 주, GBM = 보조)과 FFT 신호(보조)를 쓴다.

1. 보정 (시그모이드): 평가 베어링 b마다, 나머지 16개의 중첩 예측(그 베어링을 학습하지 않은 모델의 예측)에
   p = sigmoid(-(a x 점수 + c))를 베어링마다 같은 무게로 맞춘다. a < 0이면 신호가 없다고 보고 평균 위험으로 둔다.
2. 판단: p <= 4.8%(1/21)면 미룸, p > 50%면 교체, 그 사이는 보류.
3. 보류 추가 규칙: 2에서 "미룸"이어도 아래 중 하나면 보류한다.
   - 낯섦   : 입력 38개에서 학습 베어링까지의 거리(5번째 이웃)가, 학습 베어링끼리 잰 거리의 95% 분위수보다 크다.
   - 불일치 : 학습 베어링을 하나씩 더 뺀 16개 모델 중 하나라도 p > 4.8%라고 답한다 (FFT에는 적용하지 않음).
채점에서 보류는 교체와 같은 비용이다.

판정 (T=10, 선형)
- H5: 보정 + 보류가 보정만 한 것보다, 늦게 변한 7개 베어링의 마지막 T분 중 "미룸" 비율을 줄이고
      미룸의 위험비 차이의 95% 구간이 0보다 작으면 지지. 아무 때나 보류해도 미룸은 줄기 때문에
      위험비까지 줄어야 한다(무작위 보류는 위험비를 바꾸지 않는다).
- 성공 기준은 그대로: 위험비 <= 0.5 그리고 미룬 비율 >= 50%.

실행: python -m scripts.maintenance_decision_abstain [T ...]
결과: results/23_maintenance_decision/exp05_*.csv
"""
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from scripts.maintenance_decision import (HORIZONS, OUT, bearing_weights, bootstrap, load_all, per_bearing,
                                          signal_scores, simulate, summarize)
from scripts.maintenance_decision_loss import CACHE

P_LOW, P_HIGH = 1 / 21, 0.5
LATE = ['Bearing1_5', 'Bearing1_6', 'Bearing2_3', 'Bearing2_4', 'Bearing2_6', 'Bearing2_7', 'Bearing3_1']
K, QUANTILE, STRIDE = 5, 0.95, 6


def fit_sigmoid(score, fail, w):
    """점수(클수록 안전) → 고장 확률 함수."""
    base = np.average(fail, weights=w)
    m = LogisticRegression(C=1e6, max_iter=5000).fit(score[:, None], fail, sample_weight=w * len(w) / w.sum())
    if m.coef_[0, 0] > 0:                                      # 점수가 클수록 위험하다고 나오면 신호 없음으로 본다
        return lambda s: np.full(len(s), base)
    return lambda s: m.predict_proba(np.asarray(s)[:, None])[:, 1]


def novelty(data):
    """{b: 낯선 시점 여부}. 기준은 학습 베어링끼리만 정한다."""
    Z = {b: d['X'].to_numpy().clip(-8, 8) for b, d in data.items()}
    out = {}
    for b in data:
        train = [c for c in data if c != b]
        sc = StandardScaler().fit(np.vstack([Z[c] for c in train]))
        S = {c: sc.transform(Z[c][::STRIDE]) for c in train}
        dist, w = [], []
        for c in train:
            nn = NearestNeighbors(n_neighbors=K).fit(np.vstack([S[o] for o in train if o != c]))
            d = nn.kneighbors(S[c])[0][:, -1]
            dist.append(d)
            w.append(np.full(len(d), 1 / len(d)))
        dist, w = np.concatenate(dist), np.concatenate(w)
        o = np.argsort(dist)
        cut = dist[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), QUANTILE)]
        nn = NearestNeighbors(n_neighbors=K).fit(np.vstack(list(S.values())))
        out[b] = nn.kneighbors(sc.transform(Z[b]))[0][:, -1] > cut
    return out


def calibrate(outer, inner, data, T):
    """보정된 확률 p[b]와, 학습 베어링을 하나씩 더 뺀 모델들의 최대 확률 pmax[b]."""
    p, pmax = {}, {}
    for b in outer:
        cs = list(inner[b])
        y = np.concatenate([data[c]['left'] <= T for c in cs]).astype(int)
        f = fit_sigmoid(np.concatenate([inner[b][c] for c in cs]), y, bearing_weights([inner[b][c] for c in cs]))
        p[b] = f(outer[b])
        pmax[b] = np.max([f(inner[c][b]) for c in cs], axis=0)
    return p, pmax


def log_loss(p, data, T):
    e = []
    for b in p:
        q = np.clip(p[b], 1e-6, 1 - 1e-6)
        e.append(-np.where(data[b]['left'] <= T, np.log(q), np.log(1 - q)).mean())
    return float(np.mean(e))


def main(horizons):
    data = load_all()
    strange = novelty(data)
    rows, bear, diffs = [], [], []
    for T in horizons:
        saved, _ = pickle.load(open(CACHE / f'exp02_T{T}.pkl', 'rb'))
        src = {'선형': saved['02 위험 직접 (선형)'], 'GBM': saved['02 위험 직접 (GBM)'],
               'FFT': signal_scores(data, 'growth_band_max')}
        for tag, (outer, inner) in src.items():
            p, pmax = calibrate(outer, inner, data, T)
            base = {b: p[b] <= P_LOW for b in p}
            pol = {'보정': base, '보정 + 낯섦 보류': {b: base[b] & ~strange[b] for b in p}}
            probs = {'보정': p, '보정 + 낯섦 보류': p}
            if tag != 'FFT':
                raw = {b: 1 / (1 + np.exp(outer[b])) for b in outer}
                pol = {'보정 전': {b: raw[b] <= P_LOW for b in p}, **pol,
                       '보정 + 불일치 보류': {b: base[b] & (pmax[b] <= P_LOW) for b in p},
                       '보정 + 보류(둘 다)': {b: base[b] & (pmax[b] <= P_LOW) & ~strange[b] for b in p}}
                probs = {'보정 전': raw, **{k: p for k in pol if k != '보정 전'}}
            M = {k: per_bearing(v, data, T) for k, v in pol.items()}
            for k, post in pol.items():
                q, ci = probs[k], bootstrap(M[k])
                far = np.concatenate([q[b][data[b]['left'] > 60] for b in q])
                near = np.concatenate([q[b][data[b]['left'] <= T] for b in q])
                late = np.mean([post[b][data[b]['left'] <= T].mean() for b in LATE])
                abst = np.mean([(~post[b] & (q[b] <= P_HIGH)).mean() for b in q])
                rows.append({'T': T, 'model': tag, 'policy': k, **summarize(M[k]), **simulate(post, data, T),
                             'abstained': abst, 'late7_wrong_postpone': late, 'log_loss': log_loss(q, data, T),
                             'p_far_median': np.median(far), 'p_near_median': np.median(near),
                             **{f'{m}_ci': v for m, v in ci.items()}})
                bear += [{'T': T, 'model': tag, 'policy': k, 'bearing': b, 'postponed': m[0],
                          'missed_share': m[1] / m[3], 'novel_share': strange[b].mean()} for b, m in zip(post, M[k])]
            for k in pol:
                if k not in ('보정 전', '보정'):
                    a, c, ci = summarize(M[k]), summarize(M['보정']), bootstrap(M[k], M['보정'])
                    diffs.append({'T': T, 'model': tag, 'a': k, 'b': '보정', **{m: a[m] - c[m] for m in ci},
                                  **{f'{m}_ci': v for m, v in ci.items()}})
    pd.DataFrame(rows).to_csv(OUT / 'exp05_summary.csv', index=False)
    pd.DataFrame(bear).to_csv(OUT / 'exp05_by_bearing.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / 'exp05_diffs.csv', index=False)


if __name__ == '__main__':
    main(tuple(int(t) for t in sys.argv[1:]) or HORIZONS)
