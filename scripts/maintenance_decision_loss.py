"""23번 실험 EXP 03: 벌점 학습(B)과 임계값 조정(C)을 나눠 본다.

설계서(2026-12-28 확정)의 규칙이며 실행 전에 고정했다. 문제, 입력, 채점은 scripts/maintenance_decision.py와 같다.

방법 (교체를 권하는 기준은 미리 정한 값이고, 학습 베어링에서 고르지 않는다)
- A    : 일반 BCE, 고장 확률 > 50%면 교체
- B w배 : 놓친 고장에 w배 벌점을 준 BCE, 모델 출력 > 50%면 교체
- C w배 : A와 같은 모델, 고장 확률 > 1/(1+w)이면 교체 (20배 = 4.8%, 10배 = 9.1%)
주 비교(H3)는 T=10, 20배, 로지스틱 회귀의 B - C다. 10배, GBM, T=30·60은 보조다.
A와 C는 EXP 02의 저장된 예측을 그대로 쓴다. B의 규제 강도는 벌점을 준 손실로 같은 방식으로 고른다.

판정: B - C의 비용 차이 95% 구간이 0을 포함하면 "벌점 학습만의 효과를 구분하지 못했다"로 쓴다.
성공 기준은 그대로다: 위험비 <= 0.5 그리고 미룬 비율 >= 50%. 17개 베어링을 모두 쓴다.

실행: python -m scripts.maintenance_decision_loss [T ...]   (EXP 02를 먼저 실행해야 한다)
결과: results/23_maintenance_decision/exp03_*.csv
"""
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.maintenance_decision import (ALPHAS, HORIZONS, OUT, _stack, auc, bootstrap, decide, load_all, nested_oof,
                                          per_bearing, signal_scores, simulate, summarize)
from src.config import BEARINGS, GBM_PARAMS, ROOT

WEIGHTS = (20, 10)
CACHE = ROOT / 'data' / 'processed' / 'maintenance_decision'


def safe_cut(w):
    """점수(-고장 logit)가 이 값 이상이면 고장 확률이 1/(1+w) 이하다."""
    return float(np.log(w))


def weighted_model(data, T, w_miss, kind, alpha=None):
    def run(held_out):
        X, left, w = _stack(data, held_out)
        y = left <= T
        sw = w * np.where(y, w_miss, 1)
        if kind == 'linear':
            sc = StandardScaler().fit(X.clip(-8, 8))
            m = LogisticRegression(C=1 / (2 * alpha), max_iter=2000).fit(sc.transform(X.clip(-8, 8)), y, sample_weight=sw)
            f = lambda A: -m.decision_function(sc.transform(A.clip(-8, 8)))
        else:
            p = {k: v for k, v in GBM_PARAMS.items() if k != 'loss'}
            m = HistGradientBoostingClassifier(early_stopping=False, **p).fit(X, y, sample_weight=sw)
            f = lambda A: -m.decision_function(A)
        return {b: f(data[b]['X'].to_numpy()) for b in held_out}
    return run


def weighted_linear(data, T, w_miss, n_jobs=4):
    """평가 베어링을 뺀 중첩 예측에서 벌점 손실이 가장 작은 alpha를 고른 B 모델의 점수."""
    preds = {a: nested_oof(weighted_model(data, T, w_miss, 'linear', a), list(data), n_jobs) for a in ALPHAS}
    out, chosen = {}, {}
    for b in data:
        def loss(a):
            e = []
            for c, s in preds[a][1][b].items():
                y = data[c]['left'] <= T
                e.append((np.where(y, w_miss, 1) * np.logaddexp(0, np.where(y, s, -s))).mean())
            return np.mean(e)
        chosen[b] = min(ALPHAS, key=loss)
        out[b] = preds[chosen[b]][0][b]
    return out, chosen


def weighted_gbm(data, T, w_miss, n_jobs=4):
    fp = weighted_model(data, T, w_miss, 'gbm')
    res = Parallel(n_jobs=n_jobs)(delayed(fp)((b,)) for b in data)
    return {b: r[b] for b, r in zip(data, res)}


def run(data, T):
    saved, _ = pickle.load(open(CACHE / f'exp02_T{T}.pkl', 'rb'))
    scores, cuts = {}, {}
    for tag, name in (('선형', '02 위험 직접 (선형)'), ('GBM', '02 위험 직접 (GBM)')):
        plain = saved[name][0]
        scores[f'A 일반 ({tag})'], cuts[f'A 일반 ({tag})'] = plain, 0.0
        for w in WEIGHTS:
            scores[f'C 임계값 {w}배 ({tag})'], cuts[f'C 임계값 {w}배 ({tag})'] = plain, safe_cut(w)
            b = weighted_linear(data, T, w)[0] if tag == '선형' else weighted_gbm(data, T, w)
            scores[f'B 벌점 {w}배 ({tag})'], cuts[f'B 벌점 {w}배 ({tag})'] = b, 0.0
    posts = {n: {b: s[b] >= cuts[n] for b in s} for n, s in scores.items()}
    o, i = signal_scores(data, 'growth_band_max')
    scores['FFT 최대 대역 증가'], posts['FFT 최대 대역 증가'] = o, decide(o, i, data, T, 0.5)[0]
    return scores, posts


def main(horizons):
    data = load_all()
    rows, bear, diffs = [], [], []
    for T in horizons:
        scores, posts = run(data, T)
        M = {n: per_bearing(p, data, T) for n, p in posts.items()}
        for n in posts:
            ci = bootstrap(M[n])
            rows.append({'T': T, 'model': n, 'auc': auc(scores[n], data, T), **summarize(M[n]),
                         **simulate(posts[n], data, T), **{f'{k}_ci': v for k, v in ci.items()}})
            bear += [{'T': T, 'model': n, 'bearing': b, 'postponed': m[0], 'missed_share': m[1] / m[3]}
                     for b, m in zip(posts[n], M[n])]
        pairs = [(f'B 벌점 {w}배 ({t})', f'C 임계값 {w}배 ({t})') for t in ('선형', 'GBM') for w in WEIGHTS]
        pairs += [(f'{m} 20배 (선형)', 'FFT 최대 대역 증가') for m in ('B 벌점', 'C 임계값')]
        for a, c in pairs:
            sa, sc, ci = summarize(M[a]), summarize(M[c]), bootstrap(M[a], M[c])
            diffs.append({'T': T, 'a': a, 'b': c, **{k: sa[k] - sc[k] for k in ci}, **{f'{k}_ci': v for k, v in ci.items()}})
    tag = 'exp03_T' + '_'.join(map(str, horizons))
    pd.DataFrame(rows).to_csv(OUT / f'{tag}_summary.csv', index=False)
    pd.DataFrame(bear).to_csv(OUT / f'{tag}_by_bearing.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / f'{tag}_diffs.csv', index=False)


if __name__ == '__main__':
    main(tuple(int(t) for t in sys.argv[1:]) or HORIZONS)
