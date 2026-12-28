"""EXP 08 사후 확인 (결과를 본 뒤 정함): 반반 학습이 수식 보정과 어긋난 이유.

반반 학습은 고장의 무게를 9%에서 50%로 올린다. 고장 비율만 같게 만들려던 것인데, 고장 무게의 약 1/3을 가진
2_7이 들어가느냐에 따라 "고장이 어떻게 생겼는지"도 훨씬 크게 달라질 수 있다. 그래서 고장 비율을 원래 수준에
가까운 값으로 똑같이 맞춰 다시 학습하고, 맞추는 값을 키우면 회복이 줄어드는지 본다.

실행: python -m scripts.maintenance_decision_prior_posthoc
결과: results/23_maintenance_decision/exp08_posthoc_equal_prior.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.maintenance_decision import OUT, RAW28, _stack, load_all
from scripts.maintenance_decision_diagnose import ALPHA, ODD, SETS, fft_candidates, matrices, parts, pooled, select_signal
from src.config import BEARINGS

TARGETS = (0.05, 0.09, 0.2, 0.5)


def fit_equal(data, T, held_out, target):
    """학습 고장 비율을 target으로 맞춘 선형. 고장 logit을 돌려준다."""
    X, left, w = _stack(data, held_out)
    y = left <= T
    w = w * np.where(y, target / w[y].sum(), (1 - target) / w[~y].sum()) * len(w)
    sc = StandardScaler().fit(X.clip(-8, 8))
    m = LogisticRegression(C=1 / (2 * ALPHA), max_iter=2000).fit(sc.transform(X.clip(-8, 8)), y, sample_weight=w)
    return {b: m.decision_function(sc.transform(data[b]['X'].to_numpy().clip(-8, 8))) for b in data}


def main(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    P = np.array([(left[b] <= T).mean() for b in BEARINGS])
    cand = {b: fft_candidates(pd.read_csv(RAW28 / f'{b}.csv')) for b in BEARINGS}

    def one(h):
        z = select_signal(cand, left, h)[1]
        single = {b: {'X': pd.DataFrame({'fft': z[b]}), 'left': left[b]} for b in BEARINGS}
        return {(n, t): fit_equal(d, T, h, t) for n, d in (('FFT 하나', single), ('38개', data)) for t in TARGETS}
    fits = dict(zip(SETS, Parallel(n_jobs=2)(delayed(one)(h) for h in SETS)))
    others = [b for b in BEARINGS if b != ODD]
    rows = []
    for n in ('FFT 하나', '38개'):
        for t in TARGETS:
            S = {h: {b: -fits[h][n, t][b] for b in h} for h in SETS}
            raw, same = matrices(S, left)
            gap = np.mean([np.mean([(fits[(ODD,)][n, t][b] - fits[(c,)][n, t][b])[left[b] > T].mean() for c in others if c != b])
                           for b in others])
            rows.append({'input': n, 'training_failure_share': t, 'auc_mixed_models': pooled(raw, P), 'auc_same_model': pooled(same, P),
                         'win_2_7_mixed': parts(raw, P)['2_7 고장'][1], 'win_2_7_same': parts(same, P)['2_7 고장'][1],
                         'logit_gap_2_7_out_minus_others_on_normal': gap})
    pd.DataFrame(rows).to_csv(OUT / 'exp08_posthoc_equal_prior.csv', index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == '__main__':
    main()
