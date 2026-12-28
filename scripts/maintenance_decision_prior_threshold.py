"""EXP 08 사후 확인 (결과를 본 뒤 정함): 보정 후에도 선형의 판단이 거의 그대로인 이유.

모델은 그대로 두고, 임계값을 고를 때 2_7을 빼 본다. 이때만 크게 달라지면 임계값을 끌고 가는 것은 눈금 차이가
아니라 2_7의 고장이 보정 후에도 가장 안전해 보인다는 점이다. 2_7을 빼는 것은 원인 확인용이며 성능 결과가 아니다.

실행: python -m scripts.maintenance_decision_prior_threshold
결과: results/23_maintenance_decision/exp08_posthoc_threshold.csv
"""
import pickle

import numpy as np
import pandas as pd

from scripts.maintenance_decision import OUT, decide, load_all, per_bearing, summarize
from scripts.maintenance_decision_diagnose import ODD
from scripts.maintenance_decision_loss import CACHE
from scripts.maintenance_decision_prior import LIMIT, as_nested, correct_inner, failure_share
from src.config import BEARINGS


def main(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    share = failure_share(left, T)
    e2 = pickle.load(open(CACHE / 'exp02_T10.pkl', 'rb'))[0]
    e7 = pickle.load(open(CACHE / 'exp07.pkl', 'rb'))['scores']
    models = {'선형, FFT 하나': as_nested(e7[next(k for k in e7 if k.startswith('1 '))]), '선형, 38개': e2['02 위험 직접 (선형)'],
              'GBM, 증가': as_nested(e7['3 GBM, 증가']), 'GBM, 38개': e2['02 위험 직접 (GBM)']}
    rows = []
    for n, (o, i) in models.items():
        for v, inn in (('보정 전', i), ('보정 후', correct_inner(i, share))):
            # 임계값을 고르는 16개 안에서, 2_7의 고장 점수보다 위험하게 나온 (다른 베어링의) 정상 시점 비율
            over = [np.mean([(inn[b][c][left[c] > T] < np.median(inn[b][ODD][left[ODD] <= T])).mean() for c in inn[b] if c != ODD])
                    for b in BEARINGS if b != ODD]
            for drop in (False, True):
                use = {b: {c: s for c, s in inn[b].items() if not (drop and c == ODD)} for b in inn}
                m = summarize(per_bearing(decide(o, use, data, T, LIMIT)[0], data, T))
                rows.append({'model': n, 'version': v, 'threshold_uses_2_7': not drop, 'postponed': m['postponed'], 'risk': m['risk'],
                             'risk_ratio': m['risk_ratio'], 'cost': m['cost'], 'normal_looking_riskier_than_2_7_failure': np.mean(over)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'exp08_posthoc_threshold.csv', index=False)
    print(r.round(3).to_string())


if __name__ == '__main__':
    main()
