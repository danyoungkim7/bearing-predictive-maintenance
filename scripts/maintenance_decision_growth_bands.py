"""EXP 08 사후 확인 (결과를 본 뒤 정함): 증가량 GBM은 어느 대역으로 2_7의 고장을 알아보는가.

증가량 입력에서 대역 하나(두 축)를 빼고 최종 모델 17개만 다시 학습해, 통합 80%를 미룰 때의 위험을 비교한다.
실행: python -m scripts.maintenance_decision_growth_bands
결과: results/23_maintenance_decision/exp08_posthoc_growth_bands.csv
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts.maintenance_decision import OUT, load_all, make_new_gbm
from scripts.maintenance_decision_diagnose import ODD, risk_at
from scripts.maintenance_decision_prior import postponed_failures
from src.config import BEARINGS


def main(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    grow = [c for c in data[ODD]['X'] if c.startswith('growth')]
    cases = {'증가량 전체': grow, '최대 대역 증가 뺌': [c for c in grow if c != 'growth_band_max']}
    cases |= {f'대역 {k} 뺌': [c for c in grow if not c.endswith(f'band{k}')] for k in range(8)}

    def one(name, b):
        d = {x: {'X': data[x]['X'][cases[name]], 'left': left[x]} for x in BEARINGS}
        return make_new_gbm(d, T)((b,))[b]
    jobs = [(n, b) for n in cases for b in BEARINGS]
    S = dict(zip(jobs, Parallel(n_jobs=4)(delayed(one)(*j) for j in jobs)))
    rows = []
    for n in cases:
        o = {b: S[n, b] for b in BEARINGS}
        w, f = postponed_failures(o, left, 0.8)
        i = BEARINGS.index(ODD)
        rows.append({'inputs': n, 'risk_80': risk_at(o, left, 0.8), 'from_2_7': f[i] / w.sum(),
                     'from_others': (f.sum() - f[i]) / w.sum(), 'postponed_2_7': w[i] * len(BEARINGS)})
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'exp08_posthoc_growth_bands.csv', index=False)
    print((r.set_index('inputs') * 100).round(2).to_string())


if __name__ == '__main__':
    main()
