"""FEMTO 결과를 비용 없이 다시 보고한다 (EXP 06 설계 변경, 2026-12-28 15:46 KST). 저장된 판단과 점수만 쓰며 새 학습이 없다.

- 지표: 미룸, 위험, 위험비, 고장 미탐지율(고장 시점 중 미룸), 불필요한 교체 판단율(버티는 시점 중 교체)
- 곡선: 안전한 순서로 미룸 비율을 바꿀 때의 위험. GBM은 베어링마다 다른 모델의 점수를 EXP 08 방식으로 같은 눈금에 옮긴다.
실행: python -m scripts.maintenance_decision_metrics
결과: results/23_maintenance_decision/femto_metrics.csv, femto_curves.csv
"""
import pickle

import numpy as np
import pandas as pd

from scripts.maintenance_decision import OUT, load_all
from scripts.maintenance_decision_loss import CACHE
from scripts.maintenance_decision_prior import failure_share, logit, prior
from scripts.maintenance_decision_xjtu import GRID, curve
from src.config import BEARINGS


def table():
    a = pd.read_csv(OUT / 'exp08_table.csv')
    a = a[(a['T'] == 10) & (a.version != '참고(누출 있음)')]
    b = pd.read_csv(OUT / 'exp01_summary.csv')
    b = b[(b['T'] == 10) & (b.limit != 0.4)].assign(exp='EXP 01', policy='', version='보정 없음')
    t = pd.concat([b, a])[['exp', 'model', 'policy', 'version', 'postponed', 'risk', 'base', 'risk_ratio', 'false_alarm', 'cost']]
    t['missed_failure_rate'] = (t.postponed * t.risk / t.base).fillna(0)
    t['unneeded_replace_rate'] = t.false_alarm / (1 - t.base)
    return t.drop(columns='false_alarm').rename(columns={'cost': '보조_cost_20_1'})


def curves(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    share = failure_share(left, T)
    e7 = pickle.load(open(CACHE / 'exp07.pkl', 'rb'))['scores']
    fixed = lambda n: {b: e7[n][(b,)][b] + logit(prior(share, (b,))) for b in BEARINGS}
    S = {'가동 시간': {b: -np.arange(len(left[b])).astype(float) for b in BEARINGS},
         'FFT 규칙': {b: -data[b]['X']['growth_band_max'].to_numpy() for b in BEARINGS},
         '증가량 GBM': fixed('3 GBM, 증가'), 'GBM, 38개': fixed('5 GBM, 38개 (EXP 02)'), '선형, 38개': fixed('5 선형, 38개 (alpha 고정)')}
    base = np.mean(list(share.values()))
    return pd.DataFrame([{'rule': n, 'postponed': q, 'risk': r, 'risk_ratio': r / base} for n, s in S.items() for q, r in zip(GRID, curve(s, left, T, GRID))])


if __name__ == '__main__':
    t, c = table(), curves()
    t.to_csv(OUT / 'femto_metrics.csv', index=False)
    c.to_csv(OUT / 'femto_curves.csv', index=False)
    print(t.round(3).to_string())
    print(c.pivot(index='postponed', columns='rule', values='risk').round(3).to_string())
