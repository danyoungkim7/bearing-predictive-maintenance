"""EXP 08의 통합 AUC 0.415 → 0.780을 저장된 점수에서 다른 방법(sklearn)으로 다시 계산한다. 새 학습 없음.

- 점수: FFT 신호 하나를 넣은 Logistic Regression(alpha 30000). 베어링 b의 점수는 b를 뺀 16개로 학습한 모델이 준 고장 logit.
- 보정: 점수 - logit(pi_b). pi_b = b를 뺀 16개의 고장 비율. 여기에 어떤 공통 기준 확률을 더해도 순서가 같아 AUC가 같다.
- 임계값 재평가 수식(15개 → 16개 모델의 눈금)은 외부 점수를 옮기지 않으므로 이 AUC를 바꾸지 않는다.

실행: python -m scripts.maintenance_decision_auc_check
결과: results/23_maintenance_decision/exp08_auc_check.csv, exp08_auc_check_models.csv
"""
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.maintenance_decision import OUT, load_all
from scripts.maintenance_decision_loss import CACHE
from scripts.maintenance_decision_prior import failure_share, logit, prior
from src.config import BEARINGS


def main(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    share = failure_share(left, T)
    fits = pickle.load(open(CACHE / 'exp08_linear.pkl', 'rb'))['fits']
    selected = pickle.load(open(CACHE / 'exp07.pkl', 'rb'))['selected']
    f = {b: -fits[(b,)]['FFT 하나', False]['score'][b] for b in BEARINGS}
    lp = {b: logit(prior(share, (b,))) for b in BEARINGS}

    def auc(g, drop=()):
        bs = [b for b in BEARINGS if b not in drop]
        w = np.concatenate([np.full(len(left[b]), 1 / len(left[b])) for b in bs])
        return roc_auc_score(np.concatenate([left[b] <= T for b in bs]), np.concatenate([g[b] for b in bs]), sample_weight=w)
    fixed = {b: f[b] - lp[b] for b in BEARINGS}
    rows = [('보정 전', auc(f), auc(f, ('Bearing2_7',)))]
    rows += [(f'보정 후, 기준 확률 {r:.1%}', *(auc({b: fixed[b] + logit(r) for b in BEARINGS}, d) for d in ((), ('Bearing2_7',))))
             for r in (0.5, prior(share, ()), 0.02)]
    r = pd.DataFrame(rows, columns=['score', 'auc_17', 'auc_without_2_7'])
    r.to_csv(OUT / 'exp08_auc_check.csv', index=False)
    pd.DataFrame([{'bearing': b, 'training_failure_share_16': prior(share, (b,)), 'logit': lp[b], 'intercept': fits[(b,)]['FFT 하나', False]['intercept'],
                   'signal': selected[(b,)]} for b in BEARINGS]).to_csv(OUT / 'exp08_auc_check_models.csv', index=False)
    print(r.round(4).to_string())


if __name__ == '__main__':
    main()
