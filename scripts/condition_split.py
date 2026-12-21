"""20번 노트북용 운전조건 간 일반화: 한 운전조건의 경보 베어링을 통째로 빼고 나머지 조건으로 학습한다 (LOCO).

사전 등록: 20번 노트북 첫 셀. 모델·학습·epoch 선택은 18번과 같고, 외부 분할만 베어링 1개 → 운전조건 1개로 바뀐다.
경보 규칙은 그대로이므로 평가 구간은 18번과 같은 12개 베어링, 2,133개 시점이다.

변형
- full : 28개 특징 (18번 설정)
- h14  : 수평축 14개만 (19번 ablation 결과를 본 뒤 생긴 가설, 20번에서 처음 사전 등록)

실행 (프로젝트 루트): python -m scripts.condition_split {full|h14} {seed}
결과: results/20_condition_split/{variant}_s{seed}.json
"""
import json
import os
import sys
import time

import numpy as np

from src.config import ROOT, INTERVAL_MIN
from scripts.feature_ablation import VARIANTS, check_columns

OUT_PATH = ROOT / 'results' / '20_condition_split'
COLS = {'full': None, 'h14': VARIANTS['no_vert']}
N_INNER = 3


def condition(b):
    return int(b[len('Bearing')])


def inner_folds(train, n=N_INNER):
    """18번과 같은 이름순 라운드로빈. 학습 베어링이 n개보다 적으면 베어링 수만큼만 나눈다."""
    k = min(n, len(train))
    return [[b for i, b in enumerate(train) if i % k == j] for j in range(k)]


def run(variant, seed):
    from scripts.fpt_cnn_lstm_quantile import Data, fit, EPOCH_GRID
    d = Data(COLS[variant])
    out = {}
    for cond in sorted({condition(b) for b in d.alarm}):
        t0 = time.time()
        tests = [b for b in d.alarm if condition(b) == cond]
        train = [b for b in d.alarm if condition(b) != cond]
        cv = {ep: [] for ep in EPOCH_GRID}
        for fold in inner_folds(train):
            itr = [b for b in train if b not in fold]
            (Xi, yi), val = d.build(itr, fold)
            _, sc = fit(Xi, yi, float(yi.max()), None, seed, val=val)
            n = sum(len(v[1]) for v in val.values())
            for ep in EPOCH_GRID:
                cv[ep].append((sc[ep], n))
        cv_mae = {ep: sum(s * n for s, n in v) / sum(n for _, n in v) for ep, v in cv.items()}
        best = min(cv_mae, key=cv_mae.get)
        (Xtr, ytr), te = d.build(train, tests)
        y_scale = float(ytr.max())
        m, _ = fit(Xtr, ytr, y_scale, best, seed)
        for b in tests:
            Xt, yt = te[b]
            q = np.sort(np.clip(m.predict(Xt, verbose=0, batch_size=512) * y_scale, 0, None), axis=1)
            out[b] = {'q10': q[:, 0].tolist(), 'post_pred': q[:, 1].tolist(), 'q90': q[:, 2].tolist(),
                      'post_true': yt.tolist(), 'epochs': best, 'inner_cv_mae_steps': cv_mae,
                      'condition': cond, 'train': train}
            mae = np.abs(q[:, 1] - yt).mean() * INTERVAL_MIN
            print(variant, seed, f'cond{cond}', b, 'epochs', best, f'MAE {mae:.1f}min', flush=True)
        print(variant, seed, f'cond{cond} done {time.time() - t0:.0f}s', flush=True)
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    with open(OUT_PATH / f'{variant}_s{seed}.json', 'w') as f:
        json.dump(out, f)


if __name__ == '__main__':
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    from scripts.fpt_cnn_lstm_lobo import load_features
    check_columns(load_features()['Bearing1_1'].columns)
    run(sys.argv[1], int(sys.argv[2]))
