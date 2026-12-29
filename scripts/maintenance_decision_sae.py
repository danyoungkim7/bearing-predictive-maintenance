"""23번 실험 EXP 04: SAE 특징이 RMS·FFT에 없는 정보를 더하는가 (FEMTO만).

아래 규칙은 실행 전에 고정했다. 문제, 입력, 채점, 17개 베어링은 scripts/maintenance_decision.py와 같다.

SAE 특징 (측정마다 2개, 과거만 사용)
- 구조와 학습 절차는 13번 노트북과 같다(src/alarm.py의 make_sae, 히스토그램 200bin, 정상 구간 10~109번째,
  Adam 0.001, batch 32, 100 epoch). 153개를 학습해야 해서 여러 모델을 한 번에 갱신한다. 난수 순서만 다르다.
- 복원 오차를 20회 이동평균하고 그 베어링 자신의 정상 구간 중앙값으로 나눠 log를 취한다.
  sae_size = 그 값, sae_growth = 5분 전과의 차이
- 중첩 LOBO: 어떤 모델이 뺀 베어링(1개 또는 2개)은 그 모델이 쓰는 SAE의 학습에서도 뺀다.

비교
- 주: 로지스틱 회귀, 입력 38개(EXP 02) 대 40개(+ SAE 2개). T=10, 임계값은 EXP 02와 같이 학습 베어링에서 위험 0.5배로 고른다.
- 보조: GBM, 고정 임계값 4.8%, T=30·60, SAE 신호 하나(sae_growth) 대 FFT 신호 하나, seed 1(T=10 선형만)

판정 (H4)
- 비용 차이(SAE 넣음 - 뺌)의 95% 구간이 0보다 작으면 지지. 0을 포함하면 "구분하지 못했다"로 쓴다.
- EXP 02의 선형 모델은 거의 미루지 못했으므로, 임계값과 무관한 AUC 차이와 그 구간도 함께 보고한다.
- 성공 기준은 그대로: 위험비 <= 0.5 그리고 미룬 비율 >= 50%.

실행: python -m scripts.maintenance_decision_sae hi {seed}   → SAE 복원 오차 저장
      python -m scripts.maintenance_decision_sae score        → 학습과 채점
결과: results/23_maintenance_decision/exp04_*.csv
"""
import pickle
import sys
from functools import lru_cache
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts.maintenance_decision import (ALPHAS, GROWTH, HORIZONS, OUT, auc, bearing_weights, bootstrap, choose_alpha,
                                          decide, load_all, make_linear, make_new_gbm, nested_oof, per_bearing,
                                          simulate, summarize)
from scripts.maintenance_decision_loss import CACHE, safe_cut
from src.alarm import make_sae, smooth_hi
from src.config import BASE_END, BASE_START, BEARINGS
from src.features import load_npz

LIMIT = 0.5


def held_out_sets():
    return [(b,) for b in BEARINGS] + list(combinations(BEARINGS, 2))


def train_many(held_outs, hist, seed, epochs=100, batch_size=32, lr=0.001):
    """SAE 여러 개를 한 번에 학습한다. 손실을 모델별 평균의 합으로 두면 Adam 갱신이 모델마다 독립이라
    하나씩 학습한 것과 같다. 모든 held_out의 크기가 같아야 한다. 반환: {held_out: {베어링: 복원 오차}}."""
    import torch
    torch.set_num_threads(1)
    X = torch.tensor(np.stack([np.vstack([hist[b][BASE_START:BASE_END] for b in BEARINGS if b not in h])
                               for h in held_outs]))
    layers = []
    for i in range(len(held_outs)):
        torch.manual_seed(seed * 1000 + i)
        sae = make_sae()
        layers.append([(m.weight.detach(), m.bias.detach()) for m in [*sae.encoder, *sae.decoder] if hasattr(m, 'weight')])
    P = [(torch.stack([ly[k][0] for ly in layers]).transpose(1, 2).clone().requires_grad_(),
          torch.stack([ly[k][1] for ly in layers])[:, None].clone().requires_grad_()) for k in range(len(layers[0]))]

    def forward(x):                                            # 인코더 끝(3번째)은 활성화 없음, 마지막은 sigmoid
        for k, (W, c) in enumerate(P):
            x = torch.baddbmm(c, x, W)
            x = torch.sigmoid(x) if k == len(P) - 1 else x if k == 2 else torch.relu(x)
        return x

    opt, row = torch.optim.Adam([t for p in P for t in p], lr=lr), torch.arange(len(X))[:, None]
    torch.manual_seed(seed)
    for _ in range(epochs):
        for i in torch.rand(X.shape[:2]).argsort(1).split(batch_size, dim=1):
            x = X[row, i]
            opt.zero_grad()
            ((forward(x) - x) ** 2).mean((1, 2)).sum().backward()
            opt.step()
    out = {h: {} for h in held_outs}
    with torch.no_grad():
        for b in BEARINGS:
            x = torch.tensor(hist[b]).expand(len(held_outs), -1, -1)
            e = ((forward(x) - x) ** 2).mean(2).numpy()
            for h, v in zip(held_outs, e):
                out[h][b] = v.astype(np.float32)
    return out


def sae_features(hi):
    """복원 오차 → (크기, 5분 증가) 두 열. 자기 정상 구간 기준이며 미래를 쓰지 않는다."""
    s = smooth_hi(hi)
    size = pd.Series(np.log(np.maximum(s, 1e-12) / np.median(s[BASE_START:BASE_END])))
    first = size.iloc[BASE_START]
    size = size.fillna(first)
    return np.column_stack([size, size - size.shift(GROWTH).fillna(first)])


def with_sae(data, feats, held_out):
    f = feats[held_out]
    return {b: {'X': data[b]['X'].assign(sae_size=f[b][:, 0], sae_growth=f[b][:, 1]), 'left': data[b]['left']}
            for b in data}


def sae_model(data, seed, kind, target, alpha=None):
    def run(held_out):
        d = with_sae(data, load_feats(seed), held_out)         # 병렬 작업마다 옮기지 않고 프로세스마다 한 번 읽는다
        return (make_linear(d, target, alpha) if kind == 'linear' else make_new_gbm(d, target))(held_out)
    return run


def sae_signal(feats, bearings):
    outer = {b: -feats[(b,)][b][:, 1] for b in bearings}
    inner = {b: {} for b in bearings}
    for b, c in combinations(bearings, 2):
        inner[b][c], inner[c][b] = -feats[(b, c)][c][:, 1], -feats[(b, c)][b][:, 1]
    return outer, inner


def auc_diff_ci(a, c, data, T, n=1000, seed=0):
    """두 점수의 AUC 차이와 베어링 bootstrap 95% 구간."""
    from sklearn.metrics import roc_auc_score
    bs, rng, d = list(a), np.random.default_rng(seed), []
    y = {b: data[b]['left'] <= T for b in bs}
    for _ in range(n):
        pick = [bs[i] for i in rng.integers(0, len(bs), len(bs))]
        w, yy = bearing_weights([y[b] for b in pick]), np.concatenate([y[b] for b in pick])
        d.append(roc_auc_score(yy, -np.concatenate([a[b] for b in pick]), sample_weight=w)
                 - roc_auc_score(yy, -np.concatenate([c[b] for b in pick]), sample_weight=w))
    return auc(a, data, T) - auc(c, data, T), [float(np.percentile(d, q)) for q in (2.5, 97.5)]


def linear(data, seed, T):
    preds = {a: nested_oof(sae_model(data, seed, 'linear', T, a), BEARINGS, n_jobs=4) for a in ALPHAS}
    return choose_alpha(preds, data, T)[:2]


@lru_cache(maxsize=1)
def load_feats(seed):
    hi = pickle.load(open(CACHE / f'sae_hi_s{seed}.pkl', 'rb'))
    return {h: {b: sae_features(v)[BASE_END:] for b, v in d.items()} for h, d in hi.items()}


def score(horizons=HORIZONS, seeds=(0, 1)):
    from scripts.maintenance_decision import signal_scores
    data, feats = load_all(), load_feats(0)
    rows, diffs, bear = [], [], []
    for T in horizons:
        saved, _ = pickle.load(open(CACHE / f'exp02_T{T}.pkl', 'rb'))
        src = {'선형': saved['02 위험 직접 (선형)'], '선형 + SAE': linear(data, 0, T),
               'GBM': saved['02 위험 직접 (GBM)'],
               'GBM + SAE': nested_oof(sae_model(data, 0, 'gbm', T), BEARINGS, n_jobs=4),
               'FFT 신호': signal_scores(data, 'growth_band_max'), 'SAE 신호': sae_signal(feats, BEARINGS)}
        if T == 10:
            for s in seeds[1:]:
                src[f'선형 + SAE (seed {s})'] = linear(data, s, T)
        M, outer = {}, {n: o for n, (o, _) in src.items()}
        for n, (o, i) in src.items():
            pol = {'학습 베어링에서 고름': decide(o, i, data, T, LIMIT)[0]}
            if '신호' not in n:
                pol['고정 4.8%'] = {b: o[b] >= safe_cut(20) for b in o}
            for k, post in pol.items():
                M[n, k] = per_bearing(post, data, T)
                ci = bootstrap(M[n, k])
                rows.append({'T': T, 'model': n, 'threshold': k, 'auc': auc(o, data, T), **summarize(M[n, k]),
                             **simulate(post, data, T), **{f'{m}_ci': v for m, v in ci.items()}})
                bear += [{'T': T, 'model': n, 'threshold': k, 'bearing': b, 'postponed': m[0],
                          'missed_share': m[1] / m[3]} for b, m in zip(post, M[n, k])]
        pairs = [(n, n.split(' + ')[0]) for n in src if '+' in n] + [('SAE 신호', 'FFT 신호')]
        for a, c in pairs:
            da, ca = auc_diff_ci(outer[a], outer[c], data, T)
            for k in ('학습 베어링에서 고름', '고정 4.8%'):
                if (a, k) in M:
                    sa, sc, ci = summarize(M[a, k]), summarize(M[c, k]), bootstrap(M[a, k], M[c, k])
                    diffs.append({'T': T, 'a': a, 'b': c, 'threshold': k, 'auc': da, 'auc_ci': ca,
                                  **{m: sa[m] - sc[m] for m in ci}, **{f'{m}_ci': v for m, v in ci.items()}})
    pd.DataFrame(rows).to_csv(OUT / 'exp04_summary.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / 'exp04_diffs.csv', index=False)
    pd.DataFrame(bear).to_csv(OUT / 'exp04_by_bearing.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'hi':
        seed = int(sys.argv[2])
        hist = {b: load_npz(b)[0] for b in BEARINGS}
        sets = held_out_sets()
        groups = [sets[:17]] + [sets[17:][k::4] for k in range(4)]
        res = Parallel(n_jobs=4)(delayed(train_many)(g, hist, seed) for g in groups)
        pickle.dump({h: v for r in res for h, v in r.items()}, open(CACHE / f'sae_hi_s{seed}.pkl', 'wb'))
    else:
        from scripts.maintenance_decision_sae import score as run_score    # 병렬 작업이 load_feats 캐시를 쓰게 모듈로 부른다
        run_score()
