"""23번 실험 EXP 07: 학습 모델의 통합 AUC는 왜 FFT 신호 하나보다 낮은가 (FEMTO만, T=10분).

아래 규칙은 실행 전에 고정했다. 문제, 입력, 17개 베어링, 베어링별 비중은 scripts/maintenance_decision.py와 같다.

이미 아는 것(다시 하지 않는다): 입력 38개 모델의 점수는 EXP 02에서 저장한 것을 쓴다. 통합 AUC는 FFT 0.808,
선형 0.534, GBM 0.570이고, 차이의 대부분은 "2_7의 고장 시점 대 다른 베어링의 정상 시점" 비교에서 나온다.

1. 평가 방식인가, 학습인가
   통합 AUC = 고장 시점(베어링 i)과 정상 시점(베어링 j)의 모든 짝에서 고장 쪽이 더 위험하게 나온 비율.
   - 기존 방식: i의 점수는 i를 뺀 모델, j의 점수는 j를 뺀 모델에서 온다. 서로 다른 모델의 점수를 견준다.
   - 같은 모델: i와 j를 함께 빼고 15개로 학습한 모델 하나가 둘 다 채점한다. (i = j이면 기존과 같다)
   - 주 확인: i = 2_7, j = 나머지 16개. 승률을 16개 조합으로 보고한다.
   - 평가 방식의 몫 = (같은 모델 - 기존) / (FFT - 기존). 50% 이상이면 "주로 평가 방식", 20% 이하면 "주로 학습",
     그 사이면 "둘 다". 2_7이 하나뿐이므로 16개 조합은 독립된 증거 16개가 아니다.
   - 보조: 기존 점수에서 학습 데이터의 고장 비율(logit)만 뺀 것. 고장 비율 차이만의 영향을 본다.
2. 어느 단계에서 나빠지는가 (한 번에 하나만 바꾼다)
   0 FFT 신호(학습 없음) → 1 선형, FFT 하나 → 2 GBM, FFT 하나 → 3 + 5분 증가 → 4 + 크기 → 5 + 가동 시간(EXP 02)
   3~5단계는 선형으로도 한다. 보조로 "크기만"도 학습한다.
   - FFT 신호 하나는 FFT 후보 6개 중 학습 베어링에서만 통합 AUC가 가장 높은 것을 고른다. 고른 신호는 학습 베어링의
     평균과 표준편차로 맞춘다. 17개를 다 보고 고른 기존 신호(최대 대역 증가)와 비교한다.
   - 선형의 정규화는 alpha 30000으로 고정한다. EXP 02는 베어링마다 골랐고 16개는 30000, 2_7만 3000이었다.
     따라서 5단계 선형은 "고정"과 "EXP 02 그대로"를 둘 다 적는다.
   - 앞 단계와의 통합 AUC 차이의 95% 구간(베어링 bootstrap)이 0보다 작으면 "이 단계에서 나빠졌다".
3. 포락선: 4단계 GBM에 포락선 4개(주기 충격과 뾰족함의 크기와 5분 증가, 2~10kHz)를 넣은 것과 뺀 것
   - 통합 AUC 차이의 구간이 0보다 크면 도움이 된다고 본다. 보조: 신호 하나씩, 1단계 선형에 더한 것,
     이미 신호가 당겨지는 것을 본 1_5, 2_4, 2_6을 평가에서 뺀 것
4. 함께 보고: 베어링별 AUC(가동 시간만 쓴 더미는 1.000), 같은 미룸 비율(50, 80, 90%)에서의 위험(주: 통합 80%),
   베어링을 하나씩 평가에서 뺐을 때의 통합 AUC

17개를 이미 여러 번 봤으므로 원인을 찾는 탐색이다. 좋은 조합이 나와도 성능 향상으로 말하지 않는다.

실행: python -m scripts.maintenance_decision_diagnose
결과: results/23_maintenance_decision/exp07_*.csv
"""
import pickle
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts.maintenance_decision import (GROWTH, OUT, RAW28, SMOOTH, auc, load_all, make_linear, make_new_gbm)
from scripts.maintenance_decision_abstain import LATE
from scripts.maintenance_decision_loss import CACHE
from src.config import BASE_END, BASE_START, BEARINGS, ROOT

T, ALPHA, ODD = 10, 30000, 'Bearing2_7'
ENVELOPE = ROOT / 'data' / 'processed' / 'envelope_v1' / 'signals.csv'
SETS = [(b,) for b in BEARINGS] + list(combinations(BEARINGS, 2))
SEEN_EARLY = ['Bearing1_5', 'Bearing2_4', 'Bearing2_6']


# ----------------------------------------------------------------------------- 입력
def fft_candidates(df):
    """fft_vs_rms.py에서 비교한 FFT 신호 6개. 클수록 위험."""
    q = {}
    for a in 'hv':
        for k in range(8):
            q[f'e_{a}{k}'] = np.log((df[f'{a}_band{k}'] * df[f'{a}_fft_power']).clip(1e-12))
            q[f'r_{a}{k}'] = np.log(df[f'{a}_band{k}'].clip(1e-6))
    q = pd.DataFrame(q)
    m = (q - q.iloc[BASE_START:BASE_END].median()).rolling(SMOOTH, min_periods=1).median()
    g = m - m.shift(GROWTH).fillna(m.iloc[0])
    E, R = [c for c in q if c[0] == 'e'], [c for c in q if c[0] == 'r']
    return pd.DataFrame({'최대 대역 증가': g[E].max(axis=1), '평균 증가': g[E].mean(axis=1),
                         '고주파 증가': g[[c for c in E if c[-1] in '4567']].mean(axis=1),
                         '저주파 증가': g[[c for c in E if c[-1] in '0123']].mean(axis=1),
                         '모양 변화량': np.sqrt((g[R] ** 2).mean(axis=1)),
                         '모양 정상과의 거리': np.sqrt((m[R] ** 2).mean(axis=1))}).iloc[BASE_END:].reset_index(drop=True)


def select_signal(cand, left, held_out):
    """학습 베어링만으로 신호를 고르고 맞춘다. 반환: (이름, {b: 표준화한 값})."""
    train = [b for b in cand if b not in held_out]
    d = {b: {'left': left[b]} for b in train}
    score = {c: auc({b: -cand[b][c].to_numpy() for b in train}, d, T) for c in cand[train[0]]}
    name = max(score, key=score.get)
    mean = np.mean([cand[b][name].mean() for b in train])
    sd = np.sqrt(np.mean([((cand[b][name] - mean) ** 2).mean() for b in train]))
    return name, {b: ((cand[b][name] - mean) / sd).to_numpy() for b in cand}


def base_logit(left, held_out):
    p = np.mean([(left[b] <= T).mean() for b in left if b not in held_out])
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- 짝 비교
def win(pos, neg):
    """점수(클수록 안전). 고장 시점이 정상 시점보다 위험하게 나온 비율, 같으면 0.5."""
    n = np.sort(neg)
    lo, hi = np.searchsorted(n, pos, 'left'), np.searchsorted(n, pos, 'right')
    return float((len(n) - (lo + hi) / 2).mean() / len(n))


def matrices(scores, left, shift=None):
    """V[i, j] = i의 고장 대 j의 정상 승률. scores: {뺀 베어링들: {b: 점수}}. 반환: (기존 방식, 같은 모델)."""
    bs = list(left)
    y = {b: left[b] <= T for b in bs}
    out = np.zeros((2, len(bs), len(bs)))
    for i, a in enumerate(bs):
        for j, c in enumerate(bs):
            sa, sc = scores[(a,)][a], scores[(c,)][c]
            if shift:                                          # 고장 비율 보정: 점수 = -logit이므로 더한다
                sa, sc = sa + shift[(a,)], sc + shift[(c,)]
            out[0, i, j] = win(sa[y[a]], sc[~y[c]])
            m = scores[(a,) if i == j else (a, c) if i < j else (c, a)]
            out[1, i, j] = win(m[a][y[a]], m[c][~y[c]])
    return out


def pooled(V, P, keep=None):
    """짝 승률의 비중 평균. 기존 방식 V이면 베어링 비중이 같은 통합 AUC와 같다. keep: 베어링별 반복 횟수."""
    k = np.ones(len(P)) if keep is None else keep
    W = np.outer(k * P, k * (1 - P))
    return float((W * V).sum() / W.sum())


def parts(V, P):
    W = np.outer(P, 1 - P) / np.outer(P, 1 - P).sum()
    same, odd = np.eye(len(P), dtype=bool), np.zeros_like(W, bool)
    odd[BEARINGS.index(ODD)] = True
    masks = {'같은 베어링': same, '2_7 고장': odd & ~same, '나머지': ~odd & ~same}
    return {k: (float(W[m].sum()), float((W * V)[m].sum() / W[m].sum())) for k, m in masks.items()}


def ci_diff(Va, Vb, P, n=4000, seed=0, drop=()):
    rng, d, bs = np.random.default_rng(seed), [], [i for i, b in enumerate(BEARINGS) if b not in drop]
    for _ in range(n):
        k = np.bincount(rng.choice(bs, len(bs)), minlength=len(P))
        d.append(pooled(Va, P, k) - pooled(Vb, P, k))
    keep = np.array([b not in drop for b in BEARINGS], float)
    return pooled(Va, P, keep) - pooled(Vb, P, keep), [float(np.percentile(d, q)) for q in (2.5, 97.5)]


def risk_at(outer, left, rate, within=False):
    """안전한 순서로 rate만큼 미뤘을 때의 고장 위험 (베어링 비중 같음)."""
    s = np.concatenate([pd.Series(outer[b]).rank(pct=True) if within else outer[b] for b in left])
    y = np.concatenate([left[b] <= T for b in left])
    w = np.concatenate([np.full(len(left[b]), 1 / len(left[b])) for b in left]) / len(left)
    o = np.argsort(-s, kind='stable')
    k = min(np.searchsorted(np.cumsum(w[o]), rate), len(o) - 1)
    return float((w * y)[o][:k + 1].sum() / w[o][:k + 1].sum())


# ----------------------------------------------------------------------------- 실행
def run():
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    P = np.array([(left[b] <= T).mean() for b in BEARINGS])
    cand = {b: fft_candidates(pd.read_csv(RAW28 / f'{b}.csv')) for b in BEARINGS}
    env = pd.read_csv(ENVELOPE) if ENVELOPE.exists() else None
    cols = list(data[BEARINGS[0]]['X'])
    grow, size = [c for c in cols if c.startswith('growth')], [c for c in cols if c.startswith('size')]
    sel = {h: select_signal(cand, left, h) for h in SETS}

    X = {b: data[b]['X'] for b in BEARINGS}
    if env is not None:
        E = {}
        for b in BEARINGS:
            e = env[env.bearing == b][['periodic', 'kurtosis']].reset_index(drop=True)
            assert len(e) == len(left[b]) + BASE_END, b
            g = e - e.shift(GROWTH).fillna(e.iloc[0])
            E[b] = pd.concat([e.add_prefix('env_size_'), g.add_prefix('env_growth_')], axis=1).iloc[BASE_END:].reset_index(drop=True)
        X = {b: pd.concat([X[b], E[b]], axis=1) for b in BEARINGS}
    ec = [c for c in X[BEARINGS[0]] if c.startswith('env')]

    def frame(h, columns, single):
        d = {}
        for b in BEARINGS:
            f = X[b][columns]
            d[b] = {'X': f.assign(fft=sel[h][1][b]) if single else f, 'left': left[b]}
        return d

    def fit(kind, h, columns, single):
        d = frame(h, columns, single)
        return (make_linear(d, T, ALPHA) if kind == 'linear' else make_new_gbm(d, T))(h)

    plan = {'1 선형, FFT 하나': ('linear', [], True), '2 GBM, FFT 하나': ('gbm', [], True),
            '3 GBM, 증가': ('gbm', grow, False), '4 GBM, 증가+크기': ('gbm', grow + size, False),
            '3 선형, 증가': ('linear', grow, False), '4 선형, 증가+크기': ('linear', grow + size, False),
            '5 선형, 38개 (alpha 고정)': ('linear', grow + size + ['age'], False),
            '보조 GBM, 크기만': ('gbm', size, False), '보조 선형, 크기만': ('linear', size, False)}
    if ec:
        plan |= {'포락선 GBM, 증가+크기+포락선': ('gbm', grow + size + ec, False),
                 '포락선 선형, FFT 하나+포락선': ('linear', ec, True)}
    S = {}
    for n, (kind, columns, single) in plan.items():
        S[n] = dict(zip(SETS, Parallel(n_jobs=4)(delayed(fit)(kind, h, columns, single) for h in SETS)))
        print(n, flush=True)

    saved = pickle.load(open(CACHE / f'exp02_T{T}.pkl', 'rb'))[0]
    for n, k in (('5 GBM, 38개 (EXP 02)', '02 위험 직접 (GBM)'), ('5 선형, 38개 (EXP 02)', '02 위험 직접 (선형)')):
        o, i = saved[k]
        S[n] = {(b,): {b: o[b]} for b in BEARINGS} | {(b, c): {c: i[b][c], b: i[c][b]} for b, c in SETS[17:]}
    fixed = {'0 FFT, 17개로 고름': {b: -X[b]['growth_band_max'].to_numpy() for b in BEARINGS},
             '더미 가동 시간': {b: -X[b]['age'].to_numpy() for b in BEARINGS}}
    fixed |= {f'포락선 신호 {c}': {b: -X[b][c].to_numpy() for b in BEARINGS} for c in ec}
    S |= {n: {h: {b: s[b] for b in h} for h in SETS} for n, s in fixed.items()}
    S['0 FFT, 학습 안에서 고름'] = {h: {b: -sel[h][1][b] for b in h} for h in SETS}
    pickle.dump({'scores': S, 'selected': {h: v[0] for h, v in sel.items()}}, open(CACHE / 'exp07.pkl', 'wb'))
    return S, sel, left, P


def report(S, selected, left, P):
    from sklearn.metrics import roc_auc_score
    shift = {h: base_logit(left, h) for h in SETS}
    V = {n: matrices(s, left) for n, s in S.items()}
    ref = V['0 FFT, 17개로 고름'][0]
    odd, others = BEARINGS.index(ODD), [i for i, b in enumerate(BEARINGS) if b != ODD]
    rows, pairs, bear, infl = [], [], [], []
    for n, s in S.items():
        outer = {b: s[(b,)][b] for b in BEARINGS}
        own = {b: roc_auc_score(left[b] <= T, -outer[b]) for b in BEARINGS}
        a, m = (parts(v, P) for v in V[n])
        r = {'model': n, 'auc': pooled(V[n][0], P), 'auc_same_model': pooled(V[n][1], P)}
        r |= {f'{k} (기존)': a[k][1] for k in a} | {f'{k} (같은 모델)': m[k][1] for k in m}
        if n[0] in '12345' or '선형' in n or 'GBM' in n:
            c = matrices(s, left, shift)[0]
            r |= {'auc_prior': pooled(c, P), '2_7 고장 (비율 보정)': parts(c, P)['2_7 고장'][1]}
        r |= {'own_mean': np.mean(list(own.values())), 'own_median': np.median(list(own.values())),
              'own_late7': np.mean([own[b] for b in LATE]), 'own_other10': np.mean([own[b] for b in own if b not in LATE])}
        r |= {f'risk_{int(q * 100)}': risk_at(outer, left, q) for q in (.5, .8, .9)}
        r |= {f'risk_within_{int(q * 100)}': risk_at(outer, left, q, True) for q in (.5, .8, .9)}
        rows.append(r)
        pairs += [{'model': n, 'other': BEARINGS[j], 'cross_model': V[n][0][odd, j], 'same_model': V[n][1][odd, j],
                   'fft': ref[odd, j], 'reverse_same_model': V[n][1][j, odd]} for j in others]
        bear += [{'model': n, 'bearing': b, 'late': b in LATE, 'auc': v} for b, v in own.items()]
        for i, b in enumerate(BEARINGS):
            k = np.ones(17)
            k[i] = 0
            infl.append({'model': n, 'dropped': b, 'auc': pooled(V[n][0], P, k), 'auc_same_model': pooled(V[n][1], P, k)})
    steps = [('0 FFT, 학습 안에서 고름', '0 FFT, 17개로 고름', ()), ('1 선형, FFT 하나', '0 FFT, 학습 안에서 고름', ()),
             ('2 GBM, FFT 하나', '1 선형, FFT 하나', ()), ('3 GBM, 증가', '2 GBM, FFT 하나', ()),
             ('4 GBM, 증가+크기', '3 GBM, 증가', ()), ('5 GBM, 38개 (EXP 02)', '4 GBM, 증가+크기', ()),
             ('3 선형, 증가', '1 선형, FFT 하나', ()), ('4 선형, 증가+크기', '3 선형, 증가', ()),
             ('5 선형, 38개 (alpha 고정)', '4 선형, 증가+크기', ()), ('5 선형, 38개 (EXP 02)', '5 선형, 38개 (alpha 고정)', ()),
             ('보조 GBM, 크기만', '3 GBM, 증가', ()), ('보조 선형, 크기만', '3 선형, 증가', ()),
             ('5 GBM, 38개 (EXP 02)', '0 FFT, 17개로 고름', ()), ('5 선형, 38개 (EXP 02)', '0 FFT, 17개로 고름', ())]
    if '포락선 GBM, 증가+크기+포락선' in S:
        for d in ((), SEEN_EARLY):
            steps += [('포락선 GBM, 증가+크기+포락선', '4 GBM, 증가+크기', d), ('포락선 선형, FFT 하나+포락선', '1 선형, FFT 하나', d)]
    diffs = []
    for a, b, d in steps:
        x, y = ci_diff(V[a][0], V[b][0], P, drop=d), ci_diff(V[a][1], V[b][1], P, drop=d)
        diffs.append({'a': a, 'b': b, 'dropped': ' '.join(d), 'auc': x[0], 'auc_ci': x[1], 'same_model': y[0], 'same_model_ci': y[1]})
    for name, t in (('summary', rows), ('pairs_2_7', pairs), ('by_bearing', bear), ('influence', infl), ('diffs', diffs),
                    ('selected', [{'held_out': ' '.join(h), 'signal': v} for h, v in selected.items()])):
        pd.DataFrame(t).to_csv(OUT / f'exp07_{name}.csv', index=False)


if __name__ == '__main__':
    S, sel, left, P = run()
    report(S, {h: v[0] for h, v in sel.items()}, left, P)
