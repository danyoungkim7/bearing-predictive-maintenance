"""23번 실험 EXP 08: 고장 비율 보정 후 EXP 02~05 재평가 (FEMTO만).

아래 규칙은 실행 전에 고정했다. 기존 exp01~exp07 결과 파일은 바꾸지 않는다.

1. 보정 수식
   f_H(x)  = 베어링 집합 H를 빼고 학습한 모델이 낸 고장 logit = log(p / (1 - p))
   pi_H    = H를 뺀 학습 베어링들의 고장 비율. 베어링마다 (T분 안에 고장 나는 판단 시점의 비율)을 구해 평균한 값.
             학습 때 베어링마다 같은 비중을 주므로 모델이 실제로 본 고장 비율과 같다.
   외부 평가 베어링 b의 임계값을 고를 때 (c는 나머지 16개):
       f'(x) = f_{b,c}(x) - logit(pi_{b,c}) + logit(pi_b)
   즉 b와 c를 뺀 15개 모델의 점수를, 최종 판단에 쓰는 16개 모델(b만 뺀 것)의 눈금으로 옮긴다.
   최종 모델의 점수 f_b(x)는 바꾸지 않는다(기준 확률이 자기 학습 고장 비율이므로 보정량이 0이다).
2. 기준 확률: pi_b. b의 정답은 pi_b에도 pi_{b,c}에도 들어가지 않는다. 임계값, 확률 보정(EXP 05), alpha도
   b를 뺀 16개로만 정한다. 17개 전체의 고장 비율을 기준으로 쓴 것은 "참고(누출 있음)"로만 따로 적는다.
3. 가정: 학습 베어링이 바뀌어도 고장 시점의 특징 분포와 정상 시점의 특징 분포는 같고, 둘의 비율만 바뀐다.
   이때 logit은 상수만큼만 움직인다. 계수까지 달라지는 부분은 이 보정으로 고칠 수 없다.
   보정은 모델들의 눈금을 맞추는 것이지, 현장의 실제 고장 확률로 바꾸는 것이 아니다.
4. 임계값의 종류
   - 고정: EXP 03 전체, EXP 04의 4.8%. 최종 모델 하나의 점수에 미리 정한 값을 대므로 보정량이 0이고 결과가 같다.
   - 데이터로 선택: EXP 02, EXP 04의 위험 0.5배, EXP 05(4.8%는 고정이지만 확률 보정식을 데이터로 맞춘다). 재평가 대상이다.
   - 학습 없는 신호(FFT)는 모델이 하나라 보정할 것이 없다. 17개를 보고 고른 신호와, b를 뺀 16개에서 신호와
     임계값을 모두 고른 신호를 함께 적는다.
5. 판정: 성공 기준은 그대로다(위험비 <= 0.5, 미룸 >= 50%). H4와 H5는 원래 규칙을 보정 후 점수에 그대로 적용한다.
   H1은 01-C(RUL)와의 비교다. RUL에는 고장 비율이 없어, 같은 생각으로 log(1+RUL)의 학습 평균 차이를 옮긴 것을
   보조로 쓴다. H3은 고정 임계값이라 바뀌지 않는다.
   보조: 보정한 점수로 alpha를 다시 고른 선형.
6. 고장 비율이 정말 주원인인가 (선형, alpha 30000, 153개 모델)
   - 절편과 logit(pi_H)의 기울기와 R^2, 계수의 변화
   - 2_7을 뺀 모델과 다른 하나를 뺀 모델들의 점수 차이를 같은 시점에서 절편 몫과 계수 몫으로 나눈다.
   - 원인 확인 학습: 고장과 정상의 무게를 반반으로 맞춰 모든 모델의 학습 고장 비율을 같게 한 뒤 다시 학습한다.
   - 고장 비율의 몫 = (고장 비율을 맞춘 통합 AUC - 기존) / (같은 모델 통합 AUC - 기존).
     80% 이상이면 "주원인", 50% 미만이면 "주원인 아님", 그 사이면 "일부". 수식 보정과 반반 학습 둘 다 적는다.
   - 대조: 특징을 전혀 보지 않고 logit(pi_H)만 답하는 모델은 보정 후 통합 AUC가 0.5여야 한다.
7. 증가량 GBM의 4.7% (통합 80%를 미룰 때): 미뤄진 고장이 어느 베어링에서 왔는지 나눠 다른 단계와 비교하고,
   차이의 95% 구간을 구한다. 임계값을 학습 베어링에서 골랐을 때(실제 판단 방식)도 유지되는지 본다.

실행: python -m scripts.maintenance_decision_prior {sae|linear|report}
결과: results/23_maintenance_decision/exp08_*.csv
"""
import pickle
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from scripts.maintenance_decision import (ALPHAS, OUT, RAW28, _stack, auc, bootstrap, choose_alpha, decide, load_all,
                                          make_linear, nested_oof, per_bearing, simulate, signal_scores, summarize)
from scripts.maintenance_decision_abstain import LATE, P_HIGH, P_LOW, calibrate, log_loss, novelty
from scripts.maintenance_decision_diagnose import (ALPHA, ODD, SETS, base_logit, fft_candidates, matrices, parts,
                                                   pooled, risk_at, select_signal)
from scripts.maintenance_decision_loss import CACHE, safe_cut
from src.config import BASE_END, BEARINGS

LIMIT = 0.5


def failure_share(left, T):
    return {b: float((left[b] <= T).mean()) for b in left}


def prior(share, held_out):
    """H를 뺀 학습 베어링들의 고장 비율 pi_H."""
    return float(np.mean([v for b, v in share.items() if b not in held_out]))


def logit(p):
    return np.log(p / (1 - p))


def correct_inner(inner, share, reference=None):
    """중첩 점수를 최종 모델의 눈금으로 옮긴다. 점수 = -logit이므로 부호가 반대다.

    inner[b][c]: b와 c를 뺀 모델이 c에 준 점수. reference(b)가 없으면 pi_b (b를 뺀 16개의 고장 비율).
    """
    ref = reference or (lambda b: prior(share, (b,)))
    return {b: {c: s + logit(prior(share, (b, c))) - logit(ref(b)) for c, s in v.items()} for b, v in inner.items()}


def correct_inner_rul(inner, left):
    """RUL 모델의 같은 보정: log(1+RUL)의 학습 평균 차이를 옮긴다."""
    m = {b: np.log1p(left[b]).mean() for b in left}
    mean = lambda h: np.mean([v for b, v in m.items() if b not in h])
    return {b: {c: np.expm1(np.log1p(s) - mean((b, c)) + mean((b,))).clip(0) for c, s in v.items()}
            for b, v in inner.items()}


def as_nested(scores):
    """{뺀 베어링들: {b: 점수}} → (outer, inner)."""
    get = lambda b, c: scores[(b, c) if (b, c) in scores else (c, b)]
    return {b: scores[(b,)][b] for b in BEARINGS}, {b: {c: get(b, c)[c] for c in BEARINGS if c != b} for b in BEARINGS}


def fit_linear(data, T, held_out, balanced=False):
    """make_linear(alpha 고정)와 같은 학습. 계수까지 돌려준다. balanced: 고장과 정상의 무게를 반반으로."""
    X, left, w = _stack(data, held_out)
    y = left <= T
    if balanced:
        w = w * np.where(y, 0.5 / w[y].sum(), 0.5 / w[~y].sum()) * len(w)
    sc = StandardScaler().fit(X.clip(-8, 8))
    m = LogisticRegression(C=1 / (2 * ALPHA), max_iter=2000).fit(sc.transform(X.clip(-8, 8)), y, sample_weight=w)
    f = {b: -m.decision_function(sc.transform(d['X'].to_numpy().clip(-8, 8))) for b, d in data.items()}
    return {'score': f, 'intercept': float(m.intercept_[0]), 'coef': m.coef_[0]}


# ----------------------------------------------------------------------------- 학습이 필요한 부분
def run_sae(T=10):
    """EXP 04의 중첩 점수는 저장하지 않았으므로 같은 설정으로 다시 학습한다."""
    from scripts.maintenance_decision_sae import linear, sae_model
    data = load_all()
    res = {'선형 + SAE': linear(data, 0, T), 'GBM + SAE': nested_oof(sae_model(data, 0, 'gbm', T), BEARINGS, n_jobs=3)}
    pickle.dump(res, open(CACHE / f'exp04_T{T}.pkl', 'wb'))


def run_linear(T=10):
    data = load_all()
    cand = {b: fft_candidates(pd.read_csv(RAW28 / f'{b}.csv')) for b in BEARINGS}
    left = {b: data[b]['left'] for b in BEARINGS}

    def one(h):
        z = select_signal(cand, left, h)[1]
        single = {b: {'X': pd.DataFrame({'fft': z[b]}), 'left': left[b]} for b in BEARINGS}
        return {(n, k): fit_linear(d, T, h, k) for n, d in (('FFT 하나', single), ('38개', data)) for k in (False, True)}
    fits = dict(zip(SETS, Parallel(n_jobs=2)(delayed(one)(h) for h in SETS)))
    grid = {a: nested_oof(make_linear(data, T, a), BEARINGS, n_jobs=2) for a in ALPHAS}
    pickle.dump({'fits': fits, 'grid': grid}, open(CACHE / 'exp08_linear.pkl', 'wb'))


# ----------------------------------------------------------------------------- 재평가
def evaluate(post, data, T):
    M = per_bearing(post, data, T)
    return M, {**summarize(M), **simulate(post, data, T), **{f'{k}_ci': v for k, v in bootstrap(M).items()}}


def compare(A, B):
    a, b, ci = summarize(A), summarize(B), bootstrap(A, B)
    return {**{k: a[k] - b[k] for k in ci}, **{f'{k}_ci': v for k, v in ci.items()}}


def abstain_policies(outer, inner, data, T, strange):
    p, pmax = calibrate(outer, inner, data, T)
    base = {b: p[b] <= P_LOW for b in p}
    both = {b: base[b] & (pmax[b] <= P_LOW) for b in p}
    return p, {'보정식': base, '보정식 + 낯섦 보류': {b: base[b] & ~strange[b] for b in p}, '보정식 + 불일치 보류': both,
               '보정식 + 보류(둘 다)': {b: both[b] & ~strange[b] for b in p}}


def reevaluate():
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    strange = novelty(data)
    rows, bear, diffs, keep = [], [], [], {}

    def add(exp, kind, T, model, policy, version, post, extra=None):
        M, r = evaluate(post, data, T)
        keep[exp, T, model, policy, version] = M
        rows.append({'exp': exp, 'threshold': kind, 'T': T, 'model': model, 'policy': policy, 'version': version, **r, **(extra or {})})
        bear.extend({'exp': exp, 'T': T, 'model': model, 'policy': policy, 'version': version, 'bearing': b,
                     'postponed': m[0], 'missed_share': m[1] / m[3]} for b, m in zip(post, M))

    for T in (10, 30, 60):
        share = failure_share(left, T)
        whole = prior(share, ())
        saved = pickle.load(open(CACHE / f'exp02_T{T}.pkl', 'rb'))[0]
        models = {'선형': saved['02 위험 직접 (선형)'], 'GBM': saved['02 위험 직접 (GBM)']}
        for n, (o, i) in models.items():
            for lim in (0.5, 0.4):
                for v, inn in (('보정 전', i), ('보정 후', correct_inner(i, share)),
                               ('참고(누출 있음)', correct_inner(i, share, lambda b: whole))):
                    out = o if v != '참고(누출 있음)' else {b: s + logit(prior(share, (b,))) - logit(whole) for b, s in o.items()}
                    add('EXP 02', '데이터로 선택', T, n, f'위험 {lim}배', v, decide(out, inn, data, T, lim)[0])
            add('EXP 03', '고정', T, n, '4.8%', '보정 전 = 후', {b: s >= safe_cut(20) for b, s in o.items()})
            for v, inn in (('보정 전', i), ('보정 후', correct_inner(i, share))):
                p, pol = abstain_policies(o, inn, data, T, strange)
                for k, post in pol.items():
                    add('EXP 05', '확률 보정식을 데이터로 맞춤', T, n, k, v, post,
                        {'abstained': np.mean([(~post[b] & (p[b] <= P_HIGH)).mean() for b in p]), 'log_loss': log_loss(p, data, T),
                         'late7_wrong_postpone': np.mean([post[b][left[b] <= T].mean() for b in LATE])})
                    if k != '보정식':
                        diffs.append({'exp': 'EXP 05', 'T': T, 'version': v, 'a': f'{n} {k}', 'b': f'{n} 보정식',
                                      **compare(keep['EXP 05', T, n, k, v], keep['EXP 05', T, n, '보정식', v])})
        add('FFT', '데이터로 선택', T, 'FFT, 17개로 고름', '위험 0.5배', '보정 없음', decide(*signal_scores(data, 'growth_band_max'), data, T, LIMIT)[0])

    T, share = 10, failure_share(left, 10)
    cand = {b: fft_candidates(pd.read_csv(RAW28 / f'{b}.csv')) for b in BEARINGS}
    z = {b: select_signal(cand, left, (b,))[1] for b in BEARINGS}
    fft = {b: -z[b][b] for b in BEARINGS}, {b: {c: -z[b][c] for c in BEARINGS if c != b} for b in BEARINGS}
    add('FFT', '데이터로 선택', T, 'FFT, 학습 안에서 고름', '위험 0.5배', '보정 없음', decide(*fft, data, T, LIMIT)[0])

    sae = pickle.load(open(CACHE / 'exp04_T10.pkl', 'rb'))
    e7 = pickle.load(open(CACHE / 'exp07.pkl', 'rb'))['scores']
    more = [('EXP 04', n, *sae[n][:2]) for n in sae]
    more += [('EXP 07', n, *as_nested(e7[n])) for n in ('3 GBM, 증가', '4 GBM, 증가+크기', '5 선형, 38개 (alpha 고정)')]
    grid = pickle.load(open(CACHE / 'exp08_linear.pkl', 'rb'))['grid']
    fixed = {a: (o, correct_inner(i, share)) for a, (o, i) in grid.items()}
    o, i, alpha = choose_alpha(fixed, data, T)
    add('EXP 02', '데이터로 선택', T, '선형 (alpha도 다시 고름)', '위험 0.5배', '보정 후', decide(o, i, data, T, LIMIT)[0],
        {'note': str(alpha)})
    for exp, n, o, i in more:
        for v, inn in (('보정 전', i), ('보정 후', correct_inner(i, share))):
            add(exp, '데이터로 선택', T, n, '위험 0.5배', v, decide(o, inn, data, T, LIMIT)[0])
        if exp == 'EXP 04':
            add(exp, '고정', T, n, '4.8%', '보정 전 = 후', {b: s >= safe_cut(20) for b, s in o.items()})
    rul = pickle.load(open(CACHE / 'exp01.pkl', 'rb'))
    rul = (rul[0] if isinstance(rul, tuple) else rul)['01-C 새 RUL (선형)']
    for v, inn in (('보정 전', rul[1]), ('보정 후', correct_inner_rul(rul[1], left))):
        add('EXP 01', '데이터로 선택', T, '01-C RUL (선형)', '위험 0.5배', v, decide(rul[0], inn, data, T, LIMIT)[0])

    g = lambda e, n, v, pol='위험 0.5배': keep[e, 10, n, pol, v]
    pairs = [('H1', ('EXP 02', '선형'), ('EXP 01', '01-C RUL (선형)')), ('H4', ('EXP 04', '선형 + SAE'), ('EXP 02', '선형')),
             ('H4 보조', ('EXP 04', 'GBM + SAE'), ('EXP 02', 'GBM'))]
    for v in ('보정 전', '보정 후'):
        diffs += [{'exp': h, 'T': 10, 'version': v, 'a': a[1], 'b': b[1], **compare(g(*a, v), g(*b, v))} for h, a, b in pairs]
        for e, n in (('EXP 02', '선형'), ('EXP 02', 'GBM'), ('EXP 04', '선형 + SAE'), ('EXP 07', '3 GBM, 증가'), ('EXP 07', '4 GBM, 증가+크기')):
            for f in ('FFT, 17개로 고름', 'FFT, 학습 안에서 고름'):
                diffs.append({'exp': 'FFT와 비교', 'T': 10, 'version': v, 'a': n, 'b': f, **compare(g(e, n, v), g('FFT', f, '보정 없음'))})
    for e, n in (('EXP 02', '선형'), ('EXP 02', 'GBM'), ('EXP 04', '선형 + SAE'), ('EXP 04', 'GBM + SAE')):
        diffs.append({'exp': '보정 효과', 'T': 10, 'version': '후 - 전', 'a': n, 'b': n, **compare(g(e, n, '보정 후'), g(e, n, '보정 전'))})
    for name, t in (('table', rows), ('by_bearing', bear), ('diffs', diffs)):
        pd.DataFrame(t).to_csv(OUT / f'exp08_{name}.csv', index=False)


# ----------------------------------------------------------------------------- 고장 비율이 주원인인가
def cause(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    share, P = failure_share(left, T), np.array([(left[b] <= T).mean() for b in BEARINGS])
    fits = pickle.load(open(CACHE / 'exp08_linear.pkl', 'rb'))['fits']
    shift = {h: base_logit(left, h) for h in SETS}
    rows, models = [], []
    flat = {h: {b: np.full(len(left[b]), -shift[h]) for b in h} for h in SETS}
    rows.append({'input': '없음 (고장 비율만 답함)', 'raw': pooled(matrices(flat, left)[0], P),
                 'prior_corrected': pooled(matrices(flat, left, shift)[0], P)})
    for n in ('FFT 하나', '38개'):
        F = {k: {h: fits[h][n, k] for h in SETS} for k in (False, True)}
        S = {k: {h: {b: F[k][h]['score'][b] for b in h} for h in SETS} for k in F}
        icpt = {h: F[False][h]['intercept'] for h in SETS}
        V, Vb = matrices(S[False], left), matrices(S[True], left)
        raw, same = pooled(V[0], P), pooled(V[1], P)
        r = {'input': n, 'raw': raw, 'same_model': same, 'prior_corrected': pooled(matrices(S[False], left, shift)[0], P),
             'no_intercept': pooled(matrices(S[False], left, icpt)[0], P), 'balanced_raw': pooled(Vb[0], P), 'balanced_same_model': pooled(Vb[1], P)}
        r |= {f'share_{k}': (r[k] - raw) / (same - raw) for k in ('prior_corrected', 'no_intercept', 'balanced_raw')}
        for k, m in (('raw', V[0]), ('same_model', V[1]), ('balanced_raw', Vb[0])):
            r[f'win_2_7_{k}'] = parts(m, P)['2_7 고장'][1]
        x, y = np.array([shift[h] for h in SETS]), np.array([icpt[h] for h in SETS])
        r['slope'], r['r2'] = np.polyfit(x, y, 1)[0], np.corrcoef(x, y)[0, 1] ** 2
        # 같은 시점에서 2_7을 뺀 모델 - 다른 하나를 뺀 16개 모델의 평균 (고장 logit)
        others = [b for b in BEARINGS if b != ODD]
        at = lambda h, b: -F[False][h]['score'][b]
        d_i = icpt[(ODD,)] - np.mean([icpt[(c,)] for c in others])
        d_p = shift[(ODD,)] - np.mean([shift[(c,)] for c in others])
        r |= {'d_intercept': d_i, 'd_logit_prior': d_p}
        for tag, b_set in (('2_7 고장 시점', [ODD]), ('다른 베어링 정상 시점', others)):
            pick = {b: (left[b] <= T) if tag[:3] == ODD[-3:] else (left[b] > T) for b in b_set}
            tot = np.mean([np.mean([at((ODD,), b)[pick[b]].mean() - at((c,), b)[pick[b]].mean() for c in others if c != b]) for b in b_set])
            r[f'd_score {tag}'], r[f'd_coef {tag}'] = tot, tot - d_i
        c0 = np.mean([F[False][(c,)]['coef'] for c in others], 0)
        c1 = F[False][(ODD,)]['coef']
        r |= {'coef_norm_2_7_out': np.linalg.norm(c1), 'coef_norm_others': np.linalg.norm(c0),
              'coef_cosine': c1 @ c0 / np.linalg.norm(c1) / np.linalg.norm(c0),
              'coef_cosine_min_others': min(F[False][(c,)]['coef'] @ c0 / np.linalg.norm(F[False][(c,)]['coef']) / np.linalg.norm(c0) for c in others)}
        rows.append(r)
        models += [{'input': n, 'held_out': ' '.join(h), 'has_2_7_out': ODD in h, 'prior': prior(share, h), 'logit_prior': shift[h],
                    'intercept': icpt[h], 'coef_norm': np.linalg.norm(F[False][h]['coef']),
                    'coef_fft_max_growth': F[False][h]['coef'][0 if n == 'FFT 하나' else list(data[ODD]['X']).index('growth_band_max')]} for h in SETS]
    pd.DataFrame(rows).T.to_csv(OUT / 'exp08_cause.csv', header=False)
    pd.DataFrame(models).to_csv(OUT / 'exp08_models.csv', index=False)


# ----------------------------------------------------------------------------- 증가량 GBM의 4.7%
def postponed_failures(outer, left, rate, T=10):
    """통합 rate를 미룰 때 베어링별로 (미룬 무게, 미뤄진 고장 무게)."""
    s, y, k = (np.concatenate(v) for v in zip(*[(outer[b], left[b] <= T, np.full(len(left[b]), i)) for i, b in enumerate(left)]))
    w = np.concatenate([np.full(len(left[b]), 1 / len(left[b])) for b in left]) / len(left)
    o = np.argsort(-s, kind='stable')
    o = o[:min(np.searchsorted(np.cumsum(w[o]), rate), len(o) - 1) + 1]
    n = len(left)
    return np.bincount(k[o], w[o], n), np.bincount(k[o], (w * y)[o], n)


def growth_gbm(T=10):
    data = load_all()
    left = {b: data[b]['left'] for b in BEARINGS}
    e7 = pickle.load(open(CACHE / 'exp07.pkl', 'rb'))['scores']
    names = ['0 FFT, 학습 안에서 고름', '2 GBM, FFT 하나', '3 GBM, 증가', '4 GBM, 증가+크기', '5 GBM, 38개 (EXP 02)']
    outer = {n: {b: e7[n][(b,)][b] for b in BEARINGS} for n in names}
    rows, comp = [], []
    for n in names:
        w, f = postponed_failures(outer[n], left, 0.8)
        rows += [{'model': n, 'bearing': b, 'postponed': w[i] * 17, 'risk_part': f[i] / w.sum()} for i, b in enumerate(BEARINGS)]
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, 17, 17) for _ in range(1000)]

    def boot(n):
        r = []
        for d in draws:
            o = {i: outer[n][BEARINGS[j]] for i, j in enumerate(d)}
            r.append(risk_at(o, {i: left[BEARINGS[j]] for i, j in enumerate(d)}, 0.8))
        return np.array(r)
    B = dict(zip(names, Parallel(n_jobs=4)(delayed(boot)(n) for n in names)))
    for n in names:
        r = {'model': n, **{f'risk_{q}': risk_at(outer[n], left, q / 100) for q in (60, 70, 75, 80, 85, 90)}}
        no = [b for b in BEARINGS if b != ODD]
        r['risk_80_without_2_7'] = risk_at(outer[n], {b: left[b] for b in no}, 0.8)
        d = B['3 GBM, 증가'] - B[n]
        r |= {'growth_minus_this': risk_at(outer['3 GBM, 증가'], left, .8) - r['risk_80'], 'ci': [float(np.percentile(d, q)) for q in (2.5, 97.5)]}
        comp.append(r)
    pd.DataFrame(rows).to_csv(OUT / 'exp08_growth_by_bearing.csv', index=False)
    pd.DataFrame(comp).to_csv(OUT / 'exp08_growth_risk.csv', index=False)
    # 2_7의 고장 시점이 다른 베어링의 정상 시점보다 큰 비율을 입력마다
    X = {b: data[b]['X'] for b in BEARINGS}
    y = left[ODD] <= T
    feat = []
    for c in X[ODD]:
        v = X[ODD][c].to_numpy()[y]
        w = [(np.searchsorted(np.sort(a := X[b][c].to_numpy()[left[b] > T]), v) / len(a)).mean() for b in BEARINGS if b != ODD]
        feat.append({'feature': c, 'kind': c.split('_')[0], 'win_2_7': np.mean(w)})
    pd.DataFrame(feat).to_csv(OUT / 'exp08_growth_features.csv', index=False)


if __name__ == '__main__':
    for step in sys.argv[1:]:
        {'sae': run_sae, 'linear': run_linear, 'cause': cause, 'growth': growth_gbm, 'report': reevaluate}[step]()
