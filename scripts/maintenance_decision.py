"""23번 실험: "다음 정비(T분 뒤)까지 교체를 미뤄도 되는가"를 여러 모델로 판단하고 같은 자로 채점한다.

설계서(2026-12-28 확정)의 EXP 01, EXP 02. 아래 규칙은 실행 전에 정했고 결과를 본 뒤 바꾸지 않는다.

문제
- 판단 시점 : 정상 기준을 확보한 뒤(110번째 측정 이후)의 모든 측정. 경보를 기다리지 않는다.
- 정답      : T분 안에 고장 나면 1, 버티면 0. T = 10(주), 30·60(보조)
- 데이터    : FEMTO 17개. XJTU-SY와 Ferrara는 쓰지 않는다.

모델 (점수가 클수록 안전)
- 01-A       : 기존 배포 GBM(경보 후 RUL). 예측 RUL > T 이면 미룸. 경보 전과 미탐지 베어링은 미룸
- 01-B       : 01-A와 같은 예측, 여유 시간을 학습 베어링에서 고름
- 01-C 선형  : 새 입력 38개로 전 구간 RUL(log1p 분)을 학습한 Ridge + 여유 시간
- 01-C GBM   : 같은 입력·정답의 GBM(기존 설정) + 여유 시간 (보조)
- 02 선형    : 같은 입력으로 "T분 안에 고장"을 학습한 로지스틱 회귀 + 임계값
- 02 GBM     : 같은 입력·정답의 GBM 분류 (보조)
- 기준선     : 항상 교체, 항상 미룸(항상 보류는 채점상 항상 교체와 같음), 가동 시간만, RMS 증가, FFT 최대 대역 증가
주 비교(H1)는 T=10의 01-C 선형과 02 선형이다. 설계서에서 EXP 02의 첫 모델이 로지스틱 회귀이기 때문이다.

임계값·여유 시간
- 평가 베어링을 뺀 16개에서, 그 16개끼리 다시 하나씩 뺀 예측(중첩 LOBO)으로 고른다.
- "미룸의 고장 위험 <= 원래 위험의 LIMIT배"를 지키면서 가장 많이 미루는 값. LIMIT = 0.5(주), 0.4(보조)
- 지키는 값이 없으면 가장 엄격하게 둔다(01-A/B는 경보 뒤 항상 교체, 나머지는 항상 교체).
- 규제 강도(Ridge alpha, 로지스틱 C)도 같은 예측에서 각 모델 자신의 손실로 고른다.

채점 (베어링마다 같은 무게)
- 위험(미룬 것 중 고장 비율), 미룬 비율, 위험비(위험 / 원래 위험). 성공 = 위험비 <= 0.5 그리고 미룬 비율 >= 50%
- 비용 = 20 x (미뤘는데 고장) + 1 x (버틸 수 있는데 교체), 판단 1회 평균. H2의 순위 비교에 쓴다.
- 네 가지 실수: T분마다 정비 기회가 오는 시뮬레이션. 시작 시점은 60개로 바꿔 평균한다.
- 95% 구간은 베어링을 다시 뽑은 bootstrap 2,000회. 차이의 구간이 0을 포함하면 "구분하지 못했다"로 쓴다.

실행 (프로젝트 루트): python -m scripts.maintenance_decision {exp01|exp02} [T ...]
결과: results/23_maintenance_decision/
"""
import json
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from src.config import BASE_END, BASE_START, BEARINGS, GBM_PARAMS, INTERVAL_MIN, RESULTS_PATH, ROOT
from src.features import extract_features, normalize_by_own_baseline
from src.alarm import detect_fpt_rms
from src.rul import build_post_features, fit_gbm, predict_gbm

RAW28 = ROOT / 'data' / 'processed' / 'raw_dual_axis_v1'
OUT = RESULTS_PATH / '23_maintenance_decision'
HORIZONS = (10, 30, 60)
LIMITS = (0.5, 0.4)
COST_MISS = 20
SMOOTH, GROWTH = 10, 30                      # 이동 중앙값 10회, 5분 전과의 차이
ALPHAS = (30, 300, 3000, 30000)              # 로지스틱의 C는 1 / (2 * alpha)


# ----------------------------------------------------------------------------- 입력
def build_inputs(df):
    """28개 특징 원본 → 입력 38개. 과거 측정만 쓴다. 크기 18 + 5분 증가 18 + 최대 대역 증가 1 + 가동 시간 1."""
    q = pd.DataFrame({f'{a}_rms': np.log(df[f'{a}_rms']) for a in 'hv'})
    for a in 'hv':
        for k in range(8):
            q[f'{a}_band{k}'] = np.log((df[f'{a}_band{k}'] * df[f'{a}_fft_power']).clip(1e-12))
    q = q - q.iloc[BASE_START:BASE_END].median()
    size = q.rolling(SMOOTH, min_periods=1).median()
    growth = size - size.shift(GROWTH).fillna(size.iloc[0])
    X = pd.concat([size.add_prefix('size_'), growth.add_prefix('growth_')], axis=1)
    X['growth_band_max'] = growth[[c for c in growth if 'band' in c]].max(axis=1)
    X['age'] = np.log1p(np.arange(len(df)) * INTERVAL_MIN)
    return X


def load_all():
    """{bearing: dict(X, left)}. 판단 시점(BASE_END 이후)만 남긴다. left = 마지막 측정까지 남은 분."""
    out = {}
    for b in BEARINGS:
        df = pd.read_csv(RAW28 / f'{b}.csv')
        left = (len(df) - 1 - np.arange(len(df))) * INTERVAL_MIN
        out[b] = {'X': build_inputs(df).iloc[BASE_END:].reset_index(drop=True), 'left': left[BASE_END:]}
    return out


# ----------------------------------------------------------------------------- 중첩 LOBO
def nested_oof(fit_predict, bearings, n_jobs=1):
    """fit_predict(제외할 베어링들) → {제외한 베어링: 점수}.

    반환: outer[b] = b를 뺀 모델의 b 예측, inner[b][c] = b와 c를 뺀 모델의 c 예측.
    """
    jobs = [(b,) for b in bearings] + list(combinations(bearings, 2))
    res = Parallel(n_jobs=n_jobs)(delayed(fit_predict)(j) for j in jobs)
    outer, inner = {}, {b: {} for b in bearings}
    for j, r in zip(jobs, res):
        if len(j) == 1:
            outer[j[0]] = r[j[0]]
        else:
            b, c = j
            inner[b][c], inner[c][b] = r[c], r[b]
    return outer, inner


def bearing_weights(parts):
    return np.concatenate([np.full(len(p), 1 / len(p)) for p in parts])


def _stack(data, held_out):
    train = [b for b in data if b not in held_out]
    X = np.vstack([data[b]['X'].to_numpy() for b in train])
    left = np.concatenate([data[b]['left'] for b in train])
    w = bearing_weights([data[b]['left'] for b in train])
    return X, left, w * len(w) / w.sum()


def make_linear(data, target, alpha):
    """target: 'rul' 또는 T(분). 점수는 예측 RUL(분) 또는 -고장 확률의 logit."""
    def run(held_out):
        X, left, w = _stack(data, held_out)
        sc = StandardScaler().fit(X.clip(-8, 8))
        Z = sc.transform(X.clip(-8, 8))
        if target == 'rul':
            m = Ridge(alpha=alpha).fit(Z, np.log1p(left), sample_weight=w)
            f = lambda A: np.expm1(m.predict(A)).clip(0)
        else:
            m = LogisticRegression(C=1 / (2 * alpha), max_iter=2000).fit(Z, left <= target, sample_weight=w)
            f = lambda A: -m.decision_function(A)
        return {b: f(sc.transform(data[b]['X'].to_numpy().clip(-8, 8))) for b in held_out}
    return run


def make_new_gbm(data, target):
    def run(held_out):
        X, left, w = _stack(data, held_out)
        if target == 'rul':
            m = HistGradientBoostingRegressor(**GBM_PARAMS).fit(X, np.log1p(left), sample_weight=w)
            f = lambda A: np.expm1(m.predict(A)).clip(0)
        else:
            p = {k: v for k, v in GBM_PARAMS.items() if k != 'loss'}
            m = HistGradientBoostingClassifier(early_stopping=False, **p).fit(X, left <= target, sample_weight=w)
            f = lambda A: -m.decision_function(A)
        return {b: f(data[b]['X'].to_numpy()) for b in held_out}
    return run


def existing_rul(data):
    """기존 배포 GBM. 경보 전과 미탐지 베어링의 점수는 +inf(미룸). 반환: (fit_predict, 경보 시점)."""
    norm, fpt = {}, {}
    for b in data:
        f = extract_features(b)
        fpt[b] = detect_fpt_rms(f['rms'].to_numpy())
        norm[b] = normalize_by_own_baseline(f)
    info = {b: build_post_features(norm[b], fpt[b]) for b in data if fpt[b] is not None}

    def run(held_out):
        train = [b for b in info if b not in held_out]
        out = {b: np.full(len(data[b]['left']), np.inf) for b in held_out}
        if any(b in info for b in held_out):
            m = fit_gbm(np.vstack([info[b][0] for b in train]), np.concatenate([info[b][1] for b in train]))
            for b in held_out:
                if b in info:
                    pred = predict_gbm(m, info[b][0]) * INTERVAL_MIN
                    out[b][-len(pred):] = pred
        return out
    return run, fpt


# ----------------------------------------------------------------------------- 임계값과 채점
def pick_threshold(score, fail, w, limit):
    """점수 >= 임계값이면 미룸. 위험 <= limit x 원래 위험을 지키며 가장 많이 미루는 임계값. 없으면 +inf."""
    o = np.argsort(-score, kind='stable')
    s, cw, cf = score[o], np.cumsum(w[o]), np.cumsum((w * fail)[o])
    last = np.r_[s[1:] != s[:-1], True]                        # 같은 점수는 함께 미룬다
    ok = last & (cf <= limit * np.average(fail, weights=w) * cw)
    return s[np.where(ok)[0][-1]] if ok.any() else np.inf


def decide(outer, inner, data, T, limit):
    """베어링마다 나머지 16개의 중첩 예측으로 임계값을 정해 판단. 반환: {b: 미룸 여부}, {b: 임계값}."""
    post, thr = {}, {}
    for b in outer:
        cs = list(inner[b])
        s = np.concatenate([inner[b][c] for c in cs])
        y = np.concatenate([data[c]['left'] <= T for c in cs]).astype(float)
        thr[b] = pick_threshold(s, y, bearing_weights([inner[b][c] for c in cs]), limit)
        post[b] = outer[b] >= thr[b]
    return post, thr


def per_bearing(post, data, T):
    """베어링별 (미룸, 미뤘는데 고장, 버티는데 교체, 고장)의 비율. 모든 지표가 이 네 값에서 나온다."""
    rows = []
    for b, p in post.items():
        y = data[b]['left'] <= T
        rows.append([p.mean(), (p & y).mean(), (~p & ~y).mean(), y.mean()])
    return np.array(rows)


def summarize(M):
    m = M.mean(0)
    risk = m[1] / m[0] if m[0] > 0 else np.nan
    return {'postponed': m[0], 'risk': risk, 'base': m[3], 'risk_ratio': risk / m[3],
            'false_alarm': m[2], 'cost': COST_MISS * m[1] + m[2]}


def bootstrap(M, ref=None, n=2000, seed=0):
    """베어링 bootstrap 95% 구간. ref가 있으면 M - ref 차이의 구간."""
    rng, rows = np.random.default_rng(seed), []
    for _ in range(n):
        i = rng.integers(0, len(M), len(M))
        a = summarize(M[i])
        if ref is not None:
            r = summarize(ref[i])
            a = {k: a[k] - r[k] for k in a}
        rows.append(a)
    d = pd.DataFrame(rows)
    return {k: [float(np.nanpercentile(d[k], q)) for q in (2.5, 97.5)] for k in ('postponed', 'risk_ratio', 'cost')}


def simulate(post, data, T, n_offsets=60):
    """T분마다 정비 기회. 교체 답이 나온 첫 기회에 교체한다. 반환: 네 가지 실수의 베어링 평균."""
    step = int(round(T / INTERVAL_MIN))
    miss = late = waste = replaced = 0.0
    for b, p in post.items():
        n, life = len(p), (BASE_END + len(p) - 1) * INTERVAL_MIN
        offs = np.unique(np.linspace(0, step - 1, min(n_offsets, step)).astype(int))
        for o in offs:
            stops = np.arange(o, n - 1, step)
            hit = stops[~p[stops]] if len(stops) else stops
            if len(hit):
                replaced += 1 / len(offs)
                waste += data[b]['left'][hit[0]] / life / len(offs)
            else:
                after = stops[-1] + 1 if len(stops) else 0
                if (~p[after:]).any():
                    late += 1 / len(offs)
                else:
                    miss += 1 / len(offs)
    k = len(post)
    return {'missed': miss / k, 'late': late / k, 'prevented': replaced / k,
            'wasted_life': waste / replaced if replaced else np.nan}


def auc(outer, data, T):
    from sklearn.metrics import roc_auc_score
    s = np.concatenate([outer[b] for b in outer])
    y = np.concatenate([data[b]['left'] <= T for b in outer])
    s = np.where(np.isinf(s), 1e9, s)
    return roc_auc_score(y, -s, sample_weight=bearing_weights([outer[b] for b in outer]))


def choose_alpha(preds, data, target):
    """평가 베어링마다 중첩 예측의 손실이 가장 작은 alpha를 고른다. preds: {alpha: (outer, inner)}."""
    outer, inner, chosen = {}, {}, {}
    for b in data:
        loss = {}
        for a, (_, inn) in preds.items():
            e = []
            for c, s in inn[b].items():
                left = data[c]['left']
                if target == 'rul':
                    e.append(np.abs(np.log1p(s) - np.log1p(left)).mean())
                else:
                    e.append(np.logaddexp(0, np.where(left <= target, s, -s)).mean())
            loss[a] = np.mean(e)
        a = min(loss, key=loss.get)
        chosen[b], outer[b], inner[b] = a, preds[a][0][b], preds[a][1][b]
    return outer, inner, chosen


def signal_scores(data, col):
    """학습이 필요 없는 신호 하나. 값이 작을수록 안전."""
    s = {b: -data[b]['X'][col].to_numpy() for b in data}
    return s, {b: {c: s[c] for c in data if c != b} for b in data}


# ----------------------------------------------------------------------------- 실행
def run_exp01(data):
    fp, fpt = existing_rul(data)
    models = {'01-B 기존 RUL + 여유': nested_oof(fp, BEARINGS, n_jobs=4)}
    lin = {a: nested_oof(make_linear(data, 'rul', a), BEARINGS, n_jobs=4) for a in ALPHAS}
    o, i, chosen = choose_alpha(lin, data, 'rul')
    models['01-C 새 RUL (선형)'] = (o, i)
    models['01-C 새 RUL (GBM)'] = nested_oof(make_new_gbm(data, 'rul'), BEARINGS, n_jobs=4)
    return models, {'fpt': fpt, 'alpha': chosen}


def run_exp02(data, T):
    lin = {a: nested_oof(make_linear(data, T, a), BEARINGS, n_jobs=4) for a in ALPHAS}
    o, i, chosen = choose_alpha(lin, data, T)
    return {'02 위험 직접 (선형)': (o, i),
            '02 위험 직접 (GBM)': nested_oof(make_new_gbm(data, T), BEARINGS, n_jobs=4)}, {'alpha': chosen}


def rul_errors(outer, data, fpt):
    """RUL 오차(분). 경보 후 구간(12개 베어링)과 전 구간."""
    after = [np.abs(outer[b] - data[b]['left'])[fpt[b] - BASE_END:] for b in outer if fpt[b] is not None]
    out = {'after_micro': np.concatenate(after).mean(), 'after_macro': np.mean([e.mean() for e in after])}
    if all(np.isfinite(outer[b]).all() for b in outer):
        out['all_macro'] = np.mean([np.abs(outer[b] - data[b]['left']).mean() for b in outer])
    return out


def score_all(models, data, T, extra_posts=None):
    rows, posts = [], {}
    for name, (outer, inner) in models.items():
        for lim in LIMITS:
            posts[name, lim], thr = decide(outer, inner, data, T, lim)
            rows.append({'model': name, 'limit': lim, 'auc': auc(outer, data, T),
                         'thr_median': float(np.median(list(thr.values())))})
    for name, p in (extra_posts or {}).items():
        posts[name, None] = p
        rows.append({'model': name, 'limit': None})
    for r in rows:
        p = posts[r['model'], r['limit']]
        M = per_bearing(p, data, T)
        ci = bootstrap(M)
        r.update(T=T, **summarize(M), **simulate(p, data, T))
        r.update({f'{k}_lo': v[0] for k, v in ci.items()} | {f'{k}_hi': v[1] for k, v in ci.items()})
    return pd.DataFrame(rows), posts


def main(exp, horizons=HORIZONS):
    import pickle
    OUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / 'data' / 'processed' / 'maintenance_decision'
    cache.mkdir(parents=True, exist_ok=True)
    data = load_all()
    base = {'가동 시간만': 'age', 'RMS 증가': 'growth_h_rms', 'FFT 최대 대역 증가': 'growth_band_max'}
    if exp == 'exp01':
        models, info = run_exp01(data)
        pickle.dump((models, info), open(cache / 'exp01.pkl', 'wb'))
        err = {n: rul_errors(o, data, info['fpt']) for n, (o, _) in models.items()}
        json.dump({'rul_error_min': err, 'alpha': info['alpha'], 'fpt': info['fpt']},
                  open(OUT / 'exp01_info.json', 'w'), ensure_ascii=False, indent=1)
    models, info = pickle.load(open(cache / 'exp01.pkl', 'rb'))
    tables, bear, diffs = [], [], []
    for T in horizons:
        ms = {**models, **{n: signal_scores(data, c) for n, c in base.items()}}
        if exp == 'exp02':
            new, inf2 = run_exp02(data, T)
            pickle.dump((new, inf2), open(cache / f'exp02_T{T}.pkl', 'wb'))
            ms = {**new, **ms}
        n_ = {b: len(data[b]['left']) for b in data}
        old = models['01-B 기존 RUL + 여유'][0]
        extra = {'01-A 기존 RUL 그대로': {b: old[b] > T for b in data},
                 '항상 교체': {b: np.zeros(n_[b], bool) for b in data},
                 '항상 미룸': {b: np.ones(n_[b], bool) for b in data}}
        tab, posts = score_all(ms, data, T, extra)
        tables.append(tab)
        for (name, lim), p in posts.items():
            M = per_bearing(p, data, T)
            bear += [{'T': T, 'model': name, 'limit': lim, 'bearing': b, 'postponed': m[0],
                      'risk': m[1] / m[0] if m[0] else np.nan, 'missed_share': m[1] / m[3]} for b, m in zip(p, M)]
        pairs = [('02 위험 직접 (선형)', '01-C 새 RUL (선형)'), ('02 위험 직접 (GBM)', '01-C 새 RUL (GBM)'),
                 ('02 위험 직접 (선형)', 'FFT 최대 대역 증가')] if exp == 'exp02' else \
                [('01-C 새 RUL (선형)', '01-B 기존 RUL + 여유'), ('01-C 새 RUL (선형)', 'FFT 최대 대역 증가'),
                 ('01-B 기존 RUL + 여유', 'FFT 최대 대역 증가')]
        for a, c in pairs:
            for lim in LIMITS:
                A, C = per_bearing(posts[a, lim], data, T), per_bearing(posts[c, lim], data, T)
                sa, sc = summarize(A), summarize(C)
                ci = bootstrap(A, C)
                diffs.append({'T': T, 'limit': lim, 'a': a, 'b': c,
                              **{k: sa[k] - sc[k] for k in ci}, **{f'{k}_ci': v for k, v in ci.items()}})
    tag = exp if tuple(horizons) == HORIZONS else f'{exp}_T' + '_'.join(map(str, horizons))
    pd.concat(tables).to_csv(OUT / f'{tag}_summary.csv', index=False)
    pd.DataFrame(bear).to_csv(OUT / f'{tag}_by_bearing.csv', index=False)
    pd.DataFrame(diffs).to_csv(OUT / f'{tag}_diffs.csv', index=False)


if __name__ == '__main__':
    main(sys.argv[1], tuple(int(t) for t in sys.argv[2:]) or HORIZONS)
