"""23번 실험 EXP 06: FEMTO에서 고정한 세 규칙을 XJTU-SY에 한 번 적용한다.

아래는 XJTU 특징을 읽기 전에 고정했다(2026-12-28, 사용자 확인). 결과를 본 뒤 신호, 모델, 임계값, 판정 조건을 바꾸지 않는다.

규칙 (exp06_frozen_rules.json, 미룸 = 점수 >= 임계값)
- 가동 시간 : 측정 177회(0부터 센 번호)까지 미룸
- FFT 규칙  : 16개 대역 중 최대 증가가 1.51배 이하이면 미룸   ← 주 검증 대상
- 증가량 GBM: FEMTO 17개로 학습, 안전 점수 4.83 이상이면 미룸
- 참고: 항상 교체, 항상 미룸

주 방식 (측정 횟수 그대로): 정상 기준 10~109번째, 최근 10회 중앙값, 30회 전과 비교, 110번째부터 판단. 측정이 111회 이상인 13개.
보조 방식 (시간 맞춤): FEMTO의 각 길이를 분으로 바꾸고 XJTU 간격 1분으로 나눠 반올림한다.
  - 버리는 앞부분 10회 = 1.7분 → 2회,  정상 기준 100회 = 16.7분 → 17회 (2~18번째, 19번째부터 판단)
  - 최근 10회 중앙값 = 1.7분 → 2회 (두 값의 평균),  30회 전 = 5분 → 5회 전
  - 가동 시간 177회 = 29.5분 → 29.5분까지 미룸 (0부터 센 번호로 29번째까지)
  - 규칙의 임계값과 GBM은 그대로 쓴다. 15개 모두(보조 A)와, 주 방식과 같은 13개·같은 시점(보조 B)을 낸다.
정답: 10분 안에 고장(주). 같은 판단을 60분 정답으로도 채점(보조, FEMTO의 60회에 해당).
보조 대상: 정상 기준 구간이 수명의 1/3보다 짧은 7개(LONG7). 주 판정에는 쓰지 않는다.

지표 (베어링마다 같은 무게)
- 미룸 비율, 위험(미룬 것 중 고장), 위험비(위험 / 원래 위험)
- 고장 미탐지율: 10분 안에 고장 나는 시점 중 미룬 비율. 베어링 기준으로는 마지막 10분 내내 미룬 베어링의 수.
- 불필요한 교체 판단율: 버티는 시점 중 교체라고 한 비율.
- 곡선: 안전한 순서로 미룸 비율을 5~100%로 바꿀 때의 위험. 같은 점수는 나눠 미룬다고 보고 직선으로 잇는다.
  규칙을 비교하고 설명하는 용도이며, 임계값은 이 곡선에서 고르지 않는다. 실제 판단은 FEMTO에서 고정한 임계값만 쓴다.

판정 (주 방식, 10분, 13개)
1. 성공(FFT 규칙): 위험비 <= 0.5 그리고 미룸 >= 50%. 강한 확인: 성공이면서 위험비 95% 구간의 상한 < 1.
2. GBM이 더 낫다: GBM도 1을 지키고, 같은 미룸 비율(50, 60, 70, 80, 90%)에서 잰 위험의 평균 차이(GBM - FFT)의
   95% 구간 상한 < 0. 아니면 FFT 규칙을 유지한다.
구간은 베어링을 다시 뽑은 bootstrap 2,000회. 한 번만 실행하고, 코드 오류로 다시 돌리면 이유를 남긴다.

변경 기록 (2026-12-28 15:46 KST, XJTU 특징을 읽기 전, 사용자 요청)
- 뺀 것: 성공 조건의 "비용 < 가동 시간 기준선"과, GBM 비교에 쓰던 비용 차이.
- 이유: 고장 20, 교체 1이라는 비용은 성공 기준에서 거꾸로 정한 가정이며 실제 제조 현장의 근거가 없다.
- 비용은 "가정에 따른 보조 분석"으로만 남긴다: 20:1일 때의 비용, 항상 교체와의 차이,
  그리고 손익분기 비용비 (1 - 위험) / 위험. 고장 비용이 교체 비용의 이 배수보다 작을 때만 미루는 편이 싸다.
  20:1이면 위험 1/21 = 4.76% 미만과 같다.

실행: python -m scripts.maintenance_decision_xjtu {XJTU 특징 폴더}
결과: results/23_maintenance_decision/exp06_*.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.maintenance_decision import (GROWTH, OUT, SMOOTH, auc, bootstrap, load_all, make_new_gbm, per_bearing,
                                          summarize)
from src.config import BASE_END, BASE_START

XJTU_MIN = 1.0
COUNT = dict(start=BASE_START, end=BASE_END, smooth=SMOOTH, lag=GROWTH, age_limit=177)
CLOCK = dict(start=2, end=19, smooth=2, lag=5, age_limit=29.5)          # 1분 간격이므로 번호 = 분
LONG7 = ['XJTU2_1', 'XJTU2_3', 'XJTU2_5', 'XJTU3_1', 'XJTU3_2', 'XJTU3_3', 'XJTU3_4']
RULES = ('가동 시간', 'FFT 규칙', '증가량 GBM')
RATES = (0.5, 0.6, 0.7, 0.8, 0.9)
GRID = np.arange(0.05, 1.0001, 0.05)


def growth_inputs(df, start, end, smooth, lag, **_):
    """build_inputs의 증가량 19개. 구간 길이만 바꿀 수 있게 했다."""
    q = pd.DataFrame({f'{a}_rms': np.log(df[f'{a}_rms']) for a in 'hv'})
    for a in 'hv':
        for k in range(8):
            q[f'{a}_band{k}'] = np.log((df[f'{a}_band{k}'] * df[f'{a}_fft_power']).clip(1e-12))
    size = (q - q.iloc[start:end].median()).rolling(smooth, min_periods=1).median()
    g = (size - size.shift(lag).fillna(size.iloc[0])).add_prefix('growth_')
    g['growth_band_max'] = g[[c for c in g if 'band' in c]].max(axis=1)
    return g


def prepare(raw, setting, first=None):
    """{베어링: X(증가량), index, left}. first: 판단을 시작하는 번호 (없으면 정상 기준 직후)."""
    first = setting['end'] if first is None else first
    out = {}
    for b, df in raw.items():
        if len(df) > first:
            k = np.arange(len(df))[first:]
            out[b] = {'X': growth_inputs(df, **setting).iloc[first:].reset_index(drop=True), 'index': k,
                      'left': (len(df) - 1 - k) * XJTU_MIN}
    return out


def scores(data, gbm):
    return {'가동 시간': {b: -d['index'].astype(float) for b, d in data.items()},
            'FFT 규칙': {b: -d['X']['growth_band_max'].to_numpy() for b, d in data.items()},
            '증가량 GBM': {b: gbm(d['X']) for b, d in data.items()}}


def decisions(S, rules, setting):
    limit = {n: rules[n]['postpone_if_score_at_least'] for n in RULES} | {'가동 시간': -setting['age_limit']}
    post = {n: {b: s >= limit[n] for b, s in S[n].items()} for n in RULES}
    some = post['FFT 규칙']
    return post | {'항상 교체': {b: np.zeros(len(p), bool) for b, p in some.items()},
                   '항상 미룸': {b: np.ones(len(p), bool) for b, p in some.items()}}


def femto_gbm():
    """FEMTO 17개로 학습한 증가량 GBM. 반환: 증가량 표 → 안전 점수."""
    data = load_all()
    cols = [c for c in next(iter(data.values()))['X'] if c.startswith('growth')]
    train = {b: {'X': d['X'][cols], 'left': d['left']} for b, d in data.items()}

    def predict(X):
        # make_new_gbm은 뺀 베어링만 예측하므로, 예측할 표를 학습에서 빠지는 이름으로 넣는다
        return make_new_gbm({**train, 'target': {'X': X[cols], 'left': np.zeros(len(X))}}, 10)(('target',))['target']
    return predict


def curve(score, left, T, rates, bearings=None):
    """안전한 순서로 rates만큼 미룰 때의 위험. bearings: bootstrap에서 다시 뽑은 베어링 (중복 허용)."""
    bs = list(score) if bearings is None else bearings
    s = np.concatenate([score[b] for b in bs])
    w = np.concatenate([np.full(len(score[b]), 1 / len(score[b])) for b in bs]) / len(bs)
    wy = w * np.concatenate([left[b] <= T for b in bs])
    v, k = np.unique(-s, return_inverse=True)
    cover, fail = (np.r_[0, np.cumsum(np.bincount(k, x, len(v)))] for x in (w, wy))
    return np.interp(rates, cover, fail) / np.asarray(rates)


def curve_diff(a, b, left, T, n=2000, seed=0):
    """RATES에서 잰 위험의 평균 차이(a - b)와 95% 구간."""
    rng, bs = np.random.default_rng(seed), list(left)
    f = lambda x=None: float((curve(a, left, T, RATES, x) - curve(b, left, T, RATES, x)).mean())
    d = [f([bs[i] for i in rng.integers(0, len(bs), len(bs))]) for _ in range(n)]
    return f(), [float(np.percentile(d, q)) for q in (2.5, 97.5)]


def metrics(M):
    m, s = M.mean(0), summarize(M)
    r = s['risk']
    return {'postponed': s['postponed'], 'risk': r, 'base': s['base'], 'risk_ratio': s['risk_ratio'],
            'missed_failure_rate': m[1] / m[3], 'unneeded_replace_rate': m[2] / (1 - m[3]) if m[3] < 1 else np.nan,
            '보조_cost_20_1': s['cost'], '보조_break_even_cost_ratio': (1 - r) / r if r > 0 else np.nan}


def intervals(M, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame([metrics(M[rng.integers(0, len(M), len(M))]) for _ in range(n)])
    return {f'{k}_ci': [float(np.nanpercentile(d[k], q)) for q in (2.5, 97.5)] if d[k].notna().any() else None
            for k in ('postponed', 'risk', 'risk_ratio', 'missed_failure_rate', 'unneeded_replace_rate')}


def success(m):
    return bool(m['risk_ratio'] <= 0.5 and m['postponed'] >= 0.5)


def evaluate(raw, rules, gbm):
    rows, bear, curves, diffs, verdict = [], [], [], [], None
    sets = {'주 (횟수 그대로)': (prepare(raw, COUNT), COUNT), '보조 A (시간 맞춤, 15개)': (prepare(raw, CLOCK), CLOCK),
            '보조 B (시간 맞춤, 주 방식과 같은 시점)': (prepare(raw, CLOCK, first=BASE_END), CLOCK)}
    for name, (data, setting) in sets.items():
        S = scores(data, gbm)
        post = decisions(S, rules, setting)
        for T in (10, 60):
            for group, keep in (('전체', list(data)), ('긴 7개', [b for b in data if b in LONG7])):
                key = {'setting': name, 'T': T, 'group': group}
                d = {b: data[b] for b in keep}
                left = {b: d[b]['left'] for b in keep}
                sub = {n: {b: S[n][b] for b in keep} for n in S}
                M = {n: per_bearing({b: p[b] for b in keep}, d, T) for n, p in post.items()}
                got = {n: {**metrics(m), **intervals(m)} for n, m in M.items()}
                for n in M:
                    silent = sum(bool(post[n][b][left[b] <= T].all()) for b in keep)
                    rows.append({**key, 'bearings': len(keep), 'rule': n, 'auc': auc(sub[n], d, T) if n in sub else np.nan, **got[n],
                                 'bearings_never_replaced_at_end': silent,
                                 '보조_cost_minus_always_replace': summarize(M[n])['cost'] - summarize(M['항상 교체'])['cost'],
                                 '보조_cost_minus_always_replace_ci': bootstrap(M[n], M['항상 교체'])['cost']})
                for n in sub:
                    curves += [{**key, 'rule': n, 'postponed': q, 'risk': r, 'risk_ratio': r / got[n]['base']}
                               for q, r in zip(GRID, curve(sub[n], left, T, GRID))]
                for a, b in (('증가량 GBM', 'FFT 규칙'), ('FFT 규칙', '가동 시간'), ('증가량 GBM', '가동 시간')):
                    x, ci = curve_diff(sub[a], sub[b], left, T)
                    diffs.append({**key, 'a': a, 'b': b, 'mean_risk_difference_50_90': x, 'ci': ci})
                if (name, T, group) == ('주 (횟수 그대로)', 10, '전체'):
                    ok = {n: success(got[n]) for n in RULES}
                    verdict = {'성공 (FFT 규칙)': ok['FFT 규칙'],
                               '강한 확인 (FFT 규칙)': bool(ok['FFT 규칙'] and got['FFT 규칙']['risk_ratio_ci'][1] < 1),
                               '성공 조건 (증가량 GBM)': ok['증가량 GBM'], '성공 조건 (가동 시간)': ok['가동 시간'],
                               'GBM이 더 낫다': bool(ok['증가량 GBM'] and diffs[-3]['ci'][1] < 0)}
            bear += [{'setting': name, 'T': T, 'rule': n, 'bearing': b, 'decisions': len(p[b]), 'postponed': p[b].mean(),
                      'failures': int((data[b]['left'] <= T).sum()), 'postponed_in_failures': p[b][data[b]['left'] <= T].mean()}
                     for n, p in post.items() if n in RULES for b in data]
    return pd.DataFrame(rows), pd.DataFrame(bear), pd.DataFrame(diffs), pd.DataFrame(curves), verdict


def main(folder):
    raw = {p.name[:-len('_raw28.csv')]: pd.read_csv(p) for p in sorted(Path(folder).glob('*_raw28.csv'))}
    assert len(raw) == 15, sorted(raw)
    known = json.load(open(OUT.parent / '21_xjtu' / 'gbm.json'))
    assert {b: len(d) for b, d in raw.items()} == {b: v['n'] for b, v in known.items()}, '21번과 측정 횟수가 다르다'
    rules = json.load(open(OUT / 'exp06_frozen_rules.json'))
    table, bear, diffs, curves, verdict = evaluate(raw, rules, femto_gbm())
    table.to_csv(OUT / 'exp06_summary.csv', index=False)
    bear.to_csv(OUT / 'exp06_by_bearing.csv', index=False)
    diffs.to_csv(OUT / 'exp06_diffs.csv', index=False)
    curves.to_csv(OUT / 'exp06_curves.csv', index=False)
    json.dump(verdict, open(OUT / 'exp06_verdict.json', 'w'), ensure_ascii=False, indent=2)
    print(json.dumps(verdict, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main(sys.argv[1])
