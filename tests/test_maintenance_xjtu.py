import numpy as np
import pandas as pd

from scripts import maintenance_decision_xjtu as xj
from scripts.maintenance_decision import build_inputs, summarize


def _raw(n, seed=0, late=0):
    """가짜 특징. late > 0이면 마지막 late회 동안 한 대역이 커진다."""
    rng = np.random.default_rng(seed)
    d = {f'{a}_{k}': np.exp(rng.normal(0, 0.02, n)) for a in 'hv' for k in ['rms', 'fft_power'] + [f'band{i}' for i in range(8)]}
    if late:
        d['h_band3'][-late:] *= np.exp(np.linspace(0, 3, late))
    return pd.DataFrame(d)


def test_count_setting_equals_femto_inputs():
    df = _raw(200)
    a, b = xj.growth_inputs(df, **xj.COUNT), build_inputs(df)
    np.testing.assert_allclose(a.to_numpy(), b[a.columns].to_numpy())


def test_clock_setting_is_rounded_femto_minutes():
    c, per = xj.CLOCK, 10 / 60
    assert c['start'] == round(10 * per) and c['end'] - c['start'] == round(100 * per)
    assert c['smooth'] == round(10 * per) and c['lag'] == round(30 * per) and c['age_limit'] == 177 * per


def test_inputs_never_use_future():
    df = _raw(200, late=30)
    for s in (xj.COUNT, xj.CLOCK):
        a, b = xj.growth_inputs(df, **s), xj.growth_inputs(df.iloc[:150], **s)
        np.testing.assert_allclose(a.iloc[:150].to_numpy(), b.to_numpy())


def test_end_to_end_on_fake_bearings():
    raw = {f'XJTU{c}_{i}': _raw(n, 10 * c + i, min(60, n // 2)) for (c, i), n in zip([(1, 1), (1, 2), (2, 1), (2, 3), (3, 1)], [123, 50, 400, 500, 900])}
    rules = {'가동 시간': {'postpone_if_score_at_least': -177.0}, 'FFT 규칙': {'postpone_if_score_at_least': -0.414},
             '증가량 GBM': {'postpone_if_score_at_least': -0.414}}
    table, bear, diffs, curves, v = xj.evaluate(raw, rules, lambda X: -X['growth_band_max'].to_numpy())
    m = table[(table['T'] == 10) & (table.group == '전체')].set_index(['setting', 'rule'])
    assert m.loc['주 (횟수 그대로)', 'bearings'].iloc[0] == 4 and m.loc['보조 A (시간 맞춤, 15개)', 'bearings'].iloc[0] == 5
    assert v['성공 (FFT 규칙)'] and not v['GBM이 더 낫다']


def test_cheaper_than_always_replacing_means_risk_below_one_over_21():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b, c, d = rng.dirichlet([5, .3, 1, 1])            # 미룸·버팀, 미룸·고장, 교체·버팀, 교체·고장
        s = summarize(np.array([[a + b, b, c, b + d]]))
        assert (s['cost'] < 1 - (b + d)) == (s['risk'] < 1 / 21)


def test_curve_matches_threshold_and_ends_at_base_risk():
    rng = np.random.default_rng(1)
    left = {b: np.arange(n)[::-1].astype(float) for b, n in (('a', 80), ('b', 200))}
    s = {b: left[b] + rng.normal(0, 20, len(left[b])) for b in left}
    np.testing.assert_allclose(xj.curve(s, left, 10, [1.0]), [np.mean([(left[b] <= 10).mean() for b in left])])
    m = xj.metrics(xj.per_bearing({b: s[b] >= 15 for b in s}, {b: {'left': left[b]} for b in left}, 10))
    np.testing.assert_allclose(xj.curve(s, left, 10, [m['postponed']]), [m['risk']])


def test_error_rates_are_conditional():
    # 고장 시점 4개 중 1개를 미룸, 버티는 시점 6개 중 3개를 교체
    M = xj.per_bearing({'a': np.array([1, 1, 1, 0, 0, 0, 1, 0, 0, 0], bool)}, {'a': {'left': np.array([20] * 6 + [5] * 4)}}, 10)
    m = xj.metrics(M)
    assert np.isclose(m['missed_failure_rate'], 0.25) and np.isclose(m['unneeded_replace_rate'], 0.5)
