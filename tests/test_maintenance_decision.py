"""23번 실험의 임계값 선택, 채점, 정비 시뮬레이션 규칙 확인 (데이터 없이 실행)."""
import numpy as np
import pandas as pd
import pytest

from scripts.maintenance_decision import (build_inputs, nested_oof, per_bearing, pick_threshold, simulate, summarize)


def test_threshold_keeps_risk_and_maximizes_postponement():
    score = np.array([5., 4, 3, 2, 1])
    fail = np.array([0., 0, 0, 1, 1])
    thr = pick_threshold(score, fail, np.ones(5), 0.5)          # 원래 위험 0.4 → 한도 0.2
    assert thr == 3
    assert pick_threshold(-score, fail, np.ones(5), 0.5) == np.inf   # 가장 안전하다는 쪽이 고장이면 미루지 않음


def test_threshold_does_not_split_ties():
    score = np.array([2., 1, 1, 1])
    fail = np.array([0., 0, 0, 1])
    assert pick_threshold(score, fail, np.ones(4), 0.5) == 2     # 1점을 모두 미루면 위험 0.25 > 0.125


def test_nested_oof_never_scores_a_bearing_with_its_own_data():
    outer, inner = nested_oof(lambda h: {b: h for b in h}, ['a', 'b', 'c'])
    assert outer['a'] == ('a',)
    assert set(inner['a']) == {'b', 'c'}
    assert all('a' in inner['a'][c] and c in inner['a'][c] for c in inner['a'])


def _one(n):
    return {'x': {'left': np.arange(n - 1, -1, -1) / 6}}


def test_metrics_for_trivial_policies():
    data = _one(600)
    keep = summarize(per_bearing({'x': np.ones(600, bool)}, data, 10))
    assert keep['risk_ratio'] == 1 and keep['postponed'] == 1
    replace = summarize(per_bearing({'x': np.zeros(600, bool)}, data, 10))
    assert replace['postponed'] == 0 and np.isclose(replace['cost'], 1 - replace['base'])


def test_simulation_separates_missed_late_and_early():
    data, n = _one(600), 600
    assert simulate({'x': np.ones(n, bool)}, data, 10)['missed'] == pytest.approx(1)
    r = simulate({'x': np.zeros(n, bool)}, data, 10)
    assert r['prevented'] == pytest.approx(1) and r['wasted_life'] > 0.7
    p = np.ones(n, bool)
    p[-1] = False                                               # 마지막 측정에서야 교체 답
    assert simulate({'x': p}, data, 10)['late'] == pytest.approx(1)


def test_inputs_do_not_use_future():
    rng = np.random.default_rng(0)
    cols = [f'{a}_{c}' for a in 'hv' for c in ['rms', 'fft_power'] + [f'band{k}' for k in range(8)]]
    df = pd.DataFrame(rng.uniform(0.1, 1, (300, len(cols))), columns=cols)
    full, cut = build_inputs(df), build_inputs(df.iloc[:200])
    assert full.shape[1] == 38
    np.testing.assert_allclose(full.iloc[:200].to_numpy(), cut.to_numpy())


def test_threshold_cut_matches_penalty_ratio():
    """w배 벌점의 기대 비용이 같아지는 확률 1/(1+w)과 점수 기준이 일치한다."""
    from scripts.maintenance_decision_loss import safe_cut
    for w in (10, 20):
        p = 1 / (1 + np.exp(safe_cut(w)))
        assert p == pytest.approx(1 / (1 + w))
        assert w * p == pytest.approx(1 - p)


def test_sigmoid_calibration_recovers_probability_and_rejects_reversed_signal():
    from scripts.maintenance_decision_abstain import fit_sigmoid
    rng = np.random.default_rng(0)
    s = rng.normal(0, 2, 20000)
    y = (rng.uniform(size=len(s)) < 1 / (1 + np.exp(0.5 * s + 2))).astype(int)   # 실제 확률
    f = fit_sigmoid(s, y, np.ones(len(s)))
    assert f(np.array([0.0]))[0] == pytest.approx(1 / (1 + np.exp(2)), abs=0.02)
    g = fit_sigmoid(-s, y, np.ones(len(s)))
    assert np.allclose(g(np.array([-3.0, 3.0])), y.mean())


def test_sae_features_use_only_past_and_own_baseline():
    from scripts.maintenance_decision_sae import sae_features
    hi = np.random.default_rng(0).uniform(1, 2, 300)
    full = sae_features(hi)
    np.testing.assert_allclose(full[:200], sae_features(hi[:200]))
    np.testing.assert_allclose(full, sae_features(hi * 7), atol=1e-9)      # 크기 단위와 무관
