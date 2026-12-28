import numpy as np
import pandas as pd

from scripts import maintenance_decision_diagnose as dg
from scripts.maintenance_decision import auc


def _toy(seed=0):
    rng = np.random.default_rng(seed)
    left = {b: np.arange(40 + 15 * i)[::-1] / 2 for i, b in enumerate(dg.BEARINGS)}
    s = {b: left[b] * 0.05 + rng.normal(i * 0.3, 1, len(left[b])) for i, b in enumerate(dg.BEARINGS)}
    P = np.array([(left[b] <= dg.T).mean() for b in dg.BEARINGS])
    return left, s, P


def test_pair_average_equals_pooled_auc():
    left, s, P = _toy()
    V = dg.matrices({h: {b: s[b] for b in h} for h in dg.SETS}, left)
    want = auc(s, {b: {'left': left[b]} for b in left}, dg.T)
    np.testing.assert_allclose([dg.pooled(V[0], P), dg.pooled(V[1], P)], want)
    np.testing.assert_allclose(sum(w * v for w, v in dg.parts(V[0], P).values()), want)


def test_same_model_comparison_ignores_model_offsets():
    """모델마다 점수에 다른 상수가 붙으면 기존 방식만 흔들리고 같은 모델 비교는 그대로다."""
    left, s, P = _toy()
    rng = np.random.default_rng(1)
    clean = {h: {b: s[b] for b in h} for h in dg.SETS}
    off = {h: {b: s[b] + c for b in h} for h, c in zip(dg.SETS, rng.normal(0, 5, len(dg.SETS)))}
    A, B = dg.matrices(clean, left), dg.matrices(off, left)
    np.testing.assert_allclose(A[1], B[1])
    assert dg.pooled(B[0], P) < dg.pooled(A[0], P) - 0.05


def test_signal_selection_ignores_held_out_bearing():
    rng = np.random.default_rng(2)
    bs = dg.BEARINGS[:6]
    left = {b: np.arange(200)[::-1] / 4 for b in bs}
    cand = {b: pd.DataFrame({'좋음': (left[b] <= 10) + rng.normal(0, .5, 200), '나쁨': rng.normal(0, 1, 200)}) for b in bs}
    a = dg.select_signal(cand, left, (bs[0],))
    cand[bs[0]] = cand[bs[0]][['나쁨', '좋음']].set_axis(['좋음', '나쁨'], axis=1)[['좋음', '나쁨']]
    b = dg.select_signal(cand, left, (bs[0],))
    assert a[0] == b[0] == '좋음'
    np.testing.assert_allclose(a[1][bs[1]], b[1][bs[1]])
