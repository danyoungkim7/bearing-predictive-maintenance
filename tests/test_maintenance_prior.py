import numpy as np

from scripts import maintenance_decision_prior as pr
from scripts.maintenance_decision import decide

BS = pr.BEARINGS


def _toy(offsets=True, seed=0):
    rng = np.random.default_rng(seed)
    left = {b: np.arange(60 + 25 * i)[::-1] / 2 for i, b in enumerate(BS)}
    x = {b: (left[b] <= 10) * 2.0 + rng.normal(0, 1, len(left[b])) for b in BS}       # 공통 신호
    share = pr.failure_share(left, 10)
    f = lambda h, b: -(x[b] + (pr.logit(pr.prior(share, h)) if offsets else 0))        # 점수 = -logit
    outer = {b: f((b,), b) for b in BS}
    inner = {b: {c: f((b, c), c) for c in BS if c != b} for b in BS}
    return {b: {'left': left[b]} for b in BS}, share, outer, inner, x


def test_correction_recovers_final_model_scale():
    """고장 비율만 다른 모델이면 보정한 중첩 점수가 최종 모델이 줄 점수와 정확히 같다."""
    _, share, _, inner, x = _toy()
    fixed = pr.correct_inner(inner, share)
    for b in BS[:3]:
        for c in BS[5:8]:
            np.testing.assert_allclose(fixed[b][c], -(x[c] + pr.logit(pr.prior(share, (b,)))))


def test_held_out_labels_never_reach_its_threshold():
    data, share, outer, inner, _ = _toy()
    b = BS[4]
    thr = decide(outer, pr.correct_inner(inner, share), data, 10, 0.5)[1][b]
    share2 = {**share, b: 0.9}                                    # 평가 베어링의 정답을 바꾼다
    data2 = {**data, b: {'left': np.zeros(len(data[b]['left']))}}
    thr2 = decide(outer, pr.correct_inner(inner, share2), data2, 10, 0.5)[1][b]
    assert thr == thr2


def test_prior_excludes_held_out():
    share = {'a': 0.1, 'b': 0.2, 'c': 0.9}
    assert pr.prior(share, ('c',)) == np.mean([0.1, 0.2])


def test_balanced_training_has_equal_class_weight():
    rng = np.random.default_rng(0)
    import pandas as pd
    data = {b: {'X': pd.DataFrame({'x': rng.normal(0, 1, 80)}), 'left': np.arange(80)[::-1] / (1 + i / 4)} for i, b in enumerate(BS)}
    a = [pr.fit_linear(data, 10, (b,), True)['intercept'] for b in BS[:4]]
    np.testing.assert_allclose(a, 0, atol=0.05)                   # 신호가 없으면 확률 50%
