"""19번 ablation 변형 정의와 특징 선택 확인 (데이터·TensorFlow 없이 실행)."""
import numpy as np
import pandas as pd

from scripts import feature_ablation as fa
from scripts import fpt_cnn_lstm_quantile as q


def test_variant_sizes_and_groups():
    assert len(fa.ALL) == 28 and len(set(fa.ALL)) == 28
    for v, cols in fa.VARIANTS.items():
        assert len(cols) == fa.N_FEATURES[v]
        assert set(cols) <= set(fa.ALL)
    assert not any(c.split('_', 1)[1] in fa.TIME for c in fa.VARIANTS['no_time'])
    assert not any('band' in c for c in fa.VARIANTS['no_band'])
    assert all(c.startswith('h_') for c in fa.VARIANTS['no_vert'])
    # 스펙트럼 요약은 모든 변형(elapsed 제외)에 남는다
    for v in ('no_time', 'no_band', 'no_vert'):
        assert 'h_centroid' in fa.VARIANTS[v] and 'h_fft_power' in fa.VARIANTS[v]


def _fake_features(monkeypatch):
    def load():
        rng = np.random.default_rng(0)
        out = {}
        for b in q.BEARINGS:
            n = 400
            df = pd.DataFrame(rng.uniform(1, 2, (n, 28)), columns=fa.ALL)
            df.loc[300:, 'h_rms'] *= 5          # 모든 베어링에서 경보가 울리게
            out[b] = df
        return out
    monkeypatch.setattr(q, 'load_features', load)


def test_data_selects_columns_and_keeps_fpt(monkeypatch):
    _fake_features(monkeypatch)
    full = q.Data()
    sub = q.Data(fa.VARIANTS['no_vert'])
    none = q.Data(fa.VARIANTS['elapsed'])
    b = full.alarm[0]
    assert full.X[b].shape[1] == 29 and sub.X[b].shape[1] == 15 and none.X[b].shape[1] == 1
    assert full.fpt == sub.fpt == none.fpt               # 경보는 특징 선택과 무관
    np.testing.assert_array_equal(full.X[b][:, -1], none.X[b][:, 0])
    np.testing.assert_array_equal(full.X[b][:, :14], sub.X[b][:, :14])   # 수평축 열이 같은 순서로 남음


def test_build_works_without_vibration_features(monkeypatch):
    _fake_features(monkeypatch)
    d = q.Data([])
    train = d.alarm[:3]
    (X, y), te = d.build(train, d.alarm[3:4])
    assert X.shape[2] == 1 and len(X) == len(y)
    assert np.isfinite(X).all()


def test_check_columns_rejects_other_order():
    fa.check_columns(fa.ALL)
    try:
        fa.check_columns(list(reversed(fa.ALL)))
    except ValueError:
        return
    raise AssertionError


def test_condition_split_folds():
    from scripts import condition_split as cs
    assert cs.condition('Bearing2_7') == 2
    alarm = ['Bearing1_1', 'Bearing1_2', 'Bearing2_1', 'Bearing2_2', 'Bearing3_1']
    train = [b for b in alarm if cs.condition(b) != 1]
    folds = cs.inner_folds(train)
    assert sorted(sum(folds, [])) == sorted(train) and len(folds) == 3
    assert len(cs.inner_folds(['Bearing3_1', 'Bearing3_2'])) == 2
    assert cs.COLS['h14'] == [c for c in cs.VARIANTS['no_vert']]
