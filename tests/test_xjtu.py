"""21번 XJTU-SY 독립 테스트 코드 확인 (가짜 XJTU 폴더, 데이터·TensorFlow 없이 실행)."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest

from scripts import xjtu
from src.features import FEATS
from src.rul import fit_gbm


def _fake_xjtu(root, lengths):
    rng = np.random.default_rng(0)
    cols = ['Horizontal_vibration_signals', 'Vertical_vibration_signals']
    tmpl = {a: pd.DataFrame(rng.normal(0, a, (32768, 2)), columns=cols).to_csv(index=False) for a in (0.5, 3.0)}
    for (c, folder) in [(1, '35Hz12kN'), (2, '37.5Hz11kN'), (3, '40Hz10kN')]:
        for i in range(1, 6):
            d = root / 'XJTU-SY_Bearing_Datasets' / folder / f'Bearing{c}_{i}'
            d.mkdir(parents=True)
            n = lengths[(c, i)]
            for k in range(1, n + 1):
                amp = 0.5 if k < n - 20 else 3.0              # 끝 20분에 진동 급증 → 경보
                (d / f'{k}.csv').write_text(tmpl[amp])


@pytest.fixture
def fake(tmp_path, monkeypatch):
    lengths = {(c, i): 130 for c in (1, 2, 3) for i in range(1, 6)}
    lengths[(2, 4)] = 42                                       # 기준 구간을 못 만드는 짧은 베어링
    _fake_xjtu(tmp_path, lengths)
    monkeypatch.setattr(xjtu, 'XJTU_RAW', tmp_path / 'XJTU-SY_Bearing_Datasets')
    monkeypatch.setattr(xjtu, 'XJTU_FEAT', tmp_path / 'feat')
    monkeypatch.setattr(xjtu, 'OUT_PATH', tmp_path / 'out')
    monkeypatch.setattr(xjtu, 'ROOT', tmp_path)
    return tmp_path


def test_numeric_file_order(tmp_path):
    for k in (1, 2, 10, 11, 3):
        (tmp_path / f'{k}.csv').write_text('')
    for k in range(4, 10):
        (tmp_path / f'{k}.csv').write_text('')
    assert [p.stem for p in xjtu.measurement_files(tmp_path)][:4] == ['1', '2', '3', '4']


def test_axis_features_match_names():
    f = xjtu.axis_features(np.random.default_rng(0).normal(0, 1, 2560))
    assert list(f) == xjtu.PER_AXIS
    assert abs(sum(f[f'band{k}'] for k in range(8)) - 1) < 1e-9


def test_features_and_gbm_end_to_end(fake):
    xjtu.save_features()
    feats = xjtu.load_features()
    assert len(feats) == 15 and len(feats['XJTU2_4'][0]) == 42
    assert list(feats['XJTU1_1'][0].columns) == FEATS and feats['XJTU1_1'][1].shape[1] == 28
    # 가짜 배포 모델: 입력 40개, 정답 = FEMTO 측정 수
    rng = np.random.default_rng(1)
    X = rng.normal(0, 1, (300, 40)); y = rng.uniform(0, 300, 300)
    (fake / 'checkpoints' / 'final').mkdir(parents=True)
    joblib.dump({'model': fit_gbm(X, y), 'features': FEATS, 'input_dim': 40},
                fake / 'checkpoints' / 'final' / 'final_rul_gbm.joblib')
    xjtu.run_gbm()
    out = json.load(open(fake / 'out' / 'gbm.json'))
    assert out['XJTU2_4']['evaluable'] is False and out['XJTU2_4']['fpt'] is None
    r = out['XJTU1_1']
    assert r['fpt'] is not None and r['fpt'] >= 110
    assert len(r['post_pred']) == len(r['post_true']) == r['n'] - r['fpt']
    assert r['post_true'][-1] == 0 and r['post_true'][0] == r['n'] - 1 - r['fpt']
