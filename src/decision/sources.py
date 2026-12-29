"""과거 기록을 측정 순서대로 읽는다. 실제 센서 연결은 없다.

- FEMTO  : 원본 CSV에서 특징을 계산한다. 규칙의 신호와 임계값을 정할 때 17개를 모두 썼다.
- XJTU-SY: 21번 실험에서 저장한 특징 파일을 읽는다. 규칙을 정할 때 쓰지 않았다.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import BEARINGS, CONDITION, INTERVAL_MIN, ROOT, raw_dir

from .pipeline import FEATURES, signal_features

XJTU_FEATURES = ROOT / 'data' / 'processed' / 'xjtu_v1'
XJTU_CONDITION = {1: '2100rpm / 12kN', 2: '2250rpm / 11kN', 3: '2400rpm / 10kN'}
XJTU_BEARINGS = [f'XJTU{c}_{i}' for c in (1, 2, 3) for i in range(1, 6)]


def read_signal(path):
    """FEMTO CSV의 수평·수직 진동(5·6번째 열). 파일마다 구분자가 쉼표 또는 세미콜론이다."""
    with open(path, encoding='utf-8-sig') as f:
        sep = ';' if ';' in f.readline() else ','
        f.seek(0)
        return np.loadtxt(f, delimiter=sep, usecols=(4, 5), dtype=np.float64)


@lru_cache(maxsize=None)
def _files(bearing):
    files = sorted(raw_dir(bearing).glob('acc_*.csv'), key=lambda p: int(p.stem.split('_')[-1]))
    if [int(p.stem.split('_')[-1]) for p in files] != list(range(1, len(files) + 1)):
        raise ValueError(f'{bearing}: 빠진 측정 파일이 있습니다')
    return files


@lru_cache(maxsize=4)
def _table(bearing):
    return pd.read_csv(XJTU_FEATURES / f'{bearing}_raw28.csv')[FEATURES]


def is_xjtu(bearing):
    return bearing.startswith('XJTU')


def interval_min(bearing):
    return 1.0 if is_xjtu(bearing) else INTERVAL_MIN


def available(bearing):
    return (XJTU_FEATURES / f'{bearing}_raw28.csv').exists() if is_xjtu(bearing) else bool(_files(bearing))


def length(bearing):
    return len(_table(bearing)) if is_xjtu(bearing) else len(_files(bearing))


def read_features(bearing, index):
    """측정 하나의 특징. FEMTO는 이때 원본 CSV를 읽어 FFT부터 계산한다."""
    if is_xjtu(bearing):
        return _table(bearing).iloc[index].to_dict()
    return signal_features(read_signal(_files(bearing)[index]))


def read_table(bearing, n=None):
    """앞에서부터 n개 측정의 특징 표 (배치용)."""
    n = length(bearing) if n is None else n
    if is_xjtu(bearing):
        return _table(bearing).iloc[:n].reset_index(drop=True)
    return pd.DataFrame([signal_features(read_signal(p)) for p in _files(bearing)[:n]])


def describe(bearing):
    x, c = is_xjtu(bearing), int(bearing[-3])
    return {'id': bearing, 'dataset': 'XJTU-SY' if x else 'FEMTO-ST', 'condition': (XJTU_CONDITION if x else CONDITION)[c],
            'interval_min': interval_min(bearing), 'measurements': length(bearing), 'used_for_rule': not x,
            'input': '저장한 특징 파일' if x else '원본 진동 CSV'}


def list_bearings():
    return [describe(b) for b in BEARINGS + XJTU_BEARINGS if available(b)]
