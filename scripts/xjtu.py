"""21번 노트북용 XJTU-SY 독립 테스트: FEMTO에서 만든 경보 + RUL 모델을 고정한 채로 XJTU-SY 15개 베어링에 한 번 적용한다.

사전 등록: 21번 노트북 첫 셀. 이 스크립트는 FEMTO 쪽 설정을 바꾸지 않는다.

XJTU-SY 형식 (Wang et al., IEEE TR 2020)
- 조건 폴더 35Hz12kN / 37.5Hz11kN / 40Hz10kN 안에 Bearing{c}_{i}/ 폴더, 1분마다 1.csv, 2.csv, ...
- CSV: 헤더 1줄 + 32,768행, 열 = 수평, 수직 진동. 샘플링 25.6 kHz (1.28초)
FEMTO와 맞추기 위해 각 측정의 **앞 2,560개 샘플(0.1초)**만 쓴다 (FEMTO 측정 길이와 같음, 주파수 해상도 10 Hz 같음).

시간 단위
- 경보 규칙, 정상 기준 구간(10~109번째), 이동 평균 10회는 **측정 횟수 기준 그대로** 쓴다 (배포 시스템이 측정마다 동작하는 방식).
- 시간 값만 분 단위로 맞춘다: 모델 입력의 경보 후 경과 시간 = 경과 분 × 6 (FEMTO 10초 간격 기준 측정 수),
  모델 출력 RUL(FEMTO 측정 수) ÷ 6 = 분. 정답 RUL = 마지막 측정까지 남은 분.

실행 (프로젝트 루트)
  python -m scripts.xjtu features            # data/processed/xjtu_v1/ 에 특징 저장
  python -m scripts.xjtu gbm                 # 배포 GBM (checkpoints/final/final_rul_gbm.joblib)
  python -m scripts.xjtu cnn {seed}          # 18번 CNN-LSTM을 FEMTO 12개 전체로 학습 후 적용
결과: results/21_xjtu/
"""
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT, BASE_END
from src.preprocessing import preprocess_signal
from src.features import FEATS, features_from_arrays, normalize_by_own_baseline
from src.alarm import detect_fpt_rms

XJTU_RAW = ROOT / 'data' / 'XJTU-SY_Bearing_Datasets'
XJTU_FEAT = ROOT / 'data' / 'processed' / 'xjtu_v1'
OUT_PATH = ROOT / 'results' / '21_xjtu'
FS = 25600
N = 2560
FEMTO_STEPS_PER_MIN = 6           # FEMTO 측정 간격 10초
XJTU_INTERVAL_MIN = 1.0
CONDITION = {'35Hz12kN': 1, '37.5Hz11kN': 2, '40Hz10kN': 3}
PER_AXIS = ['rms', 'kurtosis', 'peak', 'crest', 'centroid', 'fft_power'] + [f'band{k}' for k in range(8)]


# ----------------------------------------------------------------------------- 읽기
def bearing_dirs(root=None):
    """{'XJTU1_1': Path, ...}. 조건 폴더 이름으로 조건을 확인한다."""
    root = XJTU_RAW if root is None else root
    out = {}
    for cond_dir in root.rglob('*'):
        if cond_dir.is_dir() and cond_dir.name in CONDITION:
            for b in cond_dir.iterdir():
                m = re.fullmatch(r'Bearing(\d)_(\d)', b.name)
                if b.is_dir() and m:
                    assert int(m.group(1)) == CONDITION[cond_dir.name], b
                    out[f'XJTU{m.group(1)}_{m.group(2)}'] = b
    return dict(sorted(out.items()))


def measurement_files(d):
    """1.csv, 2.csv, ... 를 숫자 순서로 (문자열 정렬이면 10.csv가 2.csv 앞에 온다)."""
    files = sorted(d.glob('*.csv'), key=lambda p: int(p.stem))
    assert [int(p.stem) for p in files] == list(range(1, len(files) + 1)), d
    return files


def read_xjtu(path):
    x = pd.read_csv(path).to_numpy(dtype=np.float64)
    if x.shape != (32768, 2) or not np.isfinite(x).all():
        raise ValueError(f'Invalid XJTU file: {path} {x.shape}')
    return x[:N]                     # 앞 2,560개


# ----------------------------------------------------------------------------- 특징
def axis_features(x):
    """15번 노트북 extract_axis_features와 같은 정의 (원본 신호 기반 14개)."""
    rms = np.sqrt(np.mean(x ** 2))
    peak = np.max(np.abs(x))
    c = x - x.mean()
    var = np.mean(c ** 2)
    power = np.abs(np.fft.rfft(c)[1:]) ** 2 / len(x) ** 2
    power[:-1] *= 2
    freqs = np.fft.rfftfreq(len(x), d=1 / FS)[1:]
    tot = power.sum()
    f = {'rms': rms, 'kurtosis': np.mean(c ** 4) / max(var ** 2, 1e-12), 'peak': peak,
         'crest': peak / max(rms, 1e-12), 'centroid': (freqs * power).sum() / max(tot, 1e-12), 'fft_power': tot}
    for k, v in enumerate(power.reshape(8, -1).sum(1) / max(tot, 1e-12)):
        f[f'band{k}'] = v
    return f


def extract_bearing(d):
    """측정마다 (1) 배포 GBM용 히스토그램 13개 특징, (2) 원본 양축 28개 특징."""
    hist, fft, raw = [], [], []
    for p in measurement_files(d):
        x = read_xjtu(p)
        h, f = preprocess_signal(x[:, 0])          # 수평축 (FEMTO도 수평축)
        hist.append(h); fft.append(f)
        raw.append({**{f'h_{k}': v for k, v in axis_features(x[:, 0]).items()},
                    **{f'v_{k}': v for k, v in axis_features(x[:, 1]).items()}})
    return features_from_arrays(np.array(hist), np.array(fft)), pd.DataFrame(raw)


def save_features():
    XJTU_FEAT.mkdir(parents=True, exist_ok=True)
    dirs = bearing_dirs()
    assert len(dirs) == 15, sorted(dirs)
    for b, d in dirs.items():
        h13, r28 = extract_bearing(d)
        h13.to_csv(XJTU_FEAT / f'{b}_hist13.csv', index=False)
        r28.to_csv(XJTU_FEAT / f'{b}_raw28.csv', index=False)
        print(b, len(h13), 'measurements', flush=True)


def load_features():
    names = sorted(p.name[:-len('_hist13.csv')] for p in XJTU_FEAT.glob('*_hist13.csv'))
    assert len(names) == 15, names
    return {b: (pd.read_csv(XJTU_FEAT / f'{b}_hist13.csv'), pd.read_csv(XJTU_FEAT / f'{b}_raw28.csv')) for b in names}


def evaluable(n):
    """정상 기준 구간(10~109번째)을 만들 수 있어야 경보·정규화가 정의된다."""
    return n >= BASE_END + 1


def truth_min(n, fpt):
    return ((n - 1 - np.arange(fpt, n)) * XJTU_INTERVAL_MIN).tolist()


# ----------------------------------------------------------------------------- 배포 GBM
def run_gbm():
    import joblib
    from src.rul import build_post_features, predict_gbm
    bundle = joblib.load(ROOT / 'checkpoints' / 'final' / 'final_rul_gbm.joblib')
    assert bundle['features'] == FEATS and bundle['input_dim'] == 40
    out = {}
    for b, (h13, _) in load_features().items():
        n = len(h13)
        rec = {'n': n, 'evaluable': evaluable(n), 'fpt': None}
        if rec['evaluable']:
            fpt = detect_fpt_rms(h13['rms'].to_numpy())       # 배포 시스템과 같은 히스토그램 RMS
            rec['fpt'] = fpt
            if fpt is not None:
                X, _, el = build_post_features(normalize_by_own_baseline(h13), fpt)
                X = X.copy()
                X[:, -1] = el * XJTU_INTERVAL_MIN * FEMTO_STEPS_PER_MIN   # 경과 시간을 FEMTO 측정 수로
                rec['post_pred'] = (predict_gbm(bundle['model'], X) / FEMTO_STEPS_PER_MIN).tolist()   # 분
                rec['post_true'] = truth_min(n, fpt)
        out[b] = rec
        print('gbm', b, rec['n'], rec['fpt'], flush=True)
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_PATH / 'gbm.json', 'w'))


# ----------------------------------------------------------------------------- 18번 CNN-LSTM
def run_cnn(seed):
    from scripts.fpt_cnn_lstm_lobo import normalize_dual, windows
    from scripts.fpt_cnn_lstm_quantile import Data, fit, EPOCH_GRID, N_INNER, ELAPSED_SCALE
    d = Data()
    train = list(d.alarm)                                        # FEMTO 경보 베어링 12개 전체
    inner = [[b for i, b in enumerate(train) if i % N_INNER == k] for k in range(N_INNER)]
    cv = {ep: [] for ep in EPOCH_GRID}
    for fold in inner:                                           # 18번과 같은 epoch 선택 규칙
        itr = [b for b in train if b not in fold]
        (Xi, yi), val = d.build(itr, fold)
        _, sc = fit(Xi, yi, float(yi.max()), None, seed, val=val)
        n = sum(len(v[1]) for v in val.values())
        for ep in EPOCH_GRID:
            cv[ep].append((sc[ep], n))
    cv_mae = {ep: sum(s * n for s, n in v) / sum(n for _, n in v) for ep, v in cv.items()}
    best = min(cv_mae, key=cv_mae.get)
    cat = np.vstack([d.X[b][:, :-1] for b in train])
    mu, sd = cat.mean(0), cat.std(0) + 1e-6
    (Xtr, ytr), _ = d.build(train, [], mu, sd)
    y_scale = float(ytr.max())
    m, _ = fit(Xtr, ytr, y_scale, best, seed)
    from scripts.feature_ablation import ALL
    out = {'_epochs': best, '_inner_cv_mae_steps': cv_mae}
    for b, (_, r28) in load_features().items():
        assert list(r28.columns) == ALL, b
        n = len(r28)
        rec = {'n': n, 'evaluable': evaluable(n), 'fpt': None}
        if rec['evaluable']:
            fpt = detect_fpt_rms(r28['h_rms'].to_numpy())       # 18번과 같은 원본 수평 RMS
            rec['fpt'] = fpt
            if fpt is not None:
                x = (normalize_dual(r28).to_numpy() - mu) / sd
                el = (np.arange(n) - fpt) * XJTU_INTERVAL_MIN * FEMTO_STEPS_PER_MIN / ELAPSED_SCALE
                x = np.hstack([x, el[:, None]]).astype('float32')
                q = np.clip(m.predict(windows(x, np.arange(fpt, n)), verbose=0, batch_size=512) * y_scale, 0, None)
                q = np.sort(q, axis=1) / FEMTO_STEPS_PER_MIN       # 분
                rec.update(q10=q[:, 0].tolist(), post_pred=q[:, 1].tolist(), q90=q[:, 2].tolist(),
                           post_true=truth_min(n, fpt))
        out[b] = rec
        print('cnn', seed, b, rec['n'], rec['fpt'], flush=True)
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT_PATH / f'cnn_s{seed}.json', 'w'))


if __name__ == '__main__':
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    cmd = sys.argv[1]
    if cmd == 'features':
        save_features()
    elif cmd == 'gbm':
        run_gbm()
    elif cmd == 'cnn':
        run_cnn(int(sys.argv[2]))
    else:
        raise SystemExit(__doc__)
