"""18번 노트북용 LOBO 학습: 경보 후 경과 시간 입력 + 분위수 CNN-LSTM.

17번 FPT 라벨 모델 대비 바뀐 점 (사전 등록: 18번 노트북 첫 셀)
1. 창의 각 시점에 경보 후 경과 시간 (t - FPT) / 100 채널 추가
2. 출력 3개 (q = 0.1, 0.5, 0.9), pinball loss. 점 예측은 q0.5
3. 학습 폴드로 맞춘 StandardScaler
4. epoch은 외부 폴드 안의 내부 3-fold(베어링 단위)로 {10, 20, 30, 40, 50} 중 선택

실행 (프로젝트 루트): python -m scripts.fpt_cnn_lstm_quantile {seed}
결과: results/18_fpt_cnn_lstm_quantile/quantile_s{seed}.json
"""
import json
import os
import sys
import time

import numpy as np

from src.config import ROOT, BEARINGS, INTERVAL_MIN
from src.alarm import detect_fpt_rms
from scripts.fpt_cnn_lstm_lobo import load_features, normalize_dual, windows, BATCH, LR

OUT_PATH = ROOT / 'results' / '18_fpt_cnn_lstm_quantile'
QUANTILES = (0.1, 0.5, 0.9)
EPOCH_GRID = (10, 20, 30, 40, 50)
N_INNER = 3
ELAPSED_SCALE = 100.0


def make_model(n_features):
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.Input((128, n_features)),
        tf.keras.layers.Conv1D(64, 3, activation='relu'),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dense(32, activation='relu'),
        tf.keras.layers.Dense(len(QUANTILES))])


def pinball(y_true, y_pred):
    import tensorflow as tf
    q = tf.constant(QUANTILES, dtype=y_pred.dtype)
    e = y_true - y_pred                      # y_true: (batch, 1) → broadcast
    return tf.reduce_mean(tf.maximum(q * e, (q - 1) * e))


class Data:
    def __init__(self, cols=None):
        """cols: 쓸 특징 열 이름 목록 (None = 28개 전부). 19번 ablation에서 특징 그룹을 뺄 때 쓴다."""
        raw = load_features()
        self.L = {b: len(raw[b]) for b in BEARINGS}
        self.fpt = {b: detect_fpt_rms(raw[b]['h_rms'].to_numpy()) for b in BEARINGS}
        self.alarm = [b for b in BEARINGS if self.fpt[b] is not None]
        self.X = {}
        for b in self.alarm:
            x = normalize_dual(raw[b])
            x = (x if cols is None else x[list(cols)]).to_numpy()
            el = (np.arange(self.L[b]) - self.fpt[b]) / ELAPSED_SCALE
            self.X[b] = np.hstack([x, el[:, None]]).astype('float32')

    def post(self, b):
        return np.arange(self.fpt[b], self.L[b])

    def build(self, train, others, mu=None, sd=None):
        """train 베어링으로 스케일러를 맞추고 train/others의 창과 정답을 만든다. 경과 시간 채널은 스케일하지 않는다."""
        if mu is None:
            cat = np.vstack([self.X[b][:, :-1] for b in train])
            mu, sd = cat.mean(0), cat.std(0) + 1e-6
        def scaled(b):
            x = self.X[b].copy(); x[:, :-1] = (x[:, :-1] - mu) / sd; return x
        def make(bs):
            Xw = np.concatenate([windows(scaled(b), self.post(b)) for b in bs])
            y = np.concatenate([self.L[b] - 1 - self.post(b) for b in bs]).astype('float32')
            return Xw, y
        return make(train), {b: make([b]) for b in others}


def fit(Xtr, ytr, y_scale, epochs, seed, val=None):
    """val이 있으면 EPOCH_GRID 시점마다 val Micro MAE(q0.5, 스텝)를 기록한다."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    m = make_model(Xtr.shape[2])
    m.compile(tf.keras.optimizers.Adam(LR), pinball)
    scores, done = {}, 0
    for ep in (EPOCH_GRID if val is not None else (epochs,)):
        m.fit(Xtr, ytr[:, None] / y_scale, epochs=ep - done, batch_size=BATCH, shuffle=True, verbose=0)
        done = ep
        if val is not None:
            err = [np.abs(np.clip(m.predict(Xv, verbose=0, batch_size=512)[:, 1] * y_scale, 0, None) - yv)
                   for Xv, yv in val.values()]
            scores[ep] = float(np.concatenate(err).mean())
    return m, scores


def run(seed, cols=None, out_path=OUT_PATH, name='quantile'):
    d = Data(cols)
    out = {}
    for test in d.alarm:
        t0 = time.time()
        train = [b for b in d.alarm if b != test]
        # 내부 3-fold: 이름순 라운드로빈
        inner = [[b for i, b in enumerate(train) if i % N_INNER == k] for k in range(N_INNER)]
        cv = {ep: [] for ep in EPOCH_GRID}
        for k in range(N_INNER):
            itr = [b for b in train if b not in inner[k]]
            (Xi, yi), val = d.build(itr, inner[k])
            _, sc = fit(Xi, yi, float(yi.max()), None, seed, val=val)
            n = sum(len(v[1]) for v in val.values())
            for ep in EPOCH_GRID:
                cv[ep].append((sc[ep], n))
        cv_mae = {ep: sum(s * n for s, n in v) / sum(n for _, n in v) for ep, v in cv.items()}
        best = min(cv_mae, key=cv_mae.get)
        (Xtr, ytr), te = d.build(train, [test])
        y_scale = float(ytr.max())
        m, _ = fit(Xtr, ytr, y_scale, best, seed)
        Xt, yt = te[test]
        q = np.clip(m.predict(Xt, verbose=0, batch_size=512) * y_scale, 0, None)
        q = np.sort(q, axis=1)   # 분위수 교차 방지
        out[test] = {'q10': q[:, 0].tolist(), 'post_pred': q[:, 1].tolist(), 'q90': q[:, 2].tolist(),
                     'post_true': yt.tolist(), 'epochs': best, 'inner_cv_mae_steps': cv_mae}
        mae = np.abs(q[:, 1] - yt).mean() * INTERVAL_MIN
        print(name, seed, test, 'epochs', best, f'{time.time() - t0:.0f}s', f'MAE {mae:.1f}min', flush=True)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / f'{name}_s{seed}.json', 'w') as f:
        json.dump(out, f)


if __name__ == '__main__':
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    run(int(sys.argv[1]))
