"""23번 실험 확인: 원본 파형에는 더 이른 고장 신호가 있었는데 요약 특징(RMS, FFT 대역)이 버렸는가 (FEMTO만).

아래 규칙은 포락선 결과를 보기 전에 고정했다. 모델은 학습하지 않는다.

배경: 17개 중 7개(LATE)는 종료 10분 전까지 RMS도 FFT 대역도 자기 정상의 2배를 계속 넘지 못했다.

신호 (측정 1회 = 0.1초, 2,560점. 두 축 중 큰 값. 과거 측정만 사용)
- 주기 충격: 2~10kHz 대역통과 → 포락선 → 파워 스펙트럼을 최근 6회(1분) 평균 → 결함 주파수(외륜, 내륜, 볼 2배)와
  그 2·3배수의 ±1칸 최댓값을 50~1000Hz 중앙값으로 나눈 값. 세 결함 중 가장 큰 값.
- 뾰족함: 같은 대역통과 신호의 첨도(kurtosis)
- 비교: RMS 크기, FFT 대역 크기(축마다 8개 중 최대). 저장된 raw_dual_axis_v1 특징 사용
- 모두 log를 취해 자기 정상 구간(10~109번째) 중앙값을 빼고, 최근 5회 중앙값으로 평활한다.
- 주파수 해상도는 10Hz다. 결함 주파수는 볼 13개, 볼 지름 3.5mm, 피치 지름 25.6mm, 접촉각 0도로 계산한다.

판정 (베어링마다)
- 시험 구간: 종료 10~20분 전. 대조 구간: 110번째 측정부터 종료 60분 전까지를 10분씩 자른 것
- 임계값: 다른 16개 베어링의 대조 구간 중앙값들의 95% 지점(베어링마다 같은 비중)
- "더 이른 신호" = 시험 구간의 중앙값이 임계값을 넘고, 자기 대조 구간에서는 20% 이하만 넘는다.

결론 (주 신호 2개: 주기 충격, 뾰족함)
- 7개 중 RMS와 FFT가 같은 규칙으로 못 잡은 베어링을, 두 신호 중 하나가 3개 이상 잡으면 "요약하면서 버린 정보가 있었다"를 지지
  (우연히 넘을 확률이 베어링마다 5%면 7개 중 3개 이상은 0.4%, 두 신호를 합쳐도 1% 미만)
- 1~2개면 판단하지 못함, 0개면 "센서에 정보가 없다" 쪽이 커진다. 다만 없다는 증명은 아니다.
- 방법 자체의 점검: 나머지 10개의 같은 구간, 그리고 7개의 종료 직전 2분에서도 잡히는지 함께 본다.
- 보조(결론에 쓰지 않음): 대역 0.5~2, 2~5, 5~10kHz와 구간 5~10분, 20~30분 전

실행: python scripts/envelope_check.py wave {파형 폴더} {출력 폴더}   → 원본이 있는 PC에서, numpy만 사용
      python -m scripts.envelope_check score {출력 폴더}
결과: results/23_maintenance_decision/envelope_*.csv (원본이 있는 PC에서 실행하고 출력을 옮겨 적었다)
      envelope_posthoc_*.csv는 결과를 본 뒤의 점검이다. onset = 임계값을 끝까지 계속 넘기 시작한 때(종료 몇 분 전, 마지막 2회 제외, 0은 없음),
      injection = 7개의 종료 10~20분 전 수평축 파형에 외륜 결함 충격(4kHz 공진)을 심었을 때 잡힌 수
"""
import sys
from pathlib import Path

import numpy as np

FS, N = 25600, 2560
BANDS = {'2-10k': (2000, 10000), '0.5-2k': (500, 2000), '2-5k': (2000, 5000), '5-10k': (5000, 10000)}
MAIN, AVG, SMOOTH, N_FREQ = '2-10k', 6, 5, 101
RPM = {1: 1800, 2: 1650, 3: 1500}
STEP = 60                      # 10분 = 측정 60회


def fault_freqs(condition):
    """외륜, 내륜, 볼(2배) 결함 주파수(Hz)."""
    fr, n, r = RPM[condition] / 60, 13, 3.5 / 25.6
    return {'외륜': n / 2 * fr * (1 - r), '내륜': n / 2 * fr * (1 + r), '볼': fr / r * (1 - r ** 2)}


def envelope(x, lo, hi):
    """대역통과 신호와 그 포락선. x: (..., N). FFT로 양의 주파수만 남겨 해석 신호를 만든다."""
    F = np.fft.fft(x, axis=-1)
    f = np.fft.fftfreq(x.shape[-1], 1 / FS)
    a = np.fft.ifft(F * (2.0 * ((f >= lo) & (f < hi))), axis=-1)
    return a.real, np.abs(a)


def wave_features(X):
    """X (측정, 축, N) → 첨도 (측정, 축, 대역), 포락선 파워 스펙트럼 (측정, 축, 대역, 0~1000Hz)."""
    kurt, spec = [], []
    win = np.hanning(N)
    for lo, hi in BANDS.values():
        y, e = envelope(X, lo, hi)
        v = (y ** 2).mean(-1)
        kurt.append((y ** 4).mean(-1) / np.maximum(v, 1e-20) ** 2)
        m = e.mean(-1, keepdims=True)
        spec.append(np.abs(np.fft.rfft((e / np.maximum(m, 1e-12) - 1) * win, axis=-1)[..., :N_FREQ]) ** 2)
    return np.stack(kurt, -1).astype(np.float32), np.stack(spec, -2).astype(np.float32)


def fault_ratio(spec, condition):
    """(측정, 축, 주파수) → 결함 주파수 성분의 두드러진 정도 (측정, 축). 최근 AVG회 평균을 쓴다."""
    c = np.cumsum(np.concatenate([np.zeros_like(spec[:1]), spec], 0, dtype=np.float64), 0)
    i = np.arange(1, len(spec) + 1)
    j = np.maximum(i - AVG, 0)
    p = (c[i] - c[j]) / (i - j)[:, None, None]
    back = np.median(p[..., 5:], -1)
    out = []
    for f in fault_freqs(condition).values():
        k = [int(round(f * h / (FS / N))) for h in (1, 2, 3)]
        out.append(np.mean([p[..., q - 1:q + 2].max(-1) for q in k], 0) / back)
    return np.max(out, 0)


# ----------------------------------------------------------------------------- 판정
def normalize(x):
    """양의 신호 (측정, 후보) → 자기 정상 기준 log 배수를 평활한 뒤 후보 중 최댓값 (측정,)."""
    import pandas as pd
    q = pd.DataFrame(np.log(np.maximum(x, 1e-12)))
    q = q - q.iloc[10:110].median()
    return q.rolling(SMOOTH, min_periods=1).median().max(axis=1).to_numpy()


def windows(z):
    """대조 구간: 110번째부터 종료 60분 전까지를 10분씩 자른 중앙값들."""
    c = z[110:max(len(z) - 360, 110)]
    return np.array([np.median(c[i:i + STEP]) for i in range(0, len(c) - STEP + 1, STEP)])


def threshold(ctrl, exclude):
    """다른 베어링들의 대조 구간 95% 지점. 베어링마다 합이 같은 비중."""
    use = [v for b, v in ctrl.items() if b != exclude and len(v)]
    x, w = np.concatenate(use), np.concatenate([np.full(len(v), 1 / len(v)) for v in use])
    o = np.argsort(x)
    return x[o][np.searchsorted(np.cumsum(w[o]) / w.sum(), 0.95)]


def before_end(z, a, b):
    """종료 a~b분 전 구간의 중앙값."""
    n = len(z)
    return np.median(z[max(n - b * 6, 0):n - a * 6])


def judge(z, periods):
    """z {bearing: 신호} → 베어링별 행."""
    ctrl, rows = {b: windows(v) for b, v in z.items()}, []
    for b, v in z.items():
        t = threshold(ctrl, b)
        own = float(np.mean(ctrl[b] > t)) if len(ctrl[b]) else np.nan
        rows.append({'bearing': b, 'threshold': t, 'own_control_rate': own, 'n_control': len(ctrl[b]),
                     **{f'value_{p}': before_end(v, *q) for p, q in periods.items()},
                     **{f'hit_{p}': before_end(v, *q) > t and not own > 0.2 for p, q in periods.items()}})
    return rows


PERIODS = {'10-20': (10, 20), '0-2': (0, 2), '5-10': (5, 10), '20-30': (20, 30)}


def score(folder):
    import pandas as pd
    from src.config import BEARINGS, RESULTS_PATH, ROOT
    from scripts.maintenance_decision_abstain import LATE
    sig = {k: {} for k in ['RMS', 'FFT 대역'] + [f'{n} {b}' for b in BANDS for n in ('주기 충격', '뾰족함')]}
    for b in BEARINGS:
        d = pd.read_csv(ROOT / 'data' / 'processed' / 'raw_dual_axis_v1' / f'{b}.csv')
        e = np.load(Path(folder) / f'{b}.npz')
        assert len(d) == len(e['kurt']), b
        sig['RMS'][b] = normalize(d[['h_rms', 'v_rms']].to_numpy())
        sig['FFT 대역'][b] = normalize(np.sqrt(np.column_stack(
            [d[f'{a}_band{k}'] * d[f'{a}_fft_power'] for a in 'hv' for k in range(8)]).clip(1e-12)))
        for i, k in enumerate(BANDS):
            sig[f'뾰족함 {k}'][b] = normalize(e['kurt'][..., i])
            sig[f'주기 충격 {k}'][b] = normalize(fault_ratio(e['spec'][:, :, i], int(b[7])))
    r = pd.DataFrame([{'signal': s, 'late': row['bearing'] in LATE, **row}
                      for s, z in sig.items() for row in judge(z, PERIODS)])
    out = RESULTS_PATH / '23_maintenance_decision'
    r.to_csv(out / 'envelope_by_bearing.csv', index=False)
    known = r[r.signal.isin(['RMS', 'FFT 대역']) & r['hit_10-20']].bearing.unique()
    rows = []
    for s, g in r.groupby('signal', sort=False):
        l, o = g[g.late], g[~g.late]
        rows.append({'signal': s, 'main': s in (f'주기 충격 {MAIN}', f'뾰족함 {MAIN}'),
                     'late7_new': int((l['hit_10-20'] & ~l.bearing.isin(known)).sum()),
                     **{f'late7_{p}': int(l[f'hit_{p}'].sum()) for p in PERIODS},
                     **{f'other10_{p}': int(o[f'hit_{p}'].sum()) for p in PERIODS},
                     'control_rate': g.own_control_rate.mean()})
    pd.DataFrame(rows).to_csv(out / 'envelope_summary.csv', index=False)


if __name__ == '__main__':
    if sys.argv[1] == 'wave':
        src, dst = Path(sys.argv[2]), Path(sys.argv[3])
        dst.mkdir(parents=True, exist_ok=True)
        for b in sys.argv[4:]:
            parts = [wave_features(np.load(p)) for p in sorted(src.glob(f'{b}*.npy'))]
            np.savez_compressed(dst / f'{b}.npz', kurt=np.concatenate([p[0] for p in parts]),
                                spec=np.concatenate([p[1] for p in parts]))   # float16은 넘친다
            print(b, sum(len(p[0]) for p in parts), flush=True)
    else:
        score(sys.argv[2])
