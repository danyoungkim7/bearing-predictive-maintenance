"""22번: RMS 경보 임계값별 탐지율·오경보(대리 지표)·선행 시간 (사후 분석, 경보 규칙은 바꾸지 않음).

채택 규칙(임계값 2.0, 이동 중앙값 10회, 10회 연속)에서 임계값만 1.2~4.0으로 바꿔 본다.
배포 시스템과 같은 히스토그램 RMS를 쓴다. XJTU-SY 특징(21번)이 있으면 함께 계산한다.

정상·열화 정답이 없으므로 오경보는 13번 노트북과 같은 대리 지표로 본다.
- 초기 구간 경보: 정상 기준 직후 110~169번째 측정에서 경보 (정상일 가능성이 높은 구간).
  초기 구간 뒤에 같은 길이(60회) 이상 기록이 더 있는 베어링(측정 230회 이상)에서만 센다. 수명이 이보다 짧으면 이 구간이 고장 직전일 수 있어
  정상 경보를 오경보로 세게 된다 (XJTU-SY 1_1·1_2·1_3·2_2. 첫 실행 결과를 본 뒤 추가한 사후 수정).
- 수명 30% 이전 경보: 의심 사례로만 센다
탐지 지연도 열화 시작 정답이 없어 직접 잴 수 없다. 대신 경보 후 기록 종료까지의 선행 시간을 쓴다.

실행 (프로젝트 루트): python -m scripts.alarm_threshold_sweep
결과: results/22_alarm_sweep/sweep.csv, by_bearing.csv, alarm_sweep.png
"""
import numpy as np
import pandas as pd

from src.config import ROOT, BEARINGS, INTERVAL_MIN, RMS_THRESHOLD, RMS_SMOOTH, RMS_PERSIST
from src.alarm import detect_fpt_rms

OUT_PATH = ROOT / 'results' / '22_alarm_sweep'
THRESHOLDS = np.round(np.arange(1.2, 4.0001, 0.1), 1)
EARLY_START, EARLY_END = 110, 170
EARLY_MIN_LIFE = EARLY_END + (EARLY_END - EARLY_START)     # 230: 초기 구간 경보를 셀 최소 측정 수


def load_rms():
    """{데이터셋: ({베어링: 히스토그램 RMS 배열}, 측정 간격(분))}"""
    from src.features import extract_features
    out = {'FEMTO': ({b: extract_features(b)['rms'].to_numpy() for b in BEARINGS}, INTERVAL_MIN)}
    from scripts import xjtu
    if len(list(xjtu.XJTU_FEAT.glob('*_hist13.csv'))) == 15:
        out['XJTU-SY'] = ({b: h['rms'].to_numpy() for b, (h, _) in xjtu.load_features().items()},
                          xjtu.XJTU_INTERVAL_MIN)
    return out


def by_bearing(rms, interval, th):
    rows = []
    for b, r in rms.items():
        n = len(r)
        f = detect_fpt_rms(r, th=th, smooth=RMS_SMOOTH, persist=RMS_PERSIST) if n > EARLY_START else None
        rows.append({'bearing': b, 'n': n, 'evaluable': n > EARLY_START, 'fpt': f, 'detected': f is not None,
                     'early_eligible': n >= EARLY_MIN_LIFE,
                     'early_alarm': f is not None and EARLY_START <= f < EARLY_END and n >= EARLY_MIN_LIFE,
                     'before_30pct': f is not None and f < 0.3 * n,
                     'lead_min': (n - 1 - f) * interval if f is not None else np.nan})
    return pd.DataFrame(rows)


def summarize(t):
    e = t[t.evaluable]
    det = e[e.detected]
    return {'평가 베어링': len(e), '탐지': int(e.detected.sum()), '탐지율(%)': 100 * e.detected.mean(),
            '초기 구간 평가 베어링': int(e.early_eligible.sum()), '초기 구간 경보': int(e.early_alarm.sum()),
            '초기 구간 경보율(%)': 100 * e.early_alarm[e.early_eligible].mean() if e.early_eligible.any() else np.nan,
            '수명 30% 이전 경보': int(e.before_30pct.sum()),
            '선행 시간 중앙값(분)': det.lead_min.median() if len(det) else np.nan,
            '10분 이상 전 경보': int((det.lead_min >= 10).sum())}


def plot(sweep, path):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['NanumGothic', 'Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False})
    TXT, SUB, GRID = '#191919', '#666666', '#e6e6e6'
    color = {'FEMTO': '#257de0', 'XJTU-SY': '#f47230'}
    panels = [('탐지율(%)', '탐지율 (%)'), ('초기 구간 경보율(%)', '초기 구간 경보율 (%) · 오경보 대리 지표'),
              ('선행 시간 중앙값(분)', '경보 선행 시간 중앙값 (분)')]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    for ax, (col, title) in zip(axs, panels):
        ends = []
        for ds, g in sweep.groupby('dataset'):
            ax.plot(g['threshold'], g[col], color=color[ds], lw=2, label=ds)
            last = g.dropna(subset=[col]).iloc[-1]
            ends.append((ds, last['threshold'], last[col]))
        if '%' in col:
            ax.set_ylim(-3, 105)
        span = np.subtract(*ax.get_ylim()[::-1])
        for k, (ds, x, y) in enumerate(sorted(ends, key=lambda e: e[2])):
            close = k > 0 and abs(y - sorted(ends, key=lambda e: e[2])[k - 1][2]) < 0.06 * span
            ax.annotate(ds, (x, y), xytext=(4, 11 if close else 0), textcoords='offset points',
                        color=TXT, fontsize=9, va='center')
        ax.axvline(RMS_THRESHOLD, color=SUB, lw=1, ls='--')
        ax.annotate(f'채택 {RMS_THRESHOLD}', (RMS_THRESHOLD, 1), xycoords=('data', 'axes fraction'),
                    xytext=(-4, -12), textcoords='offset points', color=SUB, fontsize=9, ha='right')
        ax.set_title(title, color=TXT, loc='left', fontsize=11)
        ax.set_xlabel('RMS 임계값 (정상 기준 대비 배율)', color=SUB)
        ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        for s in ['left', 'bottom']:
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=SUB)
        ax.set_xlim(THRESHOLDS[0], THRESHOLDS[-1] + 0.35)
    axs[0].legend(frameon=False, fontsize=9, loc='lower left')
    fig.suptitle('RMS 경보 임계값별 탐지·오경보·선행 시간 (이동 중앙값 10회, 10회 연속 고정, 사후 분석)',
                 color=TXT, x=0.01, ha='left', fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    OUT_PATH.mkdir(parents=True, exist_ok=True)
    rows, per = [], []
    for ds, (rms, interval) in load_rms().items():
        for th in THRESHOLDS:
            t = by_bearing(rms, interval, th)
            rows.append({'dataset': ds, 'threshold': th, **summarize(t)})
            per.append(t.assign(dataset=ds, threshold=th))
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT_PATH / 'sweep.csv', index=False)
    pd.concat(per).to_csv(OUT_PATH / 'by_bearing.csv', index=False)
    plot(sweep, OUT_PATH / 'alarm_sweep.png')
    print(sweep[sweep.threshold.isin([1.5, 2.0, 2.5, 3.0])].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
