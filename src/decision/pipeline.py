"""진동 신호 → 판단까지의 계산. 배치와 실시간이 모두 아래 단계 함수만 쓴다.

예전 시스템은 이동평균을 배치는 pandas, 실시간은 NumPy로 따로 계산해서 예측이 달라졌다.
그래서 여기서는 계산을 단계 함수로 한 번만 만들고, 두 경로는 "표를 얼마나 넘기는가"만 다르다.
- 배치  : 기록 전체를 한 번에 넘긴다
- 실시간: 최근 WINDOW개 측정만 들고 있다가 넘긴다

단계 (STAGES 순서)
1. features   : 축마다 FFT 총에너지와 8개 대역 비율
2. log_energy : 대역 에너지의 로그 (16개)
3. level      : 정상 기준 구간(10~109번째) 중앙값을 뺀 값
4. smooth     : 최근 10회 이동 중앙값
5. growth     : 30회 전과의 차이
6. score      : -(16개 대역 중 최대 증가량). 클수록 안전
"""
import numpy as np
import pandas as pd

from src.config import BASE_END, BASE_START

from .rule import load_rule

FS = 25600
SIGNAL_LENGTH = 2560
SMOOTH, LAG = 10, 30                            # 23번 실험과 같은 값
WINDOW = SMOOTH + LAG                           # 마지막 측정의 증가량에 필요한 측정 수
BANDS = [f'{a}_band{k}' for a in 'hv' for k in range(8)]
FEATURES = ['h_rms', 'v_rms', 'h_fft_power', 'v_fft_power'] + BANDS
STAGES = ('features', 'log_energy', 'level', 'smooth', 'growth', 'score')


# ----------------------------------------------------------------------------- 단계 함수
def axis_features(x):
    """한 축의 RMS, FFT 총에너지, 8개 대역 비율. 15번 노트북의 정의와 같다."""
    power = np.abs(np.fft.rfft(x - x.mean())[1:]) ** 2 / len(x) ** 2
    power[:-1] *= 2
    total = power.sum()
    bands = power.reshape(8, -1).sum(axis=1) / max(total, 1e-12)
    return {'rms': np.sqrt(np.mean(x ** 2)), 'fft_power': total, **{f'band{k}': v for k, v in enumerate(bands)}}


def signal_features(signal):
    """(2560, 2) 수평·수직 신호 → FEATURES."""
    signal = np.asarray(signal, dtype=np.float64)
    if signal.shape != (SIGNAL_LENGTH, 2):
        raise ValueError(f'신호 크기는 ({SIGNAL_LENGTH}, 2)여야 합니다: {signal.shape}')
    if not np.isfinite(signal).all():
        raise ValueError('신호에 숫자가 아닌 값이 있습니다')
    f = {f'{a}_{k}': float(v) for i, a in enumerate('hv') for k, v in axis_features(signal[:, i]).items()}
    return {c: f[c] for c in FEATURES}


def log_energy(features):
    return pd.DataFrame({c: np.log((features[c] * features[f'{c[0]}_fft_power']).clip(1e-12)) for c in BANDS})


def baseline(energy):
    return energy.iloc[BASE_START:BASE_END].median()


def smooth(level):
    return level.rolling(SMOOTH, min_periods=1).median()


def growth(smoothed):
    return smoothed - smoothed.shift(LAG).fillna(smoothed.iloc[0])


def score(grown):
    return -grown.max(axis=1)


# ----------------------------------------------------------------------------- 배치
def run_batch(features, rule=None):
    """기록 전체를 한 번에 계산한다. 반환: {단계: DataFrame}, decision은 110번째부터 True(미룸)/False(교체)."""
    rule = rule or load_rule()
    features = features[FEATURES].reset_index(drop=True)
    out = {'features': features, 'log_energy': log_energy(features)}
    if len(features) <= BASE_END:
        return out | {'decision': pd.Series(dtype=bool)}
    out['level'] = out['log_energy'] - baseline(out['log_energy'])
    out['smooth'] = smooth(out['level'])
    out['growth'] = growth(out['smooth'])
    out['score'] = score(out['growth']).to_frame('score')
    for s in STAGES[2:]:
        out[s] = out[s].iloc[BASE_END:]          # 정상 기준을 모으는 동안에는 판단하지 않는다
    s = out['score']['score']
    return out | {'decision': pd.Series(rule.postpone(s), index=s.index)}


# ----------------------------------------------------------------------------- 실시간
class OnlinePipeline:
    """측정을 하나씩 받아 판단한다. 미래 측정은 볼 수 없다."""

    def __init__(self, rule=None):
        self.rule = rule or load_rule()
        self.index = -1
        self.energy = []                         # 기준을 모으는 동안은 전부, 그 뒤에는 최근 WINDOW개
        self.base = None

    @classmethod
    def resume(cls, records, rule=None):
        """저장한 기록(store.records)에서 멈춘 상태를 되살린다."""
        p = cls(rule)
        p.index = len(records) - 1
        rows = [pd.Series(r['trace']['log_energy']) for r in records]
        if len(rows) >= BASE_END:
            p.base = baseline(pd.DataFrame(rows[:BASE_END]).reset_index(drop=True))
            rows = rows[-WINDOW:]
        p.energy = rows
        return p

    def _stage(self, name, table):
        """단계 결과가 지나가는 곳. parity.py의 모의 오류가 여기를 바꿔 끼운다."""
        return table

    def update(self, features):
        """FEATURES dict 하나 → {'index', 'status', 'decision', 'trace'}."""
        if not np.isfinite([features[c] for c in FEATURES]).all():
            raise ValueError('특징에 숫자가 아닌 값이 있습니다')
        self.index += 1
        row = self._stage('features', pd.DataFrame([features])[FEATURES])
        e = self._stage('log_energy', log_energy(row))
        self.energy.append(e.iloc[0])
        trace = {'features': row, 'log_energy': e}
        if self.index < BASE_END:
            if self.index == BASE_END - 1:
                self.base = baseline(pd.DataFrame(self.energy).reset_index(drop=True))
                self.energy = self.energy[-WINDOW:]
            return self._result('warming_up', None, trace)
        self.energy = self.energy[-WINDOW:]
        window = pd.DataFrame(self.energy).reset_index(drop=True)
        trace['level'] = self._stage('level', window - self.base)
        trace['smooth'] = self._stage('smooth', smooth(trace['level']))
        trace['growth'] = self._stage('growth', growth(trace['smooth']))
        trace['score'] = self._stage('score', score(trace['growth']).to_frame('score'))
        post = bool(self.rule.postpone(trace['score']['score'].iloc[-1]))
        return self._result('deciding', 'postpone' if post else 'replace', trace)

    def _result(self, status, decision, trace):
        return {'index': self.index, 'status': status, 'decision': decision,
                'trace': {s: t.iloc[-1].to_dict() for s, t in trace.items()}}


def run_online(features, rule=None, pipeline=None):
    """특징 표를 한 줄씩 실시간 경로에 넣는다."""
    p = pipeline or OnlinePipeline(rule)
    return [p.update(r) for r in features[FEATURES].to_dict('records')]
