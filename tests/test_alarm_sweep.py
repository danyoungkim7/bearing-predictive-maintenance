"""22번 임계값 sweep 확인 (가짜 RMS, 데이터 없이 실행)."""
import numpy as np
import pandas as pd

from scripts import alarm_threshold_sweep as sw


def _rms(n, jump_at, ratio):
    r = np.ones(n)
    r[jump_at:] = ratio
    return r


def test_by_bearing_and_summary():
    rms = {'a': _rms(400, 300, 3.0),      # 2.0과 2.5에서 탐지, 3.0 초과 기준에서는 미탐지
           'b': _rms(400, 120, 1.6),      # 1.5에서만 탐지 → 초기 구간 경보
           'c': _rms(50, 40, 5.0)}        # 기준 구간 부족 → 평가 제외
    t = sw.by_bearing(rms, 1.0, 2.0)
    assert list(t.evaluable) == [True, True, False]
    a = t.set_index('bearing').loc['a']
    assert a.detected and a.fpt >= 300 and a.lead_min == 399 - a.fpt
    s = sw.summarize(sw.by_bearing(rms, 1.0, 1.5))
    assert s['평가 베어링'] == 2 and s['탐지'] == 2 and s['초기 구간 경보'] == 1
    assert sw.summarize(sw.by_bearing(rms, 1.0, 3.5))['탐지'] == 0
    # 수명이 짧아 초기 구간이 고장 직전인 베어링은 초기 구간 경보로 세지 않는다
    short = {'s': _rms(200, 115, 3.0)}
    t = sw.by_bearing(short, 1.0, 2.0)
    assert t.detected.iloc[0] and not t.early_alarm.iloc[0]
    assert sw.summarize(t)['초기 구간 평가 베어링'] == 0


def test_main_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(sw, 'OUT_PATH', tmp_path)
    monkeypatch.setattr(sw, 'load_rms', lambda: {'FEMTO': ({'a': _rms(400, 300, 3.0)}, 1 / 6),
                                                 'XJTU-SY': ({'x': _rms(300, 200, 2.2)}, 1.0)})
    sw.main()
    sweep = pd.read_csv(tmp_path / 'sweep.csv')
    assert set(sweep.dataset) == {'FEMTO', 'XJTU-SY'} and len(sweep) == 2 * len(sw.THRESHOLDS)
    assert (tmp_path / 'alarm_sweep.png').stat().st_size > 10_000
