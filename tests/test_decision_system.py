"""정비 판단 시스템: 배치·실시간·연구 코드 일치, 재시작, 불일치 추적, API."""
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts.maintenance_decision import RAW28, build_inputs
from src.config import BASE_END, BEARINGS
from src.decision import sources
from src.decision.api import create_app
from src.decision.parity import FaultyPipeline, compare
from src.decision.pipeline import (FEATURES, STAGES, WINDOW, OnlinePipeline, axis_features, run_batch, run_online,
                                   signal_features)
from src.decision.rule import TIE_TOLERANCE, Rule, load_rule
from src.decision.store import Store


def fake_features(n=260, seed=0):
    """뒤로 갈수록 한 대역이 커지는 가짜 기록."""
    rng = np.random.default_rng(seed)
    t = {c: rng.uniform(0.05, 0.2, n) for c in FEATURES}
    t['h_band3'] = t['h_band3'] * np.exp(np.clip(np.arange(n) - 180, 0, None) / 20)
    return pd.DataFrame(t)


def need(bearing):
    if not sources.available(bearing):
        pytest.skip(f'{bearing}: 데이터 없음')


# ----------------------------------------------------------------------------- 계산
def test_same_values_at_every_stage():
    f = fake_features()
    r = compare(run_online(f), f)
    assert r['match'] and r['decisions'] == len(f) - BASE_END
    assert [s['stage'] for s in r['stages']] == list(STAGES) and all(s['max_diff'] == 0 for s in r['stages'])


def test_matches_research_code():
    f = fake_features()
    research = -build_inputs(f)['growth_band_max'].to_numpy()[BASE_END:]
    np.testing.assert_allclose(run_batch(f)['score']['score'], research, rtol=0, atol=1e-12)


def test_online_does_not_see_the_future():
    f = fake_features()
    changed = f.copy()
    changed.iloc[200:] *= 7
    a, b = run_online(f), run_online(changed)
    assert a[:200] == b[:200] and a[200:] != b[200:]


def test_no_decision_until_baseline_is_ready():
    r = run_online(fake_features(BASE_END + 1))
    assert all(x['decision'] is None and x['status'] == 'warming_up' for x in r[:BASE_END])
    assert r[BASE_END]['decision'] in ('postpone', 'replace')
    assert len(run_batch(fake_features(BASE_END))['decision']) == 0


def test_online_keeps_only_recent_window():
    p = OnlinePipeline()
    run_online(fake_features(), pipeline=p)
    assert len(p.energy) == WINDOW


@pytest.mark.parametrize('stop', [1, 60, BASE_END - 1, BASE_END, BASE_END + 1, 200])
def test_restart_gives_same_answers(tmp_path, stop):
    f = fake_features()
    store = Store(tmp_path / 'x.db')
    store.create('s', 'Bearing1_1')
    store.append('s', run_online(f.iloc[:stop]))
    rest = run_online(f.iloc[stop:], pipeline=OnlinePipeline.resume(store.records('s')))
    store.append('s', rest)
    assert store.records('s') == run_online(f)


def test_axis_features_match_research_definition():
    from scripts.xjtu import axis_features as research
    x = np.random.default_rng(1).normal(0.3, 1, 2560)
    ours, ref = axis_features(x), research(x)
    assert all(ours[k] == ref[k] for k in ours)


@pytest.mark.parametrize('bad', [np.zeros((100, 2)), np.full((2560, 2), np.nan)])
def test_rejects_bad_signal(bad):
    with pytest.raises(ValueError):
        signal_features(bad)


# ----------------------------------------------------------------------------- 불일치 추적
@pytest.mark.parametrize('stage', STAGES)
def test_report_names_the_stage_that_broke(stage):
    """실시간 경로의 한 단계만 1조분의 1 바꿔도 그 단계를 가리켜야 한다."""
    f = fake_features()
    r = compare(run_online(f, pipeline=FaultyPipeline(stage)), f)
    assert not r['match'] and r['first_bad_stage'] == stage


def test_report_finds_the_old_mistake():
    """예전처럼 이동 계산을 다른 방법(여기서는 평균)으로 바꾸면 이동 중앙값 단계에서 잡힌다."""
    class Mean(OnlinePipeline):
        def _stage(self, name, table):
            return table.rolling(10, min_periods=1).mean() if name == 'smooth' else table
    f = fake_features()
    assert compare(run_online(f, pipeline=Mean()), f)['first_bad_stage'] == 'smooth'


def test_length_mismatch_is_an_error():
    f = fake_features()
    with pytest.raises(ValueError):
        compare(run_online(f.iloc[:-1]), f)


# ----------------------------------------------------------------------------- 규칙
def test_rule_is_the_frozen_one():
    r = load_rule()
    assert r.threshold == -0.4140085620381342 and r.growth_ratio == pytest.approx(1.51287, abs=1e-5)


def test_tie_with_threshold_is_postponed():
    r = Rule(-0.4)
    assert r.postpone(-0.4) and r.postpone(-0.4 - 4e-16) and not r.postpone(-0.4 - 2 * TIE_TOLERANCE)


# ----------------------------------------------------------------------------- 실제 데이터
@pytest.mark.parametrize('bearing', BEARINGS + sources.XJTU_BEARINGS)
def test_saved_features_reproduce_research_decisions(bearing):
    """23번에서 쓴 특징 파일: 배치 = 실시간 = 연구 코드."""
    path = sources.XJTU_FEATURES / f'{bearing}_raw28.csv' if sources.is_xjtu(bearing) else RAW28 / f'{bearing}.csv'
    if not path.exists():
        pytest.skip(f'{bearing}: 데이터 없음')
    saved = pd.read_csv(path).iloc[:600]
    assert compare(run_online(saved), saved)['match']
    if len(saved) > BASE_END:
        research = -build_inputs(saved)['growth_band_max'].to_numpy()[BASE_END:]
        out = run_batch(saved)
        np.testing.assert_allclose(out['score']['score'], research, rtol=0, atol=1e-12)
        assert (out['decision'].to_numpy() == load_rule().postpone(research)).all()


@pytest.mark.parametrize('bearing', BEARINGS)
def test_raw_csv_reproduces_saved_features(bearing):
    need(bearing)
    path = RAW28 / f'{bearing}.csv'
    if not path.exists():
        pytest.skip(f'{bearing}: 특징 파일 없음')
    saved = pd.read_csv(path)
    assert sources.length(bearing) == len(saved)
    for i in (0, len(saved) // 2, len(saved) - 1):
        got = sources.read_features(bearing, i)
        np.testing.assert_allclose([got[c] for c in FEATURES], saved.loc[i, FEATURES].to_numpy(float), rtol=1e-12)


# ----------------------------------------------------------------------------- API
@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path / 'api.db'))


def play(client, session_id, count=200):
    rows = []
    while True:
        r = client.post(f'/sessions/{session_id}/step', params={'count': count}).json()
        rows += r['measurements']
        if r['finished']:
            return rows


@pytest.mark.parametrize('bearing', ['Bearing2_7', 'XJTU2_1'])
def test_full_replay_through_api(client, tmp_path, bearing):
    """원본 → API → 저장 → 배치 비교. 중간에 서버를 새로 켜도 결과가 같다."""
    need(bearing)
    sid = client.post('/sessions', json={'bearing_id': bearing}).json()['session_id']
    first = client.post(f'/sessions/{sid}/step', params={'count': 150}).json()['measurements']
    restarted = TestClient(create_app(tmp_path / 'api.db'))
    rows = first + play(restarted, sid)
    assert [r['index'] for r in rows] == list(range(sources.length(bearing)))
    expected = run_batch(sources.read_table(bearing))['decision']
    assert [r['decision'] == 'postpone' for r in rows[BASE_END:]] == expected.tolist()
    assert restarted.get(f'/sessions/{sid}').json()['measurements'] == rows
    report = restarted.post(f'/sessions/{sid}/parity').json()
    assert report['match'] and report['simulated_fault'] is None
    drill = restarted.post(f'/sessions/{sid}/parity', params={'fault': 'growth'}).json()
    assert drill['first_bad_stage'] == 'growth' and drill['simulated_fault'] == 'growth'
    assert restarted.post(f'/sessions/{sid}/parity').json()['match']        # 테스트용 오류는 저장된 값을 건드리지 않는다


def test_api_errors_and_delete(client):
    assert client.post('/sessions', json={'bearing_id': 'nope'}).status_code == 400
    assert client.post('/sessions/none/step').status_code == 404
    need('Bearing2_7')
    sid = client.post('/sessions', json={'bearing_id': 'Bearing2_7'}).json()['session_id']
    assert client.post(f'/sessions/{sid}/parity').status_code == 409
    assert client.post(f'/sessions/{sid}/step', params={'count': 0}).status_code == 422
    client.post(f'/sessions/{sid}/step', params={'count': 3})
    assert client.delete(f'/sessions/{sid}').json() == {'status': 'deleted'}
    assert client.get(f'/sessions/{sid}').status_code == 404


def test_api_says_it_is_a_prototype_that_missed_its_target(client):
    assert '40%' in client.get('/rule').json()['notice'] and '50%' in client.get('/rule').json()['notice']
    roles = {b['id']: b['used_for_rule'] for b in client.get('/bearings').json()['bearings']}
    assert all(v == b.startswith('Bearing') for b, v in roles.items())
