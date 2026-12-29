"""정비 판단 서버. 과거 기록을 재생하면서 측정마다 미룸/교체를 답하고, 단계별 값을 저장한다."""
import json
import os
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from src.config import BASE_END, RESULTS_PATH, ROOT

from . import sources
from .parity import FaultyPipeline, compare
from .pipeline import STAGES, OnlinePipeline, run_online
from .rule import HORIZON_MIN, load_rule
from .store import Store

RESULTS = RESULTS_PATH / '24_decision_system'
NOTICE = '과거 기록을 재생하는 프로토타입입니다. 외부 검증에서 정비 연기율이 40%로 목표 50%에 못 미쳤습니다.'


class StartRequest(BaseModel):
    bearing_id: str


def view(record, bearing):
    """화면에 필요한 값만 고른다. 단계별 전체 값은 저장소에 있다."""
    t, minutes = record['trace'], sources.interval_min(bearing)
    out = {'index': record['index'], 'age_min': record['index'] * minutes, 'status': record['status'],
           'decision': record['decision'], 'rms': t['features']['h_rms'], 'ratio': None, 'band': None}
    if 'growth' in t:
        band = max(t['growth'], key=t['growth'].get)
        out |= {'ratio': float(np.exp(t['growth'][band])), 'band': band,
                'bands': {b: float(np.exp(v)) for b, v in t['growth'].items()}}
    return out


def create_app(db_path=None):
    app = FastAPI(title='베어링 정비 판단 API', description=NOTICE, version='2.0.0')
    store = Store(db_path or os.environ.get('DECISION_DB', ROOT / 'data' / 'decision' / 'sessions.db'))
    rule, live, lock = load_rule(), {}, Lock()

    def find(session_id):
        bearing = store.bearing(session_id)
        if bearing is None:
            raise HTTPException(404, '세션이 없습니다')
        return bearing

    @app.get('/health')
    def health():
        return {'status': 'ok', 'bearings': len(sources.list_bearings())}

    @app.get('/rule')
    def get_rule():
        return {'horizon_min': HORIZON_MIN, 'threshold_ratio': rule.growth_ratio, 'baseline_end': BASE_END, 'notice': NOTICE}

    @app.get('/bearings')
    def bearings():
        return {'bearings': sources.list_bearings()}

    @app.post('/sessions')
    def start(request: StartRequest):
        b = request.bearing_id
        if b not in sources.BEARINGS + sources.XJTU_BEARINGS or not sources.available(b):
            raise HTTPException(400, '모르는 베어링이거나 데이터가 없습니다')
        session_id = str(uuid4())
        store.create(session_id, b)
        live[session_id] = OnlinePipeline(rule)
        return {'session_id': session_id, 'bearing': sources.describe(b)}

    @app.get('/sessions/{session_id}')
    def session(session_id: str):
        """처음부터 지금까지의 판단."""
        b = find(session_id)
        rows = [view(r, b) for r in store.records(session_id)]
        return {'session_id': session_id, 'bearing': sources.describe(b), 'finished': len(rows) >= sources.length(b),
                'measurements': rows}

    @app.post('/sessions/{session_id}/step')
    def step(session_id: str, count: int = Query(1, ge=1, le=200)):
        b = find(session_id)
        with lock:
            if session_id not in live:                  # 서버를 다시 켠 경우 저장한 기록에서 이어 간다
                live[session_id] = OnlinePipeline.resume(store.records(session_id), rule)
            p, new = live[session_id], []
            try:
                for i in range(p.index + 1, min(p.index + 1 + count, sources.length(b))):
                    new.append(p.update(sources.read_features(b, i)))
                store.append(session_id, new)
            except Exception:
                live.pop(session_id)                    # 저장하지 못한 상태는 버리고 다음에 저장소에서 되살린다
                raise
            return {'finished': p.index + 1 >= sources.length(b), 'measurements': [view(r, b) for r in new]}

    @app.post('/sessions/{session_id}/parity')
    def parity(session_id: str, fault: Literal[STAGES] | None = None):
        """저장된 실시간 값과, 기록을 처음부터 다시 읽어 한 번에 계산한 배치 값을 비교한다.

        fault를 주면 그 단계에 1조분의 1 크기의 모의 오류를 넣은 실시간 계산을 새로 돌려 비교한다. 저장된 값은 바뀌지 않는다.
        """
        b = find(session_id)
        records = store.records(session_id)
        if not records:
            raise HTTPException(409, '아직 재생한 측정이 없습니다')
        table = sources.read_table(b, len(records))
        if fault:
            records = run_online(table, pipeline=FaultyPipeline(fault, rule=rule))
        return compare(records, table, rule) | {'simulated_fault': fault}

    @app.delete('/sessions/{session_id}')
    def delete(session_id: str):
        find(session_id)
        with lock:
            live.pop(session_id, None)
            store.delete(session_id)
        return {'status': 'deleted'}

    @app.get('/results/{name}')
    def results(name: Literal['check_summary', 'legacy_skew']):
        path = Path(RESULTS) / f'{name}.json'
        if not path.exists():
            raise HTTPException(404, '결과 파일이 없습니다')
        return json.loads(path.read_text(encoding='utf-8'))

    return app
