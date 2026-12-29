"""배치와 실시간의 단계별 값을 비교해, 처음 달라진 단계를 찾는다.

기준은 "완전히 같은 값"이다. 두 경로가 같은 함수를 쓰므로 작은 차이도 어딘가 계산이 갈라졌다는 뜻이다.
"""
import numpy as np
import pandas as pd

from .pipeline import STAGES, OnlinePipeline, run_batch

LABELS = {'features': 'FFT 특징', 'log_energy': '대역 에너지(로그)', 'level': '정상 대비', 'smooth': '이동 중앙값',
          'growth': '30회 전 대비 증가량', 'score': '점수'}


def compare(records, features, rule=None):
    """records: 실시간 결과 목록(OnlinePipeline.update). features: 배치 쪽에서 따로 준비한 특징 표."""
    if len(records) != len(features):
        raise ValueError(f'측정 수가 다릅니다: 실시간 {len(records)}, 배치 {len(features)}')
    batch, stages, first = run_batch(features, rule), [], None
    for s in STAGES:
        rows = [(r['index'], r['trace'][s]) for r in records if s in r['trace']]
        if not rows or s not in batch:
            continue
        on = pd.DataFrame([v for _, v in rows], index=[i for i, _ in rows])
        off = batch[s]
        if list(on.index) != list(off.index):
            raise ValueError(f'{s}: 계산한 측정 번호가 다릅니다')
        gap = np.abs(on[off.columns].to_numpy(float) - off.to_numpy(float))
        bad = ~(gap == 0).all(axis=1)
        stages.append({'stage': s, 'label': LABELS[s], 'compared': len(on), 'mismatched': int(bad.sum()),
                       'max_diff': float(gap.max()), 'first_index': int(on.index[bad][0]) if bad.any() else None})
        if bad.any() and first is None:
            first = s
    online = {r['index']: r['decision'] == 'postpone' for r in records if r['decision']}
    flips = [int(i) for i, v in batch['decision'].items() if online[i] != bool(v)]
    return {'match': first is None and not flips, 'measurements': len(records), 'decisions': len(online),
            'first_bad_stage': first, 'first_bad_label': LABELS.get(first), 'stages': stages,
            'decision_mismatched': len(flips), 'decision_mismatch_indices': flips[:20]}


class FaultyPipeline(OnlinePipeline):
    """테스트용 오류: 실시간 경로의 한 단계 결과를 아주 조금(기본 1조분의 1) 바꾼다. 비교 기능이 단계를 제대로 찾는지 볼 때 쓴다."""

    def __init__(self, stage, size=1e-12, rule=None):
        if stage not in STAGES:
            raise ValueError(f'모르는 단계: {stage}')
        super().__init__(rule)
        self.fault, self.size = stage, size

    def _stage(self, name, table):
        return table * (1 + self.size) if name == self.fault else table
