"""24번: 새 정비 판단 시스템을 전체 기록에 돌려 배치·실시간·연구 코드(23번)의 결과를 비교한다.

베어링마다 확인하는 것
1. 원본 CSV에서 다시 계산한 특징이 23번에서 쓴 특징 파일과 같은가 (FEMTO만. XJTU-SY는 특징 파일을 그대로 읽는다)
2. 실시간(측정 하나씩)과 배치(한 번에)의 값이 단계마다 완전히 같은가
3. 23번 연구 코드(build_inputs)의 점수와 1e-9 이내로 같은가, 판단이 모두 같은가
   without_tolerance는 1e-9 허용 없이 비교했을 때 판단이 갈리는 측정 수
4. 임계값과 가장 가까운 점수가 얼마나 떨어져 있는가 (tie: 연구 때 임계값이 된 측정)

판단 성적(미룸 비율, 고장 위험)은 23번에서 이미 발표한 값과 맞는지 보는 용도이며 새 성능 평가가 아니다.

실행: python -m scripts.decision_system_check
결과: results/24_decision_system/check_by_bearing.csv, check_summary.json
"""
import json
import platform

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from scripts.maintenance_decision import RAW28, build_inputs
from src.config import BASE_END, BEARINGS, RESULTS_PATH
from src.decision import sources
from src.decision.parity import compare
from src.decision.pipeline import FEATURES, run_batch, run_online
from src.decision.rule import HORIZON_MIN, RULE_PATH, TIE_TOLERANCE, load_rule

OUT = RESULTS_PATH / '24_decision_system'


def check(b):
    rule, features = load_rule(), sources.read_table(b)
    saved = pd.read_csv(sources.XJTU_FEATURES / f'{b}_raw28.csv' if sources.is_xjtu(b) else RAW28 / f'{b}.csv')
    parity = compare(run_online(features), features)
    row = {'bearing': b, 'dataset': 'XJTU-SY' if sources.is_xjtu(b) else 'FEMTO-ST', 'measurements': len(features),
           'feature_max_diff': float(np.abs(features - saved[FEATURES]).to_numpy().max()),
           'decisions': parity['decisions'], 'parity_match': parity['match'],
           'parity_decision_mismatched': parity['decision_mismatched']}
    if len(features) <= BASE_END:
        return row
    batch = run_batch(features)
    s, post = batch['score']['score'].to_numpy(), batch['decision'].to_numpy()
    research = -build_inputs(saved)['growth_band_max'].to_numpy()[BASE_END:]
    left = (len(features) - 1 - np.arange(BASE_END, len(features))) * sources.interval_min(b)
    fail, gap = left <= HORIZON_MIN, np.abs(s - rule.threshold)
    return row | {'research_max_diff': float(np.abs(s - research).max()),
                  'research_decision_mismatched': int((post != rule.postpone(research)).sum()),
                  'research_mismatched_without_tolerance': int(((s >= rule.threshold) != (research >= rule.threshold)).sum()),
                  'nearest_gap': float(gap.min()), 'nearest_index': int(BASE_END + gap.argmin()),
                  'nearest_gap_except_tie': float(gap[gap > TIE_TOLERANCE].min()),
                  'postponed': float(post.mean()), 'postponed_then_failed': float((post & fail).mean()),
                  'failure_share': float(fail.mean()), 'switches': int((post[1:] != post[:-1]).sum())}


def main():
    names = BEARINGS + sources.XJTU_BEARINGS
    t = pd.DataFrame(Parallel(n_jobs=4)(delayed(check)(b) for b in names))
    frozen = json.load(open(RULE_PATH, encoding='utf-8'))['FFT 규칙']['femto_fit_not_performance']
    out = {'environment': {'system': platform.system(), 'python': platform.python_version(), 'numpy': np.__version__,
                           'pandas': pd.__version__},
           'bearings': len(t), 'measurements': int(t['measurements'].sum()), 'decisions': int(t['decisions'].sum()),
           'parity_all_match': bool(t['parity_match'].all()),
           'parity_decision_mismatched': int(t['parity_decision_mismatched'].sum()),
           'feature_max_diff': float(t['feature_max_diff'].max()), 'research_max_diff': float(t['research_max_diff'].max()),
           'research_decision_mismatched': int(t['research_decision_mismatched'].sum()),
           'research_mismatched_without_tolerance': int(t['research_mismatched_without_tolerance'].sum()),
           'nearest_gap_except_tie': float(t['nearest_gap_except_tie'].min())}
    for name, d in t.dropna(subset=['postponed']).groupby('dataset'):
        p, f = d['postponed'].mean(), d['postponed_then_failed'].mean()
        out[name] = {'bearings': len(d), 'postponed': float(p), 'risk': float(f / p), 'always_postpone_risk': float(d['failure_share'].mean())}
    out['FEMTO-ST']['frozen_in_2026_12_28'] = frozen
    OUT.mkdir(exist_ok=True)
    t.to_csv(OUT / 'check_by_bearing.csv', index=False)
    json.dump(out, open(OUT / 'check_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
