"""19번 노트북용 특징 그룹 ablation: 18번 모델(경과 시간 + 분위수 CNN-LSTM)에서 특징 그룹을 하나씩 뺀다.

사전 등록: 19번 노트북 첫 셀. 모델·학습·epoch 선택·평가 베어링은 18번과 같고 입력 특징만 다르다.
FPT(경보)는 모든 변형에서 원래 h_rms로 정하므로 평가 구간이 같다.

변형
- full       : 28개 전부 (18번 결과를 그대로 기준으로 쓰고, seed 0만 재현 확인용으로 다시 돌린다)
- no_time    : 시간 영역(rms, peak, kurtosis, crest) 양축 8개 제거 → 20개
- no_band    : 대역 에너지(band0~7) 양축 16개 제거 → 12개
- no_vert    : 수직축(v_*) 14개 제거 → 수평축 14개
- elapsed    : 진동 특징 0개, 경보 후 경과 시간 채널만 (진동 특징이 경과 시간 위에 더하는 정보의 대조군)

실행 (프로젝트 루트): python -m scripts.feature_ablation {variant} {seed}
결과: results/19_feature_ablation/{variant}_s{seed}.json
"""
import os
import sys

from src.config import ROOT

AXES = ('h', 'v')
PER_AXIS = ['rms', 'kurtosis', 'peak', 'crest', 'centroid', 'fft_power'] + [f'band{k}' for k in range(8)]
ALL = [f'{a}_{f}' for a in AXES for f in PER_AXIS]            # raw_dual_axis_v1 열 순서와 같음
TIME = {'rms', 'kurtosis', 'peak', 'crest'}
BAND = {f'band{k}' for k in range(8)}

VARIANTS = {
    'full': ALL,
    'no_time': [c for c in ALL if c.split('_', 1)[1] not in TIME],
    'no_band': [c for c in ALL if c.split('_', 1)[1] not in BAND],
    'no_vert': [c for c in ALL if c.startswith('h_')],
    'elapsed': [],
}
N_FEATURES = {'full': 28, 'no_time': 20, 'no_band': 12, 'no_vert': 14, 'elapsed': 0}
OUT_PATH = ROOT / 'results' / '19_feature_ablation'


def check_columns(columns):
    """CSV 열이 예상한 28개와 같은지 확인한다 (열 이름이 다르면 조용히 다른 특징을 빼는 일을 막는다)."""
    if list(columns) != ALL:
        raise ValueError(f'raw_dual_axis_v1 열이 예상과 다름: {list(columns)}')


if __name__ == '__main__':
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    variant, seed = sys.argv[1], int(sys.argv[2])
    cols = VARIANTS[variant]
    assert len(cols) == N_FEATURES[variant]
    from scripts.fpt_cnn_lstm_lobo import load_features
    check_columns(load_features()['Bearing1_1'].columns)
    from scripts.fpt_cnn_lstm_quantile import run
    run(seed, cols=None if variant == 'full' else cols, out_path=OUT_PATH, name=variant)
