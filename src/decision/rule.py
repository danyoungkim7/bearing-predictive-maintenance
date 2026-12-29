"""23번 실험(EXP 06)에서 고정한 규칙. 임계값의 원본은 results/ 아래 JSON 하나뿐이다."""
import json
from dataclasses import dataclass

import numpy as np

from src.config import RESULTS_PATH

RULE_PATH = RESULTS_PATH / '23_maintenance_decision' / 'exp06_frozen_rules.json'
HORIZON_MIN = 10

# 임계값은 FEMTO의 실제 점수 하나(Bearing3_2의 1252번째 측정)와 같은 값이다. 그래서 이 측정은 계산 환경에 따라
# 점수가 4e-16만 달라져도 "미룸"과 "교체"가 바뀐다. 실제로 Linux에서 원본 CSV로 계산하면 미룸, Windows에서 저장한
# 특징 파일로 계산하면 교체가 나왔다. 다음으로 가까운 점수는 6e-6 떨어져 있으므로 1e-9 이내는 같은 값으로 본다.
# 임계값을 새로 맞춘 것이 아니라 연구 때의 판단(미룸)을 어디서나 유지하기 위한 값이다.
TIE_TOLERANCE = 1e-9


@dataclass(frozen=True)
class Rule:
    threshold: float                    # 점수(= -최대 대역 증가량)가 이 값 이상이면 미룸

    @property
    def growth_ratio(self):
        """임계값을 "30회 전의 몇 배"로 바꾼 값."""
        return float(np.exp(-self.threshold))

    def postpone(self, score):
        return np.asarray(score) >= self.threshold - TIE_TOLERANCE


def load_rule(path=RULE_PATH):
    with open(path, encoding='utf-8') as f:
        return Rule(json.load(f)['FFT 규칙']['postpone_if_score_at_least'])
