"""보안 경보의 검토 기준을 정하는 독립 코딩 과제.

1은 검토가 필요한 사례, 0은 정상 사례입니다. 높은 점수가 더 의심스럽습니다.
실습에서는 검증 데이터로만 임계값을 선택합니다. 최종 평가 데이터는 남겨 두세요.
표준 라이브러리만 사용합니다. 이 파일은 주 실습 프로그램에서 불러오지 않습니다.

실행  python exercises/challenge.py
채점  python exercises/check.py
해설 코드입니다. 채점 스크립트와 같은 폴더에서 challenge.py라는 이름으로 사용하세요.
"""

from math import isfinite
from numbers import Integral, Real

# 정수로 순회한 후 나누면 0.01을 거듭 더할 때의 누적 오차를 피할 수 있습니다.
GRID = tuple(i / 100 for i in range(101))
LABELS = [1, 0, 1, 0, 1, 0]
SCORES = [0.95, 0.80, 0.65, 0.61, 0.39, 0.12]


def _unit(value):
    """0 이상 1 이하인 유한한 실수만 허용합니다."""
    return (isinstance(value, Real) and not isinstance(value, bool)
            and 0 <= value <= 1 and isfinite(value))


def _data(y_true, scores):
    """입력 전체를 검사합니다. 잘못된 값은 ValueError로 알립니다."""
    try:
        labels, values = tuple(y_true), tuple(scores)
    except TypeError as exc:
        raise ValueError("정답과 점수는 각각 반복 가능한 자료여야 합니다.") from exc
    if not labels or len(labels) != len(values):
        raise ValueError("정답과 점수는 길이가 같고 비어 있지 않아야 합니다.")
    if any(not _unit(y) or y not in (0, 1) for y in labels):
        raise ValueError("정답은 0 또는 1이어야 합니다.")
    if any(not _unit(s) for s in values):
        raise ValueError("점수는 0 이상 1 이하인 유한한 수여야 합니다.")
    return labels, values


def counts(y_true, scores, threshold):
    """점수가 임계값 이상이면 검토 대상으로 보고 tp, fp, tn, fn을 셉니다."""
    labels, values = _data(y_true, scores)
    if not _unit(threshold):
        raise ValueError("임계값은 0 이상 1 이하인 유한한 수여야 합니다.")
    result = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for actual, score in zip(labels, values):
        if score >= threshold:
            key = "tp" if actual == 1 else "fp"
        else:
            key = "fn" if actual == 1 else "tn"
        result[key] += 1
    return result


def choose(y_true, scores, fn_cost=5):
    """FP + fn_cost × FN이 최소인 GRID의 임계값을 반환합니다. 동점이면 큰 값입니다."""
    labels, values = _data(y_true, scores)
    if isinstance(fn_cost, bool) or not isinstance(fn_cost, Integral) or fn_cost < 1:
        raise ValueError("미탐 비용은 양의 정수여야 합니다.")
    # 큰 임계값부터 살펴보면 비용이 같을 때 기존 값을 유지하기만 하면 됩니다.
    best_cost = float("inf")
    best_threshold = 1.0
    for threshold in reversed(GRID):
        result = counts(labels, values, threshold)
        cost = result["fp"] + int(fn_cost) * result["fn"]
        if cost < best_cost:
            best_cost = cost
            best_threshold = threshold
    return best_threshold


def demo():
    print("예제 정답", LABELS)
    print("예제 점수", SCORES)
    print("손 계산 · 기준 0.65에서는 처음 세 건을 검토합니다.")
    print("TP 2, FP 1, TN 2, FN 1이므로 비용은 1 + 5 × 1 = 6입니다.")
    print("기준을 0.39로 낮추면 FP 2, FN 0이므로 비용은 2입니다.")
    print("직접 계산한 집계", counts(LABELS, SCORES, 0.65))
    for weight in (5, 1):
        t = choose(LABELS, SCORES, fn_cost=weight)
        c = counts(LABELS, SCORES, t)
        cost = c["fp"] + weight * c["fn"]
        print(f"미탐 비용 {weight} → 임계값 {t:.2f}, 총비용 {cost}, 집계 {c}")


if __name__ == "__main__":
    demo()
