"""실습 05~06. 임계값은 검증 자료에서 결정하고 평가에서는 바꾸지 않는다."""
import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from models import risk


def ratio(a, b):
    # 보고서 규칙. 분모가 0이면 0을 표시한다.
    return float(a / b) if b else 0.0


def metrics(y, pred, fn_cost):
    y, pred = np.asarray(y), np.asarray(pred)
    if type(fn_cost) is not int or fn_cost < 1:
        raise ValueError("미탐 가중치는 양의 정수여야 합니다.")
    if not (np.isin(y, [0, 1]).all() and np.isin(pred, [0, 1]).all()):
        raise ValueError("정답과 예측은 0 또는 1이어야 합니다.")
    y, pred = y.astype(int), pred.astype(int)
    if y.ndim != 1 or not len(y) or y.shape != pred.shape:
        raise ValueError("정답과 예측 길이를 확인하세요.")
    tn, fp, fn, tp = [int(n) for n in np.bincount(2 * y + pred, minlength=4)]
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "alerts": tp + fp,
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "fpr": ratio(fp, fp + tn),
            "accuracy": ratio(tp + tn, len(y)), "cost": fp + fn_cost * fn}


def sweep(y, scores, fn_cost):
    scores = np.asarray(scores, dtype=float)
    if not np.all(np.isfinite(scores) & (scores >= 0) & (scores <= 1)):
        raise ValueError("위험 점수 범위를 확인하세요.")
    return [{"threshold": i / 100, **metrics(y, scores >= i / 100, fn_cost)}
            for i in range(101)]


def best(grid):
    # 비용이 같으면 경보 수가 더 늘어나지 않는 높은 임계값을 선택한다.
    return min(grid, key=lambda row: (row["cost"], -row["threshold"]))


def rank_scores(y, score):
    return float(average_precision_score(y, score))


def importance(model, x, y):
    # 검증 행의 한 열만 섞은 후 AP가 얼마나 내려가는지 5회 반복한다.
    def ap(est, data, labels):
        return rank_scores(labels, risk(est, data))
    result = permutation_importance(model, x, y, scoring=ap, n_repeats=5,
                                    random_state=42, n_jobs=1)
    return sorted([{"feature": col, "mean_drop": float(avg), "std": float(std)}
                   for col, avg, std in zip(x.columns, result.importances_mean,
                                           result.importances_std)],
                  key=lambda item: -item["mean_drop"])


def drift(train, test):
    shares = {}
    for name, a, b in [
        ("vpn", train.service == "vpn", test.service == "vpn"),
        ("new_device", train.new_device, test.new_device),
        ("off_hours", train.off_hours, test.off_hours),
        ("many_failures", train.failures >= 5, test.failures >= 5),
    ]:
        shares[name] = {"train": float(a.mean()), "test": float(b.mean()),
                        "delta_pp": float(100 * (b.mean() - a.mean()))}
    return shares


def scenarios(curves, selection, weights=(1, 5, 20)):
    """학습이나 평가를 다시 하지 않고 검증 집계만으로 비용 가정의 영향을 비교한다."""
    for w in weights:
        entries = []
        for name, grid in curves.items():
            adjusted = [{**r, "cost": r["fp"] + w * r["fn"]} for r in grid]
            entries.append({"weight": w, "model": name, **best(adjusted)})
        yield min(entries, key=lambda r: (r["cost"], -selection[r["model"]]["ap"], r["model"]))
