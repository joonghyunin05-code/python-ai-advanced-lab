"""가상 로그인 집계를 이용한 모델 선택, 평가, 보고서 생성 실습."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from features import load, split, inputs, describe, FEATURES
from models import fit, risk
from evaluation import metrics, sweep, best, rank_scores, importance, drift, scenarios
from local_brief import make_brief

ROOT = Path(__file__).resolve().parent
NAMES = ("logistic", "forest", "isolation")


def save_json(path, value):
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")


def choose_model(train, valid, cost):
    """이 함수는 평가 데이터에 접근하지 않는다."""
    x, v = inputs(train), inputs(valid)
    models, chosen, curves = {}, {}, {}
    for name in NAMES:
        model = fit(name, x, train.label)
        scores = risk(model, v)
        grid = sweep(valid.label, scores, cost)
        row = {**best(grid), "ap": rank_scores(valid.label, scores)}
        models[name], chosen[name], curves[name] = model, row, grid
        print(f"검증  {name:10}  AP {row['ap']:.3f}  임계값 {row['threshold']:.2f}"
              f"  FP {row['fp']:3}  FN {row['fn']:3}  비용 {row['cost']}")
    # 같은 비용이면 검증 AP가 높은 모델, 그마저 같으면 이름 오름차순으로 선택한다.
    winner = min(NAMES, key=lambda n: (chosen[n]["cost"], -chosen[n]["ap"], n))
    return models, chosen, curves, winner


def evaluate(models, chosen, test, cost):
    """모델별 검증 임계값을 고정한 채 마지막 기간을 한 번 평가한다."""
    x = inputs(test)
    table = {"rule": metrics(test.label, x.failures >= 5, cost)}
    predictions = {}
    for name, model in models.items():
        scores = risk(model, x)
        threshold = chosen[name]["threshold"]
        table[name] = {**metrics(test.label, scores >= threshold, cost),
                       "ap": rank_scores(test.label, scores), "threshold": threshold}
        predictions[name] = scores
    return table, predictions


def review_frame(test, scores, threshold):
    frame = test.copy()
    frame["score"] = scores
    frame["predicted"] = (scores >= threshold).astype(int)
    # 실제값을 상위 비트, 예측값을 하위 비트로 사용한 00, 01, 10, 11 순서
    frame["outcome"] = np.array(["TN", "FP", "FN", "TP"])[2 * frame.label + frame.predicted]
    return frame.sort_values(["score", "event_id"], ascending=[False, True])


def run(path, out, cost=5, ollama=None, validation_only=False):
    if type(cost) is not int or not 1 <= cost <= 100:
        raise ValueError("미탐 가중치는 1~100의 정수로 지정하세요.")
    df = load(path)
    train, valid, test = split(df)
    parts = {"train": describe(train), "validation": describe(valid)}
    for part, info in parts.items():
        print(f"{part:10} {info['start']} ~ {info['end']}  {info['rows']}건  검토 필요 {info['positive']}건")
    models, chosen, curves, winner = choose_model(train, valid, cost)
    decision = {"model": winner, "threshold": chosen[winner]["threshold"],
                "fn_cost": cost, "validation": chosen}
    out.mkdir(exist_ok=True, parents=True)
    save_json(out / "decision.json", decision)
    pd.DataFrame([{"model": name, **row} for name, grid in curves.items()
                  for row in grid]).to_csv(out / "thresholds.csv", index=False)
    weights = sorted({1, 5, 20, cost})
    pd.DataFrame(scenarios(curves, chosen, weights)).to_csv(out / "scenarios.csv", index=False)
    print(f"선택  {winner}  임계값 {decision['threshold']:.2f}")
    if validation_only:
        print(f"검증까지만 실행했습니다. 결과 폴더  {out}")
        return decision

    # 검증에서 선택한 모델과 임계값을 그대로 사용한다. 재학습이나 재선택을 하지 않는다.
    parts["test"] = describe(test)
    results, scores = evaluate(models, chosen, test, cost)
    primary = results[winner]
    review = review_frame(test, scores[winner], decision["threshold"])
    review.to_csv(out / "predictions.csv", index=False)
    review[review.outcome.isin(["FP", "FN"])].to_csv(out / "errors.csv", index=False)
    # 서비스별 분모가 다른 점을 고려해 오탐 수와 오탐률을 함께 비교한다.
    segments = [{"service": service, "rows": len(group),
                 **metrics(group.label, group.predicted, cost)}
                for service, group in review.groupby("service")]
    pd.DataFrame(segments).to_csv(out / "segments.csv", index=False)
    feature_rank = importance(models[winner], inputs(valid), valid.label)
    pd.DataFrame(feature_rank).to_csv(out / "importance.csv", index=False)
    changes = drift(inputs(train), inputs(test))
    save_json(out / "drift.json", changes)
    totals = {name: primary[name] for name in ("tp", "fp", "tn", "fn")}
    brief = make_brief(totals, model=ollama)
    save_json(out / "brief.json", brief)
    summary = {
        "experiment": {"data_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "python": platform.python_version(), "numpy": np.__version__,
                       "pandas": pd.__version__, "sklearn": sklearn.__version__,
                       "features": FEATURES, "model_seed": 42},
        "splits": parts, "decision": decision, "test": results,
        "drift": changes, "importance": feature_rank, "brief": brief,
    }
    save_json(out / "metrics.json", summary)
    from report import render
    (out / "report.html").write_text(render(summary, curves), encoding="utf-8")
    print(f"평가  {winner}  정밀도 {primary['precision']:.1%}  재현율 {primary['recall']:.1%}"
          f"  F1 {primary['f1']:.3f}  비용 {primary['cost']}  기준 규칙 비용 {results['rule']['cost']}")
    print(f"요약  [{brief['mode']}]  {brief['text']}")
    if brief["error"]:
        print(brief["error"])
    print(f"보고서  {out / 'report.html'}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/windows.csv", help="가상 CSV 경로")
    parser.add_argument("--out", type=Path, help="결과를 저장할 폴더")
    parser.add_argument("--fn-cost", type=int, default=5, help="미탐 1건의 가중치(1~100)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ollama", metavar="MODEL", help="예시 qwen3:8b. 생략하면 오프라인으로 요약")
    group.add_argument("--validation-only", action="store_true", help="검증 임계값을 선택한 뒤 중지")
    args = parser.parse_args()
    folder = args.out or ROOT / ("output_validation" if args.validation_only else "output")
    try:
        run(args.data, folder, args.fn_cost, args.ollama, args.validation_only)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
