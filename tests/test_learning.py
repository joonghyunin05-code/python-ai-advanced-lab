"""입력 검증, 시간 분할, 위험 점수와 평가 지표를 작은 사례로 검산한다."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import evaluation as ev
import features as ft
import models
from generate import generate

DATA = Path(__file__).resolve().parents[1] / "data" / "windows.csv"


class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = ft.load(DATA)
        cls.train, cls.valid, cls.test = ft.split(cls.df)

    def test_reproduce_csv(self):
        # 배포본을 덮어쓰지 않고 같은 시드로 재생성한다.
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "windows.csv"
            generate(output, seed=42)
            self.assertEqual(DATA.read_text("utf-8-sig"), output.read_text("utf-8"))

    def test_temporal_partitions(self):
        parts = (self.train, self.valid, self.test)
        self.assertEqual([len(p) for p in parts], [3600, 1200, 1200])
        self.assertTrue(self.df.window_end.is_monotonic_increasing)
        for part, first, last in zip(parts, [1, 19, 25], [18, 24, 30]):
            desc = ft.describe(part)
            self.assertEqual(desc["start"], f"2026-10-{first:02d}")
            self.assertEqual(desc["end"], f"2026-10-{last:02d}")
        pd.testing.assert_frame_equal(pd.concat(parts), self.df)

    def test_invalid_rows(self):
        raw = pd.read_csv(DATA, nrows=2)
        edits = {"label": 2, "service": "other", "event_id": raw.event_id.iloc[0],
                 "window_end": "2026-10-01T12:01:00+09:00", "failures": -1,
                 "mfa_denied": 4, "unique_sources": 51}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.csv"
            for col, value in edits.items():
                with self.subTest(col=col), self.assertRaises(ValueError):
                    row = raw.copy()
                    row.loc[1, col] = value
                    row.to_csv(path, index=False)
                    ft.load(path)

    def test_invalid_partitions(self):
        with self.assertRaises(ValueError):
            ft.split(self.df.iloc[:800])  # 4일
        with self.assertRaises(ValueError):
            ft.split(self.df.assign(label=0))  # 단일 클래스

    def test_features_without_leakage(self):
        rows = self.train.iloc[:2].copy()
        rows["window_end"] = pd.to_datetime(["2026-10-01T05:50:00+09:00",
                                             "2026-10-01T06:00:00+09:00"])
        rows["failures"], rows["successes"] = [2, 0], [1, 2]
        x = ft.inputs(rows)
        self.assertEqual(list(x.off_hours), [1, 0])
        np.testing.assert_allclose(x.failure_ratio, [2 / 3, 0])
        self.assertFalse({"label", "event_id", "window_end"} & set(x))
        changed = rows.assign(label=1 - rows.label, event_id="무시")
        pd.testing.assert_frame_equal(ft.inputs(changed), x)

    def test_supervised_risk(self):
        x, y = ft.inputs(self.train.iloc[:400]), self.train.label.iloc[:400]
        probe = ft.inputs(self.valid.iloc[:20])
        model = models.fit("logistic", x, y)
        # 정답 1의 확률을 읽고 전처리 평균이 학습 행에서만 계산됐는지 확인한다.
        np.testing.assert_allclose(models.risk(model, probe), model.predict_proba(probe)[:, 1])
        scaler = model["prepare"].named_transformers_["continuous"]
        np.testing.assert_allclose(scaler.mean_, x[ft.NUMERIC].mean())
        with self.assertRaises(ValueError):
            models.estimator("unknown")

    def test_isolation_risk(self):
        # 낮은 원점수가 높은 이례성 점수로 변환된다.
        x = ft.inputs(self.train.iloc[:300])
        probe = ft.inputs(self.valid.iloc[:20])
        model = models.fit("isolation", x, None)
        np.testing.assert_allclose(models.risk(model, probe), -model.score_samples(probe))

    def test_metrics_and_zero_denominators(self):
        result = ev.metrics([1, 1, 0, 0, 0], [1, 0, 1, 1, 0], 5)
        self.assertEqual([result[k] for k in ("tp", "fp", "tn", "fn", "cost")],
                         [1, 2, 1, 1, 7])
        self.assertAlmostEqual(result["f1"], 0.4)
        self.assertAlmostEqual(result["fpr"], 2 / 3)
        clean = ev.metrics([0, 0], [0, 0], 5)
        for key in ("precision", "recall", "f1"):
            self.assertEqual(clean[key], 0.0)
        self.assertEqual(ev.metrics([1], [1], 5)["fpr"], 0.0)

    def test_threshold_equality_and_ties(self):
        y = [1, 0, 1, 0, 1, 0]
        scores = [0.95, 0.80, 0.65, 0.61, 0.39, 0.12]
        grid = ev.sweep(y, scores, 5)
        self.assertEqual([r["threshold"] for r in grid], [i / 100 for i in range(101)])
        self.assertEqual(grid[65]["tp"], 2)  # 경계값 0.65도 검토 대상
        self.assertEqual(ev.best(grid)["threshold"], 0.39)
        self.assertEqual(ev.best(ev.sweep(y, scores, 1))["threshold"], 0.95)

    def test_bad_scores_or_dimensions(self):
        for score in (-0.01, 1.01, float("inf"), float("nan")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                ev.sweep([1], [score], 5)
        for y, pred in [([], []), ([1], [1, 0]), ([[1]], [[1]])]:
            with self.subTest(y=y), self.assertRaises(ValueError):
                ev.metrics(y, pred, 5)

    def test_invalid_labels_and_cost(self):
        # 소수 정답이 0으로 잘리거나 예측 2가 미탐으로 잘못 집계되면 안 된다.
        for y, pred in [([0.6], [1]), ([0], [2]), ([-1], [1]), ([1], [0.2])]:
            with self.subTest(y=y, pred=pred), self.assertRaises(ValueError):
                ev.metrics(y, pred, 5)
        for weight in (0, -1, 1.5, True):
            with self.subTest(fn_cost=weight), self.assertRaises(ValueError):
                ev.metrics([1], [0], weight)

    def test_drift_and_ranking(self):
        # 25%에서 75%로 바뀌면 증가 폭은 50%p이다.
        x = ft.inputs(self.train.iloc[:4])
        shift = ev.drift(x.assign(new_device=[0, 0, 0, 1]),
                         x.assign(new_device=[0, 1, 1, 1]))
        self.assertEqual(shift["new_device"]["delta_pp"], 50.0)
        self.assertEqual(ev.rank_scores([0, 1], [0.1, 0.9]), 1.0)


if __name__ == "__main__":
    unittest.main()
