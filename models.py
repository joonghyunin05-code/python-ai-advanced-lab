"""실습 03~04. 지도학습 두 모델과 비지도 이상 탐지기를 같은 입력으로 비교한다."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import NUMERIC


def estimator(name, seed=42):
    prep = ColumnTransformer([
        ("continuous", StandardScaler(), NUMERIC),
        ("service", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["service"]),
    ])
    if name == "logistic":
        model = LogisticRegression(max_iter=600, random_state=seed)
    elif name == "forest":
        model = RandomForestClassifier(n_estimators=160, min_samples_leaf=4,
                                       max_depth=10, n_jobs=1, random_state=seed)
    elif name == "isolation":
        model = IsolationForest(n_estimators=120, max_samples=256,
                                n_jobs=1, random_state=seed)
    else:
        raise ValueError(f"알 수 없는 모델 {name}")
    return Pipeline([("prepare", prep), ("model", model)])


def fit(name, x, y, seed=42):
    model = estimator(name, seed)
    if name == "isolation":
        model.fit(x)  # 학습에는 정답을 주지 않는다. 임계값을 정할 때는 검증 정답을 사용한다.
    else:
        model.fit(x, y)
    return model


def risk(model, x):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    # IsolationForest는 score_samples가 낮을수록 이례적이다. 방향만 통일한다.
    # 이 값을 사건일 확률로 해석하지 않는다.
    return -model.score_samples(x)
