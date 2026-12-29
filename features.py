"""실습 01~02. 10분 단위 기록을 검사하고 시간순으로 나눈다."""
from pathlib import Path

import pandas as pd

from generate import COLUMNS

NUMERIC = ["failures", "successes", "unique_sources", "mfa_denied",
           "new_device", "off_hours", "failure_ratio"]
FEATURES = [*NUMERIC, "service"]
LIMITS = {"failures": (0, 50), "successes": (0, 20), "unique_sources": (1, 70),
          "mfa_denied": (0, 50), "new_device": (0, 1), "label": (0, 1)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path: Path) -> pd.DataFrame:
    """잘못된 행을 조용히 제거하지 않는다. 집계 단위와 입력 범위를 먼저 확인한다."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    require(list(df.columns) == list(COLUMNS), "CSV 열 또는 순서가 예제와 다릅니다.")
    require(not df.empty and not df.isna().any().any(), "빈 데이터나 결측치가 있습니다.")
    require(df.event_id.is_unique and df.event_id.astype(str).str.fullmatch(r"E[0-9]{5}").all(),
            "event_id의 중복 또는 형식 오류")
    require(df.service.isin(["portal", "vpn", "mail"]).all(), "등록되지 않은 service")
    for name, (low, high) in LIMITS.items():
        require(pd.api.types.is_integer_dtype(df[name]) and df[name].between(low, high).all(),
                f"{name} 열은 {low}~{high} 정수여야 합니다.")
    total = df.failures + df.successes
    require((df.unique_sources <= total).all(), "접속 지점 수가 총 시도 횟수를 초과했습니다.")
    require((df.mfa_denied <= df.failures).all(), "MFA 거절 횟수가 실패 횟수를 초과했습니다.")
    stamps = df.window_end.astype(str)
    require(stamps.str.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:00\+09:00").all(),
            "window_end는 초가 00인 KST(+09:00) 시각이어야 합니다.")
    df["window_end"] = pd.to_datetime(stamps, format="ISO8601", errors="raise")
    require((df.window_end.dt.minute % 10 == 0).all(), "10분 단위로 집계해야 합니다.")
    return df.sort_values(["window_end", "event_id"]).reset_index(drop=True)


def split(df):
    """서로 다른 날짜를 60/20/20으로 분할한다. 같은 시각의 행은 항상 한 구간에 둔다."""
    days = df.window_end.dt.normalize()
    calendar = days.drop_duplicates().sort_values().tolist()
    require(len(calendar) >= 5, "5일 이상의 관측값이 필요합니다.")
    first, second = calendar[len(calendar) * 3 // 5], calendar[len(calendar) * 4 // 5]
    groups = (df.loc[days < first], df.loc[(days >= first) & (days < second)], df.loc[days >= second])
    for part in groups:
        require(part.label.nunique() == 2, "각 구간에 정상과 검토 필요 표본이 모두 있어야 합니다.")
    return tuple(part.copy() for part in groups)


def inputs(df):
    # 한 행만으로 계산 가능한 특성만 추가한다. 전체 평균 등을 미리 학습하지 않는다.
    z = df.copy()
    z["off_hours"] = (df.window_end.dt.hour < 6).astype(int)
    z["failure_ratio"] = df.failures / (df.failures + df.successes)
    return z[FEATURES]


def describe(df):
    return {"rows": len(df), "start": str(df.window_end.min().date()),
            "end": str(df.window_end.max().date()), "positive": int(df.label.sum()),
            "prevalence": float(df.label.mean())}
