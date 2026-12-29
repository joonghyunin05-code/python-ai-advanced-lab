"""가상 계정별 10분 로그인 집계를 만든다. 실제 사용자 정보나 네트워크는 쓰지 않는다."""

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
from random import Random

COLUMNS = (
    "event_id", "window_end", "service", "failures", "successes",
    "unique_sources", "mfa_denied", "new_device", "label",
)
KST = timezone(timedelta(hours=9))


def _profile(rng, review, shift):
    # 같은 양상이 양쪽 정답에 모두 나타난다. 유형 이름은 학습 데이터에 저장하지 않는다.
    if review:
        weights = (5, 5, 38, 30, 22)
    elif shift:
        weights = (80, 14, 0.7, 1.3, 4)
    else:
        weights = (85, 12, 0.3, 0.6, 2.1)
    kind = rng.choices(("daily", "retry", "spread", "mfa", "travel"), weights)[0]
    pick = rng.randint
    if kind == "daily":  # 평소 사용
        failed = rng.choices((0, 1, 2, 3), (70, 21, 7, 2))[0]
        passed, sources, denied = pick(1, 5), pick(1, 2), pick(0, 1)
        p_new, p_night = 0.09, 0.07
    elif kind == "retry":  # 같은 환경에서 여러 차례 재입력
        failed, passed, sources, denied = pick(4, 13), pick(0, 4), pick(1, 2), pick(0, 1)
        p_new, p_night = 0.20, 0.10
    elif kind == "spread":  # 여러 접속 지점에서 실패가 겹침
        failed, passed, sources, denied = pick(5, 22), pick(0, 2), pick(2, 7), pick(0, 2)
        p_new, p_night = 0.55, 0.39
    elif kind == "mfa":  # 다중 인증 거절이 집중됨
        failed, passed, sources, denied = pick(2, 8), pick(0, 2), pick(1, 3), pick(2, 5)
        p_new, p_night = 0.42, 0.33
    else:  # 새 기기나 야간 접속이 잦은 사용 유형
        failed, passed, sources, denied = pick(0, 4), pick(1, 3), pick(1, 3), pick(0, 1)
        p_new, p_night = 0.85, 0.52

    # 같은 유형 안에서도 검토 사례에 야간과 새 기기가 함께 나타날 가능성을 높인다.
    is_new = int(rng.random() < p_new + 0.08 * shift)
    night = rng.random() < p_night + 0.25 * review * is_new
    slot = pick(0, 35) if night else pick(36, 143)
    return slot, failed, passed, min(sources, failed + passed), min(denied, failed), is_new


def generate(path: Path, seed: int = 42):
    """30일 × 하루 200건의 독립적인 가상 계정 관찰값을 시간순으로 기록한다."""
    rng = Random(seed)
    start = datetime(2026, 10, 1, tzinfo=KST)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for day in range(30):
            # 25일째부터 서비스 구성과 정상 계정의 사용 양상이 바뀐다.
            shift = day >= 24
            mix = (45, 33, 22) if shift else (22, 48, 30)
            rows = []
            for _ in range(200):
                label = int(rng.random() < 0.065)
                service = rng.choices(("vpn", "portal", "mail"), mix)[0]
                slot, *values = _profile(rng, label, shift)
                end = start + timedelta(days=day, minutes=10 * slot)
                rows.append((end.isoformat(), service, *values, label))
            rows.sort(key=lambda row: row[0])
            for index, row in enumerate(rows, 1):
                writer.writerow((f"E{day * 200 + index:05d}", *row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "data/windows.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.output, args.seed)
    print(f"가상 집계 6,000건 저장  |  {args.output}")
