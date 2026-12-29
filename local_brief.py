"""혼동행렬의 네 정수만 사용해 SOC 검토 요약을 만든다. 기본 실행은 오프라인이다."""

import http.client
import json
import re

KEYS = ("tp", "fp", "tn", "fn")
ADVICE = {
    "fn": "미탐 사례의 특징과 탐지 기준을 먼저 검토하세요.",
    "fp": "오탐으로 분류된 정상 사례의 공통점을 먼저 확인하세요.",
    "coverage": "평가 표본에 다양한 정상·이상 사례가 포함됐는지 확인하세요.",
}


def _unique(pairs):
    """같은 키가 여러 번 나오는 모호한 JSON은 거부한다."""
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError
    return obj


def _ask(metrics, model, topics):
    if (not isinstance(model, str) or "cloud" in model.lower()
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*(?::[A-Za-z0-9_.-]+)?", model)):
        raise RuntimeError("설치된 로컬 모델 이름을 확인하세요.")

    schema = {
        "type": "object",
        "properties": {
            **{k: {"type": "integer", "minimum": 0} for k in KEYS},
            "topic": {"type": "string", "enum": topics},
        },
        "required": [*KEYS, "topic"],
        "additionalProperties": False,
    }
    prompt = (
        "혼동행렬의 네 정수를 그대로 복사하고 우선 검토할 topic 하나를 선택하세요. "
        "fn은 미탐, fp는 오탐, coverage는 평가 표본 점검입니다. "
        f"선택지 {topics}. JSON으로만 응답하세요. 입력 {json.dumps(metrics)}"
    )
    request = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "stream": False, "think": False, "format": schema,
        "options": {"temperature": 0},
    }
    conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=120)
    try:
        conn.request("POST", "/api/chat", json.dumps(request).encode("utf-8"),
                     {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama HTTP {response.status}. 서비스와 모델을 확인하세요.")
        raw = response.read(65537)
    finally:
        conn.close()

    # 서버의 형식 제한과 별개로, 수신한 값을 직접 검증한다.
    if len(raw) > 65536:
        raise ValueError
    packet = json.loads(raw, object_pairs_hook=_unique)
    if packet["done"] is not True or "error" in packet:
        raise ValueError
    result = json.loads(packet["message"]["content"], object_pairs_hook=_unique)
    if not isinstance(result, dict) or set(result) != {*KEYS, "topic"}:
        raise ValueError
    if any(type(result[k]) is not int or result[k] != metrics[k] for k in KEYS):
        raise ValueError
    if result["topic"] not in topics:
        raise ValueError
    return result["topic"]


def make_brief(metrics: dict, model: str | None = None) -> dict:
    """잘못된 입력은 전송 전에 거부하고, 모델 장애 시 동일 지표로 요약을 완성한다."""
    if (not isinstance(metrics, dict) or set(metrics) != set(KEYS)
            or any(type(metrics[k]) is not int or metrics[k] < 0 for k in KEYS)):
        raise ValueError("tp, fp, tn, fn 네 항목만 0 이상의 정수로 전달하세요.")
    counts = {k: metrics[k] for k in KEYS}
    # 기본 우선순위는 미탐 → 오탐 → 표본 점검이다.
    topics = [k for k in ("fn", "fp") if counts[k] > 0] or ["coverage"]
    topic, mode, error = topics[0], "offline", None
    if model is not None:
        try:
            topic = _ask(counts, model, topics)
            mode = "ollama"
        except TimeoutError:
            error = "Ollama 응답 대기 시간(120초)을 초과했습니다."
        except (OSError, EOFError, http.client.HTTPException):
            error = "로컬 Ollama 통신에 실패했습니다. 서비스 상태를 확인하세요."
        except (ValueError, KeyError, TypeError, RecursionError):
            error = "Ollama 응답 형식이나 집계값, 검토 주제가 올바르지 않습니다."
        except RuntimeError as exc:
            error = str(exc)
        if error:
            mode = "fallback"

    # 수치와 문장은 모두 로컬에서 작성한다. 모델의 자유 형식 문장은 사용하지 않는다.
    text = (
        f"평가 {sum(counts.values())}건 중 정탐(TP) {counts['tp']}건, "
        f"오탐(FP) {counts['fp']}건, 정상 판정(TN) {counts['tn']}건, "
        f"미탐(FN) {counts['fn']}건입니다. {ADVICE[topic]}"
    )
    return {"mode": mode, "text": text, "error": error, "topic": topic}
