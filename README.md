# Python + AI 고급 실습 — AI 기반 보안관제

**로그인 실패가 5회 이상이면 모두 경보를 보내는 규칙보다 머신러닝이 더 나은 판단을 할 수 있을까요?**

30일간의 가상 로그인 기록 6,000건으로 세 가지 모델을 학습하고 비교합니다. 오탐과 미탐에 부여하는 비용을 바꿔 보면서 모델과 경보 임계값을 선택합니다. 마지막 6일의 데이터로 성능을 평가하고, 분석가가 검토할 사례와 근거를 HTML 보고서로 정리합니다.

| 항목 | 내용 |
| --- | --- |
| 실습 환경 | RHEL 9.9, Python 3.12 |
| 교육 시간 | 50분 × 8차시, 총 400분 |
| 수업 구성 | 이론 30%, 실습 및 평가 70% |
| 기본 실습 | CPU로 실행 가능하며 GPU와 유료 API 키가 필요하지 않습니다. |
| 선택 실습 | Ollama와 Qwen3 8B를 이용한 검토 주제 선택 |
| 평가 | 100점 평가 기준, 자동 테스트 및 코딩 과제 채점 프로그램 |

## 1. 실습 자료 다운로드

| 구분 | 다운로드 | 주요 내용 |
| --- | --- | --- |
| 교수자용 HTML | [Python_AI_Advanced_Instructor.html](./Python_AI_Advanced_Instructor.html) | 강의 진행 방법, 정답, 결과 해설, 평가 기준 |
| 학생용 HTML | [Python_AI_Advanced_Student.html](./Python_AI_Advanced_Student.html) | 단계별 실습, 대화형 그래프, 과제 |
| 실습 파일 ZIP | [Python_AI_Advanced_Lab.zip](./Python_AI_Advanced_Lab.zip) | 학생용 교재, Python 코드, 데이터셋, 실습 문제 |
| 정답 파일 ZIP | [Python_AI_Advanced_Key.zip](./Python_AI_Advanced_Key.zip) | 교수자용 교재, 완성 코드, 모범 답안, 두 가지 데이터 시드의 실행 결과 |

**처음 시작한다면 실습 파일 ZIP 하나를 내려받으세요.** 압축을 푼 뒤 학생용 HTML을 브라우저에서 열면 모델, 임계값, 미탐 가중치를 바꿔 가며 검토할 경보 수와 정밀도·재현율의 변화를 확인할 수 있습니다.

> 먼저 Random Forest의 임계값을 0.50으로 옮긴 뒤 **최소 비용 기준 적용**을 눌러 보세요. 미탐 가중치가 5일 때 오탐과 미탐이 각각 얼마나 달라지는지 기록합니다.

## 2. 8차시 교육과정

| 차시 | 실습 주제 | 핵심 기술 |
| --- | --- | --- |
| 1차시 | AI 개발 환경 구성 및 가상 데이터 생성 | Python, venv, CSV |
| 2차시 | 데이터 검증, 시간순 분할 및 특성 설계 | pandas, Feature Engineering |
| 3차시 | 지도학습 모델 구축 | Logistic Regression, Random Forest |
| 4차시 | 비지도학습 기반 이상 탐지 | Isolation Forest |
| 5차시 | 오탐·미탐 비용을 반영한 임계값 선택 | 비용 최소화, 임계값 탐색 |
| 6차시 | 최종 성능 평가 및 오분류 분석 | Precision, Recall, F1, AP |
| 7차시 | 모델 해석, 입력 분포 변화 분석 및 LLM 연동 | Permutation Importance, Ollama |
| 8차시 | 통합 실행, 재현성 확인 및 최종 평가 | 자동 테스트, HTML 보고서 |

## 3. 전체 실습 아키텍처

모델은 **학습 구간**으로 훈련하고, 모델과 임계값은 **검증 구간**에서 선택합니다. 선택을 마친 뒤 **평가 구간**에서 기존 규칙과 비교합니다.

```mermaid
flowchart TD
    A["가상 로그인 집계 6,000건"] --> B["입력 검증과 시간순 분할"]
    B --> C["학습 3,600건"]
    B --> D["검증 1,200건"]
    B --> E["평가 1,200건"]
    C --> F["특성 추출과 전처리 학습"]
    F --> G["Logistic Regression"]
    F --> H["Random Forest"]
    F --> I["Isolation Forest"]
    G --> J["모델과 임계값 선택"]
    H --> J
    I --> J
    D --> J
    J --> K["기존 규칙과 최종 성능 비교"]
    E --> K
    K --> L["오탐과 미탐 분석"]
    K --> M["입력 분포 변화 분석"]
    J --> N["검증 데이터로 특성 중요도 계산"]
    K -.-> O["Ollama로 검토 주제 선택"]
    L --> P["HTML 통합 보고서"]
    M --> P
    N --> P
    O -.-> P
```

| 구간 | 기간 | 전체 건수 | 검토 필요 사례 | 사용 목적 |
| --- | --- | ---: | ---: | --- |
| 학습 | 2026년 10월 1~18일 | 3,600건 | 233건 | 전처리 기준과 모델 학습 |
| 검증 | 2026년 10월 19~24일 | 1,200건 | 83건 | 비용 가정별 모델과 임계값 선택 |
| 평가 | 2026년 10월 25~30일 | 1,200건 | 71건 | 선택한 모델과 기존 규칙의 성능 비교 |

같은 날짜의 기록은 한 구간에만 포함합니다. 전처리 과정에서 평균, 표준편차, 서비스 범주를 학습 데이터로만 구하고 검증·평가 데이터에는 같은 변환을 적용합니다.

## 4. 실습 환경 구성

### 4.1. Python 설치

RHEL 9.9에서 Python 3.12와 압축 해제 도구를 설치합니다.

```bash
sudo dnf install -y python3.12 python3.12-pip unzip
python3.12 --version
```

### 4.2. 압축 해제 및 가상환경 구성

`Python_AI_Advanced_Lab.zip`을 일반 사용자의 홈 디렉터리에 복사한 뒤 실행합니다.

```bash
cd ~
unzip Python_AI_Advanced_Lab.zip
cd ai-soc-lab

python3.12 -m venv .venv
source .venv/bin/activate
python -c "import sys; print(sys.executable)"
```

실행 경로가 `ai-soc-lab/.venv/bin/python`으로 끝나는지 확인합니다. 새 터미널에서 작업을 이어갈 때는 다음 두 줄만 실행하면 됩니다.

```bash
cd ~/ai-soc-lab
source .venv/bin/activate
```

### 4.3. AI 라이브러리 설치

```bash
python -m pip install -r requirements.txt
python -m pip check
```

| 라이브러리 | 실습 버전 | 용도 |
| --- | --- | --- |
| NumPy | 2.3.5 | 위험 점수 처리 및 혼동행렬 계산 |
| pandas | 2.2.3 | CSV 검증, 시간순 분할, 서비스별 분석 |
| scikit-learn | 1.8.0 | 전처리, 모델 학습, 성능 평가, 특성 중요도 계산 |

간접 의존성까지 포함한 버전은 `requirements-tested.txt`에 기록되어 있습니다. 인터넷 연결이 제한된 Host-Only VM에서는 학생용 HTML 1차시의 오프라인 설치 절차를 참고하세요.

## 5. 고급 AI 실습 예제

### 실습 1. 가상 보안 데이터 생성

실습 ZIP에는 기본 데이터가 포함되어 있습니다. 다음 명령은 시드 42로 `data/windows.csv`를 다시 생성합니다. 원본을 보존하려면 `--output data/rebuilt.csv`를 추가하세요.

```bash
python generate.py --seed 42
head -n 5 data/windows.csv
```

한 행은 가상 계정 하나의 10분간 로그인 기록을 집계한 값입니다.

| 필드 | 설명 |
| --- | --- |
| `event_id` | 집계 행의 고유 식별자 |
| `window_end` | 한국 시각 기준 10분 집계 종료 시각 |
| `service` | 접속 서비스인 `vpn`, `portal`, `mail` 중 하나 |
| `failures` | 로그인 실패 횟수 |
| `successes` | 로그인 성공 횟수 |
| `unique_sources` | 서로 다른 접속 지점 수 |
| `mfa_denied` | 다중 인증 거절 횟수 |
| `new_device` | 새 기기 사용 여부. 기존 기기는 0, 새 기기는 1 |
| `label` | 실제 분류값. 정상은 0, 검토 필요는 1 |

학습할 때는 야간 접속 여부인 `off_hours`와 전체 시도 중 실패 비율인 `failure_ratio`를 추가합니다. 식별자, 원본 시각, 정답 열은 입력 특성에서 제외합니다.

### 실습 2. 머신러닝 모델 학습 및 비교

```bash
python run.py --validation-only
cat output_validation/decision.json
cat output_validation/scenarios.csv
```

검증 구간에서 모델별로 0.00부터 1.00까지 0.01 간격으로 101개 임계값을 비교합니다. 점수가 임계값 이상이면 검토 대상으로 분류합니다.

**검증 결과 · 시드 42, 미탐 가중치 5**

| 모델 | 평균 정밀도(AP) | 선택 임계값 | 오탐(FP) | 미탐(FN) | 가중 비용 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.719 | 0.09 | 76건 | 8건 | 116점 |
| **Random Forest** | **0.746** | **0.15** | **43건** | **11건** | **98점** |
| Isolation Forest | 0.676 | 0.59 | 73건 | 14건 | 143점 |

기본 설정에서는 **Random Forest와 임계값 0.15**가 선택됩니다. AP는 여러 임계값에 걸친 점수 순위의 성능을 보여 줍니다. 실제 모델 선택 기준은 검증 구간의 가중 비용입니다.

Isolation Forest는 정답 없이 학습합니다. 원래 점수가 낮을수록 이례적인 사례이므로 부호를 바꿔 점수 방향을 통일합니다. 이 점수는 사고 발생 확률로 해석할 수 없습니다.

### 실습 3. 위험도 임계값 최적화

오탐 한 건의 비용은 1점, 미탐 한 건의 비용은 기본 5점으로 가정합니다.

$$
\mathrm{Cost} = \mathrm{FP} + 5 \times \mathrm{FN}
$$

예를 들어 Random Forest의 검증 비용은 **43 + 5 × 11 = 98점**입니다. 한 모델에서 최소 비용이 같은 임계값이 여러 개라면 더 높은 임계값을 선택합니다.

먼저 검증 구간에서 미탐 가중치를 바꿔 봅니다. 실험별로 출력 폴더를 분리하면 결과를 보존할 수 있습니다.

```bash
python run.py --validation-only --fn-cost 1 --out output_w1
python run.py --validation-only --fn-cost 20 --out output_w20
```

| 미탐 가중치 | 선택 모델 | 임계값 | 검토 경보 | 오탐 | 미탐 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1배 | Random Forest | 0.44 | 70건 | 15건 | 28건 |
| 5배 | Random Forest | 0.15 | 115건 | 43건 | 11건 |
| 20배 | Logistic Regression | 0.09 | 151건 | 76건 | 8건 |

가중치를 1배에서 5배로 높이면 검토할 경보가 45건 늘고 미탐은 17건 줄어듭니다. 20배로 높이면 선택 모델도 바뀝니다. 분석팀이 검토할 수 있는 경보 수와 놓친 사건의 영향을 함께 고려해 가중치를 정하세요.

기본 실험은 미탐 가중치를 5로 고정하고 최종 평가를 실행합니다.

```bash
python run.py --fn-cost 5
cmp output_validation/decision.json output/decision.json
```

앞서 기본 설정으로 검증을 실행했다면 `cmp`가 아무것도 출력하지 않고 종료하면 두 결정 파일이 일치합니다. `output/report.html`을 브라우저에서 열어 결과를 확인하세요.

### 실습 4. Ollama + Qwen3:8b 연동 (선택)

기본 분석은 Ollama 없이 실행됩니다. 로컬 모델을 사용하려면 Python을 실행하는 컴퓨터에서 Ollama 서비스와 설치된 모델을 확인합니다.

```bash
ollama list
sudo systemctl status ollama --no-pager
```

`qwen3:8b`가 목록에 없고 해당 모델을 사용하려는 경우에만 다운로드합니다.

```bash
ollama pull qwen3:8b
```

```bash
python run.py \
  --ollama qwen3:8b \
  --out output_llm

cat output_llm/brief.json
```

로컬 API에 보내는 분석 데이터는 혼동행렬의 네 집계값인 TP, FP, TN, FN으로 제한합니다. 모델이 반환한 JSON의 수치와 검토 주제를 확인한 뒤 Python 코드가 최종 문장을 작성합니다.

| `brief.json`의 `mode` | 의미 |
| --- | --- |
| `offline` | 모델 호출 없이 로컬 규칙으로 요약했습니다. |
| `ollama` | 모델이 반환한 집계값과 검토 주제가 검증을 통과했습니다. |
| `fallback` | `EOF`, 응답 지연, JSON 불일치 등으로 기본 요약을 사용했습니다. 원인은 `error`에 기록됩니다. |

## 6. 최종 성능 평가 결과

마지막 6일의 가상 평가 데이터 1,200건을 사용했습니다. 비교 기준은 **10분 동안 로그인 실패가 5회 이상이면 검토 대상으로 분류하는 규칙**입니다.

| 평가 지표 | 기존 규칙 | Random Forest |
| --- | ---: | ---: |
| 검토 경보 | 207건 | 137건 |
| 정탐(TP) | 51건 | 60건 |
| 오탐(FP) | 156건 | 77건 |
| 정상 판정(TN) | 973건 | 1,052건 |
| 미탐(FN) | 20건 | 11건 |
| 정밀도 | 24.6% | 43.8% |
| 재현율 | 71.8% | 84.5% |
| F1 점수 | 0.367 | 0.577 |
| 가중 비용 | 256점 | 132점 |

기존 규칙과 비교해 **오탐은 50.6%, 미탐은 45.0%, 가중 비용은 48.4% 감소**했습니다.

실제 검토가 필요했던 71건 중 60건을 찾아 재현율은 84.5%였습니다. 반면 모델이 경보를 낸 137건 중 77건은 정상이어서 정밀도는 43.8%였습니다. 이 실습은 분석가가 검토할 사례를 선별하며 실제 계정이나 방화벽 설정을 변경하지 않습니다.

### 추가 분석 과제

1. `output/errors.csv`에서 오탐과 미탐을 각각 한 건씩 골라 모델 점수와 실제 분류값을 비교하세요.
2. `output/segments.csv`에서 서비스별 오탐 건수와 오탐률을 비교하세요. 두 지표를 구분해야 하는 이유를 설명하세요.
3. `output/importance.csv`와 `output/drift.json`을 읽고 모델이 의존한 특성과 기간별 입력 비율이 크게 변한 특성을 구분하세요.

## 7. 자동 생성 산출물

기본 실행 결과는 `output/`에 저장됩니다. `--validation-only` 실행 시에는 `output_validation/`에 아래 표의 첫 세 파일만 생성됩니다. `--out`을 사용하면 저장 폴더를 직접 지정할 수 있습니다.

| 파일 | 주요 내용 |
| --- | --- |
| `decision.json` | 선택 모델, 임계값, 미탐 가중치 및 검증 지표 |
| `thresholds.csv` | 모델 3종 × 임계값 101개에 대한 검증 결과 303행 |
| `scenarios.csv` | 비용 가중치별 모델과 임계값 선택 결과 |
| `metrics.json` | 평가 지표, 데이터 해시, 패키지 버전, 실행 조건 |
| `predictions.csv` | 최종 평가 1,200건의 점수와 예측 결과 |
| `errors.csv` | 오탐 및 미탐 사례 |
| `segments.csv` | 서비스별 성능과 오탐률 |
| `importance.csv` | 특성별 순열 중요도와 표준편차 |
| `drift.json` | 학습·평가 구간의 입력 비율 변화 |
| `brief.json` | 분석가 검토 메모, 요약 모드와 오류 사유 |
| `report.html` | 검증 임계값을 조작할 수 있는 대화형 통합 보고서 |

보고서에서 슬라이더를 움직이면 검증 구간의 지표만 바뀝니다. 최종 평가 표에는 실행할 때 선택한 설정과 결과가 유지됩니다.

## 8. 자동 테스트 및 검증

### 기본 자동 테스트

가상환경을 활성화한 뒤 `run.py`가 있는 폴더에서 실행합니다.

```bash
python -m unittest discover -s tests -v
```

### 코딩 과제 채점

학생용 실습 파일의 `exercises/challenge.py`에서 혼동행렬을 계산하는 `counts()`와 임계값을 선택하는 `choose()`를 완성합니다.

```bash
python exercises/challenge.py
python exercises/check.py
```

학생용의 두 함수를 완성하기 전에는 과제 검사 일부가 실패합니다. 기본 분석과 자동 테스트는 이 과제와 독립적으로 실행할 수 있습니다. 제출 서식은 `exercises/submission.md`에 있습니다.

### 검증 결과

| 항목 | 결과 |
| --- | --- |
| 기본 자동 테스트 | 21개 통과 |
| 정답 코드의 과제 검사 | 12개 통과 |
| 시드 42 데이터 재현성 | 통과 |
| 모델 학습 및 평가 결과 재현 | 통과 |
| HTML 대화형 그래프 | 통과 |
| Ollama 요청 및 오류 처리 | 모의 응답으로 검증 |
| RHEL 9.9 패키지 설치 및 실제 Qwen3 추론 | 실습 서버에서 별도 확인 필요 |

Linux x86-64와 Python 3.12.16에서 검증했습니다. 성능 수치와 임계값은 교육용 가상 데이터에서 얻은 결과입니다. 정답 ZIP의 `reference/seed42/`와 `reference/seed73/`에서 서로 다른 데이터로 실행한 결과를 비교할 수 있습니다.

실습을 마치면 가상환경을 종료합니다.

```bash
deactivate
```
