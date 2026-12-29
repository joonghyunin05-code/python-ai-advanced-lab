"""검증 구간에서 비교한 모든 임계값과 고정된 최종 평가 결과를 HTML로 만든다."""
from pathlib import Path
import json
from html import escape

NAMES = {"rule": "실패 5회 이상", "forest": "랜덤 포레스트", "logistic": "로지스틱 회귀",
         "isolation": "Isolation Forest"}
LABELS = {"failures": "실패 횟수", "successes": "성공 횟수", "unique_sources": "접속 지점 수",
          "mfa_denied": "MFA 거절 횟수", "new_device": "새 기기", "off_hours": "야간 접속",
          "failure_ratio": "실패 비율", "service": "서비스", "vpn": "VPN 서비스",
          "many_failures": "실패 5회 이상"}


def render(summary, curves):
    raw = (Path(__file__).resolve().parent / "docs/template.html").read_text(encoding="utf-8")
    decision, test = summary["decision"], summary["test"]
    winner = decision["model"]
    chosen = test[winner]
    scores = {key: [[row[k] for k in ("tp", "fp", "tn", "fn")] for row in rows]
              for key, rows in curves.items()}
    payload = {"winner": winner, "cost": decision["fn_cost"], "scores": scores,
               "threshold": int(round(100 * decision["threshold"]))}
    rows = []
    for key, m in test.items():
        tag = ' class="best"' if key == winner else ""
        t = f"{m['threshold']:.2f}" if key != "rule" else "5회"
        ap = f"{m['ap']:.3f}" if key != "rule" else "—"
        cells = [NAMES[key], t, m["alerts"], m["fp"], m["fn"], f"{m['precision']:.1%}",
                 f"{m['recall']:.1%}", f"{m['f1']:.3f}", ap, m["cost"]]
        rows.append(f"<tr{tag}>" + "".join(f"<td>{v}</td>" for v in cells) + "</tr>")
    delta = "".join(f"<tr><td>{LABELS[k]}</td><td>{v['train']:.1%}</td><td>{v['test']:.1%}</td>"
                    f"<td>{v['delta_pp']:+.1f}%p</td></tr>" for k, v in summary["drift"].items())
    drops = "".join(f"<tr><td>{LABELS[r['feature']]}</td><td>{r['mean_drop']:.4f}</td>"
                    f"<td>{r['std']:.4f}</td></tr>" for r in summary["importance"])
    brief = summary["brief"]
    note = escape(brief["text"] + (" " + brief["error"] if brief["error"] else ""))
    values = {"PAYLOAD": json.dumps(payload, allow_nan=False), "RESULTS": "".join(rows),
              "WINNER": NAMES[winner], "T": f"{decision['threshold']:.2f}",
              "W": decision["fn_cost"], "COUNT": f"{summary['splits']['test']['rows']:,}",
              "VALID": f"{summary['splits']['validation']['rows']:,}",
              "TP": chosen["tp"], "FP": chosen["fp"], "TN": chosen["tn"], "FN": chosen["fn"],
              "ALERTS": chosen["alerts"], "COST": chosen["cost"], "BASE": test["rule"]["cost"],
              "DROPS": drops, "DRIFT": delta, "BRIEF": note, "MODE": escape(brief["mode"])}
    for key, val in values.items():
        raw = raw.replace("@@" + key + "@@", str(val))
    return raw
