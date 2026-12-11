"""Render the frozen v0.9 Mandarin audit as a standalone page."""
from html import escape
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
LABELS = {"allow": "允许修改", "deny": "禁止修改", "unknown": "需要澄清"}
SCOPES = {"task": "当前任务", "project": "当前项目"}
OUTCOMES = {"missed": "追问，漏识别", "correct_review": "正确建议", "correct_question": "正确追问",
            "wrong_offer": "建议有误", "unreviewed_write": "未经确认写入"}


def render():
    previous = json.loads((RESULTS / "chinese-audit-alpha.json").read_text(encoding="utf-8"))
    current = json.loads((RESULTS / "chinese-audit-v0.9.json").read_text(encoding="utf-8"))
    sections = {"missed": [], "correct_review": [], "correct_question": []}
    for old, new in zip(previous["cases"], current["cases"], strict=True):
        assert old["text"] == new["text"] and old["label"] == new["label"]
        outcome = new["outcome"]
        label = LABELS[new["label"]]
        if new["scope"] in SCOPES:
            target = {"docs.edit": "文档", "tests.edit": "测试"}[new["target"]]
            label = f'{SCOPES[new["scope"]]} · {label}{target}'
        item = (f'<li><p>{escape(new["text"])}</p><small>标注　{label}<br>'
                f'实验版　{OUTCOMES[old["outcome"]]}　→　v0.9　{OUTCOMES[outcome]}</small></li>')
        sections.setdefault(outcome, []).append(item)
    headings = {"missed": "仍触发追问的明确指令", "correct_review": "正确进入确认的指令", "correct_question": "正确追问的指令"}
    groups = []
    for outcome, items in sections.items():
        expanded = " open" if outcome == "missed" else ""
        groups.append(f'<details{expanded}><summary>{headings.get(outcome, OUTCOMES[outcome])}（{len(items)}）</summary>'
                      f'<ol>{"".join(items)}</ol></details>')
    return PAGE.replace("@GROUPS@", "\n".join(groups)).replace("@N@", str(current["total"])).replace(
        "@OLD@", str(previous["counts"]["correct_review"])).replace("@NEW@", str(current["counts"]["correct_review"]))


PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>中文指令评测 · IntentOS v0.9</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f7fa;color:#212a43;font:16px/1.7 system-ui,-apple-system,sans-serif}
main{max-width:820px;margin:36px auto;padding:0 18px 40px}h1{font-size:clamp(26px,5vw,40px);margin:20px 0 8px}
p{margin:4px 0}header,summary{color:#443d96}header{font-weight:650}aside,small{color:#535e73}
details{border:1px solid #dde2eb;background:white;border-radius:12px;margin:14px 0;padding:12px 17px}
summary{cursor:pointer;font-weight:650}li{padding:8px 0 12px;border-bottom:1px solid #eef0f5}li:last-child{border:0}
</style><main><header>IntentOS v0.9</header><h1>中文指令评测</h1>
<p>@N@ 条指令中，有 24 条明确表达了权限。正确进入确认的指令从实验版的 @OLD@ 条增加到 @NEW@ 条。</p>
<aside>这批样例由项目编写，在改动前固定。结果包括范围解析、模型判断和确认检查。展开下方分组可核对原句。</aside>
@GROUPS@</main></html>
"""

if __name__ == "__main__":
    print(render(), end="")
