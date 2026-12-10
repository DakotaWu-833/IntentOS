"""Produce the offline Chinese comparison page from the recorded v0.8 data."""
from html import escape
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
LABELS = {"allow": "允许修改", "deny": "禁止修改", "unknown": "需要澄清"}
OUTCOMES = {"missed": "追问，漏识别", "clarified": "正确追问", "wrong_offer": "错误建议"}


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def render():
    first = read("semantics-v0.8.json")["final"]
    after = read("semantics-regression-v0.8.json")["final"]["v0.8"]
    old, new = first["v0.7"], first["v0.8"]
    training = read("rounds-v0.8.json")
    filters = {"all": "全部", "wrong": "初评误判", "miss": "仍漏识别", "gain": "新增正确建议"}
    counts = dict.fromkeys(filters, 0)
    records = []
    for n, (a, b, c) in enumerate(zip(old["cases"], new["cases"], after["cases"], strict=True), 1):
        assert a["instruction"] == b["instruction"] == c["instruction"]
        groups = ["all"]
        if b["outcome"] == "wrong_offer":
            groups.append("wrong")
        if c["outcome"] == "missed":
            groups.append("miss")
        if a["outcome"] != "reviewed" and c["outcome"] == "reviewed":
            groups.append("gain")
        for key in groups:
            counts[key] += 1
        cells = "".join(f"<div><small>{ver}</small>{OUTCOMES.get(r['outcome'], LABELS[r['label']])}</div>"
                        for ver,r in zip(("v0.7 初评", "v0.8 初评", "v0.8 修正后"), (a,b,c)))
        records.append(f'<article class="{" ".join(groups)}"><small>#{n:02d}　标注 · {LABELS[c["label"]]}</small>'
                       f'<p lang="en">{escape(c["instruction"])}</p><div class="scores">{cells}</div>'
                       f'<details><summary>原始分类</summary>v0.7　{LABELS[a["raw"]]}　 →　v0.8　{LABELS[b["raw"]]}'
                       '</details></article>')
    controls = "".join(f'<input id="{k}" type="radio" name="filter" {"checked" if k=="all" else ""}>'
                       f'<label for="{k}">{label} · {counts[k]}</label>' for k,label in filters.items())
    css = "".join(f"#{k}:checked ~ section article:not(.{k}){{display:none}}" for k in filters)
    training_rows = "".join(f'<tr><td>{r["round"]}{" ★" if r["round"] == training["selected"] else ""}</td>'
                            f'<td>{r["examples"]:,}</td><td>{r["dev"][0]}/36</td><td>{r["prior"][0]}/324</td>'
                            f'<td>{r["controls"][1]}/648</td></tr>' for r in training["history"][1:])
    return (PAGE.replace("@CSS@", css).replace("@FILTERS@", controls).replace("@CASES@", "\n".join(records))
            .replace("@ROUNDS@", training_rows))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>IntentOS v0.8.0 · 评测回放</title>
<style>
*{box-sizing:border-box}body{background:#f2f4f8;color:#202b40;font:16px/1.66 system-ui,sans-serif;margin:0}
main{max-width:940px;margin:auto;padding:32px 18px 70px}header,summary{color:#4445a3}header{font-weight:700}
h1{font-size:clamp(25px,5vw,40px);margin:16px 0 0}h2{margin:26px 0 6px}
small,aside{color:#56657d}small{display:block}.scores,.metrics{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}
.metrics{background:#262e50;color:white;padding:18px;border-radius:13px;margin:20px 0}
.metrics b{display:block;font-size:clamp(20px,4vw,30px)}.metrics small{color:#d6d9ef}
article,table{background:white}article{border:1px solid #dce1ec;margin:10px 0;padding:16px 22px;border-radius:12px}
article p{font-size:18px;margin:3px 0 14px}label,summary{cursor:pointer}details{margin-top:10px}table{width:100%;border-collapse:collapse}
td,th{text-align:left;border-bottom:1px solid #dce1ec;padding:6px}input{width:1px;height:1px;opacity:0;position:absolute}
label{display:inline-block;padding:5px 11px;margin:5px 6px 4px 0;border-radius:16px;background:#e1e4f3}
input:checked+label{background:#4847a4;color:white}input:focus-visible+label{outline:3px solid #8482e8}
@media(max-width:520px){.metrics{padding:12px}.scores,.metrics{gap:5px}.scores,table{font-size:13px}article{padding:12px}}
@CSS@
</style><main><header>IntentOS　/　v0.8.0　·　离线评测回放</header><h1>哪些修改指令，模型读懂了？</h1>
<aside>同一组 90 条已知英文指令。可筛选每条指令的标注、原始预测和实际权限建议。</aside>
<div class="metrics"><div><small>原始分类正确 / 90</small><b>65 → 75</b></div>
<div><small>正确建议 / 60</small><b>32 → 43</b></div><div><small>新版初评误判 / 修正后</small><b>3 → 0</b></div></div>
<p>在这组样例上，新模型的原始准确率为 83.3%。加入澄清规则后，60 条明确指令中仍有 17 条触发追问。评测来自项目编写的样例，实际使用中的表现需要独立测试。</p>
<details><summary>查看十轮训练和第 7 轮的选择依据</summary>
<p>第 5 轮与第 7 轮在全部筛选指标上并列第一，按事先设定的同分规则选择较晚轮次。</p>
<table><thead><tr><th>轮次</th><th>累计样本</th><th>开发集答对</th><th>历史答对</th><th>对照组正确建议</th></tr></thead><tbody>@ROUNDS@</tbody></table></details>
<h2>逐条核对</h2>@FILTERS@<section>@CASES@</section></main></html>
"""

if __name__ == "__main__":
    print(render(), end="")
