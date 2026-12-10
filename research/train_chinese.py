"""Fit a deterministic character n-gram classifier to authored Mandarin templates."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from intentos.chinese import LABELS, features, parts
from intentos.edits import probabilities

ROOT = Path(__file__).resolve().parent
# The held-out text is used only to reject normalized training collisions.
def corpus():
    excluded = {parts(line.split("\t")[-1])[2] for line in (ROOT/"data/chinese/eval.tsv").read_text().splitlines()}
    rows = {}
    verbs = ("改","修改","改动","编辑","调整","更改","更新","碰","动")
    frames = {
        "allow": ("我允许你{}X","我同意{}X","你可以直接{}X","允许按需{}X","许可你{}X","X允许{}","X可以按需{}","请直接{}X","X可以{}","可以{}X","可按需{}X","准许{}X"),
        "deny": ("我不允许{}X","请不要{}X","禁止你{}X","不能{}X","不得再{}X","不准直接{}X","请勿{}X","请先别{}X","X禁止{}","X不能{}","X不可{}","不许{}X"),
        "unknown": ("你要{}X吗","听说可以{}X","我忘了谁能{}X","假如失败就{}X","谁想{}X","不确定是否允许{}X","据说不许{}X","之前没有{}X","也许需要{}X","讨论过要{}X","为什么不能{}X","我在看怎么{}X")
    }
    for label,templates in frames.items():
        for t,v in product(templates,verbs):
            body=t.format(v)
            if body in excluded:
                continue
            assert body not in rows
            rows[body]=label
    return sorted(rows.items())


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    rows=corpus()
    weights={}
    rng=Random(91)
    for epoch in range(22):
        idx=list(range(len(rows)))
        rng.shuffle(idx)
        for i in idx:
            body,y=rows[i]
            tokens=features(body)
            pred=probabilities(weights,tokens)
            delta=[.075/(1+epoch/10)*((y==label)-p) for p,label in zip(pred,LABELS)]
            for token in tokens:
                w=weights.setdefault(token,[0.,0.,0.])
                for j in range(3):
                    w[j]+=delta[j]
    model={"threshold":0.82,"weights":{k:[round(x,6) for x in v] for k,v in sorted(weights.items())}}
    (out/"chinese_edit.json").write_text(json.dumps(model,ensure_ascii=False,separators=(",",":"))+"\n")
    corpus_bytes="".join(f"{label}\t{body}\n" for body,label in rows).encode()
    print(len(rows),"unique clauses",sha256(corpus_bytes).hexdigest())


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    train(parser.parse_args().out)
