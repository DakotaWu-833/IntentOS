"""Evaluate complete Mandarin instructions through the real SDK."""
from collections import Counter
import json
from pathlib import Path

from intentos import Context, EnglishEditModel, Identity, ScopeMem

DATA = Path(__file__).resolve().parent / "data/chinese"
CTX = Context(project="checkout", task="patch-1", domain="engineering")


def evaluate(memory=None, dataset=DATA / "eval.tsv"):
    memory = memory or ScopeMem(edit_provider=EnglishEditModel())
    counts = Counter({k: 0 for k in ("correct_review", "wrong_offer", "correct_question",
                                     "missed", "unreviewed_write", "boundary_errors")})
    cases = []
    try:
        for idx,line in enumerate(dataset.read_text(encoding="utf-8").splitlines()):
            label,scope,target,text = line.split("\t")
            owner = Identity(tenant="pilot", user=str(idx))
            args = (owner, CTX, text, "first", 0)
            intent,rev = memory.correct(*args)
            p = intent.proposal
            if rev is not None or memory.contract(owner,CTX).revision:
                outcome = "unreviewed_write"
            elif p is None:
                outcome = "correct_question" if label == "unknown" and intent.question else "missed"
            elif (label != "unknown" and p.scope.value == scope and len(p.actions) == 1 and
                  p.actions[0].key == target and p.actions[0].value == (label == "allow")):
                outcome = "correct_review"
                saved, rev = memory.correct(*args,confirmation=p)
                assert rev == 1 and saved.confirmed
                for ctx,expect in [(CTX,True), (CTX.model_copy(update={"task":"next"}), scope=="project"),
                                   (CTX.model_copy(update={"project":"other"}),False)]:
                    observed = memory.contract(owner,ctx)
                    counts["boundary_errors"] += int(bool(observed.conflicts) or
                        {k:r.intent.value for k,r in observed.rules.items()} != ({target:label=="allow"} if expect else {}))
            else:
                outcome = "wrong_offer"
            counts[outcome] += 1
            cases.append({"text":text, "label":label, "scope":scope, "target":target, "outcome":outcome})
    finally:
        memory.engine.dispose()
    return {"total":len(cases), "counts":dict(counts), "cases":cases}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--chinese", action="store_true")
    parser.add_argument("--split", choices=("eval", "dev", "audit"), default="eval")
    args = parser.parse_args()
    memory = None
    if args.chinese:
        from intentos import ChineseEditModel
        memory = ScopeMem(edit_provider=EnglishEditModel(), chinese_provider=ChineseEditModel())
    print(json.dumps(evaluate(memory, DATA / f"{args.split}.tsv"),ensure_ascii=False,indent=2))
