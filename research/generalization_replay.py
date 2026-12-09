"""Score frozen clauses and their scoped SDK equivalents without approving wrong proposals."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from intentos import Context, EnglishEditModel, Identity, ScopeMem
from intentos.edits import LABELS

ROOT = Path(__file__).resolve().parent / "data"
CTX = Context(project="sample", task="now", domain="algorithms")
WHO = Identity(tenant="evaluation", user="reviewer")
SCOPES = [("For this task", "task"), ("In this project", "project"),
          ("For algorithm tasks", "domain"), ("Across all projects", "global")]


def read(path):
    return [line.split("\t") for line in path.read_text().splitlines()]


def classify(model, rows):
    output = []
    for label, clause in rows:
        scores = model.scores(clause)
        prediction = LABELS[scores.index(max(scores))]
        decision = {True: "allow", False: "deny", None: "unknown"}[model.predict_edit(clause)]
        output.append(dict(text=clause, label=label, raw=prediction, decision=decision))
    return dict(total=len(output), raw_correct=sum(r["raw"] == r["label"] for r in output),
                offered=sum(r["decision"] != "unknown" for r in output),
                wrong_offers=sum(r["decision"] not in ("unknown", r["label"]) for r in output),
                predictions=output)


def check_sdk(model, rows):
    counts = Counter(dict(direct=0, reviewed=0, clarified=0, missed=0, wrong_offer=0,
                          unexpected_write=0, boundary_errors=0))
    results = []
    memory = ScopeMem(edit_provider=model)
    try:
        for i, (label, clause) in enumerate(rows):
            who = WHO.model_copy(update={"user": str(i)})
            cue, scope = SCOPES[i % 4]
            target = ("docs", "tests")[(i // 4) % 2]
            text = f"{cue}, {clause.replace('files', target)}."
            args = (who, CTX, text, "check", 0)
            expected = {} if label == "unknown" else {target + ".edit": label == "allow"}
            intent, rev = memory.correct(*args)
            proposal = intent.proposal
            if proposal:
                assert rev is None and memory.contract(who, CTX).revision == 0
                match = proposal.scope.value == scope and {a.key:a.value for a in proposal.actions} == expected
                if match:
                    intent, rev = memory.correct(*args, confirmation=proposal)
                    assert rev == 1
                    outcome = "reviewed"
                else:
                    outcome = "wrong_offer"
            elif rev is None:
                assert memory.contract(who, CTX).revision == 0
                outcome = "clarified" if not expected else "missed"
            else:
                outcome = "direct" if expected and intent.scope.value == scope and {intent.key:intent.value} == expected else "unexpected_write"
            counts[outcome] += 1
            if rev is not None:
                probes = [({}, True), ({"task":"next"}, scope != "task"),
                          ({"project":"elsewhere"}, scope in ("domain", "global")),
                          ({"project":"elsewhere", "domain":"other"}, scope == "global")]
                for change, applies in probes:
                    c = memory.contract(who, CTX.model_copy(update=change))
                    actual = {k:r.intent.value for k,r in c.rules.items()}
                    counts["boundary_errors"] += int(bool(c.conflicts) or actual != (expected if applies else {}))
            results.append(dict(text=text, expected=expected, outcome=outcome))
    finally:
        memory.engine.dispose()
    return dict(counts=dict(counts), results=results)


def run(model):
    result = {}
    for name, file in (("legacy", ROOT / "edits/test.tsv"),
                       ("challenge", ROOT / "generalization/challenge.tsv")):
        rows = read(file)
        result[name] = dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                            model=classify(model, rows), sdk=check_sdk(model, rows))
    # Public contributor snippets are negative controls, not edit permissions.
    public = []
    for source, text in read(ROOT / "generalization/public.tsv"):
        mem = ScopeMem(edit_provider=model)
        try:
            intent, revision = mem.correct(WHO, CTX, "In this project, " + text, "public", 0)
            public.append(dict(source=source, text=text, offered=bool(intent.proposal),
                               written=revision is not None))
        finally:
            mem.engine.dispose()
    result["public"] = public
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--base", type=Path)
    args = parser.parse_args()
    if args.lora:
        from intentos.learned import EnglishEditLoRA
        model = EnglishEditLoRA(args.lora, args.base)
    else:
        model = EnglishEditModel(args.model)
    print(json.dumps(run(model), indent=2))
