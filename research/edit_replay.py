"""Compare direct decisions with reviewable suggestions. No simulated blanket approval."""
import json
from pathlib import Path

from intentos import Context, EnglishEditModel, Identity, ScopeMem

ROOT = Path(__file__).resolve().parent / "data"
WHO = Identity(tenant="replay", user="reviewer")
CTX = Context(project="sample", task="today", domain="algorithms")


def evaluate(row, model):
    mem = ScopeMem(edit_provider=model)
    text, expected = row["text"], row["rules"]
    scope = row.get("scope")
    args = (WHO, CTX, text, "review", 0)
    try:
        intent, revision = mem.correct(*args)
        proposal = intent.proposal
        if proposal:
            assert revision is None and mem.contract(WHO, CTX).revision == 0
            offered = {a.key: a.value for a in proposal.actions}
            if offered != expected or proposal.scope.value != scope:
                return "incorrect_proposal"
            # Replay an exact match only, then check committed rules across contexts.
            intent, revision = mem.correct(*args, confirmation=proposal)
        if intent.question:
            assert revision is None and mem.contract(WHO, CTX).revision == 0
            return "missed" if expected else "clarified"
        assert revision == 1 and expected and intent.scope.value == scope
        for changes, applies in (({}, True), ({"task": "next"}, scope != "task"),
                                 ({"project": "other"}, scope in ("domain", "global")),
                                 ({"project": "other", "domain": "other"}, scope == "global")):
            contract = mem.contract(WHO, CTX.model_copy(update=changes))
            rules = {key: r.intent.value for key, r in contract.rules.items()}
            assert not contract.conflicts and rules == (expected if applies else {})
        return "confirmed" if proposal else "direct"
    finally:
        mem.engine.dispose()


def replay():
    model = EnglishEditModel()
    report = {}
    for name, path in (("known_v04", ROOT / "compound.jsonl"),
                       ("new_sentences", ROOT / "edits" / "sentences.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [r for r in rows if r.get("split", "test") == "test"]
        assert len(rows) == len({r["text"].casefold() for r in rows})
        results = [dict(text=r["text"], explicit=evaluate(r, None), learned=evaluate(r, model))
                   for r in rows]
        counts = {mode: {key: sum(r[mode] == key for r in results)
                         for key in ("direct", "confirmed", "clarified", "missed", "incorrect_proposal")}
                  for mode in ("explicit", "learned")}
        report[name] = dict(counts=counts, results=results)
    return report


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
