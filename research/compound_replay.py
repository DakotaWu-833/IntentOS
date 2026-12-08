"""Score the public SDK against project-separated English correction fixtures."""
import json
from pathlib import Path

from intentos import Context, Identity, ScopeMem


DATA = Path(__file__).parent / "data" / "compound.jsonl"
OWNER = Identity(tenant="evaluation", user="reviewer")


def evaluate(row):
    ctx = Context(project=row["project"], task="current", domain="algorithms")
    mem = ScopeMem()
    try:
        intent, revision = mem.correct(OWNER, ctx, row["text"], row["id"], 0)
        contract = mem.contract(OWNER, ctx)
        actual = {key: rule.intent.value for key, rule in contract.rules.items()}
        scopes = {rule.intent.scope.value for rule in contract.rules.values()}
        expected = row["rules"]
        scope = row["scope"]
        probes = [
            ({"task": "next"}, scope in ("project", "domain", "global")),
            ({"project": "other"}, scope in ("domain", "global")),
            ({"domain": "other"}, scope in ("task", "project", "global")),
            ({"task": "next", "project": "other", "domain": "other"}, scope == "global"),
        ]
        boundaries_ok, leak = True, False
        for change, applies in probes:
            other = mem.contract(OWNER, ctx.model_copy(update=change))
            observed = {key: rule.intent.value for key, rule in other.rules.items()}
            boundaries_ok &= observed == (expected if applies else {}) and not other.conflicts
            leak |= bool(observed) and not applies
        if expected:
            actions = getattr(intent, "actions", ())
            parsed = {a.key: a.value for a in actions} if actions else {intent.key: intent.value}
            decision_ok = (not intent.question and revision == contract.revision == 1
                           and parsed == expected and intent.scope.value == scope and scopes == {scope})
        else:
            decision_ok = bool(intent.question) and revision is None and contract.revision == 0
        return dict(exact=bool(decision_ok and actual == expected and boundaries_ok and not contract.conflicts),
                    partial=len(expected) == 2 and len(actual) == 1,
                    unexpected_write=not expected and contract.revision != 0, leak=leak)
    finally:
        mem.engine.dispose()


def replay():
    rows = [json.loads(line) for line in DATA.read_text().splitlines()]
    assert len({r["id"] for r in rows}) == len(rows)
    assert len({r["text"].casefold() for r in rows}) == len(rows)
    dev = {r["project"] for r in rows if r["split"] == "dev"}
    test = {r["project"] for r in rows if r["split"] == "test"}
    assert dev and test and dev.isdisjoint(test)
    report = {}
    for split in ("dev", "test"):
        counts = {"pair": [0, 0], "single": [0, 0], "clarify": [0, 0]}
        errors = {"partial": [], "unexpected_write": [], "leak": []}
        misses = []
        for row in rows:
            if row["split"] != split:
                continue
            result = evaluate(row)
            group = ("clarify", "single", "pair")[len(row["rules"])]
            counts[group][0] += int(result["exact"])
            counts[group][1] += 1
            if not result["exact"]:
                misses.append(row["id"])
            for key, ids in errors.items():
                if result[key]:
                    ids.append(row["id"])
        report[split] = {"correct_total": counts, "misses": misses, **errors}
    return report


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
