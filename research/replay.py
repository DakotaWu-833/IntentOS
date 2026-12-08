"""Hand-authored regression probes. Both baselines receive the same accepted updates."""
import json
from pathlib import Path

from intentos import Context, Identity, ScopeMem


CONTEXTS = [Context(project=p, task=t, domain=d) for p, t, d in [
    ("a", "fix", "algorithms"), ("a", "next", "algorithms"), ("b", "fix", "algorithms"),
    ("a", "next", "engineering"), ("b", "next", "engineering")]]
OWNER = Identity(tenant="research", user="pilot")


def replay():
    cases = json.loads((Path(__file__).parent / "data" / "memory-pilot.json").read_text())
    counts = {"scope_aware": 0, "latest_per_key": 0, "exact_context_history": 0}
    failures = {key: [] for key in counts}
    probes = 0
    for name, messages, expected in cases:
        mem = ScopeMem()
        history = {}
        revision = 0
        for index, message in enumerate(messages):
            if message.startswith("revoke:"):
                target = int(message.split(":")[1])
                revision = mem.revoke(OWNER, target, str(index), revision)
                history.pop(target)
            else:
                intent, new_revision = mem.correct(OWNER, CONTEXTS[0], message, str(index), revision)
                if new_revision is not None:
                    revision = new_revision
                    history[revision] = intent
        tests = [r.value for r in history.values() if r.key == "tests.edit"]
        latest = tests[-1] if tests else None
        for ctx, gold in zip(CONTEXTS, expected, strict=True):
            contract = mem.contract(OWNER, ctx)
            rule = contract.rules.get("tests.edit")
            scoped = "conflict" if "tests.edit" in contract.conflicts else rule.intent.value if rule else None
            actual = {"latest_per_key": latest, "scope_aware": scoped,
                      "exact_context_history": latest if ctx == CONTEXTS[0] else None}
            for method, prediction in actual.items():
                counts[method] += int(gold == prediction)
                if gold != prediction:
                    failures[method].append({"case": name, "context": ctx.model_dump(),
                                             "expected": gold, "actual": prediction})
            probes += 1
        mem.engine.dispose()
    return {"episodes": len(cases), "probes": probes, "correct": counts, "failures": failures}


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))
