# IntentOS

IntentOS compiles English user corrections into scoped, verifiable contracts for AI agents. **ScopeMem** updates and retrieves only the preferences applicable to a task. The first host is a coding agent.

## Run locally

Use Python 3.12 and Git. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[api,test]'
intentos demo
pytest -q
python research/replay.py
```

The demo creates a temporary Git worktree. A fixture host changes a protected test file. The verifier reports the real path and violated rule ID. A new task no longer inherits this exception.

## Embed in a host

```python
from pathlib import Path
from intentos import Context, Identity, ScopeMem
from intentos.coding import snapshot, verify

memory = ScopeMem("sqlite:///pilot.sqlite")
# Bind this identity from the authenticated host session.
who = Identity(tenant="team-a", user="developer-7")
ctx = Context(project="checkout", task="issue-12", domain="engineering")
version = memory.contract(who, ctx).revision
intent, revision = memory.correct(who, ctx, "For this patch, do not edit tests.",
                                  request_id="feedback-182", expected=version)
if intent.question:
    print(intent.question)
else:
    contract = memory.contract(who, ctx)
    if contract.conflicts:
        raise ValueError(f"Clarify competing rules: {contract.conflicts}")
    before = snapshot(Path("."))
    # Here the host consumes contract.rules and performs its normal task.
    evidence = verify(contract, before, snapshot(Path(".")))
    print(evidence)
```

The REST factory `intentos.api.create_app(memory, identify)` accepts the host's authenticated identity dependency. Clients cannot choose a tenant or user in the request body. Local calls are trusted application code. Scope matching is independent of tool authorization: a preference to allow edits never grants access to a file.

## Scope and evidence

The reference compiler accepts a scope clause, comma, and one tests/docs instruction. For example: “In this repo, keep docs unchanged.” An ambiguous sentence returns a question and leaves the revision unchanged. Revocation targets an active rule ID and includes a request ID and expected revision. Reuse the same request ID only for retries of the same input.

The replay dataset contains labeled context probes grouped by correction history. The baselines use the latest preference per key everywhere, or remember it only in the originating context. These are deterministic engineering baselines. No human study has been run.

See [release notes](RELEASES.md) and [delivery plan](ROADMAP.md).

## English intent training

The optional LoRA adapter suggests the scope of unfamiliar English clauses. See the [model card and SDK example](research/MODEL_CARD.md) for installation, weights, evaluation and limitations.
