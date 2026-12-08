import json
import os
from pathlib import Path

import pytest

from intentos import Context, Identity, Scope, ScopeMem

CTX = Context(project="one", task="today", domain="engineering")


class OvergeneralizingProvider:
    def predict(self, text, context):
        return Scope.GLOBAL


def test_model_proposal_does_not_become_persistent_authority():
    memory = ScopeMem(provider=OvergeneralizingProvider())
    who = Identity(tenant="org", user="dev")
    intent, revision = memory.correct(who, CTX, "For the earlier thing, leave tests alone.", "f", 0)
    assert intent.suggested_scope == Scope.GLOBAL
    assert intent.question and revision is None
    assert not memory.contract(who, CTX).rules
    clarified, revision = memory.correct(who, CTX, "For this patch, leave tests alone.", "g", 0)
    assert clarified.scope == Scope.TASK and revision == 1


@pytest.mark.skipif(not os.getenv("INTENTOS_BASE_SNAPSHOT"), reason="requires local pinned base model")
def test_reloaded_weights_reproduce_every_recorded_prediction():
    from intentos.learned import EnglishScopeModel

    adapter = Path(__file__).resolve().parents[1] / "models" / "english-scope-v0.2"
    model = EnglishScopeModel(adapter, os.environ["INTENTOS_BASE_SNAPSHOT"])
    report = json.loads((adapter / "evaluation.json").read_text())
    for row in report["predictions"]:
        assert model.predict(row["text"], CTX) == row["after"]
    intent = ScopeMem(provider=model).compile("In future changes to this project, keep docs unchanged.", CTX)
    assert intent.suggested_scope == Scope.PROJECT and intent.question
    memory = ScopeMem(provider=model)
    args = (Identity(tenant="team", user="owner"), CTX, "Keep docs unchanged.", "reply-1", 0)
    suggestion, revision = memory.correct(*args, scope_reply="In future changes to this project")
    assert suggestion.suggested_scope == Scope.PROJECT and suggestion.accepts_scope_reply
    assert revision is None and memory.contract(args[0], CTX).revision == 0
    confirmed, revision = memory.correct(*args, scope_reply="Just this task")
    assert confirmed.scope == Scope.TASK and revision == 1
