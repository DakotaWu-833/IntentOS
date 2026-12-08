import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from intentos import Context, Identity, RevisionConflict, Scope, ScopeMem
from intentos.api import create_app
from intentos.memory import events


WHO = Identity(tenant="team", user="alice")
CTX = Context(project="checkout", task="issue-12", domain="engineering")
TEXT = "Please don’t touch the tests."


@pytest.mark.parametrize(("reply", "scope", "applies"), [
    ("Just this task.", Scope.TASK, [False, False, True]),
    ("This project only", Scope.PROJECT, [True, False, True]),
    ("This domain", Scope.DOMAIN, [True, True, False]),
    ("All projects", Scope.GLOBAL, [True, True, True]),
])
def test_scope_reply_survives_reopen_and_obeys_boundaries(tmp_path, reply, scope, applies):
    url = f"sqlite:///{tmp_path / 'memory.sqlite'}"
    mem = ScopeMem(url)
    args = (WHO, CTX, TEXT, "correction-8", 0)
    pending, revision = mem.correct(*args)
    assert pending.question and pending.accepts_scope_reply and revision is None
    assert (pending.key, pending.value) == ("tests.edit", False)
    assert mem.contract(WHO, CTX).revision == 0

    accepted = mem.correct(*args, scope_reply=reply)
    assert accepted[1] == 1 and accepted[0].scope == scope
    assert not accepted[0].question and not accepted[0].accepts_scope_reply
    mem.engine.dispose()
    reopened = ScopeMem(url)
    assert reopened.correct(*args, scope_reply=reply) == accepted
    rule = reopened.contract(WHO, CTX).rules["tests.edit"]
    assert rule.intent.source == TEXT and rule.intent.scope_reply == reply
    contexts = [CTX.model_copy(update=change) for change in
                ({"task": "other"}, {"project": "other"}, {"domain": "other"})]
    assert ["tests.edit" in reopened.contract(WHO, ctx).rules for ctx in contexts] == applies
    assert reopened.contract(WHO.model_copy(update={"user": "bob"}), CTX).revision == 0
    reopened.revoke(WHO, rule.id, "undo", 1)
    assert reopened.contract(WHO, CTX).rules == {}


@pytest.mark.parametrize(("text", "reply"), [
    (TEXT, "yes"), (TEXT, "this project unless tests fail"), (TEXT, "this task or all projects"),
    (TEXT, "all projects?"), (TEXT, "algorithm submissions"),
    ("You may edit docs?", "global"), ("Leave tests alone and edit docs.", "task"),
    ("If CI is green, leave tests alone.", "project"), ("For this task, leave tests alone.", "global"),
])
def test_unclear_reply_or_ineligible_feedback_never_writes(text, reply):
    mem = ScopeMem()
    intent, revision = mem.correct(WHO, CTX, text, "a", 0, scope_reply=reply)
    assert intent.question and revision is None and mem.contract(WHO, CTX).revision == 0


def test_http_followup_keeps_optimistic_lock_and_idempotency():
    mem = ScopeMem()
    client = TestClient(create_app(mem, lambda: WHO))
    body = dict(context=CTX.model_dump(), text="You may edit docs.", request_id="a", expected=0)
    route = "/v1/corrections"
    prompt = client.post(route, json=body).json()
    assert prompt["intent"]["accepts_scope_reply"] and prompt["revision"] is None
    mem.correct(WHO, CTX, "For this task, leave tests alone.", "b", 0)
    assert client.post(route, json={**body, "scope_reply": "task"}).status_code == 409
    refreshed = {**body, "expected": 1, "scope_reply": "task"}
    result = client.post(route, json=refreshed).json()
    assert result["revision"] == 2 and result["intent"]["value"] is True
    assert client.post(route, json=refreshed).json() == result
    assert client.post(route, json={**refreshed, "scope_reply": "global"}).status_code == 409
    for invalid in ["  ", "x" * 257]:
        assert client.post(route, json={**body, "scope_reply": invalid}).status_code == 422


def test_retry_of_stored_v02_event():
    mem = ScopeMem()
    text = "For this patch, leave tests alone."
    legacy = {"source": text, "key": "tests.edit", "value": False, "scope": "task",
              "suggested_scope": None, "question": None}
    with mem.engine.begin() as conn:
        conn.execute(insert(events).values(tenant=WHO.tenant, subject=WHO.user, revision=1,
                     request_id="old", payload={"intent": legacy, "conditions": {"project": CTX.project, "task": CTX.task}}))
    assert mem.correct(WHO, CTX, text, "old", 0)[1] == 1
    assert mem.contract(WHO, CTX).rules["tests.edit"].intent.scope_reply is None
    client = TestClient(create_app(mem, lambda: WHO))
    wire = client.post("/v1/contract", json=CTX.model_dump()).json()
    assert wire["rules"]["tests.edit"]["intent"] == legacy
    with pytest.raises(RevisionConflict):
        mem.correct(WHO, CTX, TEXT, "old", 0, scope_reply="task")
