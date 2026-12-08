from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event

from intentos import Context, Identity, RevisionConflict, Scope, ScopeMem
from intentos.api import create_app
from intentos.coding import verify


WHO = Identity(tenant="team", user="dev")
CTX = Context(project="p", task="patch", domain="engineering")
PAIR = "For this patch, leave the tests alone, but you can update the docs."


def test_http_compound_is_one_revision_with_two_visible_rules(tmp_path):
    url = f"sqlite:///{tmp_path / 'history.sqlite'}"
    mem = ScopeMem(url)
    client = TestClient(create_app(mem, lambda: WHO))
    body = dict(text=PAIR, context=CTX.model_dump(), request_id="pair", expected=0)
    route = "/v1/corrections"
    response = client.post(route, json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["revision"] == 1
    assert result["intent"]["actions"] == [{"key": "tests.edit", "value": False},
                                         {"key": "docs.edit", "value": True}]
    assert result["intent"]["source"] == PAIR
    assert client.post(route, json=body).json() == result
    assert client.post(route, json={**body, "request_id": "late"}).status_code == 409
    assert client.post(route, json={**body, "text": PAIR.replace("this patch", "this repo")}).status_code == 409
    contract = client.post("/v1/contract", json=body["context"]).json()
    assert set(contract["rules"]) == {"tests.edit", "docs.edit"}
    mem.engine.dispose()

    reopened = ScopeMem(url)
    current = reopened.contract(WHO, CTX)
    assert current.revision == 1
    tests, docs = current.rules["tests.edit"], current.rules["docs.edit"]
    assert tests.id != docs.id and tests.intent.source == docs.intent.source == PAIR
    assert verify(current, {}, {"tests/a.py": "1", "docs/a.md": "2"})["violations"] == [
        {"path": "tests/a.py", "rule": tests.id, "key": "tests.edit"}]
    assert not reopened.contract(WHO, CTX.model_copy(update={"task": "next"})).rules
    assert reopened.contract(WHO.model_copy(update={"tenant": "other"}), CTX).revision == 0
    assert reopened.revoke(WHO, docs.id, "undo-docs", 1) == 2
    assert reopened.contract(WHO, CTX).rules == {"tests.edit": tests}
    reopened.correct(WHO, CTX, "For this patch, you can edit tests.", "replace", 2)
    newer = reopened.contract(WHO, CTX).rules["tests.edit"]
    assert newer.id > max(tests.id, docs.id) and newer.intent.value is True
    with pytest.raises(ValueError, match="not an active rule"):
        reopened.revoke(WHO, tests.id, "undo-old-tests", 3)
    assert reopened.correct(WHO, CTX, PAIR, "pair", 0)[1] == 1
    assert reopened.contract(WHO, CTX).rules == {"tests.edit": newer}


def test_compound_scope_reply_requires_explicit_shared_scope():
    class Guesser:
        def predict(self, text, context):
            return Scope.GLOBAL

    mem = ScopeMem(provider=Guesser())
    args = (WHO, CTX, "Leave tests alone and keep docs unchanged.", "ask", 0)
    prompt, rev = mem.correct(*args)
    assert rev is None and prompt.accepts_scope_reply and len(prompt.actions) == 2
    guess, rev = mem.correct(*args, scope_reply="like we discussed")
    assert rev is None and guess.suggested_scope == Scope.GLOBAL
    assert mem.contract(WHO, CTX).revision == 0
    resolved, rev = mem.correct(*args, scope_reply="Just this task.")
    assert rev == 1 and resolved.scope == Scope.TASK
    assert all(r.intent.scope_reply == "Just this task." for r in mem.contract(WHO, CTX).rules.values())


def test_task_pair_overrides_defaults_and_one_revoke_restores_its_default():
    mem = ScopeMem()
    mem.correct(WHO, CTX, "For all projects, you may edit tests.", "default-tests", 0)
    mem.correct(WHO, CTX, "For all projects, keep docs unchanged.", "default-docs", 1)
    defaults = mem.contract(WHO, CTX).rules
    mem.correct(WHO, CTX, PAIR, "exception", 2)
    current = mem.contract(WHO, CTX)
    assert current.revision == 3
    assert current.rules["tests.edit"].intent.value is False
    assert current.rules["docs.edit"].intent.value is True
    assert mem.contract(WHO, CTX.model_copy(update={"task": "next"})).rules == defaults
    mem.revoke(WHO, current.rules["docs.edit"].id, "restore-docs", 3)
    assert mem.contract(WHO, CTX).rules == {"tests.edit": current.rules["tests.edit"],
                                           "docs.edit": defaults["docs.edit"]}


@pytest.mark.parametrize("text", [
    "For this task, leave tests alone but you can edit docs if necessary.",
    "For this task, if approved keep docs unchanged and you can edit tests.",
    "For this task, keep docs unchanged and for this repo, you may edit tests.",
    "For this patch, leave tests alone but you can edit docs?",
    "For this patch, leave tests alone and you may edit tests.",
    "For this patch, allow editing docs and keep tests untouched and build the site.",
])
def test_unsupported_half_preserves_preexisting_rules(text):
    mem = ScopeMem()
    mem.correct(WHO, CTX, "For this project, you can edit tests.", "base", 0)
    before = mem.contract(WHO, CTX)
    intent, revision = mem.correct(WHO, CTX, text, "compound", before.revision)
    assert intent.question and intent.source == text and revision is None
    assert mem.contract(WHO, CTX) == before


def test_failed_transaction_can_retry_entire_pair(tmp_path):
    mem = ScopeMem(f"sqlite:///{tmp_path / 'rollback.sqlite'}")
    def fail_after_insert(conn, cursor, statement, parameters, context, executemany):
        if context.isinsert:
            raise RuntimeError("injected failure")
    args = (WHO, CTX, PAIR, "retry", 0)
    event.listen(mem.engine, "after_cursor_execute", fail_after_insert)
    with pytest.raises(RuntimeError, match="injected failure"):
        mem.correct(*args)
    event.remove(mem.engine, "after_cursor_execute", fail_after_insert)
    assert mem.contract(WHO, CTX).revision == 0 and not mem.contract(WHO, CTX).rules
    assert mem.correct(*args)[1] == 1
    assert len(mem.contract(WHO, CTX).rules) == 2


def test_pair_racing_single_writer_has_one_complete_winner(tmp_path):
    url = f"sqlite:///{tmp_path / 'race.sqlite'}"
    pair_store, single_store = ScopeMem(url), ScopeMem(url)
    ready = Barrier(2)
    def write(store, text, request):
        ready.wait(timeout=5)
        try:
            return store.correct(WHO, CTX, text, request, 0)[1]
        except RevisionConflict:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        pair = pool.submit(write, pair_store, PAIR, "pair")
        single = pool.submit(write, single_store, "For this task, you may edit tests.", "one")
    assert {pair.result(), single.result()} == {None, 1}
    contract = single_store.contract(WHO, CTX)
    assert contract.revision == 1
    expected = {"tests.edit": False, "docs.edit": True} if pair.result() else {"tests.edit": True}
    assert {key: r.intent.value for key, r in contract.rules.items()} == expected
