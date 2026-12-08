from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from intentos import Context, Identity, RevisionConflict, ScopeMem
from intentos.api import create_app
from intentos.cli import demo

WHO = Identity(tenant="team", user="u1")
CTX = Context(project="p1", task="t1", domain="algorithms")


@pytest.fixture
def memory(tmp_path):
    return ScopeMem(f"sqlite:///{tmp_path / 'test.sqlite'}")


def test_scoped_exception_revoke_and_reopen(memory):
    memory.correct(WHO, CTX, "Across all projects, you may edit tests.", "global", 0)
    memory.correct(WHO, CTX, "For this patch, leave the tests untouched.", "local", 1)
    assert not memory.contract(WHO, CTX).rules["tests.edit"].intent.value
    for change in [{"project": "p2"}, {"task": "next"}]:
        assert memory.contract(WHO, CTX.model_copy(update=change)).rules["tests.edit"].intent.value
    memory.revoke(WHO, 2, "withdraw", 2)
    reopened = ScopeMem(str(memory.engine.url))
    assert reopened.contract(WHO, CTX).rules["tests.edit"].intent.value


def test_retry_and_isolation(memory):
    args = (WHO, CTX, "For this repo, keep docs unchanged.", "id", 0)
    assert memory.correct(*args) == memory.correct(*args)
    with pytest.raises(RevisionConflict):
        memory.correct(WHO, CTX, "For this task, keep docs unchanged.", "id", 0)
    for identity in [{"tenant": "other"}, {"user": "other"}]:
        assert memory.contract(WHO.model_copy(update=identity), CTX).revision == 0
    with pytest.raises(RevisionConflict):
        memory.revoke(WHO, 1, "stale", 0)


def test_concurrent_writer(memory):
    def write(i):
        try:
            return memory.correct(WHO, CTX, "For this repo, keep docs unchanged.", str(i), 0)[1]
        except RevisionConflict:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert set(pool.map(write, [1, 2])) == {None, 1}


@pytest.mark.parametrize("message", ["Make it less AI.", "For this repo, change docs and tests.",
                                    "If needed, you may edit tests.", "For algorithm tasks, keep tests.",
                                    "Except in this repo, do not edit tests."])
def test_unknown_is_not_written(memory, message):
    intent, revision = memory.correct(WHO, CTX, message, "id", 0)
    assert intent.question and revision is None
    assert memory.contract(WHO, CTX).revision == 0


def test_equal_authority_conflict(memory):
    memory.correct(WHO, CTX, "For this repo, keep docs unchanged.", "repo", 0)
    memory.correct(WHO, CTX, "For algorithm submissions, you may edit docs.", "algo", 1)
    assert memory.contract(WHO, CTX).conflicts == ["docs.edit"]


def test_verifier_observes_real_files():
    result = demo()
    assert result["evidence"]["status"] == "failed"
    assert result["evidence"]["violations"][0]["path"] == "tests/test_example.py"
    assert result["next_task"]["rules"] == {}


def test_host_identity_and_wire_contract(memory):
    client = TestClient(create_app(memory, lambda: WHO))
    body = dict(context=CTX.model_dump(), text="For this task, do not edit tests.", expected=0, request_id="a")
    assert client.post("/v1/corrections", json={**body, "tenant": "forged"}).status_code == 422
    assert client.post("/v1/corrections", json=body).json()["revision"] == 1
    assert client.post("/v1/corrections", json={**body, "request_id": "b"}).status_code == 409
    assert client.post("/v1/contract", json=CTX.model_dump()).json()["revision"] == 1
