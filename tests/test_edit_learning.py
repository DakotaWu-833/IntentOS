import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentos import Context, EnglishEditModel, Identity, RevisionConflict, Scope, ScopeMem
from intentos.api import create_app

ROOT = Path(__file__).resolve().parents[1]
WHO = Identity(tenant="tenant", user="user")
CTX = Context(project="p", task="t", domain="engineering")
PAIR = "For this task, the docs are fair game but the tests are off limits."
MODEL = EnglishEditModel()


def test_opt_in_model_is_review_only_and_atomic(tmp_path):
    assert ScopeMem().compile(PAIR, CTX).proposal is None
    url = f"sqlite:///{tmp_path / 'review.sqlite'}"
    memory = ScopeMem(url, edit_provider=MODEL)
    args = (WHO, CTX, PAIR, "req", 0)
    prompt, revision = memory.correct(*args)
    assert prompt.question and not prompt.actions and prompt.key is None
    assert revision is None and memory.contract(WHO, CTX).revision == 0
    proposal = prompt.proposal
    assert proposal.scope == Scope.TASK
    assert [(a.key, a.value) for a in proposal.actions] == [("docs.edit", True), ("tests.edit", False)]
    for changed in ({"source": "different"}, {"scope": Scope.GLOBAL}, {"actions": proposal.actions[:1]},
                    {"context": CTX.model_copy(update={"task": "different"})}):
        with pytest.raises(RevisionConflict):
            memory.correct(*args, confirmation=proposal.model_copy(update=changed))
    assert memory.contract(WHO, CTX).revision == 0
    saved = memory.correct(*args, confirmation=proposal)
    assert saved[1] == 1 and saved[0].confirmed and saved[0].proposal is None
    assert memory.correct(*args, confirmation=proposal) == saved
    memory.engine.dispose()
    reopened = ScopeMem(url)
    rules = reopened.contract(WHO, CTX).rules
    assert len(rules) == 2 and rules["tests.edit"].intent.confirmed
    assert rules["docs.edit"].intent.source == PAIR
    assert not reopened.contract(WHO, CTX.model_copy(update={"task": "other"})).rules


def test_http_clarify_then_confirm_preserves_original_and_handles_stale_review():
    memory = ScopeMem(edit_provider=MODEL)
    client = TestClient(create_app(memory, lambda: WHO))
    route = "/v1/corrections"
    body = dict(context=CTX.model_dump(), text="The docs are fair game.", request_id="one", expected=0)
    pending = client.post(route, json=body).json()
    assert pending["intent"]["accepts_scope_reply"] and "proposal" not in pending["intent"]
    body["scope_reply"] = "This project"
    review = client.post(route, json=body).json()
    assert review["revision"] is None
    body["confirmation"] = review["intent"]["proposal"]
    assert client.post(route, json={**body, "scope_reply": "All projects"}).status_code == 409
    assert client.post(route, json={**body, "confirmation": True}).status_code == 422
    memory.correct(WHO, CTX, "For this task, leave tests alone.", "other", 0)
    assert client.post(route, json=body).status_code == 409
    body["expected"] = 1
    result = client.post(route, json=body).json()
    assert result["revision"] == 2 and result["intent"]["confirmed"]
    assert result["intent"]["key"] == "docs.edit" and result["intent"]["value"] is True
    assert result["intent"]["scope_reply"] == "This project"
    assert client.post(route, json=body).json() == result


@pytest.mark.parametrize("text", [
    "For this task, the docs are not off limits.",
    "For this patch, the tests are fair game unless CI fails.",
    "In this repo, leave docs alone but edits to tests may be fine.",
    "For this patch, the docs are fair game and the tests are off limits and you can edit docs.",
    "For this task, you can edit docs?",
    "For this project, are tests fair game",
    "For this project, feel free to run tests.",
    "In this project, the docs are fair game but leave docs unchanged.",
    "For this task, docs are fair game but change the config.",
    "For this task, the tests are fair game but in this project the docs are off limits.",
    "For algorithm submissions, the tests are fair game.",
    "In this project, tests or docs are fair game.",
    "For this repo, the docs are fair game if I agree.",
    "For the next release, tests are off limits.",
])
def test_unsupported_input_cannot_trigger_a_review_even_with_an_overconfident_model(text):
    class AlwaysAllow:
        def predict_edit(self, clause):
            return True

    memory = ScopeMem(edit_provider=AlwaysAllow())
    intent, rev = memory.correct(WHO, CTX, text, "id", 0)
    assert intent.question and not intent.proposal and rev is None
    assert memory.contract(WHO, CTX).revision == 0


def check_predictions(model, report):
    for split in ("dev", "test"):
        for row in report[split]["predictions"]:
            scores = model.scores(row["text"])
            assert report["labels"][scores.index(max(scores))] == row["raw"]
            expected = {"allow": True, "deny": False, "unknown": None}[row["decision"]]
            assert model.predict_edit(row["text"]) is expected


def test_packaged_model_reproduces_predictions():
    legacy = EnglishEditModel(ROOT / "models/english-edit-v0.5/english_edit.json")
    check_predictions(legacy, json.loads((ROOT / "research/results/edits-v0.5.json").read_text()))


@pytest.mark.skipif(not os.getenv("INTENTOS_BASE_SNAPSHOT"), reason="requires local pinned base model")
def test_lora_reloads_and_reproduces_predictions():
    from intentos.learned import EnglishEditLoRA

    adapter = ROOT / "models/english-edit-lora-v0.5"
    model = EnglishEditLoRA(adapter, os.environ["INTENTOS_BASE_SNAPSHOT"])
    check_predictions(model, json.loads((adapter / "evaluation.json").read_text()))


def test_playground_review_replay_and_tab_isolation(monkeypatch):
    monkeypatch.delenv("INTENTOS_BASE_SNAPSHOT", raising=False)
    monkeypatch.syspath_prepend(str(ROOT))
    from examples.playground import app

    client = TestClient(app)
    base = {"text": "In this repo, you may edit tests."}
    turn = {"text": PAIR}
    review = client.post("/preview", json={**turn, "history": [base]}).json()
    assert review["revision"] is None
    assert review["views"]["current"]["contract"]["revision"] == 1
    assert client.post("/preview", json={**base, "history": [turn]}).status_code == 409
    turn["confirmation"] = review["intent"]["proposal"]
    result = client.post("/preview", json={**turn, "history": [base]}).json()
    assert result["revision"] == 2
    assert result["views"]["current"]["checks"]["tests/test_cart.py"]["status"] == "failed"
    assert result["views"]["next"]["checks"]["tests/test_cart.py"]["status"] == "passed"
    assert not result["views"]["project"]["contract"]["rules"]
    assert client.post("/preview", json={**base, "history": [base] * 20}).status_code == 422
    assert client.post("/preview", json=base).json()["revision"] == 1
    assert client.post("/v1/contract", json=CTX.model_dump()).json()["revision"] == 0
