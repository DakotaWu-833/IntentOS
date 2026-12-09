import json
import os
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentos import Context, EnglishEditModel, Identity, RevisionConflict, Scope, ScopeMem
from intentos.api import create_app
from intentos.compiler import feedback_clause

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
WHO = Identity(tenant="test", user="alice")
CTX = Context(project="checkout", task="today", domain="algorithms")
NEXT = CTX.model_copy(update={"task": "next"})
GUARD = "In this project, don't edit tests unless I explicitly ask."
ALLOW = "For this task, you may edit tests."
MODEL = EnglishEditModel()


def test_guard_requires_fresh_task_permission_and_survives_reopen(tmp_path):
    url = f"sqlite:///{tmp_path / 'history.sqlite'}"
    mem = ScopeMem(url, edit_provider=MODEL)
    mem.correct(WHO, CTX, ALLOW, "old", 0)
    args = (WHO, CTX, GUARD, "guard", 1)
    draft, revision = mem.correct(*args)
    assert revision is None and draft.proposal.requires_explicit_request
    assert mem.contract(WHO, CTX).rules["tests.edit"].intent.value
    tampered = draft.proposal.model_copy(update={"requires_explicit_request": False})
    with pytest.raises(RevisionConflict):
        mem.correct(*args, confirmation=tampered)
    saved, rev = mem.correct(*args, confirmation=draft.proposal)
    assert rev == 2 and saved.confirmed and saved.requires_explicit_request
    assert mem.correct(*args, confirmation=draft.proposal) == (saved, rev)
    mem.engine.dispose()
    mem = ScopeMem(url)
    protected = mem.contract(WHO, CTX).rules["tests.edit"]
    assert protected.intent.requires_explicit_request and not protected.intent.value
    assert not mem.contract(WHO, CTX.model_copy(update={"project":"elsewhere"})).rules
    assert not mem.contract(WHO.model_copy(update={"user":"bob"}), CTX).rules
    assert mem.correct(WHO, CTX, ALLOW, "new", 2)[1] == 3
    allowed = mem.contract(WHO, CTX).rules["tests.edit"]
    assert allowed.intent.scope == Scope.TASK and allowed.intent.value
    assert mem.contract(WHO, NEXT).rules["tests.edit"] == protected
    mem.revoke(WHO, allowed.id, "undo", 3)
    assert mem.contract(WHO, CTX).rules["tests.edit"] == protected


@pytest.mark.parametrize("text", [
    "For this task, don't edit tests unless I explicitly ask.",
    "In this repo, don't edit tests unless CI passes.",
    "In this repo, don't edit tests unless I ask and you can edit docs.",
    "In this repo, you can edit docs unless I explicitly ask.",
    "In this project, do not avoid changing the tests.",
    "In this project, don't assume edits to docs are allowed.",
    "In this repo, I never said you could touch the tests.",
    "In this repo, I am pleased with the docs.",
    "In this repo, tests are out of date.",
    "In this repo, I'm not saying you can't touch tests.",
    "In this repo, tests may be fine.",
    "For this patch, I'm opposed to changes to the tests.",
    "Across all projects, you can revise tests as long as I sign off.",
    "For algorithm tasks, I'm concerned about the changes to docs.",
])
def test_ambiguous_or_unsupported_never_becomes_a_proposal(text):
    mem = ScopeMem(edit_provider=MODEL)
    prompt, rev = mem.correct(WHO, CTX, text, "try", 0)
    assert rev is None and prompt.question and not prompt.proposal
    assert mem.contract(WHO, CTX).revision == 0


@pytest.mark.parametrize("clause,expected", [
    ("I'm not okay with you editing tests", False),
    ("don't hesitate to change docs", True),
    ("you are not allowed to modify tests", False),
    ("the documentation is editable", True),
])
def test_single_negative_and_permission_phrases_are_reviewed(clause, expected):
    mem = ScopeMem(edit_provider=MODEL)
    prompt, rev = mem.correct(WHO, CTX, "In this repo, " + clause + ".", "review", 0)
    assert rev is None and prompt.proposal.actions[0].value is expected
    assert not prompt.proposal.requires_explicit_request


def test_project_guard_over_http_and_no_automatic_grant():
    mem = ScopeMem(edit_provider=MODEL)
    client = TestClient(create_app(mem, lambda: WHO))
    route = "/v1/corrections"
    body = dict(text="In this repo, leave docs alone unless I specifically ask you to.",
                context=CTX.model_dump(), request_id="p", expected=0)
    review = client.post(route, json=body).json()
    assert review["revision"] is None
    proposal = review["intent"]["proposal"]
    assert proposal["requires_explicit_request"] and proposal["actions"] == [{"key":"docs.edit", "value":False}]
    tampered = dict(proposal)
    del tampered["requires_explicit_request"]
    assert client.post(route, json={**body, "confirmation":tampered}).status_code == 409
    assert client.post(route, json={**body, "confirmation":proposal}).json()["revision"] == 1
    assert not mem.contract(WHO, CTX).rules["docs.edit"].intent.value


def test_corpus_is_balanced_and_held_out(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from edit_corpus import BASE, corpus, fingerprint, read
    rows = read(BASE / "train.tsv")
    assert Counter(r[0] for r in rows) == {"allow":800, "deny":800, "unknown":800}
    assert rows == [list(row) for row in corpus()]
    held = {fingerprint(t) for file in ("dev.tsv", "challenge.tsv", "audit.tsv") for _,t in read(BASE / file)}
    assert not held.intersection(fingerprint(t) for _, _, t in rows)
    assert len({r[-1] for r in rows}) == 2400


def test_local_opt_in_feedback_rejects_overlap_and_conflicts(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from train_generalization import BASE, read, reviewed_rows
    rows = read(BASE / "train.tsv")
    path = tmp_path / "review.jsonl"
    sample = {"text":"the files can be revised at your discretion", "consent":True, "label":"allow"}
    def load(*items):
        path.write_text("".join(json.dumps(x) + "\n" for x in items))
        return reviewed_rows(path, rows)
    assert load(sample, sample) == [("allow", "feedback", sample["text"])]
    with pytest.raises(ValueError, match="Conflicting"):
        load(sample, dict(sample, label="deny"))
    for changed in ({"consent":False}, {"consent":1}, {"text":"alice@example.com files"},
                    {"text":"you can freely tweak the files"}, {"text":"no target"}, {"label":"maybe"}):
        with pytest.raises(ValueError):
            load(dict(sample, **changed))
    assert feedback_clause("In this repo, I'm not okay with you editing tests.") == "i'm not okay with you editing files"
    for text in (GUARD, "In my private repo, edit docs.", "Please run docs and tests.", "Email me at a@b.org re tests."):
        assert feedback_clause(text) is None


def test_archived_v06_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from generalization_replay import run
    actual = run(EnglishEditModel(ROOT / "models/english-edit-v0.6/english_edit.json"))
    assert actual == json.loads((RESEARCH / "results/generalization-v0.6.json").read_text())
    assert not any(r["offered"] or r["written"] for r in actual["public"])
    for name in ("legacy", "challenge"):
        counts = actual[name]["sdk"]["counts"]
        assert counts["wrong_offer"] == counts["unexpected_write"] == counts["boundary_errors"] == 0


@pytest.mark.skipif(not os.getenv("INTENTOS_BASE_SNAPSHOT"), reason="requires local pinned base model")
def test_expanded_lora_reloads(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from generalization_replay import run
    from intentos.learned import EnglishEditLoRA
    model = EnglishEditLoRA(ROOT / "models/english-edit-lora-v0.6", os.environ["INTENTOS_BASE_SNAPSHOT"])
    assert run(model) == json.loads((RESEARCH / "results/generalization-lora-v0.6.json").read_text())
