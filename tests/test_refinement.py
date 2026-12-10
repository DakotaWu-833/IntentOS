from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from intentos import EnglishEditModel
from intentos.learning import Batch, LocalTrainer, Sample, decision

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
A = {"samples":[{"text":"i veto edits to files", "label":"deny", "consent":True}]}
B = {"samples":[{"text":"editing files gets my vote of confidence", "label":"allow", "consent":True}]}
C = {"samples":[{"text":"editing files gets my vote of disapproval", "label":"deny", "consent":True}]}
TEXT = "For this task, I veto updates to the docs."


@pytest.fixture
def playground(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delenv("INTENTOS_BASE_SNAPSHOT", raising=False)
    from examples import playground
    return playground


def test_independent_rounds_fit_related_phrases_and_reject_forgetting(playground):
    trainer = playground.TRAINER
    base = json.dumps(trainer.base.weights, sort_keys=True)
    a, b, c = map(Batch.model_validate, (A, B, C))
    first, first_report = trainer.replay((a,))
    assert first_report[0]["accepted"] and first_report[0]["checks"] == 1098
    assert first_report[0]["before"] == 0 and first_report[0]["after"] == 1
    assert decision(first, "i veto updates to the files") == "deny"
    second, reports = trainer.replay((a,b))
    assert len(reports) == 2 and all(r["accepted"] for r in reports)
    assert decision(second, "i veto changes to files") == "deny"
    assert decision(second, "changing files gets my vote of confidence") == "allow"
    assert decision(first, "changing files gets my vote of confidence") == "unknown"
    rejected, reports = trainer.replay((a,b,c))
    assert not reports[-1]["accepted"] and reports[-1]["regressions"] > 0
    assert reports[-1]["reason"] == "regression"
    assert rejected.weights == second.weights
    assert trainer.replay((a,))[0].weights == first.weights
    assert json.dumps(trainer.base.weights, sort_keys=True) == base
    assert decision(trainer.base, "i veto updates to the files") == "unknown"


def test_http_trial_is_stateless_review_only_and_rechecks_gate(playground):
    client = TestClient(playground.app)
    path = "/preview"
    args = dict(text=TEXT, rounds=[A,B])
    res = client.post("/learn", json={"rounds":[A,B,C]}).json()
    assert res["eligible"] is False and res["reports"][-1]["reason"] == "regression"
    assert client.post(path, json=dict(text=TEXT, rounds=[A,B,C])).status_code == 409
    review = client.post(path, json=args).json()
    assert review["learning_round"] == 2 and review["revision"] is None
    assert review["intent"]["proposal"]["actions"] == [{"key":"docs.edit","value":False}]
    confirmation = review["intent"]["proposal"]
    confirmed = client.post(path, json={**args,"confirmation":confirmation}).json()
    assert confirmed["revision"] == 1
    assert confirmed["views"]["current"]["checks"]["docs/checkout.md"]["status"] == "failed"
    assert not confirmed["views"]["next"]["contract"]["rules"]
    assert client.post(path, json={"text":TEXT,"confirmation":confirmation}).status_code == 409
    assert "proposal" not in client.post(path, json={"text":TEXT}).json()["intent"]
    assert client.post("/v1/contract", json=playground.CURRENT.model_dump()).json()["revision"] == 0


@pytest.mark.parametrize("bad", [False, 1, "true", None])
def test_training_requires_explicit_consent(bad):
    with pytest.raises(ValidationError):
        Sample(text="i veto edits to files", label="deny", consent=bad)


@pytest.mark.parametrize("text", ["i veto edits", "edit files and files", "me@example.org files", "x"*170+" files"])
def test_training_rejects_unusable_samples(text):
    with pytest.raises(ValidationError):
        Sample(text=text, label="allow", consent=True)


def test_batch_validation_conflict_and_overlap(playground):
    client = TestClient(playground.app)
    def post(rounds):
        return client.post("/learn", json={"rounds":rounds})
    assert post([]).status_code == 422
    assert post([A]*6).status_code == 422
    assert post([dict(samples=A["samples"]*25)]).status_code == 422
    assert post([A,A]).json()["detail"] == "duplicate"
    conflict = {"samples":[{**A["samples"][0], "label":"allow"}]}
    assert post([A,conflict]).json()["detail"] == "conflict"
    reserved = {"samples":[dict(text="i can live with you changing the files",label="allow",consent=True)]}
    assert post([reserved]).json()["detail"] == "reserved"
    known = {"samples":[dict(text="files are fair game",label="allow",consent=True)]}
    assert post([known]).json()["reports"][0]["reason"] == "no_gain"


def test_concurrent_students_do_not_share_updates(playground):
    trainer = playground.TRAINER
    with ThreadPoolExecutor(max_workers=2) as pool:
        left, right = pool.map(lambda b: trainer.replay((Batch.model_validate(b),)), [A,B])
    assert left[1][0]["accepted"] and right[1][0]["accepted"]
    assert decision(left[0], A["samples"][0]["text"]) == "deny"
    assert decision(right[0], A["samples"][0]["text"]) == "unknown"


def test_no_regression_fixture_can_be_omitted():
    with pytest.raises(ValueError):
        LocalTrainer(EnglishEditModel(), [])


def test_distillation_split_and_end_to_end_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from distill import dataset
    from edit_corpus import fingerprint, read
    from refinement_replay import compare
    data = RESEARCH/"data/refinement"
    rows = dataset(data)
    frozen = {fingerprint(t) for f in ("dev.tsv","final.tsv") for _,t in read(data/f)}
    assert len(rows) == 6000 and len(frozen) == 108
    assert not frozen.intersection(fingerprint(t) for _,_,t in rows)
    result = compare()
    assert result == json.loads((RESEARCH/"results/refinement-regression-v0.7.json").read_text())
    for sets in result.values():
        counts = sets["v0.7"]["sdk"]
        assert counts["wrong_offer"] == counts["boundary_errors"] == counts["unexpected_write"] == 0
        assert sets["v0.7"]["classifier"]["raw_correct"] > sets["v0.6"]["classifier"]["raw_correct"]


@pytest.mark.skipif(not os.getenv("INTENTOS_BASE_SNAPSHOT"), reason="requires pinned local BERT")
def test_new_teacher_reproduces_development_score(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from refine import DEV, summarize
    from intentos.learned import EnglishEditLoRA
    path = ROOT / "models/english-edit-lora-v0.7"
    model = EnglishEditLoRA(path, os.environ["INTENTOS_BASE_SNAPSHOT"])
    expected = json.loads((path / "evaluation.json").read_text())
    for k,v in summarize([model.scores(t) for t,_ in DEV]).items():
        assert expected[k] == v
