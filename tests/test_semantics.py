import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentos import Context, EnglishEditModel, Identity, RevisionConflict, ScopeMem
from intentos.api import create_app
from intentos.coding import verify

WHO = Identity(tenant="org", user="alice")
CTX = Context(project="checkout", task="A", domain="algorithms")
NEXT = CTX.model_copy(update={"task":"B"})
OTHER = CTX.model_copy(update={"project":"unrelated"})
MODEL = EnglishEditModel()
GUARD = "In this project, don't change the tests unless the existing implementation is broken, and even then ask me first."
REQUEST = "You can modify them for this task only."
ALLOW = "For this task, you may edit tests."
ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"


def review(mem, text, expected, *, ctx=CTX, reply=None):
    args = (WHO, ctx, text, f"event-{expected}", expected)
    result, revision = mem.correct(*args, scope_reply=reply)
    assert revision is None and result.proposal
    assert mem.contract(WHO, ctx).revision == expected
    saved, rev = mem.correct(*args, scope_reply=reply, confirmation=result.proposal)
    assert rev == expected + 1 and saved.confirmed
    assert mem.correct(*args, scope_reply=reply, confirmation=result.proposal) == (saved, rev)
    return saved


@pytest.mark.parametrize("target,key,fact,condition", [
    ("the tests","tests.edit","the existing implementation is broken","implementation_broken"),
    ("docs","docs.edit","tests fail","tests_failing"),
    ("the documentation","docs.edit","the tests are failing","tests_failing"),
    ("test files","tests.edit","the current implementation is broken","implementation_broken"),
])
def test_evidence_required_again_when_confirming_and_reading(target,key,fact,condition,tmp_path):
    state = {}
    def evidence(who, ctx, name):
        return state.get((who, ctx, name))
    url = f"sqlite:///{tmp_path / 'rules.sqlite'}"
    mem = ScopeMem(url, edit_provider=MODEL, evidence_provider=evidence)
    text = f"In this project, never modify {target} unless {fact}, but even then get my approval first."
    saved = review(mem, text, 0)
    assert saved.basis.condition == condition
    default = mem.contract(WHO,CTX).rules[key]
    assert default.intent.value is False
    args = (WHO,CTX,REQUEST,"r",1)
    blocked, rev = mem.correct(*args)
    assert rev is None and blocked.basis.guard_id == default.id and not blocked.proposal
    state[WHO,CTX,condition] = "build-1"
    pending, rev = mem.correct(*args)
    proposal = pending.proposal
    assert rev is None and proposal.basis.evidence_id == "build-1"
    assert proposal.basis.reference_id == default.id and proposal.actions[0].key == key
    assert mem.contract(WHO,CTX).rules[key] == default
    altered = proposal.model_copy(update={"basis":None})
    with pytest.raises(RevisionConflict):
        mem.correct(*args, confirmation=altered)
    state[WHO,CTX,condition] = "build-2"
    with pytest.raises(RevisionConflict):
        mem.correct(*args, confirmation=proposal)
    review(mem, REQUEST, 1)
    assert mem.contract(WHO,CTX).rules[key].intent.value is True
    assert mem.contract(WHO,NEXT).rules[key] == default
    assert not mem.contract(WHO,OTHER).rules
    mem.engine.dispose()
    reopened = ScopeMem(url)
    assert reopened.contract(WHO,CTX).rules[key] == default
    reopened.engine.dispose()
    mem = ScopeMem(url,evidence_provider=evidence)
    assert mem.contract(WHO,CTX).rules[key].intent.value is True
    state.clear()
    assert mem.contract(WHO,CTX).rules[key] == default
    state[WHO,CTX,condition] = "build-3"
    assert mem.contract(WHO,CTX).rules[key] == default
    mem.revoke(WHO,default.id,"remove",2)
    assert not mem.contract(WHO, CTX).rules


def test_task_grant_cannot_bypass_protected_project_and_unrelated_action_is_independent():
    state = {}
    mem = ScopeMem(edit_provider=MODEL,evidence_provider=lambda *args:state.get("id"))
    assert mem.correct(WHO, CTX, ALLOW,"earlier",0)[1] == 1
    review(mem,GUARD,1)
    for phrase in [ALLOW, "For this task, you may edit tests and you may edit docs.",
                   "In this project, you may edit tests.", "The implementation is broken.",
                   "In this project, don't edit tests unless I explicitly ask."]:
        blocked, rev = mem.correct(WHO,CTX,phrase,"blocked",2)
        assert rev is None and blocked.question and not blocked.proposal
    state["id"] = "verified"
    assert not mem.contract(WHO,CTX).rules["tests.edit"].intent.value
    assert mem.correct(WHO,CTX,"For this task, you may edit docs.","other",2)[1] == 3
    grant = review(mem,ALLOW,3)
    assert grant.basis.guard_id and grant.basis.reference_id is None
    contract = mem.contract(WHO,CTX)
    assert verify(contract,{},{"tests/unit.py":"new"})["status"] == "passed"
    mem.revoke(WHO,contract.rules["tests.edit"].id,"revoke",4)
    assert verify(mem.contract(WHO,CTX),{},{"tests/unit.py":"new"})["status"] == "failed"


@pytest.mark.parametrize("signal",[True, False, "", " ", "x"*129, 1, None])
def test_no_implicit_evidence(signal):
    mem = ScopeMem(edit_provider=MODEL,evidence_provider=lambda *args:signal)
    review(mem,GUARD,0)
    result, rev = mem.correct(WHO,CTX,ALLOW,"grant",1)
    assert rev is None and not result.proposal and result.basis.condition == "implementation_broken"


def test_evidence_provider_failure_keeps_rule():
    def unavailable(*args):
        raise TimeoutError("host offline")
    mem = ScopeMem(edit_provider=MODEL,evidence_provider=unavailable)
    review(mem,GUARD,0)
    assert not mem.correct(WHO,CTX,ALLOW,"grant",1)[0].proposal
    assert mem.contract(WHO,CTX).rules["tests.edit"].intent.value is False


def test_missing_scope_and_unrecognized_condition_do_not_enable_edits():
    mem = ScopeMem(edit_provider=MODEL)
    bare = GUARD.split(", ",1)[1]
    question, rev = mem.correct(WHO,CTX,bare,"x",0)
    assert rev is None and question.accepts_scope_reply and not question.proposal
    for reply in ("This task","All projects","This domain"):
        assert not mem.correct(WHO,CTX,bare,"x",0,scope_reply=reply)[0].proposal
    for text in (GUARD + " Also update docs.", GUARD.replace("broken","slow"),
                 GUARD.replace("ask me first","skip review"),GUARD.replace("project","task"),
                 GUARD.replace("don't change","you may change"),GUARD.replace("first.","first?")):
        result, rev = mem.correct(WHO,CTX,text,"x",0)
        assert rev is None and result.question and not result.proposal
    assert review(mem,bare,0,reply="This project").basis.condition == "implementation_broken"


def test_project_pronoun_only_targets_immediately_previous_active_rule():
    mem = ScopeMem(edit_provider=MODEL)
    assert not mem.correct(WHO,CTX,REQUEST,"none",0)[0].proposal
    review(mem,"Never modify my tests in this project.",0)
    for who,ctx,rev in [(WHO,OTHER,1),(WHO.model_copy(update={"user":"bob"}),CTX,0),
                        (WHO.model_copy(update={"tenant":"second"}),CTX,0)]:
        assert not mem.correct(who,ctx,REQUEST,"cross",rev)[0].proposal
    args = (WHO,CTX,REQUEST,"task",1)
    pending = mem.correct(*args)[0].proposal
    assert pending.basis.reference_id == 1
    assert mem.correct(WHO,CTX,"For this task, leave docs alone.","docs",1)[1] == 2
    for expected in (1,2):
        with pytest.raises(RevisionConflict):
            mem.correct(WHO,CTX,REQUEST,"task",expected,confirmation=pending)
    saved = review(mem,"For this task, you may edit them.",2)
    assert saved.key == "docs.edit"
    assert not mem.correct(WHO,NEXT,REQUEST,"different",3)[0].proposal
    mem.revoke(WHO,3,"undo",3)
    assert not mem.correct(WHO,CTX,REQUEST,"revoked",4)[0].proposal
    assert mem.correct(WHO,CTX,"In this repo, leave tests alone and you may edit docs.","pair",4)[1] == 5
    assert not mem.correct(WHO,CTX,REQUEST,"ambiguous",5)[0].proposal


def test_task_reference_restores_project_on_next_task():
    mem = ScopeMem(edit_provider=MODEL)
    review(mem,"Never modify my tests in this project.",0)
    grant = review(mem,REQUEST,1)
    assert grant.basis.reference_id == 1 and grant.value
    assert mem.contract(WHO,CTX).rules["tests.edit"].intent.value
    assert not mem.contract(WHO,NEXT).rules["tests.edit"].intent.value


def test_rest_does_not_accept_assertions_of_evidence():
    mem = ScopeMem(edit_provider=MODEL)
    review(mem,GUARD,0)
    client = TestClient(create_app(mem,lambda:WHO))
    body = dict(context=CTX.model_dump(),text=ALLOW,expected=1,request_id="grant")
    path = "/v1/corrections"
    assert client.post(path,json={**body,"evidence":"implementation_broken"}).status_code == 422
    res = client.post(path,json=body).json()
    assert res["revision"] is None and "proposal" not in res["intent"]
    assert res["intent"]["basis"]["condition"] == "implementation_broken"


def test_playground_checks_facts_before_and_after_review(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.delenv("INTENTOS_BASE_SNAPSHOT",raising=False)
    from examples.playground import app
    client = TestClient(app)
    history = []
    def run(**turn):
        res = client.post("/preview",json=dict(history=history,**turn))
        assert res.status_code == 200
        return res.json()
    def approve(**turn):
        proposal = run(**turn)["intent"]["proposal"]
        turn["confirmation"] = proposal
        result = run(**turn)
        history.append(turn)
        return result
    assert approve(text=GUARD)["revision"] == 1
    assert "proposal" not in run(text=REQUEST,evidence="tests_failing")["intent"]
    granted = approve(text=REQUEST,evidence="implementation_broken",observation=1)
    assert granted["views"]["current"]["checks"]["tests/test_cart.py"]["status"] == "passed"
    other = run(text="Inspect",task="next",inspect_only=True)
    assert other["views"]["current"]["context"]["task"] == "fix-43"
    assert other["views"]["current"]["checks"]["tests/test_cart.py"]["status"] == "failed"
    assert other["views"]["next"]["checks"]["tests/test_cart.py"]["status"] == "passed"
    invalidated = run(text="Inspect",inspect_only=True,observation=2)
    assert invalidated["views"]["current"]["checks"]["tests/test_cart.py"]["status"] == "failed"
    assert invalidated["views"]["current"]["contract"]["revision"] == 2
    restored = run(text="Inspect", inspect_only=True, evidence="implementation_broken", observation=3)
    assert restored["views"]["current"]["checks"]["tests/test_cart.py"]["status"] == "failed"
    switched = run(text="Inspect", task="next", inspect_only=True, other_observation=2)
    assert switched["views"]["next"]["checks"]["tests/test_cart.py"]["status"] == "failed"
    assert client.post("/v1/contract",json=CTX.model_dump()).json()["revision"] == 0


def test_selection_and_locked_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(RESEARCH))
    from semantic_data import DATA, build, checks, read, fingerprint
    from semantics_replay import compare
    initial, pool, prior, dev = build()
    assert len(initial)==24000 and len(prior)==324 and len(dev)==36
    assert [tuple(r) for r in read(DATA/"controls.tsv")]==list(checks())
    assert len(set(checks())) == 648
    excluded = {fingerprint(t) for file in DATA.glob("*.tsv") for _,t in read(file)}
    assert len(excluded) == 774
    assert not excluded.intersection(fingerprint(t) for _,_,t in initial)
    assert not excluded.intersection(fingerprint(t) for rows in pool.values() for _,_,t in rows)
    report = json.loads((RESEARCH / "results/rounds-v0.8.json").read_text())
    assert len(report["history"])==11 and report["history"][-1]["examples"]==30000
    actual = compare()
    assert actual == json.loads((RESEARCH/"results/semantics-regression-v0.8.json").read_text())
    for split, versions in actual.items():
        result = versions["v0.8"]
        assert result["classifier"]["raw_correct"] > versions["v0.7"]["classifier"]["raw_correct"]
        for key in ("wrong_offer","unexpected_write","boundary_errors"):
            assert result["sdk"][key] == 0
    for old,new in zip(actual["prior"]["v0.7"]["cases"],actual["prior"]["v0.8"]["cases"],strict=True):
        if old["outcome"] in {"reviewed","clarified"}:
            assert new["outcome"] == old["outcome"]


def test_playground_report_is_offline_and_reproducible(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(RESEARCH))
    from examples.playground import app
    from semantics_report import render
    response = TestClient(app).get("/evaluation")
    assert response.status_code == 200 and response.text == render()
    assert response.text.count("<article ") == 90 and "<script" not in response.text
    for metric in ("初评误判 · 3", "仍漏识别 · 17", "新增正确建议 · 11"):
        assert metric in response.text


def test_local_trial_can_now_learn_formerly_rejected_idiom(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from examples.playground import TRAINER
    from intentos.learning import Batch, Sample, decision
    clause = "i put a hold on edits to files"
    batch = Batch(samples=(Sample(text=clause, label="deny", consent=True),))
    model, reports = TRAINER.replay((batch,))
    assert reports[0]["accepted"] and reports[0]["checks"] == 1098
    assert decision(model, clause) == "deny" and decision(TRAINER.base, clause) == "unknown"
