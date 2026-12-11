import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from intentos import ChineseEditModel, Context, EnglishEditModel, Identity, ScopeMem, RevisionConflict
from intentos.chinese import parts

ROOT = Path(__file__).resolve().parents[1]
WHO = Identity(user="u",tenant="t")
CTX = Context(project="p",task="A",domain="coding")
NEXT = CTX.model_copy(update={"task":"B"})
GUARD = "当前项目，不要修改测试文件。"
REF = "本次任务，允许修改它们。"


def review(m, text, rev):
    args=(WHO,CTX,text,str(rev),rev)
    proposal = m.correct(*args)[0].proposal
    assert proposal and m.contract(WHO,CTX).revision==rev
    saved,revision=m.correct(*args,confirmation=proposal)
    assert saved.confirmed and revision==rev+1
    return saved


def test_chinese_reference_and_isolation():
    m=ScopeMem(chinese_provider=ChineseEditModel())
    assert not m.correct(WHO,CTX,REF,"empty",0)[0].proposal
    review(m,GUARD,0)
    for who,ctx,rev in [(WHO, CTX.model_copy(update={"project":"other"}),1),
                        (WHO.model_copy(update={"tenant":"other"}),CTX,0)]:
        assert not m.correct(who,ctx,REF,"isolated",rev)[0].proposal
    saved=review(m,REF,1)
    assert saved.basis.reference_id==1 and saved.key=="tests.edit" and saved.value is True
    assert m.contract(WHO,CTX).rules["tests.edit"].intent.value
    assert not m.contract(WHO,NEXT).rules["tests.edit"].intent.value


def test_mandarin_grant_respects_existing_english_condition():
    state={}
    m=ScopeMem(chinese_provider=ChineseEditModel(), edit_provider=EnglishEditModel(),
               evidence_provider=lambda who,ctx,name:state.get(name))
    review(m,"In this project, don't change the tests unless the existing implementation is broken, and even then ask me first.",0)
    for text in (REF, "本次任务，可以修改测试文件。"):
        blocked,_=m.correct(WHO,CTX,text,"candidate",1)
        assert not blocked.proposal and blocked.basis.condition=="implementation_broken"
    state["implementation_broken"]="test-1"
    p = m.correct(WHO,CTX,REF,"pending",1)[0].proposal
    state["implementation_broken"]="test-2"
    with pytest.raises(RevisionConflict):
        m.correct(WHO,CTX,REF,"pending",1,confirmation=p)
    assert review(m,REF,1).basis.evidence_id=="test-2"
    state.clear()
    assert not m.contract(WHO,CTX).rules["tests.edit"].intent.value


@pytest.mark.parametrize("text", ["修改文档。","本次任务，允许修改它们吗","当前项目，文档都改完了。",
    "当前项目，允许修改文档和测试。","本次任务，未经批准不得修改文档，除非我另说。",
    "当前项目，例会上有人说可以修改文档。","当前项目，允许修改测试？","当前项目，别以为可以改文档。",
    "本次任务，不是不准修改测试。","本次任务，允许修改文档。还有测试。"])
def test_unclear_chinese_stays_uncommitted(text):
    m=ScopeMem(chinese_provider=ChineseEditModel())
    i,r=m.correct(WHO,CTX,text,"r",0)
    assert i.question and not i.proposal and r is None


def test_reproduce_model_and_benchmark(tmp_path,monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"research"))
    from chinese_replay import DATA,evaluate
    from train_chinese import corpus, read_cases, train
    reserved={parts(text)[2] for split in ("eval","dev","audit") for _,_,_,text in read_cases(split)}
    assert not reserved.intersection(text for text,_ in corpus())
    train(tmp_path)
    assert (tmp_path/"chinese_edit.json").read_bytes()==(ROOT/"src/intentos/chinese_edit.json").read_bytes()
    assert (tmp_path/"chinese-rounds.json").read_bytes() == (ROOT/"research/results/chinese-rounds-v0.9.json").read_bytes()
    for split, report in (("eval", "chinese-regression-v0.9"), ("audit", "chinese-audit-v0.9")):
        memory = ScopeMem(chinese_provider=ChineseEditModel(), edit_provider=EnglishEditModel())
        result = evaluate(memory, DATA / f"{split}.tsv")
        assert result == json.loads((ROOT / f"research/results/{report}.json").read_text())
        counts = result["counts"]
        assert counts["wrong_offer"] == counts["unreviewed_write"] == counts["boundary_errors"] == 0
    assert evaluate()==json.loads((ROOT/"research/results/chinese-baseline-v0.8.json").read_text())


def test_playground_offers_chinese_and_requires_separate_review(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    from examples.playground import app
    api=TestClient(app)
    turn={"text":GUARD}
    res=api.post("/preview",json=turn).json()
    assert res["models"]["chinese"] and res["revision"] is None
    turn["confirmation"]=res["intent"]["proposal"]
    assert api.post("/preview",json=turn).json()["revision"]==1
    out=api.post("/preview",json={"text":REF,"history":[turn]}).json()
    assert out["revision"] is None and out["intent"]["proposal"]["basis"]["reference_id"]==1


def test_scope_suffix_and_nested_scope_never_expand_a_review():
    model = ScopeMem(chinese_provider=ChineseEditModel())
    saved = review(model, "允许更新文档，仅限本次任务。", 0)
    assert saved.scope.value == "task" and saved.key == "docs.edit"
    assert "docs.edit" not in model.contract(WHO, NEXT).rules
    for text in ("当前项目，允许更新文档，仅限本次任务。", "允许更新文档，仅限本次任务吗？",
                 "允许更新文档或测试，仅限本次任务。", "就这个仓库而言，文档随你改这个说法对吗"):
        intent, rev = model.correct(WHO, CTX, text, "question", 1)
        assert rev is None and not intent.proposal


def test_chinese_report_serves_the_frozen_audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    monkeypatch.syspath_prepend(str(ROOT / "research"))
    from examples.playground import app
    from chinese_report import render
    response = TestClient(app).get("/evaluation/chinese")
    assert response.status_code == 200 and response.text == render()
    assert response.text.count("<li>") == 48
