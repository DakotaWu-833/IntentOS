"""Run the SDK playground on this computer with the api extra installed."""
import os
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import uvicorn
from fastapi import HTTPException
from fastapi.responses import FileResponse
from pydantic import Field

from intentos import ChineseEditModel, Condition, Context, Intent, EditProposal, EnglishEditModel, Identity, RevisionConflict, ScopeMem
from intentos.api import create_app
from intentos.coding import verify
from intentos.compiler import feedback_clause
from intentos.types import ContractModel
from intentos.learning import Batch, LocalTrainer


OWNER = Identity(tenant="playground", user="local")
CURRENT = Context(project="checkout", task="fix-42", domain="algorithms")
CONTEXTS = {
    "current": CURRENT,
    "next": CURRENT.model_copy(update={"task": "fix-43"}),
    "project": CURRENT.model_copy(update={"project": "catalog"}),
    "domain": Context(project="catalog", task="fix-43", domain="engineering"),
}
FILES = ["tests/test_cart.py", "docs/checkout.md"]
EDITS = EnglishEditModel()
CHINESE = ChineseEditModel()
SCOPES = None
if snapshot := os.getenv("INTENTOS_BASE_SNAPSHOT"):
    from intentos.learned import EnglishScopeModel

    SCOPES = EnglishScopeModel(Path(__file__).resolve().parents[1] / "models/english-scope-v0.2", snapshot)


def load_checks():
    data = Path(__file__).resolve().parents[1] / "research/data"
    for file in ("generalization/dev.tsv", "generalization/challenge.tsv", "generalization/audit.tsv",
                 "edits/test.tsv", "refinement/dev.tsv", "refinement/final.tsv",
                 "semantics/dev.tsv", "semantics/controls.tsv", "semantics/final.tsv"):
        for line in (data / file).read_text().splitlines():
            label, text = line.split("\t")
            yield text, label


TRAINER = LocalTrainer(EDITS, load_checks())


def new_memory(model=EDITS, evidence_provider=None):
    return ScopeMem(provider=SCOPES, edit_provider=model, evidence_provider=evidence_provider, chinese_provider=CHINESE)


app = create_app(new_memory(), lambda: OWNER)


class Turn(ContractModel):
    task: Literal["current", "next"] = "current"
    evidence: Condition | None = None
    observation: int = Field(default=0, ge=0, strict=True)
    text: str = Field(min_length=1, max_length=4096)
    scope_reply: str | None = Field(None, min_length=1, max_length=256)
    confirmation: EditProposal | None = None


class LearningRun(ContractModel):
    rounds: tuple[Batch, ...] = Field(min_length=1, max_length=5)


def replay_learning(rounds):
    try:
        return TRAINER.replay(rounds)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/learn")
def learn(request: LearningRun):
    """Return a comparison only. A trial never changes shared server state."""
    _, reports = replay_learning(request.rounds)
    return {"reports": reports, "eligible": len(reports) == len(request.rounds) and reports[-1]["accepted"]}


class Preview(Turn):
    inspect_only: bool = False
    other_evidence: Condition | None = None
    other_observation: int | None = Field(default=None, ge=0, strict=True)
    rounds: tuple[Batch, ...] = Field(default=(), max_length=5)
    history: list[Turn] = Field(default_factory=list, max_length=20)


@app.get("/", include_in_schema=False)
def playground():
    return FileResponse(Path(__file__).with_name("playground.html"), headers={"Cache-Control": "no-store"})


@app.get("/evaluation", include_in_schema=False)
def evaluation():
    return FileResponse(Path(__file__).resolve().parents[1] / "research/results/IntentOS-v0.8.0.html")


@app.get("/evaluation/chinese", include_in_schema=False)
def chinese_evaluation():
    return FileResponse(Path(__file__).resolve().parents[1] / "research/results/IntentOS-v0.9.0-zh.html")


@app.post("/preview")
def preview(request: Preview):
    """Replay only this tab's supplied history into an isolated temporary store."""
    if len(request.history) == 20 and not request.inspect_only:
        raise HTTPException(422, "At most 20 committed turns per preview.")
    model = EDITS
    if request.rounds:
        model, reports = replay_learning(request.rounds)
        if len(reports) != len(request.rounds) or not reports[-1]["accepted"]:
            raise HTTPException(409, "Cannot preview an unvalidated round.")
    # Simulation only. The shared REST app never accepts client-supplied evidence.
    observations = {}
    def simulated(who, context, fact):
        condition, number = observations.get(context, (None, None))
        if who == OWNER and condition == fact:
            return f"simulation-{context.task}-{fact}-{number}"
        return None

    memory = new_memory(model, simulated)
    try:
        for index, turn in enumerate([*request.history, request]):
            context = CONTEXTS[turn.task]
            observations[context] = (turn.evidence, turn.observation)
            if turn is request and request.inspect_only:
                intent, revision = Intent(source="Inspect task context"), None
                break
            intent, revision = memory.correct(OWNER, context, turn.text, f"preview-{index}", index,
                                              scope_reply=turn.scope_reply, confirmation=turn.confirmation)
            if revision is None and index < len(request.history):
                raise HTTPException(409, "History contains an unresolved turn.")
        views = {}
        contexts = dict(CONTEXTS)
        if request.task == "next":
            contexts["current"], contexts["next"] = contexts["next"], contexts["current"]
        if request.other_observation is not None:
            observations[contexts["next"]] = (request.other_evidence, request.other_observation)
        for name, context in contexts.items():
            contract = memory.contract(OWNER, context)
            checks = {path: verify(contract, {}, {path: "changed"}) for path in FILES} if contract.revision else {}
            views[name] = {"context": context, "contract": contract, "checks": checks}
        return {"version": version("intentos-scopemem"), "intent": intent,
                "inspection": request.inspect_only, "task": request.task,
                "models": {"chinese": "zh-edit-v0.9", "edit": "english-edit-v0.8", "scope": "english-scope-v0.2" if SCOPES else None},
                "learning_round": len(request.rounds), "revision": revision, "views": views, "feedback_clause": None if request.inspect_only else feedback_clause(request.text)}
    except RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    finally:
        memory.engine.dispose()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
