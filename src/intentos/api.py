"""Local REST integration. Identity comes from a trusted host dependency."""
from collections.abc import Callable

from fastapi import Depends, FastAPI, HTTPException
from pydantic import Field

from . import Context, Identity, RevisionConflict, ScopeMem
from .types import ContractModel, EditProposal


class Feedback(ContractModel):
    context: Context
    text: str = Field(min_length=1, max_length=4096)
    request_id: str = Field(min_length=1, max_length=128)
    expected: int = Field(ge=0)
    scope_reply: str | None = Field(None, min_length=1, max_length=256)
    confirmation: EditProposal | None = None


def create_app(memory: ScopeMem, identify: Callable[..., Identity]) -> FastAPI:
    app = FastAPI(title="IntentOS")

    @app.post("/v1/corrections")
    def correct(request: Feedback, who: Identity = Depends(identify)):
        try:
            intent, revision = memory.correct(who, request.context, request.text, request.request_id,
                                              request.expected, scope_reply=request.scope_reply,
                                              confirmation=request.confirmation)
        except RevisionConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"intent": intent, "revision": revision}

    @app.post("/v1/contract")
    def contract(context: Context, who: Identity = Depends(identify)):
        return memory.contract(who, context)

    return app
