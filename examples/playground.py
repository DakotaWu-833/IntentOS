"""Run the SDK playground on this computer with the api extra installed."""
from importlib.metadata import version
from pathlib import Path

import uvicorn
from fastapi.responses import FileResponse
from pydantic import Field

from intentos import Context, Identity, ScopeMem
from intentos.api import create_app
from intentos.coding import verify
from intentos.types import ContractModel


OWNER = Identity(tenant="playground", user="local")
CURRENT = Context(project="checkout", task="fix-42", domain="algorithms")
CONTEXTS = {
    "current": CURRENT,
    "next": CURRENT.model_copy(update={"task": "fix-43"}),
    "project": CURRENT.model_copy(update={"project": "catalog"}),
    "domain": Context(project="catalog", task="fix-43", domain="engineering"),
}
FILES = ["tests/test_cart.py", "docs/checkout.md"]
app = create_app(ScopeMem(), lambda: OWNER)


class Preview(ContractModel):
    text: str = Field(min_length=1, max_length=4096)
    scope_reply: str | None = Field(None, min_length=1, max_length=256)


@app.get("/", include_in_schema=False)
def playground():
    return FileResponse(Path(__file__).with_name("playground.html"), headers={"Cache-Control": "no-store"})


@app.post("/preview")
def preview(request: Preview):
    """Evaluate one isolated correction and hypothetical file changes in four contexts."""
    memory = ScopeMem()
    try:
        intent, revision = memory.correct(OWNER, CURRENT, request.text, "preview", 0,
                                          scope_reply=request.scope_reply)
        views = {}
        for name, context in CONTEXTS.items():
            contract = memory.contract(OWNER, context)
            checks = {path: verify(contract, {}, {path: "changed"}) for path in FILES} if revision else {}
            views[name] = {"context": context, "contract": contract, "checks": checks}
        return {"version": version("intentos-scopemem"), "intent": intent,
                "revision": revision, "views": views}
    finally:
        memory.engine.dispose()


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)
