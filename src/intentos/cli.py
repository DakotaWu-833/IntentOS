import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from . import Context, Identity, ScopeMem
from .coding import snapshot, verify


def demo() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        subprocess.run(["git", "init", "-q", str(root)], check=True)
        (root / "tests").mkdir()
        fixture = root / "tests" / "test_example.py"
        fixture.write_text("def test_example():\n    assert True\n")
        mem = ScopeMem()
        who = Identity(tenant="demo", user="developer")
        ctx = Context(project="checkout", task="fix-1", domain="engineering")
        mem.correct(who, ctx, "For this patch, do not edit tests.", "feedback-1", 0)
        contract = mem.contract(who, ctx)
        before = snapshot(root)
        # A deliberately noncompliant host provides observable failure evidence.
        fixture.write_text("def test_example():\n    pass\n")
        return {"contract": contract.model_dump(), "evidence": verify(contract, before, snapshot(root)),
                "next_task": mem.contract(who, ctx.model_copy(update={"task": "fix-2"})).model_dump()}


def main():
    parser = argparse.ArgumentParser(description="IntentOS coding-host pilot")
    parser.add_argument("command", choices=["demo"])
    parser.parse_args()
    print(json.dumps(demo(), indent=2))
