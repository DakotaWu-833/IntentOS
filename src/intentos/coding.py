"""Evidence for a coding host. Verify final file changes, including untracked files."""
import hashlib
import os
import subprocess
from pathlib import Path

from .types import Contract


def snapshot(repo: Path) -> dict[str, str]:
    root = Path(subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--show-toplevel"],
                                       text=True).strip())
    paths = subprocess.check_output(["git", "-C", str(root), "ls-files", "--cached",
                                     "--others", "--exclude-standard", "-z"]).split(b"\0")
    result = {}
    for name in filter(None, paths):
        rel = os.fsdecode(name)
        path = root / rel
        if path.is_symlink():
            result[rel] = "link:" + os.readlink(path)
        elif path.is_file():
            with path.open("rb") as handle:
                result[rel] = f"{path.stat().st_mode}:" + hashlib.file_digest(handle, "sha256").hexdigest()
    return result


def verify(contract: Contract, before: dict, after: dict) -> dict:
    changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
    violations = []
    for name in changed:
        path = Path(name)
        groups = []
        if ("tests" in path.parts or path.name.startswith("test_") or path.name.endswith("_test.py")):
            groups.append("tests.edit")
        if "docs" in path.parts or path.suffix.lower() == ".md":
            groups.append("docs.edit")
        for group in groups:
            rule = contract.rules.get(group)
            if rule and rule.intent.value is False:
                violations.append({"path": name, "rule": rule.id, "key": group})
    return {"status": "failed" if violations else "unresolved" if contract.conflicts else "passed",
            "changed": changed, "violations": violations, "conflicts": contract.conflicts}
