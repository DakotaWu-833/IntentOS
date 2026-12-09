"""A fresh portable-only check after the edit evidence guard was frozen."""
import json

from edit_corpus import BASE, fingerprint
from generalization_replay import check_sdk, classify, read
from intentos import EnglishEditModel


def audit():
    rows = read(BASE / "audit.tsv")
    other = {fingerprint(r[-1]) for file in [BASE/"train.tsv", BASE/"dev.tsv", BASE/"challenge.tsv",
             BASE.parent/"edits/test.tsv", BASE.parent/"edits/dev.tsv"] for r in read(file)}
    assert len(set(fingerprint(t) for _, t in rows) - other) == len(rows) == 36
    model = EnglishEditModel(BASE.parents[2] / "models/english-edit-v0.6/english_edit.json")
    return {"model": classify(model, rows), "sdk": check_sdk(model, rows)}


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
