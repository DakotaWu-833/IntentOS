"""A fresh portable-only check after the edit evidence guard was frozen."""
import argparse
import json
from pathlib import Path

from edit_corpus import BASE, fingerprint
from generalization_replay import check_sdk, classify, read
from intentos import EnglishEditModel


def audit(path=None):
    rows = read(BASE / "audit.tsv")
    other = {fingerprint(r[-1]) for file in [BASE/"train.tsv", BASE/"dev.tsv", BASE/"challenge.tsv",
             BASE.parent/"edits/test.tsv", BASE.parent/"edits/dev.tsv"] for r in read(file)}
    assert len(set(fingerprint(t) for _, t in rows) - other) == len(rows) == 36
    model = EnglishEditModel(path)
    return {"model": classify(model, rows), "sdk": check_sdk(model, rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    print(json.dumps(audit(parser.parse_args().model), indent=2))
