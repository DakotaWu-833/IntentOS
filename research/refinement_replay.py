"""Compare original and distilled models on locked cases, with identical SDK checks."""
from pathlib import Path
import json

from intentos import EnglishEditModel
from generalization_replay import ROOT, check_sdk, classify, read

REPO = Path(__file__).resolve().parents[1]


def compare():
    report = {}
    old = EnglishEditModel(REPO/"models/english-edit-v0.6/english_edit.json")
    student = EnglishEditModel(REPO/"models/english-edit-v0.7/english_edit.json")
    for name, paths in (("regressions", ["generalization/challenge.tsv", "generalization/audit.tsv",
                                         "edits/test.tsv"]), ("fresh", ["refinement/final.tsv"])):
        rows = [row for file in paths for row in read(ROOT/file)]
        report[name] = {}
        for tag, model in (("v0.6", old), ("v0.7", student)):
            raw = classify(model, rows)
            details = raw.pop("predictions")
            actions = check_sdk(model, rows)
            report[name][tag] = dict(classifier=raw, sdk=actions["counts"],
                                     cases=[dict(**r, outcome=a["outcome"])
                                            for r,a in zip(details, actions["results"], strict=True)])
    return report


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
