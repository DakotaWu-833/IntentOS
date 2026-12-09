"""Compare both frozen classifiers using the same scoped SDK replay."""
import json
from intentos import EnglishEditModel
from generalization_replay import classify, check_sdk, read
from semantic_data import ARCHIVE, DATA, HISTORY, ROOT


def compare():
    prior = [row for f in HISTORY for row in read(ROOT.parent / f)]
    report = {}
    for name, examples in (("prior", prior), ("final", read(DATA/"final.tsv"))):
        result = {}
        for version, model in [("v0.7", EnglishEditModel(ARCHIVE)), ("v0.8", EnglishEditModel())]:
            raw = classify(model, examples)
            sdk = check_sdk(model, examples)
            rows = [dict(**a, outcome=b["outcome"], instruction=b["text"])
                    for a,b in zip(raw.pop("predictions"),sdk["results"], strict=True)]
            result[version] = dict(classifier=raw, sdk=sdk["counts"], cases=rows)
        report[name] = result
    return report


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
