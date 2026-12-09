"""Small offline classifier for English edit-permission clauses."""
import json
import math
from importlib.resources import files
from pathlib import Path

LABELS = ("allow", "deny", "unknown")


def features(clause: str) -> list[str]:
    words = ["<", *clause.split(), ">"]
    ngrams = [" ".join(words[i:i+n]) for n in (1, 2, 3) for i in range(len(words)-n+1)]
    # A second view links the words on either side of the file category.
    frame = [word for word in words if word not in {"the", "files"}]
    return ngrams + ["~" + " ".join(frame[i:i+n]) for n in (2, 3)
                     for i in range(len(frame)-n+1)]


# Share statistical evidence among inflections while keeping the surrounding
# modal, subject, tense and negation visible to the student.
_VARIANTS = {
    "edit": "edit change modify revise alter adjust amend tweak update patch correct rewrite rework",
    "edits": "edits changes revisions modifications adjustments alterations amendments updates tweaks corrections",
    "editing": "editing changing modifying revising altering adjusting amending tweaking updating rewriting",
    "edited": "edited changed modified revised altered adjusted amended updated rewritten touched",
    "permission": "permission authorization consent approval",
    "okay": "ok okay fine alright acceptable",
    "permitted": "allowed permitted authorized",
    "untouched": "unchanged untouched unmodified intact",
}
_LEMMA = {word: key for key, group in _VARIANTS.items() for word in group.split()}


def shared_features(clause: str) -> list[str]:
    words = [_LEMMA.get(w, w) for w in clause.split() if w not in {"kindly", "please"}]
    return features(" ".join(words))


def probabilities(weights, tokens):
    scores = [0.0] * len(LABELS)
    for token in tokens:
        if token in weights:
            for i, w in enumerate(weights[token]):
                scores[i] += w
    exps = [math.exp(s - max(scores)) for s in scores]
    total = sum(exps)
    return [v / total for v in exps]


class EnglishEditModel:
    """Input is one normalized clause, with the file category replaced by 'files'."""

    def __init__(self, path: Path | None = None):
        source = path or files("intentos").joinpath("english_edit.json")
        data = json.loads(source.read_text(encoding="utf-8"))
        if tuple(data["labels"]) != LABELS:
            raise ValueError("Unexpected edit model labels.")
        self.encode = {"word": features, "shared": shared_features}[data.get("encoding", "word")]
        self.weights = data["weights"]
        self.threshold = data["threshold"]

    def scores(self, clause: str) -> list[float]:
        return probabilities(self.weights, self.encode(clause))

    def predict_edit(self, clause: str) -> bool | None:
        scores = self.scores(clause)
        if max(scores) < self.threshold:
            return None
        return (True, False, None)[scores.index(max(scores))]
