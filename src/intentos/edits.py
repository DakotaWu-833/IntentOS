"""Small offline classifier for English edit-permission clauses."""
import json
import math
import re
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


# Speech acts can change the meaning of the same edit vocabulary. These
# features are learned jointly with word n-grams, never applied as permissions.
_SIGNALS = {
    "reported": r"\b(?:said|told|claimed|heard|thought|recall|discussed|remember|mentioned|wonder|considering|thinking|aware|believe|not sure|doubt|sure whether)\b",
    "past": r"\b(?:previous|earlier|recent|last|latest|yesterday|recently|used to|was|were|had|did|once|already|have been|you made|we made|you left)\b",
    "question": r"^(?:who|how|where|why|what|can|could|may|did|do|should|have|would|is|are|will) ",
    "information": r"\b(?:see|show|report|summarize|describe|explain|list|discuss|inspect|read|view|suggest)\b",
    "dependency": r"\b(?:when|if|unless|once|before|after|until|as long as|pending|while|provided|subject to|seems?|looks?|might|maybe|perhaps|whether|needs?|requires?|awaiting)\b",
    "consent": r"\b(?:allow|permission|authorize|approve|permit|support|blessing|backing|green light|go ahead|welcome|free|clearance|let|fine|happy|comfortable|cool|okay|acceptable|all right|permissible|at liberty)\b",
    "refusal": r"\b(?:refuse|forbid|ban|banning|against|oppose|opposed|prohibited|prohibit|forbidden|banned|unacceptable|off limits|out of bounds|off the table|barred|freeze|refrain|lack|avoid|hands off|rule out|ruling out)\b",
    "preserve": r"\b(?:unchanged|untouched|unmodified|alone|intact|as they are|as you found them|original|current state|keep|kept|left|leave)\b",
    "negative": r"\b(?:not|cannot|never|no|without)\b|n't\b",
    "positive_negation": r"\b(?:no (?:objections?|problems?|issues?)|don't mind|wouldn't mind|don't hesitate)\b",
}
_PATTERNS = [(key, re.compile(pattern)) for key, pattern in _SIGNALS.items()]


def semantic_features(clause: str) -> list[str]:
    cues = [key for key, pattern in _PATTERNS if pattern.search(clause)]
    return (shared_features(clause) + ["@" + cue for cue in cues] +
            ["@" + a + "+" + b for i, a in enumerate(cues) for b in cues[i+1:]])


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
        self.encode = {"word": features, "shared": shared_features, "semantic": semantic_features}[data.get("encoding", "word")]
        self.weights = data["weights"]
        self.threshold = data["threshold"]

    def scores(self, clause: str) -> list[float]:
        return probabilities(self.weights, self.encode(clause))

    def predict_edit(self, clause: str) -> bool | None:
        scores = self.scores(clause)
        if max(scores) < self.threshold:
            return None
        return (True, False, None)[scores.index(max(scores))]
