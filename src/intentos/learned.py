"""Optional English LoRA classifiers; load once per host process."""
import json
from pathlib import Path

from .edits import LABELS
from .types import Context, Scope


class _Classifier:
    def __init__(self, adapter: Path, base_snapshot: str | Path | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        report = json.loads((adapter / "evaluation.json").read_text())
        self.labels = report["labels"]
        if tuple(self.labels) != self.expected_labels:
            raise ValueError("Wrong classifier for this adapter.")
        self.threshold = report.get("threshold", 0)
        base = base_snapshot or report["base"]
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=report["revision"])
        backbone = AutoModelForSequenceClassification.from_pretrained(
            base, revision=report["revision"], num_labels=len(self.labels))
        self.model = PeftModel.from_pretrained(backbone, adapter).eval()
        self.torch = torch

    def scores(self, text: str) -> list[float]:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        with self.torch.inference_mode():
            return self.model(**inputs).logits.softmax(dim=-1)[0].tolist()


class EnglishScopeModel(_Classifier):
    expected_labels = tuple(scope.value for scope in Scope)

    def predict(self, text: str, context: Context) -> Scope:
        scores = self.scores(text)
        return Scope(self.labels[scores.index(max(scores))])


class EnglishEditLoRA(_Classifier):
    """Experimental comparison model. Supply one normalized file clause."""

    expected_labels = LABELS

    def predict_edit(self, clause: str) -> bool | None:
        scores = self.scores(clause)
        if max(scores) < self.threshold:
            return None
        return (True, False, None)[scores.index(max(scores))]
