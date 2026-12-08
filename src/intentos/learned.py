"""Optional English scope classifier; load once per host process."""
import json
from pathlib import Path

from .types import Context, Scope


class EnglishScopeModel:
    def __init__(self, adapter: Path, base_snapshot: str | Path | None = None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        report = json.loads((adapter / "evaluation.json").read_text())
        self.labels = [Scope(label) for label in report["labels"]]
        base = base_snapshot or report["base"]
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=report["revision"])
        backbone = AutoModelForSequenceClassification.from_pretrained(
            base, revision=report["revision"], num_labels=len(self.labels))
        self.model = PeftModel.from_pretrained(backbone, adapter).eval()
        self.torch = torch

    def predict(self, text: str, context: Context) -> Scope:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=64)
        with self.torch.inference_mode():
            index = self.model(**inputs).logits.argmax(dim=-1).item()
        return self.labels[index]
