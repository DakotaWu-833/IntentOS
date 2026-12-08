"""Fit a LoRA scope classifier on English scope clauses, then score once on held-out clauses."""
import argparse
import json
import random
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE = "google/bert_uncased_L-2_H-128_A-2"
REVISION = "30b0a37ccaaa32f332884b96992754e246e48c5f"
LABELS = ["task", "project", "domain", "global", "unknown"]
ROOT = Path(__file__).resolve().parent


def load_rows(split):
    return [json.loads(line) for line in (ROOT / "data" / f"{split}.jsonl").read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default=BASE, help="Pinned HF model or a local snapshot of that revision")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    seed = 41
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    random.seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=REVISION)
    base = AutoModelForSequenceClassification.from_pretrained(
        args.base, revision=REVISION, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={v: i for i, v in enumerate(LABELS)})
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                                          target_modules=["query", "value"], lora_dropout=0.05))
    train = load_rows("train")
    test = load_rows("test")
    assert not {r["text"].casefold() for r in train} & {r["text"].casefold() for r in test}

    def batch(rows):
        return tokenizer([r["text"] for r in rows], padding=True, truncation=True,
                         max_length=64, return_tensors="pt")

    def predict(rows):
        model.eval()
        with torch.no_grad():
            logits = model(**batch(rows)).logits
        return [LABELS[i] for i in logits.argmax(dim=1).tolist()]

    original = predict(test)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.002)
    model.train()
    for _ in range(36):
        random.shuffle(train)
        for start in range(0, len(train), 16):
            rows = train[start:start + 16]
            labels = torch.tensor([LABELS.index(r["scope"]) for r in rows])
            optimizer.zero_grad()
            model(**batch(rows), labels=labels).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    final = predict(test)
    args.out.mkdir(parents=True, exist_ok=True)
    model.peft_config["default"].base_model_name_or_path = BASE
    model.peft_config["default"].revision = REVISION
    model.save_pretrained(args.out, save_embedding_layers=False)
    # PEFT also generates a generic model card; the repository supplies its own.
    (args.out / "README.md").unlink(missing_ok=True)
    report = {"base": BASE, "revision": REVISION, "seed": seed, "labels": LABELS,
              "train_count": len(train), "test_count": len(test),
              "before_correct": sum(p == r["scope"] for p, r in zip(original, test)),
              "after_correct": sum(p == r["scope"] for p, r in zip(final, test)),
              "predictions": [dict(r, before=b, after=a) for r, b, a in zip(test, original, final)]}
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k != "predictions"})


if __name__ == "__main__":
    main()
