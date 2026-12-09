"""Train and evaluate an offline baseline or an optional BERT LoRA challenger."""
import argparse
import json
import random
from pathlib import Path

from intentos.edits import LABELS, EnglishEditModel, features, probabilities

ROOT = Path(__file__).resolve().parent
SEED = 41


def load_data():
    seen, splits = set(), {}
    for name in ("train", "dev", "test"):
        rows = []
        for line in (ROOT / "data" / "edits" / f"{name}.tsv").read_text().splitlines():
            label, clause = line.split("\t")
            assert label in LABELS and clause not in seen and clause.count("files") == 1
            seen.add(clause)
            rows.append((clause, LABELS.index(label)))
        splits[name] = rows
    return splits


def compact(train, out, epochs=50):
    weights = {}
    rng = random.Random(SEED)
    rows = [(features(x), y) for x, y in train]
    for epoch in range(epochs):
        rng.shuffle(rows)
        for tokens, target in rows:
            scores = probabilities(weights, tokens)
            for token in tokens:
                w = weights.setdefault(token, [0.0] * len(LABELS))
                for i, score in enumerate(scores):
                    w[i] += 0.12 / (1 + epoch / 25) * ((i == target) - score - 0.002 * w[i])
    weights = {k: [round(v, 6) for v in w] for k, w in sorted(weights.items())}
    def save(threshold):
        model = dict(labels=LABELS, threshold=threshold, weights=weights)
        (out / "english_edit.json").write_text(json.dumps(model, separators=(",", ":")) + "\n")
    save(0)
    model = EnglishEditModel(out / "english_edit.json")
    return lambda rows: [model.scores(x) for x, _ in rows], save, {}


def lora(train, out, snapshot, epochs=32):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from train import BASE, REVISION

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    rng = random.Random(SEED)
    tokenizer = AutoTokenizer.from_pretrained(snapshot or BASE, revision=REVISION)
    base = AutoModelForSequenceClassification.from_pretrained(
        snapshot or BASE, revision=REVISION, num_labels=len(LABELS))
    model = get_peft_model(base, LoraConfig(task_type=TaskType.SEQ_CLS, r=8, lora_alpha=16,
                                           target_modules=["query", "value"], lora_dropout=0.05))
    def batch(rows):
        return tokenizer([x for x, _ in rows], padding=True, return_tensors="pt")

    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=0.002)
    rows = list(train)
    model.train()
    for _ in range(epochs):
        rng.shuffle(rows)
        for start in range(0, len(rows), 16):
            examples = rows[start:start + 16]
            labels = torch.tensor([y for _, y in examples])
            optimizer.zero_grad()
            model(**batch(examples), labels=labels).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    def predict(rows):
        model.eval()
        with torch.inference_mode():
            return model(**batch(rows)).logits.softmax(dim=-1).tolist()

    def save(threshold):
        model.peft_config["default"].base_model_name_or_path = BASE
        model.peft_config["default"].revision = REVISION
        model.save_pretrained(out, save_embedding_layers=False)
        (out / "README.md").unlink(missing_ok=True)
    return predict, save, dict(base=BASE, revision=REVISION)


def evaluate(rows, scores, threshold):
    predictions = []
    correct = offered = wrong = 0
    for (text, truth), p in zip(rows, scores, strict=True):
        raw = p.index(max(p))
        decision = raw if max(p) >= threshold else LABELS.index("unknown")
        correct += raw == truth
        if LABELS[decision] != "unknown":
            offered += 1
            wrong += truth != decision
        predictions.append(dict(text=text, label=LABELS[truth], raw=LABELS[raw],
                                score=round(max(p), 6), decision=LABELS[decision]))
    return dict(total=len(rows), raw_correct=correct, offered=offered, wrong_offers=wrong,
                predictions=predictions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--base")
    parser.add_argument("--test", action="store_true", help="Include the reserved test split")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load_data()
    train, dev = data["train"], data["dev"]
    predict, save, metadata = (lora(train, args.out, args.base) if args.lora
                               else compact(train, args.out))
    scores = predict(dev)
    # Select the lowest cutoff with zero incorrect development offers.
    threshold = next((n / 100 for n in range(65, 100)
                      if evaluate(dev, scores, n / 100)["wrong_offers"] == 0), 1.0)
    save(threshold)
    report = dict(**metadata, seed=SEED, labels=LABELS, train_count=len(train),
                  threshold=threshold, dev=evaluate(dev, scores, threshold))
    if args.test:
        report["test"] = evaluate(data["test"], predict(data["test"]), threshold)
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("threshold", threshold)
    for split in ("dev", "test"):
        if split in report:
            print(split, {k: v for k, v in report[split].items() if k != "predictions"})


if __name__ == "__main__":
    main()
