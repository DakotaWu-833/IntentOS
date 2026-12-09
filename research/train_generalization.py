"""Fit the v0.6 candidates. Model selection sees only development scores."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from edit_corpus import BASE, fingerprint
from generalization_replay import read
from train_edits import LABELS, SEED, compact, evaluate, lora


def reviewed_rows(path, rows):
    """Read opt-in local feedback without mixing in evaluation clauses."""
    if path.stat().st_size > 1_000_000:
        raise ValueError("Use feedback batches smaller than 1 MB.")
    existing = {fingerprint(text): label for label, _, text in rows}
    reserved = {fingerprint(t) for file in (BASE / "challenge.tsv", BASE / "dev.tsv", BASE / "audit.tsv",
                BASE.parent / "edits/dev.tsv", BASE.parent / "edits/test.tsv",
                BASE.parent / "refinement/dev.tsv", BASE.parent / "refinement/final.tsv",
                BASE.parent / "semantics/dev.tsv", BASE.parent / "semantics/final.tsv",
                BASE.parent / "semantics/controls.tsv")
                for _, t in read(file)}
    extra = []
    for index, line in enumerate(path.read_text().splitlines(), 1):
        sample = json.loads(line)
        if (not isinstance(sample, dict) or set(sample) != {"text", "label", "consent"}
                or sample["consent"] is not True or sample["label"] not in LABELS
                or not isinstance(sample["text"], str) or len(sample["text"]) > 160
                or not re.fullmatch(r"[a-z]+(?:[ '][a-z]+)*", sample["text"])
                or sample["text"].split().count("files") != 1):
            raise ValueError(f"Invalid or unapproved sample at line {index}.")
        label, text = sample["label"], sample["text"]
        key = fingerprint(text)
        if key in reserved:
            raise ValueError(f"Evaluation overlap at line {index}.")
        if key in existing:
            if existing[key] != label:
                raise ValueError(f"Conflicting feedback at line {index}.")
            continue
        existing[key] = label
        extra.append((label, "feedback", text))
    if not extra:
        raise ValueError("No new approved clauses to train on.")
    return extra


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--feedback", type=Path, help="Reviewed local JSONL, output to a fresh directory")
    args = parser.parse_args()
    if args.feedback and args.out.exists() and any(args.out.iterdir()):
        parser.error("Use an empty output directory for a feedback experiment.")
    args.out.mkdir(exist_ok=True, parents=True)
    path = BASE / "train.tsv"
    rows = read(path)
    if args.feedback:
        rows.extend(reviewed_rows(args.feedback, rows))
    train = [(text, LABELS.index(label)) for label, _, text in rows]
    dev = [(text, LABELS.index(label)) for label, text in read(BASE / "dev.tsv")]
    assert len({text for text, _ in train}) == len(train)
    assert not {fingerprint(t) for t, _ in train} & {fingerprint(t) for t, _ in dev}
    # Replay human-authored seeds more often to retain low-frequency idioms.
    weighted = train + 3 * [(t, LABELS.index(y)) for y, family, t in rows if family in ("original", "feedback")]
    predict, save, meta = (lora(weighted, args.out, args.base, epochs=10) if args.lora
                           else compact(weighted, args.out))
    scores = predict(dev)
    # Penalize incorrect suggestions five times more than a missed suggestion.
    def utility(t):
        result = evaluate(dev, scores, t)
        return (result["offered"] - 6 * result["wrong_offers"], -result["wrong_offers"], -t)
    threshold = max([n / 100 for n in range(65, 101)], key=utility)
    save(threshold)
    report = dict(**meta, seed=SEED, labels=LABELS, threshold=threshold,
                  train_count=len(train), epoch_examples=len(weighted), families=Counter(r[1] for r in rows),
                  train_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  dev=evaluate(dev, scores, threshold))
    if args.feedback:
        report["feedback_sha256"] = hashlib.sha256(args.feedback.read_bytes()).hexdigest()
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("threshold", threshold, {k:v for k,v in report["dev"].items() if k != "predictions"})


if __name__ == "__main__":
    main()
