"""Fit the v0.6 candidates. Model selection sees only development scores."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from edit_corpus import BASE, fingerprint
from generalization_replay import read
from train_edits import LABELS, SEED, compact, evaluate, lora


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base")
    parser.add_argument("--lora", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    path = BASE / "train.tsv"
    rows = read(path)
    train = [(text, LABELS.index(label)) for label, _, text in rows]
    dev = [(text, LABELS.index(label)) for label, text in read(BASE / "dev.tsv")]
    assert len({text for text, _ in train}) == len(train)
    assert not {fingerprint(t) for t, _ in train} & {fingerprint(t) for t, _ in dev}
    # Replay human-authored seeds more often to retain low-frequency idioms.
    weighted = train + 3 * [(t, LABELS.index(y)) for y, family, t in rows if family == "original"]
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
    (args.out / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    print("threshold", threshold, {k:v for k,v in report["dev"].items() if k != "predictions"})


if __name__ == "__main__":
    main()
