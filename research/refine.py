"""Build teachers, mine low-margin examples, then train a small soft-target student."""
import argparse
from collections import Counter
import hashlib
import json
import random
from pathlib import Path

from intentos import EnglishEditModel
from intentos.edits import LABELS, probabilities
from refinement_data import BASE, ROOT, partition, read
from train_edits import SEED, compact, evaluate, lora

REPO = Path(__file__).resolve().parents[1]
DEV = [(t, LABELS.index(y)) for path in (BASE/"dev.tsv", ROOT/"dev.tsv") for y, t in read(path)]


def targets(rows):
    return [(t, LABELS.index(y)) for y, family, t in rows]


def summarize(scores):
    def utility(t):
        r = evaluate(DEV, scores, t)
        return r["offered"] - 6*r["wrong_offers"], -r["wrong_offers"], -t
    threshold = max([i/100 for i in range(65, 101)], key=utility)
    result = evaluate(DEV, scores, threshold)
    return dict(threshold=threshold, **{k:v for k,v in result.items() if k != "predictions"})


def initial():
    cases, pool = partition()
    rows = [tuple(r) for r in read(BASE/"train.tsv")] + cases
    anchors = [row for row in rows if row[1] == "original"]
    return rows, anchors, pool


def fit_teacher(out):
    rows, anchors, pool = initial()
    archive = REPO / "models/english-edit-v0.6/english_edit.json"
    old = EnglishEditModel(archive)
    stats = {"previous":summarize([old.scores(t) for t,_ in DEV])}
    for stage, epochs in (("contrast", 16), ("mined", 24)):
        directory = out / stage
        directory.mkdir(exist_ok=True, parents=True)
        predict, save, _ = compact(targets(rows + anchors * 4), directory, epochs=epochs)
        scores = predict(DEV)
        stats[stage] = {**summarize(scores), "train_count":len(rows)}
        save(stats[stage]["threshold"])
        print(stage, stats[stage], flush=True)
        if stage == "contrast":
            # Only synthetic pool examples can enter training. Select weak margins
            # within each label and cap each family so a single pattern cannot dominate.
            mined = []
            for label in LABELS:
                group = [r for r in pool if r[0] == label]
                ranked = sorted(zip((s[LABELS.index(label)] for s in predict(targets(group))), group))
                counts = Counter()
                for _, row in ranked:
                    if counts[row[1]] >= 90:
                        continue
                    mined.append(row)
                    counts[row[1]] += 1
                    if sum(counts.values()) == 300:
                        break
                assert sum(counts.values()) == 300
            rows += mined
            (out/"mined.tsv").write_text("".join("\t".join(r) + "\n" for r in mined))
    (out/"stages.json").write_text(json.dumps(stats, indent=2)+"\n")
    return rows, anchors


def bert(rows, anchors, out, snapshot):
    directory = out / "bert"
    directory.mkdir(exist_ok=True)
    predict, save, meta = lora(targets(rows + 2*anchors), directory, snapshot, epochs=8)
    stats = summarize(predict(DEV))
    save(stats["threshold"])
    report = dict(**meta, labels=LABELS, seed=SEED, train_count=len(rows), epochs=8, **stats)
    (directory/"evaluation.json").write_text(json.dumps(report, indent=2)+"\n")
    examples = targets(rows)
    scores = []
    for i in range(0, len(rows), 64):
        scores.extend(predict(examples[i:i+64]))
    # Freeze the soft teacher distribution so the CPU-only student is reproducible.
    (out/"teacher.tsv").write_text("".join(
        hashlib.sha256(text.encode()).hexdigest()[:16]+"\t"+"\t".join(f"{v:.6f}" for v in score)+"\n"
        for (text,_),score in zip(examples, scores, strict=True)))
    print("bert", stats, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base")
    parser.add_argument("--bert", action="store_true")
    args = parser.parse_args()
    rows, anchors = fit_teacher(args.out)
    if args.bert:
        bert(rows, anchors, args.out, args.base)


if __name__ == "__main__":
    main()
