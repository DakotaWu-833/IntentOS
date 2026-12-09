"""Train a portable student from two frozen teachers and the original labels."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from intentos.compiler import _suggest_edit
from intentos.edits import LABELS, EnglishEditModel, probabilities, shared_features
from refine import DEV, SEED, initial, read, summarize


def dataset(folder):
    base, _, pool = initial()
    mined = [tuple(r) for r in read(folder/"mined.tsv")]
    assert len(mined) == 900 and set(mined).issubset(set(pool))
    rows = base + mined
    assert len({t for _, _, t in rows}) == len(rows) == 6000
    return rows


def train(rows, soft, teacher, epochs=25):
    rng = random.Random(SEED)
    examples = []
    counts = Counter()
    for (label, family, text), (digest, *values) in zip(rows, soft, strict=True):
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest
        bert = list(map(float, values))
        word = teacher.scores(text)
        assert len(bert) == 3 and abs(sum(bert)-1) < 0.00001
        target = [0.76*(y == label) + 0.12*a + 0.12*b for y,a,b in zip(LABELS, word, bert)]
        tokens = shared_features(text)
        counts.update(tokens)
        examples.extend([(tokens, target)] * (5 if family == "original" else 1))
    weights = {}
    for epoch in range(epochs):
        rng.shuffle(examples)
        for enc, dist in examples:
            score = probabilities(weights, enc)
            step = 0.09 / (1 + epoch / 12)
            delta = [step*(a-b) for a,b in zip(dist,score)]
            for token in enc:
                w = weights.setdefault(token, [0.,0.,0.])
                for i in range(3):
                    w[i] += delta[i] - step*0.003*w[i]
    return weights, counts


def calibrate(path):
    """Lowest cutoff with no incorrect *guarded* development suggestions."""
    model = EnglishEditModel(path)
    for n in range(65, 101):
        model.threshold = n / 100
        proposals = [(LABELS[y], _suggest_edit(text.replace("files", "tests"), model)) for text,y in DEV]
        if all(not p or label == ("allow" if p.value else "deny") for label,p in proposals):
            return {"threshold": model.threshold, "guarded_correct":sum(p is not None for _,p in proposals)}
    raise ValueError("No safe development cutoff.")


def candidates(weights, counts, out, protected):
    reports = []
    for minimum, cutoff in ((1,0), (2,0.02), (3,0.04), (4,0.07), (5,0.10), (8,0.15)):
        small = {t:[round(x,5) for x in w] for t,w in sorted(weights.items())
                 if t in protected or counts[t] >= minimum and max(w)-min(w) >= cutoff}
        dev = [probabilities(small, shared_features(t)) for t,_ in DEV]
        metrics = summarize(dev)
        data = dict(labels=LABELS, encoding="shared", threshold=metrics["threshold"], weights=small)
        path = out / f"student-{minimum}.json"
        path.write_text(json.dumps(data, separators=(",",":"))+"\n")
        operating = calibrate(path)
        data["threshold"] = operating["threshold"]
        path.write_text(json.dumps(data, separators=(",",":"))+"\n")
        reports.append(dict(min_count=minimum, cutoff=cutoff, features=len(small),
                            size=path.stat().st_size, raw_correct=metrics["raw_correct"],
                            total=len(DEV), **operating))
    return reports


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = dataset(args.data)
    weights, counts = train(rows, read(args.data/"teacher.tsv"), EnglishEditModel(args.teacher))
    protected = {token for _, family, text in rows if family == "original" for token in shared_features(text)}
    stats = candidates(weights, counts, args.out, protected)
    (args.out/"students.json").write_text(json.dumps(stats,indent=2)+"\n")
    for row in stats:
        print(row)


if __name__ == "__main__":
    main()
