"""Ten rounds of class-balanced hard mining with replay and teacher regularization."""
import argparse
import json
import random
from collections import Counter
from hashlib import sha256
from pathlib import Path

from intentos import EnglishEditModel
from intentos.edits import LABELS, probabilities, semantic_features
from intentos.learning import decision
from semantic_data import ARCHIVE, build, checks


def metrics(model, rows):
    correct = offered = errors = 0
    for label, text in rows:
        values = model.scores(text)
        correct += LABELS[values.index(max(values))] == label
        result = decision(model, text)
        offered += result != "unknown" and result == label
        errors += result != "unknown" and result != label
    return [correct, offered, errors]


def rank(r):
    return (r["dev"][0], r["dev"][1], r["prior"][1], r["prior"][0], r["controls"][1], r["round"])


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    initial, pool, prior, dev = build()
    controls = list(checks())
    teacher = EnglishEditModel(ARCHIVE)
    current = EnglishEditModel(ARCHIVE)
    current.encode = semantic_features
    rng = random.Random(88)
    weights = current.weights
    old = set(weights)
    freq = Counter()
    rows = []
    def encode(row):
        y, family, text = row
        tokens = semantic_features(text)
        freq.update(tokens)
        target = [0.88 * (lab == y) + 0.12 * p for lab,p in zip(LABELS,teacher.scores(text))]
        rows.extend([(tokens, target)] * (6 if family == "original" else 1))
    for r in initial:
        encode(r)
    def update(batch, step):
        rng.shuffle(batch)
        for tokens, target in batch:
            pred = probabilities(weights, tokens)
            delta = [step*(a-b) for a,b in zip(target,pred)]
            for token in tokens:
                v = weights.setdefault(token, [0.,0.,0.])
                for i in range(3):
                    v[i] += delta[i] - step * 0.002 * v[i]
    def measure(model):
        return dict(prior=metrics(model,prior), dev=metrics(model,dev), controls=metrics(model,controls))
    history = [dict(round=0, **measure(teacher))]
    print(history[0], flush=True)
    keep = [(y,t) for y,t in prior if decision(teacher,t)==y]
    mined = []
    update(rows, 0.035)
    for n in range(1,11):
        batch = []
        for i, label in enumerate(LABELS):
            part = pool[label][(n-1)*1500:n*1500]
            assert len(part) == 1500
            ranked = sorted((current.scores(t)[i], (y,f,t)) for y,f,t in part)
            family_counts = Counter()
            for score, row in ranked:
                if family_counts[row[1]] >= 80:
                    continue
                family_counts[row[1]] += 1
                batch.append(row)
                if sum(family_counts.values()) == 200:
                    break
            assert sum(family_counts.values()) == 200
        mined.extend(batch)
        for r in batch:
            encode(r)
        update(rows, 0.042 / (1+n/5))
        # Keep the original vocabulary and prune weak or rare new features.
        compact = {t:[round(v,5) for v in w] for t,w in sorted(weights.items())
                   if t in old or (freq[t] >= 4 and max(w)-min(w) >= 0.045)}
        # Retain every previously correct compiler decision on the original suite.
        # Interpolate with the frozen teacher to recover low-frequency expressions.
        candidates = []
        for fraction in (0, 0.15, 0.25, 0.30, 0.40):
            student = EnglishEditModel(ARCHIVE)
            student.encode = semantic_features
            student.weights = {
                k: [round(a*(1-fraction)+b*fraction, 5)
                    for a,b in zip(w,teacher.weights.get(k,[0.]*3))]
                for k,w in compact.items()}
            for cutoff in range(66,101,2):
                student.threshold = cutoff / 100
                if any(y != "unknown" and decision(student,t) != y for y,t in keep):
                    break  # increasing the cutoff can only lose more correct offers
                stats = measure(student)
                if any(scores[2] for scores in stats.values()):
                    continue
                record = dict(round=n, examples=len(initial)+len(mined), threshold=student.threshold,
                              teacher_share=fraction, features=len(compact), **stats)
                candidates.append((record,student.weights))
                break
        if not candidates:
            history.append(dict(round=n, examples=len(initial)+len(mined), rejected=True))
            continue
        record, saved = max(candidates, key=lambda pair: rank(pair[0]))
        artifact = dict(labels=LABELS, encoding="semantic", threshold=record["threshold"], weights=saved)
        (out/f"round-{n}.json").write_text(json.dumps(artifact,separators=(",",":"))+"\n")
        history.append(record)
        print(record, flush=True)
    eligible = [r for r in history[1:] if not r.get("rejected") and r["prior"][0]>=history[0]["prior"][0]]
    winner = max(eligible, key=rank) if eligible else None
    if winner:
        (out/"english_edit.json").write_bytes((out/f"round-{winner['round']}.json").read_bytes())
    content = "".join("\t".join(r)+"\n" for r in initial+mined)
    (out/"train.tsv").write_text(content)
    report = dict(per_split=["raw_correct","correct_offers","wrong_offers"], prior=len(prior),
                  dev=len(dev), controls=len(controls), history=history, selected=winner and winner["round"],
                  sha256=sha256(content.encode()).hexdigest())
    (out/"rounds.json").write_text(json.dumps(report,indent=2)+"\n")
    print("Selected", winner, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    train(parser.parse_args().out)
