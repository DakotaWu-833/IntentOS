"""Train Mandarin edit permissions with deterministic class-balanced hard-example mining."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random

from intentos.chinese import LABELS, REVIEW_PATTERNS, features, parts
from intentos.edits import probabilities

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/chinese"
VERBS = ("改", "修改", "改动", "编辑", "调整", "更改", "更新", "碰", "动")
CORE = {
    "allow": ("我允许你{}X", "我同意{}X", "你可以直接{}X", "允许按需{}X", "许可你{}X", "X允许{}", "X可以按需{}", "请直接{}X", "X可以{}", "可以{}X", "可按需{}X", "准许{}X"),
    "deny": ("我不允许{}X", "请不要{}X", "禁止你{}X", "不能{}X", "不得再{}X", "不准直接{}X", "请勿{}X", "请先别{}X", "X禁止{}", "X不能{}", "X不可{}", "不许{}X"),
    "unknown": ("你要{}X吗", "听说可以{}X", "我忘了谁能{}X", "假如失败就{}X", "谁想{}X", "不确定是否允许{}X", "据说不许{}X", "之前没有{}X", "也许需要{}X", "讨论过要{}X", "为什么不能{}X", "我在看怎么{}X"),
}
ADDITIONAL = {
    "allow": ("你可以{}X", "我准许你{}X", "我许可你直接{}X", "我不反对你{}X", "我不反对你直接{}X", "你{}X没问题", "{}X没问题", "{}X我没意见", "X随你{}", "X尽管{}吧", "X放开{}吧", "X放手{}吧", "X可直接{}", "X允许按需{}", "你可按需{}X", "X可以直接{}", "准许你{}X"),
    "deny": ("先别{}X", "暂时别{}X", "X先不要{}", "X一律不{}", "X保持原样别{}", "X谁也不要{}", "X谁都不许{}", "X一律禁止{}", "X都不能{}", "X请先别{}", "X不可以{}", "我不准你{}X", "请先别{}X", "X先别{}", "禁止直接{}X"),
    "unknown": ("你说过可以{}X吗", "谁说X谁也不许{}", "有人说X随你{}", "X放开{}吧是原话", "是不是{}X也没问题", "如果负责人同意就{}X", "X随你{}这一说法对吗", "我不记得说过别{}X", "别把讨论当作许可去{}X", "昨天是否{}X了", "据说X一律不{}", "是否能保留X暂时别{}", "不能断言X可直接{}", "没说不允许{}X", "你{}X的理由是什么"),
}


def read_cases(split):
    return [line.split("\t") for line in (DATA / f"{split}.tsv").read_text(encoding="utf-8").splitlines()]


def datasets():
    reserved = {parts(text)[2] for split in ("eval", "dev", "audit") for _, _, _, text in read_cases(split)}
    used = set(reserved)

    def expand(frames):
        rows = []
        for label, templates in frames.items():
            for frame, verb in product(templates, VERBS):
                body = frame.format(verb)
                if body not in used:
                    rows.append((body, label))
                    used.add(body)
        return rows

    core = expand(CORE)
    pool = expand(ADDITIONAL)
    for front, tail in product(("请", "", "先"), ("不变", "原样")):
        for verb in ("保持", "保留"):
            for body in (front + verb + "X" + tail, "X" + front + verb + tail):
                if body not in used:
                    pool.append((body, "deny"))
                    used.add(body)
    return core, pool


def corpus():
    core, pool = datasets()
    return core + pool


def fit(rows):
    weights = {}
    rng = Random(91)
    examples = [(features(body), label) for body, label in sorted(rows)]
    for epoch in range(22):
        rng.shuffle(examples)
        rate = 0.075 / (1 + epoch / 10)
        for tokens, label in examples:
            scores = probabilities(weights, tokens)
            delta = [rate * ((label == expected) - value) for expected, value in zip(LABELS, scores)]
            for token in tokens:
                entry = weights.setdefault(token, [0.0] * len(LABELS))
                for index, change in enumerate(delta):
                    entry[index] += change
    return {key: [round(value, 6) for value in vector] for key, vector in sorted(weights.items())}


def metrics(weights, cases):
    correct = wrong = raw = 0
    for label, expected_scope, expected_target, text in cases:
        scope, target, body = parts(text)
        scores = probabilities(weights, features(body))
        guess = LABELS[scores.index(max(scores))]
        raw += guess == label
        pattern = REVIEW_PATTERNS.get(guess)
        if scope and target and pattern and pattern.fullmatch(body) and max(scores) >= 0.82:
            matches = (guess, scope.value, target) == (label, expected_scope, expected_target)
            correct += matches
            wrong += not matches
    return {"raw_correct": raw, "correct_offers": correct, "wrong_offers": wrong}


def train(out):
    out.mkdir(parents=True, exist_ok=True)
    rows, pool = datasets()
    development = read_cases("dev")
    prior = read_cases("eval")
    history = []
    best = None
    for iteration in range(5):
        weights = fit(rows)
        dev = metrics(weights, development)
        old = metrics(weights, prior)
        model = {"threshold": 0.82, "weights": weights}
        history.append({"round": iteration, "examples": len(rows), "classes": dict(Counter(y for _, y in rows)),
                        "dev": dev, "previous": old})
        rank = (dev["correct_offers"], dev["raw_correct"], old["correct_offers"], -len(weights), -iteration)
        if not (dev["wrong_offers"] or old["wrong_offers"]) and (best is None or rank > best[0]):
            best = rank, iteration, model
        if iteration < 4:
            selected = []
            for index, label in enumerate(LABELS):
                group = [row for row in pool if row[1] == label]
                group.sort(key=lambda row: (probabilities(weights, features(row[0]))[index], row[0]))
                selected.extend(group[:25])
            chosen = set(selected)
            pool = [row for row in pool if row not in chosen]
            rows.extend(selected)
    if best is None:
        raise ValueError("No candidate qualified on development and historical cases.")
    _, winner, model = best
    model_bytes = (json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    (out / "chinese_edit.json").write_bytes(model_bytes)
    report = {"selected": winner, "sha256": sha256(model_bytes).hexdigest(), "rounds": history}
    (out / "chinese-rounds.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    print(json.dumps(train(parser.parse_args().out), indent=2))
