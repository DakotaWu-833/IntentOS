"""Opt-in local correction experiments. The base model and rule store are read-only."""
from collections import Counter
from copy import copy
import re
from typing import Literal

from pydantic import Field, StrictBool, model_validator

from .compiler import ExplicitScope, compile_intent
from .edits import EnglishEditModel, LABELS
from .types import Context, ContractModel

_SAMPLE_CONTEXT = Context(project="evaluation", task="now", domain="algorithms")


class Sample(ContractModel):
    text: str = Field(min_length=1, max_length=160, pattern=r"^[a-z]+(?:[ '][a-z]+)*$")
    label: Literal["allow", "deny", "unknown"]
    consent: StrictBool

    @model_validator(mode="after")
    def approved(self):
        if not self.consent or self.text.split().count("files") != 1:
            raise ValueError("One reviewed clause with explicit opt-in is required.")
        return self


class Batch(ContractModel):
    samples: tuple[Sample, ...] = Field(min_length=1, max_length=24)


def key(text):
    return " ".join(w for w in re.findall("[a-z']+", text.lower()) if w not in {"the", "please", "kindly"})


def decision(model, clause):
    """Score the permission offered by the compiler, including abstention."""
    text = "For this task, " + re.sub(r"\bfiles\b", "tests", clause) + "."
    intent = compile_intent(text, _SAMPLE_CONTEXT, ExplicitScope(), edit_provider=model)
    if intent.proposal:
        return "allow" if intent.proposal.actions[0].value else "deny"
    if not intent.question and intent.key:
        return "allow" if intent.value else "deny"
    return "unknown"


def _steps(base, rows, common):
    # Copy-on-write sparse updates. Only learn local multiword features. Sharing
    # isolated words across all inputs causes unrelated permissions to flip.
    candidate = copy(base)
    candidate.weights = base.weights.copy()
    encoded = []
    for text, label in rows:
        counts = Counter(t for t in base.encode(text) if " " in t and t not in common)
        encoded.append((text, LABELS.index(label), counts))
    for epoch in range(1, 33):
        for text, label, counts in encoded:
            prob = candidate.scores(text)
            for token, count in counts.items():
                w = candidate.weights.get(token, (0., 0., 0.))
                candidate.weights[token] = [a + 0.16 * count * ((i == label) - prob[i])
                                             for i, a in enumerate(w)]
        if epoch in (2, 8, 16, 32):
            yield epoch, candidate


class LocalTrainer:
    """Replay bounded rounds for one caller. Nothing is retained between calls."""

    def __init__(self, model: EnglishEditModel, checks, *, reserved=()):
        self.base = model
        self.checks = tuple(checks)  # (normalized clause, label)
        if not self.checks:
            raise ValueError("Provide independent regression checks.")
        self.reserved = {key(t) for t, _ in self.checks} | {key(t) for t in reserved}
        frequency = Counter(token for t, _ in self.checks for token in set(model.encode(t)))
        self.common = {token for token, count in frequency.items() if count >= 12} | {"< files", "files >"}
        self.baseline = tuple(decision(model, t) for t, _ in self.checks)

    def replay(self, rounds: tuple[Batch, ...]):
        if not 1 <= len(rounds) <= 5:
            raise ValueError("Use one to five learning rounds.")
        model, reference = self.base, self.baseline
        seen, previous, reports = {}, [], []
        for batch in rounds:
            rows = []
            for sample in batch.samples:
                normalized = key(sample.text)
                if normalized in self.reserved:
                    raise ValueError("reserved")
                if normalized in seen:
                    if seen[normalized] != sample.label:
                        raise ValueError("conflict")
                    raise ValueError("duplicate")
                seen[normalized] = sample.label
                rows.append((sample.text, sample.label))
            before = [decision(model, t) for t, _ in rows]
            truth = [label for _, label in rows]
            old_count = sum(a == b for a,b in zip(before, truth))
            report = dict(round=len(reports)+1, samples=len(rows), before=old_count, after=old_count,
                          checks=len(reference), regressions=0, accepted=False, reason="no_gain",
                          predictions=[dict(before=b, after=b, expected=y) for b,y in zip(before, truth)])
            if old_count < len(rows):
                for epoch, trial in _steps(model, rows, self.common):
                    after = [decision(trial, t) for t, _ in rows]
                    report.update(epochs=epoch, after=sum(a == b for a,b in zip(after, truth)),
                                  predictions=[dict(before=b, after=a, expected=y)
                                               for b,a,y in zip(before, after, truth)])
                    if after != truth:
                        report["reason"] = "unresolved"
                        continue
                    tested = tuple(decision(trial, t) for t,_ in self.checks)
                    lost = sum(new != old and new != expected for new,old,(_,expected)
                               in zip(tested, reference, self.checks, strict=True))
                    lost += sum(decision(trial,t) != y for t,y in previous)
                    report.update(regressions=lost, reason="regression" if lost else "improved")
                    if lost == 0:
                        model, reference = trial, tested
                        report["accepted"] = True
                        previous.extend(rows)
                        break
            reports.append(report)
            if not report["accepted"]:
                break
        return model, reports
