"""Reproducible English clause augmentation. No access to user sessions."""
import hashlib
import itertools
import json
import re
from collections import Counter
from pathlib import Path

from generalization_replay import ROOT, read
from intentos.edits import LABELS

BASE = ROOT / "generalization"
VERBS = "edit|change|modify|update|revise|adjust|touch|alter|tweak|amend|rewrite|rework|patch"
GERUNDS = "editing|changing|modifying|updating|revising|adjusting|touching|altering|tweaking|amending|rewriting"
CHANGES = "edits|changes|updates|revisions|modifications|adjustments|alterations|amendments|corrections"
PASSIVE = "edited|changed|modified|updated|revised|adjusted|touched|altered|rewritten|amended"
OK = "fine|okay|ok|acceptable|permitted|allowed|welcome|all right|authorized|approved|perfectly fine|absolutely fine|fine with me|fine by me|perfectly acceptable"
BAN = "forbidden|prohibited|not allowed|not permitted|not acceptable|not okay|not authorized|not fine|out of bounds|off limits|out of the question|off the table|banned|disallowed"
OTHER = "run|read|inspect|browse|review|check|open|view|list|download|compare|locate|scan|discuss|print|summarize|search|publish|build|remove|delete|rename|move|create"
KEEP = "alone|as is|unchanged|untouched|intact|as they are|exactly as they are|just as they are|in place|in their current state|in their original form|unmodified|the way they are"


def families():
    yield "allow", "permission", "you may|you can|you are free to|you're free to|you're welcome to|you are welcome to|you have my permission to|i give you permission to|you have permission to|you are allowed to|you're allowed to|you are authorized to|you have the green light to|you have my blessing to|you're good to|it's safe to|i authorize you to|feel free to|please feel free to|go ahead and|you may go ahead and|you can go ahead and|it's up to you to", VERBS, "@"
    yield "allow", "short-permission", "you can|you may|feel free to|you are free to|you are welcome to|you have permission to", VERBS, "@"
    yield "allow", "approval", GERUNDS, "@", "is", OK
    yield "allow", "approval-noun", CHANGES, "to @ are", OK
    yield "allow", "approval-verb", "it's|it is|i think it's", OK, "to", VERBS, "@"
    yield "allow", "approval-personal", "i'm fine with|i'm okay with|i'm comfortable with|i don't mind|i have no objection to|i have no problem with|i'm happy with|i'm good with|i'm all for|i approve of|i'm fine with you|i'm happy with you|i don't mind you|i have no objection to you|no problem with|no objections to|i wouldn't mind you", GERUNDS, "@"
    yield "allow", "approval-personal-noun", "i approve|i allow|i welcome|i'm fine with|i'm happy with|i have no objections to|go ahead with|you have my approval for|i'm okay with|i don't mind|i'm comfortable with", CHANGES, "to @"
    yield "allow", "discretion", "don't hesitate to|do not hesitate to|you can freely|you may freely|you have my approval to|i'm happy for you to|you have the go ahead to|it's your call whether to|you have the freedom to|i'd be happy for you to", VERBS, "@"
    yield "allow", "make", "feel free to|you are allowed to|you may|you can|go ahead and|you're welcome to|you have permission to|it's fine to|it's okay to|i'm happy for you to", "make", CHANGES, "to @"
    yield "allow", "passive", "@", "can be|may be|can freely be|can also be|are allowed to be|are free to be", PASSIVE
    yield "allow", "status", "@ are", "fair game|editable|open for edits|open for changes|open to edits|open to changes|fair game for edits|available for edits|open for revision|fair game for changes|open for editing|fair game for updates|fair game for modifications|open to modification|okay to edit|fine to edit|okay to touch|fine to change|yours to change|yours to edit|safe to edit|within scope for edits"
    yield "deny", "ban", "please do not|please don't|do not|don't|you may not|you must not|you mustn't|you can't|you cannot|you should not|you shouldn't|you are not allowed to|you're not allowed to|you aren't allowed to|you're not authorized to|you are forbidden to|you are not permitted to|please never|never|i don't want you to|i'd prefer you not to|i would rather you didn't|i'd rather you didn't|i can't let you|under no circumstances may you|i forbid you to", VERBS, "@"
    yield "deny", "emphatic", "never|don't|do not|please do not|you must not|you cannot", VERBS, "@", "under any circumstances|please|in any way|at all|without exception"
    yield "deny", "ban-passive", "@", "cannot be|should not be|must not be|may not be|can't be|must never be|are not to be|are never to be|shouldn't be|are not allowed to be|are not meant to be", PASSIVE
    yield "deny", "ban-noun", CHANGES, "to @ are", BAN
    yield "deny", "ban-gerund", GERUNDS, "@ is", BAN
    yield "deny", "ban-personal", "avoid|please avoid|please refrain from|i forbid|refrain from|please stop|i'm against|i'm not okay with|i'm not comfortable with|i object to|i don't approve of|i prohibit|stay away from|i'm not fine with you|i don't want you", GERUNDS, "@"
    yield "deny", "ban-make", "no|absolutely no|please make no|don't make|make no|there must be no|do not make any|i don't want any|i won't allow|please don't make any|you must not make|there should not be any|i forbid|i prohibit|don't make any|i won't accept", CHANGES, "to @"
    yield "deny", "keep", "leave|please leave|keep|please keep|you must leave|i want you to leave|i'd like you to leave|make sure you leave|i need you to leave|kindly leave|you should leave|you must keep|i want you to keep|i'd prefer you to keep", "@", KEEP
    yield "deny", "preserve", "@", "must remain|must stay|should stay|should remain|need to remain|need to stay|are to remain|are to stay|have to stay|shall remain|must be left|should be left|are to be left|need to be left", "unchanged|untouched|intact|as they are|exactly as they are|as is|unmodified|frozen"
    yield "deny", "status-ban", "@ are", "off limits|out of bounds|not fair game|strictly off limits|completely off limits|off limits for edits|off limits for changes|read only|read-only|immutable|frozen|protected|locked|not editable|hands off|closed to changes|not open for edits|not to be touched|off the table|protected from edits|protected from changes"
    yield "deny", "distance", "hands off|keep your hands off|please keep your hands off|stay away from|please stay away from|steer clear of|please steer clear of|don't mess with|don't go near|keep away from", "@"
    yield "unknown", "other", "please|please don't|you can|you may|don't|feel free to|you're welcome to|can you|could you|do not|we should|make sure you|you are free to|go ahead and|it's fine to|it's okay to|i need you to|don't forget to|remember to|be sure to|i want you to", OTHER, "@"
    yield "unknown", "other-qualified", "you can freely|you can also|please don't|you are free to|you may freely|it's okay to|go ahead and|you may also|feel free to", "skip|browse|execute|list|examine|inspect|run|open|view|archive|read|download|look at|review|scan|print|check", "@"
    yield "unknown", "question", "can i|can we|should i|should we|could you|would you|may i|are we allowed to|do you want to|do i have to|why did you|did you|did i say you could|when can we|is it ok to|is it okay to|how can i|do you have permission to|are you allowed to|is it fine to|is it safe to", VERBS, "@"
    yield "unknown", "request", "please|please go and|i need you to|you need to|you must|remember to|don't forget to|make sure to|i'd like you to|you should|we need to|we have to|you'll need to|it is necessary to|i want you to", VERBS, "@"
    yield "unknown", "hedge", "i never said you could|i didn't say you could|i don't know if you can|i'm not sure you should|i'm not sure whether to|maybe we can|we might|we may need to|we could|you might have to|i didn't ask you to|you used to be able to|i'm not saying you can't|i thought you could|i was told to|maybe don't|i don't know whether to|we could possibly", VERBS, "@"
    yield "unknown", "condition", "you may|you can|feel free to|don't|do not|you are free to", VERBS, "@", "if needed|if necessary|only if i agree|unless i approve|if the build passes|after approval|when approved|provided i agree|unless i say otherwise|once approved|if you have to|but only after review"
    yield "unknown", "description", "@", "look fine|look good|seem fine|are fine|are okay|are good|are missing|need work|need an update|need to change|are ready|have changed|have been updated|were changed|were edited|were off limits|may be fine|are failing|are important|were editable|are outdated|are out of date|look great|are fine as is|are fine as they are|are broken|are incomplete|have been modified|are almost done|have not changed|are insufficient|look wrong|are now ready"
    yield "unknown", "reported", "i never said|i thought|i'm not sure|it seems|i was told|i assumed|i heard|maybe|perhaps|do you think|are you sure|please confirm|check whether|i wonder if|i'm not saying|i can't tell if|apparently", "@", "are editable|are off limits|are fair game|are read only|can be changed|are okay to edit|can be modified|must remain untouched"
    yield "unknown", "uncertain", CHANGES, "to @", "might be fine|may be fine|may be allowed|could be okay|were fine|were not allowed|are missing|are needed|are required|are fine if needed|are okay after review|might be allowed|have already been made|have been reverted|would be useful"


def fingerprint(text):
    return " ".join(w for w in re.findall("[a-z']+", text.lower()) if w not in {"the", "please", "kindly"})


def corpus():
    # Exclude exact and lightly reworded evaluation examples before sampling.
    reserved = {fingerprint(t) for path in [BASE/"dev.tsv", BASE/"challenge.tsv",
                ROOT/"edits/dev.tsv", ROOT/"edits/test.tsv"] for _, t in read(path)}
    original = read(ROOT / "edits/train.tsv")
    prior = {fingerprint(t) for _, t in original}
    candidates = {}
    for label, family, *parts in families():
        for variant in itertools.product(*(part.split("|") for part in parts)):
            clause = " ".join(variant).replace("@", "files")
            key = fingerprint(clause)
            if key in reserved or key in prior:
                continue
            if key in candidates and candidates[key][0] != label:
                raise ValueError(f"Conflicting labels for {key}")
            candidates[key] = (label, family, clause)
    # Some v0.5 seeds already have article variants in the old diagnostic set.
    # Preserve their original exposure, excluding near matches to both new splits.
    fresh = {fingerprint(t) for file in ("dev.tsv", "challenge.tsv") for _,t in read(BASE / file)}
    rows = [(label, "original", text) for label, text in original if fingerprint(text) not in fresh]
    # Interleave families to avoid letting the largest product dominate.
    def rank(s):
        return hashlib.sha256(s.encode()).hexdigest()
    for label in LABELS:
        buckets = {}
        for key, (kind, family, text) in sorted(candidates.items(), key=lambda entry: rank(entry[0])):
            if kind == label:
                target = "the files" if int(rank(key)[-1], 16) % 2 else "files"
                buckets.setdefault(family, []).append(text.replace("files", target))
        count = 800 - sum(r[0] == label for r in rows)
        picked = [(label, family, group[i]) for i in range(max(map(len, buckets.values())))
                  for family, group in sorted(buckets.items()) if i < len(group)][:count]
        assert len(picked) == count
        rows.extend(picked)
    assert len({t for _, _, t in rows}) == len(rows) == 2400
    assert not fresh.intersection(fingerprint(t) for _, _, t in rows)
    return rows


if __name__ == "__main__":
    rows = corpus()
    print(json.dumps(Counter(family for _, family, _ in rows), indent=2))
    (BASE / "train.tsv").write_text("".join(f"{label}\t{family}\t{text}\n" for label, family, text in rows))
