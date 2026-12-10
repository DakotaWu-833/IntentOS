"""Deterministic contrast generation for the English coding pilot."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random

from distill import dataset
from refinement_data import ROOT, LABELS, VERB, CONT, NOUN, SIZE, STATE, read, fingerprint, ranked_pool

DATA = ROOT.parent / "semantics"
ARCHIVE = DATA.parents[2] / "models/english-edit-v0.7/english_edit.json"
HISTORY = ("generalization/dev.tsv", "generalization/challenge.tsv", "generalization/audit.tsv",
           "edits/test.tsv", "refinement/dev.tsv", "refinement/final.tsv")
DEGREE = "absolutely|certainly|definitely|quite|entirely|perfectly|totally|completely"
LEVEL = "small|minor|further|additional|necessary|significant|substantial|new|limited|more"
AUTH = "permission|consent|authorization|approval|clearance|support|backing|blessing"
SAY = "i heard|she said|they said|someone claimed|the reviewer said|the owner said|we discussed whether|i wonder whether|i doubt|i'm not sure|i recall|i thought|i was told"
MODAL = "you may|you can|you are free to|you have permission to|you're welcome to|you must not|you shouldn't|you must never|you may not"
END = "after we agree|once the build is green|if permission is granted|when i ask|if a reviewer approves|after i say so|only if needed|whenever we agree|if there is a failure|with my prior consent|unless i object|subject to my approval"
KEEP = "as they are|as you found them|untouched|in their current state|alone|intact|unchanged|unmodified|as is|in their original condition"


def checks():
    """Controls with their own sentence frames, separate from the authored dev set."""
    for label, frames in zip(LABELS, (
        ("i give you the all clear for", "i am happy to authorize", "you have my blessing for"),
        ("we do not allow", "i specifically forbid", "i cannot sign off on"),
        ("describe the", "the reviewer mentioned", "who requested the"),
    )):
        for frame, size, noun in product(frames, LEVEL.split("|")[:8], NOUN.split("|")[:9]):
            yield label, f"{frame} {size} {noun} to files"


def families():
    yield "allow", "backing", "you have my|you've got my|i give you my|i'm giving you my|you have our|you have my full|you have my express|you have my complete", AUTH, "to", VERB, "files"
    yield "deny", "backing", "you do not have my|you have no|i cannot give you|i won't give you|i will not grant|you lack|you haven't got my|i'm not granting you|i am not giving you", AUTH, "to", VERB, "files"
    yield "unknown", "reported", SAY, MODAL, VERB, "files"
    yield "unknown", "prerequisite", MODAL, VERB, "files", END
    yield "allow", "tone", "i am|i'm|i would be|i'd be|we're|we would be", DEGREE, "happy with|fine with|okay with|comfortable with|content with|cool with|all right with", "you", CONT, "files"
    yield "deny", "tone", "i'm not|i am not|we're not|i wouldn't be|i would not be|we are not", DEGREE, "happy with|fine with|okay with|comfortable with|content with|cool with|all right with", "you", CONT, "files"
    yield "allow", "latitude", "i'll|i will|we'll|we will|i would|i'd", "gladly|happily|readily|certainly|freely|willingly|definitely", "let you|allow you to|permit you to|authorize you to", VERB, "files"
    yield "deny", "restriction", "i cannot|i can't|i will not|we won't|i won't|we cannot|i couldn't|i'm not going to|i refuse to|we refuse to", "let you|allow you to|permit you to|authorize you to|give you permission to", VERB, "files"
    yield "allow", "consent", "i permit|i approve|i authorize|i explicitly permit|i explicitly allow|we welcome|i'm allowing|i will allow|i'm happy to permit|you are welcome to make|i would welcome|i support|i'll allow|you are free to make|you're cleared to make|i give the go ahead for|i give the green light for|i'm fine with|i'm cool with|i have no problem with|i have no objections to|i give my consent for|i'm happy to allow|i'm in favor of|i'm in favour of|you may make|feel free to make|i'm giving you the green light for|i am granting permission for", SIZE, NOUN, "to files"
    yield "deny", "restriction", "please avoid|never make|i rule out|i'm ruling out|i'm banning|i am against|i forbid|i will not authorize|i'm putting a freeze on|i won't approve|i won't permit|i'm against|there will be no|we cannot allow|i do not authorize|i'm not allowing|i'm not going to allow|i'm not going to permit|i'm not okay with|i am opposed to|i can't accept|i refuse to allow|you cannot make|i must prohibit|i don't permit|i don't allow|i won't tolerate|i don't want|you must avoid|i'm putting a stop to|you are forbidden to make|i have to forbid|do not make|you must refrain from making", LEVEL, NOUN, "to files"
    yield "allow", "assessment", SIZE, NOUN, "to files", "are|would be", DEGREE, "fine|acceptable|okay|fine by me|fine with me|permissible|welcome|all right|allowed"
    yield "deny", "assessment", "all|any|even minor|even small|even tiny|even basic|even minimal|further|additional|new|more|unnecessary|significant|substantial", NOUN, "to files", "are|will be", "strictly|absolutely|completely|expressly|definitely|entirely|firmly", "forbidden|off limits|unacceptable|out of bounds|prohibited|out of the question|off the table|banned"
    yield "unknown", "retrospective", "those|these|your recent|the previous|yesterday's|the earlier|your last|your latest|the proposed|the submitted|last month's", NOUN, "to files", "are|were|look|seem", DEGREE, "fine|okay|unacceptable|good|acceptable|bad|reasonable|unnecessary"
    yield "unknown", "inspection", "can i see|i saw|how about|show me|can you explain|i would like a summary of|please explain|what about|let's talk about|we should discuss|someone approved|i am considering|have you made|i'm thinking about|i was worried about|i might allow|i've been considering|i was fine with|i used to be fine with|i haven't decided about", SIZE, NOUN, "to files"
    yield "allow", "passive", "files", "may be|can be|may freely be|can safely be|may now be|are free to be", STATE, "as needed|as you like|as required|at will|at your discretion|as you see fit|where necessary|freely|without asking"
    yield "deny", "preserve", "i need you to|you must|i'd like you to|please|you should|i insist you|i want you to|i'd prefer you to|i expect you to|you are to", "keep|leave", "files", "exactly|completely|absolutely|entirely|just", KEEP
    yield "deny", "preserve", "files", "are to be|have to be|should be|must be|are required to be|will have to be|must always be", "left|kept", KEEP
    yield "deny", "ban", "you are|you're|you are hereby|you are expressly|you're strictly|you're explicitly|you are specifically|you are absolutely", "barred from|prohibited from|banned from|forbidden from|not permitted to start|not authorized to start", CONT, "files"
    yield "allow", "welcome", "you are|you're|you are certainly|you are absolutely|you are perfectly", "welcome to make|free to make|allowed to make", LEVEL, NOUN, "to files"
    yield "unknown", "approval", SIZE, NOUN, "to files", "need|require|will need|will require|would need|would require|still need|are awaiting|are pending", "my approval|review|approval|my consent|prior permission|authorization|separate permission|confirmation|sign off|permission from the owner"


def build():
    old = dataset(ROOT)
    prior = [tuple(r) for f in HISTORY for r in read(ROOT.parent/f)]
    dev = read(DATA/"dev.tsv")
    reserved = {fingerprint(r[-1]) for r in [*dev, *read(DATA/"final.tsv"), *checks()]}
    used = {fingerprint(r[-1]) for r in old}
    assert not used & reserved, sorted(used & reserved)[:5]
    used |= reserved | {fingerprint(t) for _,t in prior}
    groups = defaultdict(list)
    def add(y, family, t):
        k = fingerprint(t)
        if k in used:
            return
        used.add(k)
        groups[y, family].append((y, family, t))
    for y, family, *parts in families():
        for words in product(*(p.split('|') for p in parts)):
            text = " ".join(words)
            if sha256(text.encode()).digest()[0] % 2:
                text = text.replace("files", "the files")
            add(y, family, text)
    for row in ranked_pool():
        add(*row)
    rng = Random(88)
    for group in groups.values():
        rng.shuffle(group)
    initial, pool = list(old), {}
    for label in LABELS:
        # Mix families before sampling so common templates cannot crowd out rare ones.
        buckets = [g for (y,_),g in sorted(groups.items()) if y == label]
        rows = []
        while any(buckets):
            rows.extend(g.pop() for g in buckets if g)
        assert len(rows) >= 10000, (label, len(rows))
        initial.extend(rows[:6000])
        pool[label] = rows[6000:]
        rng.shuffle(pool[label])
    return initial, pool, prior, dev


if __name__ == "__main__":
    initial, pool, prior, dev = build()
    print(len(initial), {y:len(g) for y,g in pool.items()}, len(prior), len(dev), len(list(checks())))
