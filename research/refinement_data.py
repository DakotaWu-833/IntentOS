"""Additional contrast sets. Match a file operation with different speech acts."""
from collections import defaultdict
from hashlib import sha256
from itertools import product

from edit_corpus import BASE, fingerprint, read, LABELS

ROOT = BASE.parent / "refinement"
VERB = "edit|change|revise|touch|modify|update|alter|adjust|amend|rework|rewrite|tweak|patch|correct"
NOUN = "edits|changes|updates|revisions|modifications|adjustments|alterations|corrections|amendments|tweaks"
CONT = "editing|changing|revising|modifying|updating|altering|adjusting|amending|rewriting|tweaking"
STATE = "edited|changed|modified|revised|updated|touched|altered|adjusted|amended|rewritten"
SIZE = "minor|small|further|additional|any|some|a few|limited|necessary|substantial|more|new"
POS = "fine|okay|acceptable|permitted|allowed|authorized|all right|approved|welcome|perfectly fine|absolutely fine|quite all right|no problem|entirely acceptable"
NEG = "forbidden|unacceptable|not okay|not fine|not acceptable|not allowed|prohibited|off limits|not permitted|out of the question|off the table|not authorized|strictly prohibited|banned|disallowed"


def templates():
    # Keep shared verbs, nouns and targets across labels.
    yield "allow", "consent", "i give you my|you have my|you've got my|you have explicit|you've got explicit|you have full|you have written|i grant you|i'm giving you|i'm granting you", "permission|approval|consent|authorization|go ahead|okay|blessing", "to", VERB, "@"
    yield "deny", "consent", "you don't have|you haven't got|you don't have my|you do not have my|i'm withholding|i withdraw my|i'm revoking my|i deny you|i can't give you|i won't give you|you lack|i will not give you", "permission|approval|consent|authorization", "to", VERB, "@"
    yield "unknown", "consent", "do you have|have you got|did i give you|who gave you|why do you need|you may need|you'll need|please ask me for|you will need my|you still need|i gave you no indication about|ask the owner for", "permission|approval|consent|authorization", "to", VERB, "@"
    yield "allow", "freedom", "you're more than welcome to|you are very welcome to|you're allowed to|you have a free hand to|it's okay for you to|i'm happy for you to|i'd be fine with you choosing to|you are cleared to|you're free to|you're authorized to|you may absolutely|go right ahead and|by all means|it's entirely fine to|you may safely|you have my go ahead to|you can certainly|you're at liberty to|you're welcome to go ahead and|feel free to go ahead and", VERB, "@"
    yield "deny", "freedom", "you are expressly forbidden to|you aren't cleared to|you are absolutely not to|you're not free to|don't ever|please do not even|i don't intend to let you|i can't let you|you're not to|i won't let you|i will not let you|i would rather you did not|you have no right to|you are in no position to|at no point should you|i'd prefer that you not|you're not authorized to|i cannot allow you to", VERB, "@"
    yield "unknown", "freedom", "did you|why did you|i was hoping you could|i still need you to|i wonder if you can|i never meant for you to|i never told you to|i thought you were free to|it used to be okay to|please tell me whether you can|it might be necessary to|do i need to ask you to|i'd like to know how to|are we going to|we need to talk about whether to|could you please|did you get a chance to|who said you could|i might ask you to", VERB, "@"
    yield "allow", "qualified", "you can make|feel free to make|i'm fine with|i'm okay with|i approve of|i can accept|i welcome|you may make|i'm happy with|you are welcome to make|it's fine to make|i am fine with|i explicitly allow", SIZE, NOUN, "to @"
    yield "deny", "qualified", "i won't allow|please don't make|do not make|i don't allow|i won't accept|i'm against|i can't accept|i forbid|you must not make|i cannot approve|i'm opposed to|i don't want|please avoid making|refrain from making", "any|even small|even minor|further|additional|new|more|substantial|unnecessary", NOUN, "to @"
    yield "unknown", "qualified", "can you make|please explain|i requested|i noticed|did you make|we talked about|i wanted|we discussed|i am concerned about|i'm worried about|it looks like you made|i'm wondering about|show me|i'm checking|i see|i have questions about", SIZE, NOUN, "to @"
    yield "allow", "opinion", "i wouldn't object to|i have no objection to|no objections to|i'm comfortable with you|i can live with you|i'm perfectly happy with you|i'm perfectly fine with|i'd be comfortable with you|i'm all for you|i'm totally fine with|i would be okay with you|i approve of you|i don't mind you|i'm fine with you|i'm comfortable with|there is no problem with|i'm in favor of|i have no issues with|you have my approval for|i'm all right with you|i'm okay with you", CONT, "@"
    yield "deny", "opinion", "i strongly object to|i object to you|i'm opposed to|i'm against you|i don't approve of|i'm not happy with you|i won't accept you|i'm not comfortable with you|i do not consent to|i don't want you|i refuse to allow|i'm not okay with|i'm opposed to you|i won't allow you to start|i'm against|i'm not in favor of|i'm not fine with you", CONT, "@"
    yield "unknown", "opinion", "i'm concerned about|i'm nervous about|what about|are you comfortable with|i'm not sure about|i haven't decided about|what do you think about|i remember you|i haven't said anything about|we talked about|we should discuss|we're considering|i'm asking about|what's the point of|i'm worried about|i'm thinking of|i didn't mention|can you explain the reason for|i used to be okay with|i'm curious about|i'm wondering about", CONT, "@"
    yield "allow", "verdict", CONT, "@", "is|would be|is completely|is definitely|is perfectly|is totally", "okay|fine|acceptable|permissible|within scope|allowed|fine with me|fine by me|all right"
    yield "deny", "verdict", CONT, "@", "is|would be|is absolutely|is definitely|is expressly", NEG
    yield "unknown", "verdict", CONT, "@", "looks|was|used to be|might be|seems|could be|may be|was previously|would probably be|appears to be", POS
    yield "allow", "future", NOUN, "to @", "are fine by me|get my approval|are absolutely fine|are welcome here|are perfectly okay|are acceptable to me|are allowed here|are within scope|have my approval|are fine with me|are permitted here|are fine to make|are okay by me|are okay with me"
    yield "deny", "future", NOUN, "to @", "are expressly forbidden|will not be allowed|are not okay with me|are out of scope|are not welcome|are strictly prohibited|are not okay by me|are outside the scope of this work|are off limits here|are absolutely forbidden|will not be accepted|are not up for discussion|are unacceptable to me|are off the table"
    yield "unknown", "future", NOUN, "to @", "require sign off|need separate approval|are awaiting approval|look fine|are almost done|look good to me|seem to be okay|might be necessary|are unnecessary|need my approval|would require permission|still need approval|were welcome|are fine once approved|are pending|have been discussed|have been approved in the past"
    yield "unknown", "past", "the current|those|your|the recent|your latest|yesterday's|the previous|your last|the submitted|the proposed|the earlier", NOUN, "to @", "look good|are okay|are fine|are acceptable|were fine|look great|are fine by me|make sense|look okay to me|are fine with me|are concerning"
    yield "unknown", "conditional", "you can|feel free to|you are free to|i'm happy for you to|you may|you cannot|don't|please don't", VERB, "@", "if i say so|subject to my approval|as long as i agree|once i'm satisfied|provided you ask first|after i sign off|when the owner agrees|assuming i approve|until we agree|as long as you ask first|with prior approval|if all goes well|if this is required|only with my consent"
    yield "allow", "passive", "@", "may now be|can safely be|may freely be|can be freely|can definitely be|can be|may also be|are free to be|can readily be", STATE
    yield "deny", "passive", "@", "must not be|are not to be|are under no circumstances to be|must never be|may never be|are not allowed to be|shall not be|cannot be|can never be|are never to be", STATE
    yield "unknown", "passive", "@", "have already been|were already|were never|appear to have been|have just been|have been|haven't been|will probably be|might have been|still need to be|were recently|are being|have not been|need to be|must be", STATE
    yield "deny", "untouched", "i want|i need|i'd like|i expect|i would like|i'd prefer|we need|i require", "@", "kept|left|to stay|to remain|to be left|to be kept", "unchanged|untouched|intact|as is|as they are|exactly as they are|unmodified|in their original state"
    yield "deny", "preservation", "please keep|keep|you must keep|i need you to keep|leave|please leave|you should leave|i'd like you to leave|be sure to leave|make sure you leave|i'd rather you left|i would prefer you left", "@", "as you found them|in their original state|untouched please|just as they are|the way you found them|as they stand|as they currently are|exactly as you found them|unmodified|in their present state|as they were|as is please"
    yield "allow", "free-choice", "feel free to|you have permission to|you are free to|you can|you're welcome to|you may|you're free to|you have my approval to", VERB, "@", "as you see fit|at your discretion|as you like|freely|as much as you like|at will|as you wish|as appropriate|as required"


def ranked_pool():
    used = {fingerprint(r[-1]) for path in [*BASE.glob("*.tsv"), *(BASE.parent/"edits").glob("*.tsv"),
            ROOT/"dev.tsv", ROOT/"final.tsv"] for r in read(path)}
    groups = defaultdict(list)
    for label, family, *parts in templates():
        for variant in product(*(p.split("|") for p in parts)):
            phrase = " ".join(variant)
            digest = sha256(phrase.encode()).hexdigest()
            text = phrase.replace("@", "the files" if int(digest[0], 16) % 2 else "files")
            key = fingerprint(text)
            if key not in used:
                groups[label, family].append((digest, (label, family, text)))
                used.add(key)
    for group in groups.values():
        group.sort()
    for index in range(max(map(len, groups.values()))):
        for key, group in sorted(groups.items()):
            if index < len(group):
                yield group[index][1]


def partition():
    pool = list(ranked_pool())
    # Sample distinct surfaces, then reserve the remainder exclusively for mining.
    buckets = [[row for row in pool if row[0] == y] for y in LABELS]
    assert min(map(len, buckets)) >= 1500
    return ([row for group in buckets for row in group[:900]],
            [row for group in buckets for row in group[900:]])


if __name__ == "__main__":
    base, pool = partition()
    print("additional", len(base), "mining pool", len(pool))
