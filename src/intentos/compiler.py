"""A conservative reference compiler and a replaceable scope inference interface."""
import re
from typing import Protocol

from .types import Context, EditAction, EditProposal, Intent, ReviewBasis, Scope


class EditProvider(Protocol):
    def predict_edit(self, clause: str) -> bool | None: ...


class ScopeProvider(Protocol):
    def predict(self, text: str, context: Context) -> Scope: ...


CUES = {
    Scope.TASK: r"\b(this (task|change|patch|time)|just (this once|for now)|for now)\b",
    Scope.PROJECT: r"\b(this (repo(sitory)?|project)|project[- ]wide|repo[- ]wide)\b",
    Scope.DOMAIN: r"\b(algorithm (tasks|submissions)|coding challenges)\b",
    Scope.GLOBAL: r"\b(all (projects|repos)|every (project|repo)|globally|across repositories)\b",
}


class ExplicitScope:
    def predict(self, text: str, context: Context) -> Scope:
        matches = [scope for scope, cue in CUES.items() if re.fullmatch(r"(?:(?:for|in|on|across) )?" + cue, text.strip(), re.I)]
        return matches[0] if len(matches) == 1 else Scope.UNKNOWN


# Match the entire instruction body. An extra condition or second clause must not
# silently disappear when lowering a sentence into a persistent rule.
ACTION = re.compile(
    r"(?:please )?(?P<verb>do not (?:edit|change|touch)|don't (?:edit|change|touch)|"
    r"leave|keep|allow (?:editing|changes to)|you (?:may|can) (?:edit|change|update)) "
    r"(?:the )?(?P<object>tests?|test files|documentation|docs)"
    r"(?P<ending> alone| unchanged| untouched)?", re.I
)
JOIN = re.compile(r"(?:,\s*|\s+)(?:and|but)\s+")
CLARIFY_ACTIONS = "Please restate both file-edit preferences and the scope they share."


def _edit_action(text: str) -> EditAction | None:
    match = ACTION.fullmatch(text)
    if match is None:
        return None
    verb = match["verb"]
    if (verb in {"leave", "keep"}) != bool(match["ending"]):
        return None
    return EditAction(key="tests.edit" if match["object"].startswith("test") else "docs.edit",
                      value=verb.startswith(("allow", "you ")))


TARGET = re.compile(r"\b(?:test files|tests?|documentation|docs)\b")
# Keep conditions, mixed scopes, non-edit operations and negation traps out of
# the classifier. A review prompt must never drop an unsupported second action.
UNSAFE = re.compile(
    r"\b(?:if|unless|when|while|until|except|after|before|provided|assuming|once|"
    r"maybe|perhaps|possibly|probably|might|may be(?! (?:edited|changed|modified|updated|revised|adjusted|touched|altered|rewritten|amended)\b)|could|whether|or|nor|and|but|otherwise|"
    r"as long as|so long as|on condition|contingent|pending|subject to|dependent on|upon|"
    r"opposed|oppose|against|concerned|concerns|worried|worry|uneasy|disagree|disapprove|"
    r"task|patch|repo|repository|project|domain|global|always|sometimes|today|yesterday|"
    r"run|build|delete|remove|add|read(?![ -]only)|publish|execute|rename|move|review|check|"
    r"view|inspect|show|fix|create|write|install|deploy|browse|skip|open(?! (?:for|to) )|code|config|source|readme|"
    r"forget|unsure|said|saying|say|assume|asked|think|thought|told|decided|know|wonder|"
    r"was|were|used to|need to change|have to change|already|previously|earlier|"
    r"you made|we made|you did|we did|have made|had made|did make|turned out|"
    r"nothing (?:prevents|stops|prohibits)|no reason to|not object|not opposed|"
    r"recall|remember|stand in (?:the|your) way|(?:i|we|you|they|he|she) kept|glad we|glad you|"
    r"withdrawing|withdraw|revoking|revoke|tell me|explain why)\b"
)
NEGATION = re.compile(r"\b(?:not|never|no|cannot|avoid|without|forbid)\b|n't\b")
# Allow a single negative cue only when its expected direction is unambiguous.
POSITIVE_IDIOM = re.compile(
    r"(?:i (?:don't|wouldn't) mind |(?:i have )?no (?:objections?|problem) (?:with|to) |"
    r"(?:please )?(?:don't|do not) hesitate to )"
)
NEGATIVE_EDIT = re.compile(
    r"\b(?:edits?|changes?|modify|modifications?|modifying|update|updates|touch|touching|"
    r"alter|revise|editing|changing|editable|adjust|tweak|revising|revised|updated|updating|edited|"
    r"modified|changed|touched|fair game|permitted|allowed|authorized)\b"
)
# A file description can have high positive sentiment without offering an edit.
# Require lexical evidence for the operation, independently of the predicted label.
EDIT_EVIDENCE = re.compile(
    r"\b(?:edit(?:s|ed|ing|able)?|chang(?:e|es|ed|ing)|modif(?:y|ying|ied|ications?)|"
    r"updat(?:e|es|ed|ing)|touch(?:ed|ing)?|revis(?:e|ed|ing|ions?)|tweak(?:s|ed|ing)?|"
    r"alter(?:ations?|ed|ing)?|adjust(?:ments?|ed|ing)?|amend(?:ments?|ed|ing)?|"
    r"rewrit(?:e|ing|ten)|rework(?:ed|ing)?|fair game|hands off|off limits|out of bounds|"
    r"frozen|locked|immutable|protected|read only|alone|as is|as found|as it is|as they are|"
    r"unchanged|unmodified|untouched|intact|original (?:state|form)|current state|"
    r"keep away|stay away|steer clear|mess with)\b"
)
EXCEPTION = re.compile(r" unless i (?:explicitly|specifically) (?:ask|request it|ask you to)$")


def normalize_target(text: str) -> str:
    clause = TARGET.sub("files", text).replace("-", " ")
    return re.sub(r"\bfiles is\b", "files are", clause)


def feedback_clause(text: str) -> str | None:
    """Show a reviewable sample for one clause. Never infer the training label."""
    text = text.lower().replace("’", "'").strip().rstrip(".!")
    if "," in text:
        cue, text = text.split(",", 1)
        if not any(re.fullmatch(r"(?:(?:for|in|on|across) )?" + pattern, cue.strip())
                   for pattern in CUES.values()):
            return None
    body = text.strip()
    if (EXCEPTION.search(body) or len(body) > 160 or not re.fullmatch(r"[a-z]+(?:[ '-][a-z]+)*", body)
            or JOIN.search(body) or len(TARGET.findall(body)) != 1):
        return None
    clause = normalize_target(body)
    return clause if len(re.findall(r"\bfiles\b", clause)) == 1 else None


def _suggest_edit(text: str, provider: EditProvider) -> EditAction | None:
    if (len(text) > 160 or not re.fullmatch(r"[a-z]+(?:[ '-][a-z]+)*", text)
            or UNSAFE.search(text) or re.match(r"(?:can|is|are|do i|do we|did|will|should|may|how|why|what|who|would) ", text)):
        return None
    targets = TARGET.findall(text)
    if len(targets) != 1:
        return None
    clause = normalize_target(text)
    if not EDIT_EVIDENCE.search(clause) or re.search(r"\b(?:has|have|had) (?:already )?been\b", clause):
        return None
    negatives = NEGATION.findall(clause)
    if len(negatives) > 1:
        return None
    if negatives and (not NEGATIVE_EDIT.search(clause) or
                      re.search(r"\b(?:not|never) (?:off limits|forbidden|prohibited|restricted|banned|necessary|required|needed|obliged)\b", clause)):
        return None
    value = provider.predict_edit(clause)
    if value is None or (negatives and value != bool(POSITIVE_IDIOM.match(clause))):
        return None
    return EditAction(key="tests.edit" if targets[0].startswith("test") else "docs.edit", value=value)


SCOPE_QUESTION = "Should this apply to this task, this project, this domain, or all projects?"
REPLY_SCOPES = {scope.value: scope for scope in Scope if scope != Scope.UNKNOWN}
REPLY_SCOPES.update(dict.fromkeys(("this domain", "for this domain", "in this domain"), Scope.DOMAIN))


def _reply_cue(reply: str) -> str:
    cue = reply.lower().rstrip(".!").strip()
    qualified = re.fullmatch(r"(?:just |only )?(this (?:task|patch|change|repo|repository|project|domain))(?: only)?", cue)
    return qualified[1] if qualified else cue


# Full matches keep conditions intact. No evidence is inferred from user text.
_CONDITIONAL = re.compile(
    r"(?:(?P<scope>(?:in|for) this (?:project|repo|repository)),\s*)?"
    r"(?:please )?(?:do not|don't|never) (?:change|edit|modify|touch|update) "
    r"(?:(?:the|my) )?(?P<target>tests?|test files|docs|documentation) unless "
    r"(?P<fact>(?:the )?(?:(?:existing|current) )?implementation is broken|(?:the )?tests (?:are failing|fail))"
    r",? (?:and |but )?(?:even then )?(?:ask me first|get my approval first|ask for my approval first)"
)
_REFERENCE = re.compile(
    r"(?:(?P<prefix>for this (?:task|patch)(?: only)?),\s*)?"
    r"(?P<verb>you (?:may|can)|do not|don't|never) (?:edit|modify|change|update|touch) them"
    r"(?P<suffix> for this (?:task|patch)(?: only)?| just this once)?"
)
_PROJECT_DENIAL = re.compile(
    r"(?:please )?(?:never|don't|do not) (?:change|edit|modify|touch|update) "
    r"(?:(?:the|my) )?(?P<target>tests?|test files|docs|documentation) in this (?:project|repo|repository)"
)


def reference_value(text: str) -> bool | None:
    match = _REFERENCE.fullmatch(text.lower().replace("’", "'").strip().rstrip(".!"))
    if match and bool(match["prefix"]) != bool(match["suffix"]):
        return match["verb"].startswith("you ")
    return None


def _project_review(raw, context, reply):
    normalized = raw.lower().replace("’", "'").rstrip(".!")
    guarded = _CONDITIONAL.fullmatch(normalized)
    match = guarded or _PROJECT_DENIAL.fullmatch(normalized)
    if not match:
        return None
    implicit = guarded and not guarded["scope"]
    if implicit and (not reply or _reply_cue(reply) not in
                     {"project", "this project", "this repo", "this repository", "in this project", "for this project"}):
        return Intent(source=raw, question="Should this conditional prohibition apply to this project?",
                      accepts_scope_reply=True)
    if not implicit and reply is not None:
        return Intent(source=raw, question="The project scope was already specified.")
    basis = None
    if guarded:
        condition = "implementation_broken" if "implementation" in guarded["fact"] else "tests_failing"
        basis = ReviewBasis(condition=condition)
    key = "tests.edit" if match["target"].startswith("test") else "docs.edit"
    proposal = EditProposal(source=raw, context=context, scope=Scope.PROJECT,
                            actions=(EditAction(key=key, value=False),), scope_reply=reply,
                            requires_explicit_request=bool(guarded), basis=basis)
    return Intent(source=raw, scope=Scope.PROJECT, scope_reply=reply, proposal=proposal,
                  question="Confirm this project prohibition and any conditions on exceptions?")


def compile_intent(text: str, context: Context, provider: ScopeProvider,
                   *, scope_reply: str | None = None,
                   edit_provider: EditProvider | None = None) -> Intent:
    raw = text.strip()
    if not 0 < len(raw) <= 4096:
        raise ValueError("Feedback must contain 1 to 4096 characters.")
    reply = scope_reply.strip() if scope_reply is not None else None
    if reply is not None and not 0 < len(reply) <= 256:
        raise ValueError("A scope reply must contain 1 to 256 characters.")
    if edit_provider is not None:
        special = _project_review(raw, context, reply)
        if special:
            return special
    pieces = JOIN.split(raw.lower().replace("’", "'"))
    compound = len(pieces) > 1
    if "?" in raw:
        return Intent(source=raw, question=CLARIFY_ACTIONS if compound else
                      "Please state the edit permission as an instruction.")
    if compound and len(pieces) != 2:
        return Intent(source=raw, question=CLARIFY_ACTIONS)
    clauses = pieces[0].split(",")
    if len(clauses) > 2:
        return Intent(source=raw, question="Which files may change, and where should this apply?")
    bare_action = len(clauses) == 1
    # Keep the punctuation accepted by earlier single-action releases on retries.
    trim = " " if compound else " .!"
    bodies = [clauses[-1].strip(trim)]
    if compound:
        bodies.append(pieces[1].strip().rstrip(".!").rstrip())
    # This narrow exception means a project default that a later explicit task
    # permission can override. Other conditions continue to require clarification.
    exception = EXCEPTION.search(bodies[0]) if edit_provider and not compound else None
    if exception:
        body = bodies[0][:exception.start()]
        denial = _edit_action(body)
        if not denial or denial.value or bare_action:
            return Intent(source=raw, question="Please specify a project default denial and its exception.")
        bodies[0] = body
    parsed = []
    inferred = bool(exception)
    for body in bodies:
        action = _edit_action(body)
        if action is None and edit_provider is not None:
            action = _suggest_edit(body, edit_provider)
            inferred = True
        if action is None or (parsed and parsed[0].key == action.key):
            return Intent(source=raw, question=CLARIFY_ACTIONS if compound else
                          "Which files may change, and where should this apply?")
        parsed.append(action)
    fields = dict(source=raw, scope_reply=reply)
    # Pending model guesses are never exposed as actionable keys or rules.
    if not inferred:
        if compound:
            fields["actions"] = tuple(parsed)
        else:
            fields.update(parsed[0].model_dump())
    if reply is not None and not bare_action:
        return Intent(source=raw, question="Please restate the complete correction with its intended scope.")
    if bare_action and reply is None:
        return Intent(**fields, accepts_scope_reply=True, question=SCOPE_QUESTION)

    cue = _reply_cue(reply) if reply is not None else clauses[0].strip(trim)
    scope = ExplicitScope().predict(cue, context)
    pending_fields = fields if bare_action else {"source": raw}
    if scope == Scope.DOMAIN and context.domain != "algorithms":
        return Intent(**pending_fields, accepts_scope_reply=bare_action,
                      question="Which task domain does this preference refer to?")
    if bare_action and scope == Scope.UNKNOWN:
        scope = REPLY_SCOPES.get(cue, Scope.UNKNOWN)
    if scope == Scope.UNKNOWN:
        proposal = provider.predict(cue, context)
        question = SCOPE_QUESTION
        if proposal != Scope.UNKNOWN:
            question = f"My suggested scope is {proposal.value}. {SCOPE_QUESTION}"
        if not bare_action:
            question += " Restate the correction with the intended scope."
        return Intent(**pending_fields, accepts_scope_reply=bare_action,
                      suggested_scope=proposal if proposal != Scope.UNKNOWN else None, question=question)
    if inferred:
        if exception and scope != Scope.PROJECT:
            return Intent(source=raw, question="This exception needs an explicit project scope.")
        proposal = EditProposal(**fields, context=context, scope=scope, actions=tuple(parsed),
                                requires_explicit_request=bool(exception))
        return Intent(**fields, scope=scope, proposal=proposal,
                      question="Confirm the proposed edit permissions and their shared scope?")
    return Intent(**fields, scope=scope)
