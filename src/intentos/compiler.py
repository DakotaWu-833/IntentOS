"""A conservative reference compiler and a replaceable scope inference interface."""
import re
from typing import Protocol

from .types import Context, Intent, Scope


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
    r"leave|keep|allow (?:editing|changes to)|you (?:may|can) (?:edit|change)) "
    r"(?:the )?(?P<object>tests?|test files|documentation|docs)"
    r"(?P<ending> alone| unchanged| untouched)?", re.I
)


SCOPE_QUESTION = "Should this apply to this task, this project, this domain, or all projects?"
REPLY_SCOPES = {scope.value: scope for scope in Scope if scope != Scope.UNKNOWN}
REPLY_SCOPES.update(dict.fromkeys(("this domain", "for this domain", "in this domain"), Scope.DOMAIN))


def _reply_cue(reply: str) -> str:
    cue = reply.lower().rstrip(".!").strip()
    qualified = re.fullmatch(r"(?:just |only )?(this (?:task|patch|change|repo|repository|project|domain))(?: only)?", cue)
    return qualified[1] if qualified else cue


def compile_intent(text: str, context: Context, provider: ScopeProvider,
                   *, scope_reply: str | None = None) -> Intent:
    raw = text.strip()
    if not 0 < len(raw) <= 4096:
        raise ValueError("Feedback must contain 1 to 4096 characters.")
    reply = scope_reply.strip() if scope_reply is not None else None
    if reply is not None and not 0 < len(reply) <= 256:
        raise ValueError("A scope reply must contain 1 to 256 characters.")
    parts = raw.lower().replace("’", "'").split(",")
    # Preserve the v0.2 scoped grammar when replaying a one-turn correction.
    punctuation = " .!?" if len(parts) == 2 else " .!"
    clauses = [part.strip(punctuation) for part in parts]
    action = ACTION.fullmatch(clauses[-1])
    if not action or len(clauses) > 2:
        return Intent(source=raw, question="Which files may change, and where should this apply?")
    verb = action["verb"]
    if (verb in {"leave", "keep"}) != bool(action["ending"]):
        return Intent(source=raw, question="Should the agent edit these files or preserve them?")
    bare_action = len(clauses) == 1
    if reply is not None and not bare_action:
        return Intent(source=raw, question="Please restate the complete correction with its intended scope.")
    fields = dict(source=raw, key="tests.edit" if action["object"].startswith("test") else "docs.edit",
                  value=verb.startswith(("allow", "you ")), scope_reply=reply)
    if bare_action and reply is None:
        return Intent(**fields, accepts_scope_reply=True, question=SCOPE_QUESTION)

    cue = _reply_cue(reply) if reply is not None else clauses[0]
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
    return Intent(**fields, scope=scope)
