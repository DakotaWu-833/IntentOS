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


def compile_intent(text: str, context: Context, provider: ScopeProvider) -> Intent:
    raw = text.strip()
    if not 0 < len(raw) <= 4096:
        raise ValueError("Feedback must contain 1 to 4096 characters.")
    clauses = [part.strip(" .!?") for part in raw.lower().replace("’", "'").split(",")]
    action = ACTION.fullmatch(clauses[-1])
    if not action or len(clauses) != 2:
        return Intent(source=raw, question="Which files may change, and where should this apply?")
    verb = action["verb"]
    if (verb in {"leave", "keep"}) != bool(action["ending"]):
        return Intent(source=raw, question="Should the agent edit these files or preserve them?")
    scope = ExplicitScope().predict(clauses[0], context)
    if scope == Scope.UNKNOWN:
        proposal = provider.predict(clauses[0], context)
        if proposal != Scope.UNKNOWN:
            return Intent(source=raw, suggested_scope=proposal,
                          question=f"Should this apply at {proposal.value} scope, or somewhere else?")
        return Intent(source=raw, question="Is this for one task, this project, a domain, or all projects?")
    # The domain cue can name a different domain than the current task.
    if scope == Scope.DOMAIN and (ExplicitScope().predict(clauses[0], context) != Scope.DOMAIN
                                  or context.domain != "algorithms"):
        return Intent(source=raw, question="Which task domain does this preference refer to?")
    return Intent(source=raw, key="tests.edit" if action["object"].startswith("test") else "docs.edit",
                  value=verb.startswith(("allow", "you ")), scope=scope)
