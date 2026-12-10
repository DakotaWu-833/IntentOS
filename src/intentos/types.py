"""Public contracts for the English coding-agent pilot."""
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


class Identity(ContractModel):
    tenant: str = Field(min_length=1, max_length=128)
    user: str = Field(min_length=1, max_length=128)


class Context(ContractModel):
    project: str = Field(min_length=1, max_length=128)
    task: str = Field(min_length=1, max_length=128)
    domain: str = Field(min_length=1, max_length=128)


class Scope(StrEnum):
    TASK = "task"
    PROJECT = "project"
    DOMAIN = "domain"
    GLOBAL = "global"
    UNKNOWN = "unknown"


EditKey = Literal["tests.edit", "docs.edit"]


class EditAction(ContractModel):
    key: EditKey
    value: bool


Condition = Literal["implementation_broken", "tests_failing"]


class ReviewBasis(ContractModel):
    """An antecedent, a project condition, or a single-task exception."""
    reference_id: int | None = Field(default=None, gt=0, strict=True)
    condition: Condition | None = None
    guard_id: int | None = Field(default=None, gt=0, strict=True)
    evidence_id: str | None = Field(default=None, min_length=1, max_length=128)
    revision: int | None = Field(default=None, ge=0, strict=True)


class EditProposal(ContractModel):
    """Reviewable permissions tied to their original text and execution context."""
    source: str
    context: Context
    scope: Scope
    actions: tuple[EditAction] | tuple[EditAction, EditAction]
    scope_reply: str | None = None
    requires_explicit_request: bool = False
    basis: ReviewBasis | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        data = handler(self)
        if self.basis is None:
            data.pop("basis", None)
        if not self.requires_explicit_request:
            data.pop("requires_explicit_request", None)
        return data


class Intent(ContractModel):
    source: str
    key: EditKey | None = None
    value: bool | None = None
    actions: tuple[EditAction, EditAction] | tuple[()] = ()
    scope: Scope = Scope.UNKNOWN
    suggested_scope: Scope | None = None
    question: str | None = None
    accepts_scope_reply: bool = False
    scope_reply: str | None = None

    proposal: EditProposal | None = None
    confirmed: bool = False
    requires_explicit_request: bool = False
    basis: ReviewBasis | None = None

    @model_serializer(mode="wrap")
    def _serialize(self, handler):
        # One-turn intents retain their v0.2 wire and event representation.
        data = handler(self)
        if self.basis is None:
            data.pop("basis", None)
        if not self.requires_explicit_request:
            data.pop("requires_explicit_request", None)
        if self.proposal is None:
            data.pop("proposal", None)
        if not self.confirmed:
            data.pop("confirmed", None)
        if not self.actions:
            data.pop("actions", None)
        if not self.accepts_scope_reply:
            data.pop("accepts_scope_reply", None)
        if self.scope_reply is None:
            data.pop("scope_reply", None)
        return data

    def rule_intents(self) -> tuple["Intent", ...]:
        if not self.actions:
            return (self,)
        return tuple(self.model_copy(update={"actions": (), "key": a.key, "value": a.value})
                     for a in self.actions)


class Rule(ContractModel):
    id: int
    intent: Intent
    conditions: dict[str, str]


class Contract(ContractModel):
    revision: int
    rules: dict[str, Rule]
    conflicts: list[str]
