"""Public contracts for the English coding-agent pilot."""
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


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


class Intent(ContractModel):
    source: str
    key: Literal["tests.edit", "docs.edit"] | None = None
    value: bool | None = None
    scope: Scope = Scope.UNKNOWN
    suggested_scope: Scope | None = None
    question: str | None = None


class Rule(ContractModel):
    id: int
    intent: Intent
    conditions: dict[str, str]


class Contract(ContractModel):
    revision: int
    rules: dict[str, Rule]
    conflicts: list[str]
