"""Transactional event log. The host binds Identity before creating a session."""
import json
from contextlib import nullcontext
from threading import RLock

from sqlalchemy import (JSON, Column, Integer, MetaData, String, Table, UniqueConstraint,
                        and_, create_engine, insert, select)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

from .compiler import EditProvider, ExplicitScope, ScopeProvider, compile_intent
from .types import Context, Contract, EditProposal, Identity, Intent, Rule, Scope


class RevisionConflict(ValueError):
    pass


metadata = MetaData()
events = Table(
    "memory_events", metadata,
    Column("tenant", String(128), primary_key=True),
    Column("subject", String(128), primary_key=True),
    Column("revision", Integer, primary_key=True),
    Column("request_id", String(128), nullable=False),
    Column("payload", JSON, nullable=False),
    UniqueConstraint("tenant", "subject", "request_id"),
)


def conditions(scope: Scope, context: Context) -> dict[str, str]:
    fields = {Scope.TASK: ("project", "task"), Scope.PROJECT: ("project",),
              Scope.DOMAIN: ("domain",), Scope.GLOBAL: ()}[scope]
    return {key: getattr(context, key) for key in fields}


class ScopeMem:
    def __init__(self, url: str = "sqlite://", provider: ScopeProvider | None = None,
                 *, edit_provider: EditProvider | None = None):
        options = {}
        if url in {"sqlite://", "sqlite:///:memory:"}:
            options = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        self._lock = RLock() if options else nullcontext()
        self.engine = create_engine(url, **options)
        metadata.create_all(self.engine)
        self.provider = provider or ExplicitScope()
        self.edit_provider = edit_provider

    def compile(self, text: str, context: Context, *, scope_reply: str | None = None) -> Intent:
        return compile_intent(text, context, self.provider, scope_reply=scope_reply,
                              edit_provider=self.edit_provider)

    def _owner(self, who: Identity):
        return and_(events.c.tenant == who.tenant, events.c.subject == who.user)

    def _history(self, conn, who):
        return conn.execute(select(events).where(self._owner(who))
                            .order_by(events.c.revision)).mappings().all()

    @staticmethod
    def _active(history):
        rules = {}
        next_id = 1
        for row in history:
            payload = row["payload"]
            if "target" in payload:
                rules.pop(payload["target"], None)
                continue
            # Preserve historical IDs (including gaps from revocations). An atomic
            # pair consumes two rule IDs but only one event revision.
            next_id = max(next_id, row["revision"])
            for intent in Intent(**payload["intent"]).rule_intents():
                for old in list(rules.values()):
                    if old.intent.key == intent.key and old.conditions == payload["conditions"]:
                        del rules[old.id]
                rules[next_id] = Rule(id=next_id, intent=intent, conditions=payload["conditions"])
                next_id += 1
        return rules

    def _append(self, who, request_id, expected, payload):
        if not request_id.strip() or len(request_id) > 128:
            raise ValueError("A request ID of 1 to 128 characters is required.")
        def retry(row):
            if row["payload"] != payload:
                raise RevisionConflict("Request ID already used for a different update.")
            return row["revision"]
        try:
            with self._lock, self.engine.begin() as conn:
                history = self._history(conn, who)
                for row in history:
                    if row["request_id"] == request_id:
                        return retry(row)
                if expected != len(history):
                    raise RevisionConflict("Stale revision. Re-read the contract.")
                if "target" in payload and payload["target"] not in self._active(history):
                    raise ValueError("Target is not an active rule.")
                revision = expected + 1
                conn.execute(insert(events).values(tenant=who.tenant, subject=who.user,
                             revision=revision, request_id=request_id, payload=payload))
                return revision
        except IntegrityError as exc:
            with self._lock, self.engine.connect() as conn:
                duplicate = conn.execute(select(events).where(self._owner(who),
                                         events.c.request_id == request_id)).mappings().first()
                if duplicate:
                    return retry(duplicate)
            raise RevisionConflict("Concurrent update. Re-read the contract.") from exc

    def correct(self, who: Identity, context: Context, text: str, request_id: str, expected: int,
                *, scope_reply: str | None = None, confirmation: EditProposal | None = None):
        intent = self.compile(text, context, scope_reply=scope_reply)
        if confirmation is not None:
            if intent.proposal is None or confirmation != intent.proposal:
                raise RevisionConflict("Proposal changed. Review the correction again.")
            actions = intent.proposal.actions
            fields = {"actions": actions} if len(actions) == 2 else actions[0].model_dump()
            intent = Intent(source=intent.source, scope=intent.scope, scope_reply=intent.scope_reply,
                            confirmed=True, requires_explicit_request=intent.proposal.requires_explicit_request,
                            **fields)
        if intent.question:
            return intent, None
        payload = {"intent": intent.model_dump(mode="json"), "conditions": conditions(intent.scope, context)}
        return intent, self._append(who, request_id, expected, payload)

    def revoke(self, who: Identity, target: int, request_id: str, expected: int) -> int:
        return self._append(who, request_id, expected, {"target": target})

    def contract(self, who: Identity, context: Context) -> Contract:
        with self._lock, self.engine.connect() as conn:
            history = self._history(conn, who)
        # A newer correction replaces only the identical scope and key.
        latest = {}
        for rule in self._active(history).values():
            if all(getattr(context, k) == v for k, v in rule.conditions.items()):
                latest[rule.intent.key, json.dumps(rule.conditions, sort_keys=True)] = rule
        grouped = {}
        for rule in latest.values():
            grouped.setdefault(rule.intent.key, []).append(rule)
        chosen, conflicts = {}, []
        for key, candidates in grouped.items():
            # An existing task permission predating a protected project default
            # cannot count as the fresh explicit request named by that default.
            protected = max((r.id for r in candidates if r.intent.requires_explicit_request), default=0)
            if protected:
                candidates = [r for r in candidates if not
                              (r.id < protected and r.intent.scope == Scope.TASK and r.intent.value)]
            maximal = [r for r in candidates if not any(
                r.conditions.items() < other.conditions.items() for other in candidates)]
            if len({r.intent.value for r in maximal}) > 1:
                conflicts.append(key)
            else:
                chosen[key] = max(maximal, key=lambda r: r.id)
        return Contract(revision=len(history), rules=chosen, conflicts=sorted(conflicts))
