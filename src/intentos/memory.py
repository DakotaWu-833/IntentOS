"""Transactional event log. The host binds Identity before creating a session."""
import json
from collections.abc import Callable
from contextlib import nullcontext
from threading import RLock

from sqlalchemy import (JSON, Column, Integer, MetaData, String, Table, UniqueConstraint,
                        and_, create_engine, insert, select)
from sqlalchemy.exc import IntegrityError
from sqlalchemy.pool import StaticPool

from .chinese import CJK, ChineseEditModel, task_reference
from .compiler import EditProvider, ExplicitScope, ScopeProvider, compile_intent, reference_value
from .types import (Condition, Context, Contract, EditAction, EditProposal, Identity,
                    Intent, ReviewBasis, Rule, Scope)

EvidenceProvider = Callable[[Identity, Context, Condition], str | None]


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
                 *, edit_provider: EditProvider | None = None,
                 evidence_provider: EvidenceProvider | None = None,
                 chinese_provider: ChineseEditModel | None = None):
        options = {}
        if url in {"sqlite://", "sqlite:///:memory:"}:
            options = {"poolclass": StaticPool, "connect_args": {"check_same_thread": False}}
        self._lock = RLock() if options else nullcontext()
        self.engine = create_engine(url, **options)
        metadata.create_all(self.engine)
        self.provider = provider or ExplicitScope()
        self.chinese_provider = chinese_provider
        self.edit_provider = edit_provider
        self.evidence_provider = evidence_provider

    def compile(self, text: str, context: Context, *, scope_reply: str | None = None) -> Intent:
        if self.chinese_provider and CJK.search(text):
            return self.chinese_provider.compile(text, context, scope_reply=scope_reply)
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

    def _evidence(self, who, context, condition):
        # The host returns a stable, non-secret ID for a verified observation.
        # An unavailable provider cannot enable a task exception.
        if self.evidence_provider is None:
            return None
        try:
            value = self.evidence_provider(who, context, condition)
        except Exception:
            return None
        if isinstance(value, str) and value.strip() == value and 0 < len(value) <= 128:
            return value
        return None

    def _review_context(self, who, context, intent, expected, scope_reply):
        ref = reference_value(intent.source) if self.edit_provider and scope_reply is None else None
        if self.chinese_provider and scope_reply is None and CJK.search(intent.source):
            ref = task_reference(intent.source)
        if ref is None and intent.question and not intent.proposal:
            return intent
        with self._lock, self.engine.connect() as conn:
            history = self._history(conn, who)
        # Reconstruct the original precondition on retries. _append still checks
        # the live revision and compares the entire payload on duplicate IDs.
        if expected < 0 or expected > len(history):
            raise RevisionConflict("Stale revision. Re-read the contract.")
        history = history[:expected]
        active = self._active(history)
        applicable = [r for r in active.values()
                      if all(getattr(context,k) == v for k,v in r.conditions.items())]
        source = intent.source
        reference_id = None
        if ref is not None:
            # Only the immediately preceding committed single-target correction
            # in this project can supply a referent. Never search older turns.
            last = history[-1]["payload"].get("intent") if history else None
            if not last or not last.get("key") or last.get("scope") not in ("project","task"):
                return Intent(source=source, question="Which files does 'them' refer to?")
            target = max(active.values(), key=lambda r: r.id, default=None)
            if (target not in applicable or target.intent.model_dump(mode="json") != last
                    or any(r.intent.key == target.intent.key and r.intent.value != target.intent.value
                           and r.intent.scope == Scope.DOMAIN for r in applicable)):
                return Intent(source=source, question="Which files does 'them' refer to here?")
            reference_id = target.id
            scope = Scope.TASK
            actions = (EditAction(key=target.intent.key, value=ref),)
        else:
            scope = intent.scope
            actions = intent.proposal.actions if intent.proposal else intent.actions or (
                EditAction(key=intent.key, value=intent.value),)
        guards = {r.intent.key:r for r in applicable if r.intent.scope == Scope.PROJECT
                  and r.intent.basis and r.intent.basis.condition}
        guarded = [a for a in actions if a.key in guards]
        if guarded and scope == Scope.PROJECT:
            return Intent(source=source, question="Revoke the conditional project rule before replacing it.")
        grant = next((a for a in guarded if a.value), None)
        basis = ReviewBasis(reference_id=reference_id, revision=expected)
        if grant and scope == Scope.TASK:
            if len(actions) != 1:
                return Intent(source=source, question="Review the conditional task exception separately.")
            guard = guards[grant.key]
            condition = guard.intent.basis.condition
            evidence = self._evidence(who, context, condition)
            if not evidence:
                return Intent(source=source, question="Verified evidence is required before task approval.",
                              basis=basis.model_copy(update={"condition":condition, "guard_id":guard.id}))
            basis = basis.model_copy(update={"condition":condition, "guard_id":guard.id,
                                             "evidence_id":evidence})
        elif ref is None:
            return intent
        proposal = EditProposal(source=source, context=context, scope=scope, actions=actions,
                                scope_reply=intent.scope_reply, basis=basis)
        return Intent(source=source, scope=scope, scope_reply=intent.scope_reply, proposal=proposal,
                      question="Confirm this task-only exception?" if basis.guard_id else
                               "Confirm the referenced files and this task's permission?")

    def correct(self, who: Identity, context: Context, text: str, request_id: str, expected: int,
                *, scope_reply: str | None = None, confirmation: EditProposal | None = None):
        intent = self.compile(text, context, scope_reply=scope_reply)
        intent = self._review_context(who, context, intent, expected, scope_reply)
        if confirmation is not None:
            if intent.proposal is None or confirmation != intent.proposal:
                raise RevisionConflict("Proposal changed. Review the correction again.")
            actions = intent.proposal.actions
            fields = {"actions": actions} if len(actions) == 2 else actions[0].model_dump()
            intent = Intent(source=intent.source, scope=intent.scope, scope_reply=intent.scope_reply,
                            confirmed=True, basis=intent.proposal.basis,
                            requires_explicit_request=intent.proposal.requires_explicit_request,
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
            gates = {r.id:r for r in candidates if r.intent.scope == Scope.PROJECT and
                     r.intent.basis and r.intent.basis.condition}
            def valid(rule):
                basis = rule.intent.basis
                if basis and basis.guard_id is not None:
                    guard = gates.get(basis.guard_id)
                    return bool(guard and guard.intent.basis.condition == basis.condition and
                                basis.evidence_id and basis.evidence_id ==
                                self._evidence(who, context, basis.condition))
                return not (gates and rule.intent.scope == Scope.TASK and rule.intent.value)
            candidates = [r for r in candidates if valid(r)]
            if not candidates:
                continue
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
