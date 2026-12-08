# Release notes

## v0.2.0 — English intent training pilot

Adds a trained LoRA adapter, an optional SDK provider, training and evaluation data, a reproducible training entry point and per-example results. Model-only scope guesses generate clarification without mutating memory. The adapter classified 22/25 held-out authored clauses correctly. See the model card for the three mistakes and benchmark limitations.

## v0.1.0 — ScopeMem developer pilot

English Python SDK, typed intent and execution contract, SQL-backed memory events, task/project/domain/global scope, revocation, idempotency and revision checks. Includes an embeddable FastAPI factory, rule-based reference compiler, a local coding-host example, and two scope-blind/restrictive retrieval baselines.

The compiler accepts one supported tests/docs action plus an explicit scope clause. A task exception is scoped by project and task ID. Hosts must use unique task IDs within each project. A conflict between incomparable scopes calls for clarification. The verifier inspects final tracked and nonignored untracked file contents in a local Git worktree. Ignored files, intermediate side effects, test behavior and submodules are outside this check.
