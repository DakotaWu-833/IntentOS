# Release notes

## v0.4.0 — Atomic English compound corrections

The SDK and REST endpoint accept two explicit English test/documentation edit preferences with one shared scope. A successful pair creates two independently revocable rules in one revision. Unsupported or conflicting clauses return a clarification question before either rule is written.

On 16 project-separated evaluation cases, whole-sentence correctness rose from 7/16 at v0.3.0 to 14/16. Explicit and indirect pairs together improved from 0/9 to 7/9. The two missed pairs used indirect permission language. Both prompted clarification. These figures come from a small, predominantly authored fixture set. The English model weights are unchanged.

## v0.3.0 — Scope clarification replies

When a supported English instruction omits its scope, the SDK and REST API return the parsed action and ask where it applies. The host can send the original correction with a short scope reply. An explicit answer commits one rule and records both sentences. Ambiguous answers and model suggestions keep the revision unchanged. A stale revision still returns a conflict.

Existing single-turn rules retain their stored and wire formats. The same v0.2 English adapter can suggest a scope for an unfamiliar reply. This release adds no new training data or weights.

## v0.2.0 — English intent training pilot

Adds a trained LoRA adapter, an optional SDK provider, training and evaluation data, a reproducible training entry point and per-example results. Model-only scope guesses generate clarification without mutating memory. The adapter classified 22/25 held-out authored clauses correctly. See the model card for the three mistakes and benchmark limitations.

## v0.1.0 — ScopeMem developer pilot

English Python SDK, typed intent and execution contract, SQL-backed memory events, task/project/domain/global scope, revocation, idempotency and revision checks. Includes an embeddable FastAPI factory, rule-based reference compiler, a local coding-host example, and two scope-blind/restrictive retrieval baselines.

The compiler accepts one supported tests/docs action plus an explicit scope clause. A task exception is scoped by project and task ID. Hosts must use unique task IDs within each project. A conflict between incomparable scopes calls for clarification. The verifier inspects final tracked and nonignored untracked file contents in a local Git worktree. Ignored files, intermediate side effects, test behavior and submodules are outside this check.
