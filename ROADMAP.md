# Delivery plan

| Milestone | Acceptance evidence |
| --- | --- |
| 0.1 — ScopeMem pilot | An installable Python SDK, typed intent and context, scoped overrides, revocation, idempotency, replayable baselines, and a coding host that checks actual artifacts. |
| 0.2 — English intent training pilot | Versioned English examples, held-out paraphrases, an actual supervised training run, inference integration, and honest results including failure cases. |
| 0.3 — Scope clarification replies | A host can retain a supported action, ask for scope, and apply an explicit English reply through the SDK or REST API. Regression tests cover scope boundaries, stale replies, and replay of v0.2 events. |
| Next — Generalization | Independently annotated developer feedback, cross-project blind test, implicit scope and multi-clause corrections, clarification utility, calibrated abstention. |
| Next — Deployment | Postgres integration under concurrency, trusted host authentication, access boundaries, governed tool runner, tracing and cost measurements. |

Use feature branches and conventional commits. Merge after checks. Use annotated version tags and release notes. Publish measured results with their test population.
