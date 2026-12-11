# Delivery plan

| Milestone | Acceptance evidence |
| --- | --- |
| 0.1 — ScopeMem pilot | An installable Python SDK, typed intent and context, scoped overrides, revocation, idempotency, replayable baselines, and a coding host that checks actual artifacts. |
| 0.2 — English intent training pilot | Versioned English examples, held-out paraphrases, an actual supervised training run, inference integration, and honest results including failure cases. |
| 0.3 — Scope clarification replies | A host can retain a supported action, ask for scope, and apply an explicit English reply through the SDK or REST API. Regression tests cover scope boundaries, stale replies, and replay of v0.2 events. |
| 0.4 — Atomic compound corrections | Two independently revocable rules per shared-scope correction, one committed revision, and a project-separated whole-sentence comparison against v0.3.0. |
| 0.5 — Reviewed edit proposals | Trained portable and LoRA classifiers, opt-in SDK and REST review, ephemeral multi-turn playground and replay checks. |
| 0.6 — English generalization | Expanded portable and LoRA training, audited suggestions, project exceptions, opt-in local labels and offline retraining. |
| 0.7 — Multi-round learning | Mined examples, two trained teachers, a smaller distilled classifier, first-pass and post-fix results, local opt-in trials with regression checks, export, replay and rollback. |
| 0.8 — Conditional task approvals | Ten rounds of mining, first and regression replays, host evidence, single-target references and fresh approvals. |
| 0.9 — Mandarin edit review | Deterministic character classifier, four mining rounds, task-only references, 36 historical cases, 18 development cases and a 48-instruction audit. |
| Next — Generalization | Independently annotated developer feedback, cross-project blind test, broader permissions, implicit and mixed scopes, clarification utility, calibrated abstention. |
| Next — Deployment | Postgres integration under concurrency, trusted host authentication, access boundaries, governed tool runner, tracing and cost measurements. |

Use feature branches and conventional commits. Merge after checks. Use annotated version tags and release notes. Publish measured results with their test population.
