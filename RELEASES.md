# Release notes

## v0.9.0 — Reviewed Mandarin edit permissions

The playground now accepts Mandarin permissions and prohibitions for tests and documentation. The current task or project can appear before the instruction or after a comma. Every proposed change requires confirmation. A task-only reference to “它们” resolves to one applicable target from the preceding committed instruction and follows the same evidence and scope checks as an English exception.

Four rounds of hard-example mining produced a selected classifier trained on 534 clauses. On 48 newly reserved project-authored instructions, correct review proposals rose from 3 to 20 of 24 actionable cases. All 24 clarification cases prompted questions. The four remaining misses are included in the [evaluation](research/CHINESE_V09.md). In the playground choose **查看中文评测** to inspect all 48 outcomes.

## v0.8.0 — English permission learning and conditional task approvals

A project prohibition can now require a verified implementation failure or failing tests and a separate approval for each task exception. The playground demonstrates reference resolution, evidence withdrawal and task switching. Local learning trials now check 1,098 fixed cases and earlier accepted labels.

Ten rounds mined 30,000 distinct English examples. The selected seventh round used 28,200. On 90 authored cases raw correctness rose from 65 to 75 and correct SDK suggestions rose from 32 to 43. Three wrong first-pass suggestions now prompt clarification. The updated compiler still missed 17 of 60 valid permissions. [Methods, evidence and limitations](research/SEMANTICS.md).

## v0.7.0 — Multi-round learning and a smaller English model

The playground can now learn from explicitly labeled clauses over up to five local rounds. Each candidate must improve the new labels, fit all of them and preserve prior decisions across 324 regression cases and earlier labels. Review a trial, test a paraphrase, roll back, or export the rounds for later revalidation. Trials leave shared weights and stored rules unchanged.

We trained two teachers on 6,000 English clauses, including 900 mined examples. The distilled model uses 38% less space than the previous portable weights. On 72 newly reserved authored clauses, raw classification rose from 42 to 54 correct. The first SDK replay produced 31 correct suggestions and three wrong ones. Clarification checks addressed those three mistakes. The subsequent regression replay still missed 17 of 48 valid permissions. [Methods, first-pass results and limitations](research/REFINEMENT.md).

## v0.6.0 — English generalization and project exceptions

The portable and LoRA edit classifiers were retrained on 2,400 English clauses including 2,253 template-generated combinations. The portable classifier improved from 53/90 to 68/90 on the same authored challenge and from 22/36 to 29/36 on a second audit. Three incorrect audit suggestions triggered additional clarification guards. The final audit replay offered 16 of 24 valid permissions, clarified the other eight and made no unexpected writes. The corrected replay is a regression check.

A reviewed project prohibition can now require a fresh task permission. The playground demonstrates the override and can export explicitly labeled single clauses for a separate offline training experiment. No feedback is collected automatically. The scope and edit categories remain limited to the English coding pilot.

## v0.5.0 — Reviewable English edit suggestions

The local playground now understands indirect edit preferences such as “fair game” and “off limits”. It shows the proposed permissions and scope for review. Confirmed pairs commit together. The optional continuous preview holds up to 20 turns in one tab and supports undo. Refreshing clears the session.

The SDK enables this feature with `ScopeMem(edit_provider=EnglishEditModel())`. REST clients confirm by echoing the proposal with the original correction. The explicit compiler now asks for clarification when a scoped instruction ends in a question mark.

Two classifiers were trained on 150 authored clauses. The portable classifier scored 30/45 and BERT LoRA scored 31/45 before abstention on a separate clause test. The portable model offered more correct suggestions at zero development errors. On 30 authored full instructions the integrated compiler produced 18 matching proposals and 12 appropriate clarification requests. Both known v0.4 misses now produce correct review prompts. Human review remains required. See [the evaluation and limitations](https://github.com/DakotaWu-833/IntentOS/blob/v0.5.0/research/EDIT_MODEL_CARD.md).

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
