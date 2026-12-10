# English permission learning and task exceptions · v0.8

## Training

Commit `4d30a7b` reserved [90 final clauses](data/semantics/final.tsv), 30 per class, and [36 development clauses](data/semantics/dev.tsv). See the [protocol](data/semantics/protocol.md). These are authored examples from this project. No private user conversations were used.

Starting from 6,000 v0.7 clauses, the [generator](semantic_data.py) adds 6,000 contrasts per class. Each of ten rounds scores a fresh 1,500 candidates per class and retains the 200 hardest with a cap of 80 per family. The last round reaches 30,000 distinct examples. Normalized matches with the reserved splits are excluded. The student combines 88% assigned labels with 12% frozen v0.7 teacher scores. It uses shared word forms, phrase features and indicators of negation, reported speech and conditions.

The [selection run](results/rounds-v0.8.json) checks development results, 324 historical cases and 648 generated controls. Previously correct historical decisions must be retained and incorrect compiler offers are disqualifying. Rounds five and seven tied on the selection metrics. The later round won under the predefined tie break. The shipped model uses 28,200 examples, 8,710 features, 15% teacher interpolation and a 0.66 confidence cutoff. The portable weights grew from 289,893 to 380,285 bytes.

## Results and limits

Both classifiers were first tested with the compiler at `cde5083`. The SDK inserts a target and scope, confirms only matching suggestions and checks four contexts. Raw accuracy measures the top class before abstention.

| 90 cases, including 60 permissions | Raw correct | Correct suggestions | Wrong suggestions | Appropriate clarifications | Missed permissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| v0.7 first pass | 65 | 32 | 3 | 29 | 26 |
| v0.8 first pass | 75 | 43 | 3 | 28 | 16 |
| v0.8 after fixes | 75 | 43 | 0 | 30 | 17 |

The three wrong suggestions in the [first replay](results/semantics-v0.8.json) concern standing in the way of a change, remembering a past grant and being glad files were kept intact. The compiler now asks for clarification on these patterns. One of the three was a genuine permission. The [post-fix replay](results/semantics-regression-v0.8.json) measures known examples. On 324 earlier cases, raw correctness rose from 279 to 284 and correct SDK suggestions from 164 to 176. Before compiler checks, incorrect classifier offers on that set rose from 18 to 20. Both SDKs recorded zero unexpected writes or scope boundary errors in these replays. Independent data is needed to estimate real-world performance.

## Using conditional approvals

Enable the portable compiler with `ScopeMem(edit_provider=EnglishEditModel(), evidence_provider=lookup)`. The trusted host implements `lookup(identity, context, condition)`. Return a stable, non-secret observation ID (1–128 characters) only while the specified implementation failure or failed tests are still verified. Return `None` if unavailable. Supply a fresh ID when a fault is reverified after withdrawal. The SDK checks the observation while preparing a proposal, at confirmation and again when reading the contract. Read the current contract before executing a tool.

A task-only instruction with “them” requires a single applicable project or task target in that identity's preceding committed event. Ambiguous references prompt a question. The ordinary corrections endpoint rejects client-supplied evidence. The playground can simulate evidence and approval in an isolated session. Only the two documented English conditions and the tests/docs categories are supported.

## Reproduction

Use the Python 3.12 development environment from the README. The following commands run at the repository root.

```sh
out=$(mktemp -d)
python research/train_semantics.py --out "$out"
cmp src/intentos/english_edit.json "$out/english_edit.json"
diff -u research/results/rounds-v0.8.json "$out/rounds.json"
python research/semantics_replay.py > "$out/current.json"
diff -u research/results/semantics-regression-v0.8.json "$out/current.json"
python research/semantics_report.py > "$out/report.html"
cmp research/results/IntentOS-v0.8.0.html "$out/report.html"
original=$(mktemp -d)
git archive cde5083 src/intentos research models/english-edit-v0.7 | tar -x -C "$original"
PYTHONPATH="$original/src" python "$original/research/semantics_replay.py" > "$original/first.json"
diff -u research/results/semantics-v0.8.json "$original/first.json"
```
