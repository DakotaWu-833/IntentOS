# English edit permissions · v0.7

The portable model classifies one English clause as allow, deny or unknown. The compiler checks the target and scope and can ask for clarification. Model suggestions require review. The SDK defaults to explicit rules. The playground enables the portable model and tests simulated changes to tests and documentation.

## Training and selection

Commit `06f7ed4` reserved [36 development clauses](data/refinement/dev.tsv) and [72 final clauses](data/refinement/final.tsv) before the new training run. Each split has equal counts per class. They have no normalized matches in the training corpus. The material comes from project-authored examples and templates. No user conversations or playground corrections went into the release. Related wording and common authorship across sets limit what these scores say about new users.

1. Start with the [2,400 v0.6 clauses](data/generalization/train.tsv). Add 2,700 [generated contrasts](refinement_data.py) including permission, refusal, past activity, questions and conditions. Train a word n-gram classifier for 16 passes.
2. Rank 12,926 unused synthetic clauses by the model score for the assigned class, lowest first. Keep [300 per class](data/refinement/mined.tsv) with a cap of 90 per template family in each class. This gives 6,000 distinct clauses, 2,000 per class.
3. Fit a fresh word teacher for 24 passes and a [rank-8 BERT LoRA teacher](../models/english-edit-lora-v0.7/evaluation.json) for eight epochs. The latter uses the pinned two-layer Google encoder on CPU, AdamW at 0.002 and batches of 16. Seed 41 controls shuffling. The 147 authored anchors appear five times per word-model pass and three times per BERT epoch.
4. Train a [student](distill.py) for 25 passes, repeating anchors five times. Its targets combine 76% assigned labels, 12% word teacher scores and 12% [BERT scores](data/refinement/teacher.tsv). The student shares features across related edit verbs while preserving distinctions in tense and negation. Pruning preserves anchor features.
5. Evaluate [six compression settings](results/students-v0.7.json) on 81 development clauses including 45 earlier cases. For each candidate, choose the lowest cutoff from 0.65 through 1.00 in 0.01 steps with no incorrect suggestions after compiler checks. The smallest candidate matching the best raw score and guarded coverage retained 6,730 features at 0.72. Its remaining features had at least four occurrences and a weight range of at least 0.07, except protected anchors.

| Development model | Raw correct out of 81 |
| --- | ---: |
| [Archived v0.6](results/stages-v0.7.json) | 69 |
| Word model after contrasts | 76 |
| Word teacher after mining | 76 |
| BERT LoRA teacher | 74 |
| Selected student | 77 |

The selected model made 44 correct guarded development suggestions. The portable JSON shrank from 467,456 to 289,893 bytes, down 38.0%. Data, features, optimization and pruning all changed together. These measurements cannot isolate the contribution of distillation or mining alone. Model scores have no probability calibration guarantee.

## First evaluation and follow-up

[First pass at 8799df9](results/refinement-v0.7.json) uses the same pre-fix compiler for both sets of weights. Raw accuracy counts the top class before abstention. The SDK replay inserts a target and an explicit scope. It confirms only proposals matching both, then checks four contexts for scope errors. A missed permission prompted a question. A wrong suggestion was shown for review and left unconfirmed.

| 72 reserved clauses, 48 valid permissions | Raw correct | Wrong offers after model cutoff | Correct SDK suggestions | Wrong SDK suggestions | Appropriate clarifications | Missed permissions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v0.6 weights, first pass | 42 | 12 | 24 | 4 | 23 | 21 |
| v0.7 weights, first pass | 54 | 9 | 31 | 3 | 23 | 15 |
| v0.7 weights, after fixes | 54 | 9 | 31 | 0 | 24 | 17 |

The student misread “I would not object to updating files”, “nothing prevents you from editing files” and “I can live with the changes you made to files”. The compiler now asks about ambiguous negation and references to completed changes. Two genuine permissions consequently became misses. The [post-fix replay](results/refinement-regression-v0.7.json) uses the updated compiler for both sets of weights. It is a regression check on known cases. Further evaluation requires fresh examples.

Across 171 earlier cases (45 diagnostics, 90 challenge clauses and 36 audit clauses), raw correctness rose from 133 to 148 and correct SDK suggestions from 86 to 89. Neither version made incorrect SDK suggestions on those cases. Both the earlier and new suites recorded zero unexpected writes and zero scope boundary errors. These small authored suites cannot establish a real-world error rate.

## Learning inside one playground tab

The playground sends reviewed samples to the local server on each trial and preview. The server starts with the bundled weights each time, then replays up to five rounds of 1–24 samples. Only multiword features receive sparse updates. At 2, 8, 16 and 32 passes, the trainer checks whether the compiler now handles every new label correctly. A round must improve on its starting result, retain every earlier label, and introduce no changed incorrect decision on 324 fixed cases. Those checks combine 81 development, 171 older and 72 newly evaluated clauses, each tested with a task scope and tests as the target. They are now known regression cases.

The trainer rejects duplicate or conflicting samples, missing opt-in and overlap with the checks. Unsupported expressions can remain unresolved. Passing a trial establishes a fit on the supplied labels with these checks. Test several fresh paraphrases separately before relying on the suggestions. The built-in demonstration shows two accepted examples and one rejected update. See the [playground walkthrough](../README.md#try-multiple-learning-rounds).

The server keeps no personal model between calls. Rolling back removes the latest batch from subsequent requests. Exported rounds contain the original normalized text and labels, which can include private information. Only import authorized examples. The consent flag records a choice and provides no identity verification. Imports replay the samples with the current model and may produce different results on a future release.

## Reproduction

From the repository root, use the [Python 3.12 environment](../README.md#run-locally). The frozen BERT scores let the following steps run without the ML extra.

```sh
work=$(mktemp -d)
python research/refine.py --out "$work/refine"
cmp research/data/refinement/mined.tsv "$work/refine/mined.tsv"
diff -u research/results/stages-v0.7.json "$work/refine/stages.json"
python research/distill.py --data research/data/refinement --teacher "$work/refine/mined/english_edit.json" --out "$work/students"
cmp models/english-edit-v0.7/english_edit.json "$work/students/student-4.json"
diff -u research/results/students-v0.7.json "$work/students/students.json"
python research/refinement_replay.py > "$work/regression.json"
diff -u research/results/refinement-regression-v0.7.json "$work/regression.json"
pytest -q
```

Reproduce the original first pass from its archived code in a separate directory.

```sh
original=$(mktemp -d)
git archive 8799df9 src/intentos research/refinement_replay.py research/generalization_replay.py research/data models/english-edit-v0.6 | tar -x -C "$original"
PYTHONPATH="$original/src" python "$original/research/refinement_replay.py" > "$original/first.json"
diff -u research/results/refinement-v0.7.json "$original/first.json"
```

To retrain BERT, install the ML extra and point to the [pinned base snapshot](EDIT_MODEL_CARD.md). Floating point results can vary across machines. This command writes fresh soft targets and adapters into a temporary directory.

```sh
export INTENTOS_BASE_SNAPSHOT=/path/to/snapshot
export HF_HUB_OFFLINE=1
full=$(mktemp -d)
python research/refine.py --bert --base "$INTENTOS_BASE_SNAPSHOT" --out "$full"
python research/distill.py --data "$full" --teacher "$full/mined/english_edit.json" --out "$full/students"
pytest -q
```
