# English edit permissions · v0.6

## What changed

The SDK retains its opt-in edit provider. The playground uses the offline word n-gram model. It proposes edits to tests and documentation for human review. A separate parser recognizes a single reviewed project denial ending in “unless I explicitly ask”. An older task permission cannot satisfy that condition. A later explicit or user-confirmed permission for the specific task can. Other tasks retain the project denial. The rule has no access to external approvals or the user's intentions outside the submitted corrections.

## Data and selection

We froze [90 authored challenge clauses](data/generalization/challenge.tsv) and [45 development clauses](data/generalization/dev.tsv) before expanding training. All three labels have equal counts within each split. The [training corpus](data/generalization/train.tsv) contains 2,400 distinct clauses, 800 per label. It combines 147 earlier authored seeds with 2,253 deterministic combinations of phrases and verbs. The generator excludes overlap with the new splits after removing articles and politeness markers. Vocabulary and patterns still overlap. The development and evaluation examples share an author. This is a controlled pilot without external annotators.

We gave each earlier seed four appearances per epoch to retain less common expressions. That produces 2,841 training presentations per pass. Both models used seed 41. The portable classifier ran for 50 passes. The BERT challenger used rank-8 LoRA on the pinned two-layer Google encoder for 10 epochs on CPU, with AdamW at 0.002 and batches of 16. For each model we maximized correct offers minus five times wrong offers on development, breaking ties toward fewer errors and then a lower threshold. The search used 0.01 steps from 0.65 through 1.00.

| Development results | Raw correct | Threshold | Correct suggestions | Wrong suggestions |
| --- | ---: | ---: | ---: | ---: |
| [Portable](results/edits-v0.6.json) | 41/45 | 0.77 | 26 | 0 |
| [BERT LoRA](../models/english-edit-lora-v0.6/evaluation.json) | 39/45 | 0.97 | 18 | 0 |

The portable model had higher development coverage, so we retained it as the playground default. These model scores are not calibrated probabilities.

## Results and error analysis

The raw score measures the top class before abstention. For SDK evaluation the harness substitutes tests or docs for the placeholder and adds one of four explicit scopes. It approves only suggestions matching both the label and the scope, then checks retrieval in four contexts. Incorrect offers are counted even when there was no write.

| 90-clause challenge, first pass | Raw correct | Wrong model offers after cutoff | Correct SDK suggestions out of 60 | Wrong SDK suggestions | Unexpected writes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v0.5 portable](results/generalization-v0.5.json) | 53 | 17 | 28 | 2 | 0 |
| [v0.6 portable](results/generalization-before-guard-v0.6.json) | 68 | 9 | 44 | 2 | 0 |
| [v0.6 LoRA](results/generalization-lora-before-guard-v0.6.json) | 66 | 6 | 29 | 2 | 0 |

Two descriptions of file status prompted mistaken portable suggestions. We added a requirement for evidence of editing or a restriction and excluded completed actions. The [portable regression replay](results/generalization-v0.6.json) then returned 44 exact suggestions, 30 appropriate clarifications and 16 missed permissions, with no wrong suggestions, cross-scope errors or unexpected writes. The [LoRA regression replay](results/generalization-lora-v0.6.json) offered 29 correct suggestions. These replays include fixes informed by the cases.

On the original 45 diagnostic clauses the portable raw score rose from 30 to 36. The new LoRA model scored 38. Separately, 12 short [public contribution snippets](data/generalization/public.tsv) from pytest, attrs, Black and Ruff tested false positives on tasks, questions and descriptions. The four MIT-licensed source distributions are listed in the [source manifest](data/generalization/public_sources.json). List markup was removed, and the replay prepended an explicit project cue. All 12 prompted clarification with the final models. They are negative controls only.

## Fresh 36-clause audit

After fixing the file status errors we froze a [new authored audit](data/generalization/audit.tsv) with 12 examples per class. It has no matching normalized strings in training, development or the earlier challenge.

| Audit | Raw correct | Correct suggestions | Wrong suggestions | Appropriate clarifications | Missed permissions |
| --- | ---: | ---: | ---: | ---: | ---: |
| [v0.5](results/audit-v0.5.json) | 22/36 | 10 | 4 | 9 | 13 |
| [v0.6 before audit fixes](results/audit-v0.6.json) | 29/36 | 16 | 3 | 10 | 7 |
| [v0.6 after audit fixes](results/audit-regression-v0.6.json) | 29/36 | 16 | 0 | 12 | 8 |

The three errors involved opposition to edits, conditional sign-off and a statement of concern. The final compiler asks for clarification on those patterns. That also leaves one additional denial unresolved. The last row is a regression check. None of these results establishes a zero real-world error rate. All model suggestions require review.

## Reproduce locally

From the repository root with the SDK installed, use Python 3.12.

```sh
python research/edit_corpus.py
python research/train_generalization.py --out /tmp/portable-06
cmp /tmp/portable-06/english_edit.json models/english-edit-v0.6/english_edit.json
python research/generalization_replay.py --model models/english-edit-v0.6/english_edit.json
python research/audit.py --model models/english-edit-v0.6/english_edit.json
pytest -q
```

The original challenge baseline was run at the v0.5 code state with the harness committed in 8ce45ea. The first v0.6 challenge used b9fd57b and the pre-fix audit used 70865d6. For the old audit, put the archived v0.5 SDK first on the import path.

```sh
mkdir -p /tmp/scopemem-05
git archive v0.5.0 src/intentos | tar -x -C /tmp/scopemem-05
PYTHONPATH=/tmp/scopemem-05/src python research/audit.py
```

Install the ML extra and supply the [pinned base](EDIT_MODEL_CARD.md) to retrain or verify the optional challenger without a network connection.

```sh
export INTENTOS_BASE_SNAPSHOT=/path/to/snapshot
export HF_HUB_OFFLINE=1
python research/train_generalization.py --lora --base "$INTENTOS_BASE_SNAPSHOT" --out /tmp/lora-06
python research/generalization_replay.py --lora models/english-edit-lora-v0.6 --base "$INTENTOS_BASE_SNAPSHOT"
pytest -q
```

## Feedback experiments

Use **训练反馈** under a single instruction to review a normalized English clause. Choose its meaning, opt in for that sample, and select **收录本条**. The browser holds these labels in the current tab until reload or deletion. Export JSONL before leaving. Rule confirmation never opts in. The text is not fully anonymized, so review it for sensitive content. Only import feedback approved for this use. The consent flag is a record of the user's selection, not authentication.

```sh
python research/train_generalization.py --feedback ~/Downloads/intentos-feedback.jsonl --out /tmp/local-candidate
python research/generalization_replay.py --model /tmp/local-candidate/english_edit.json
```

The importer checks the consent flag, shape, duplicate and conflicting labels and overlap with evaluation clauses. Use a fresh output directory. The active model remains unchanged. Keep feedback and experimental weights private because learned n-grams may contain phrases from the submitted text.
