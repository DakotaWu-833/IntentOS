# English edit permission models · v0.5

This historical card describes v0.5. For the current model, see [the v0.6 evaluation](GENERALIZATION.md).

The classifier receives one short lowercase English clause with one category replaced by `files`. Its labels are allow, deny and unknown. The compiler handles the category, connectors, scope and conditions separately. Neither model edits files, grants access or trains on live requests.

## Selection and limits

We authored 150 training clauses, 30 development clauses and 45 reserved test clauses, balanced across labels. There are no duplicate clause strings between these splits. Similar wording and related templates recur. The four fragments missed by v0.4 appear in development after target substitution. No private conversations or independent annotations were used.

The portable model uses supervised multinomial logistic regression with word unigrams, bigrams, trigrams and a second set of bigrams and trigrams without the article and file category. It uses 50 shuffled passes, seed 41 and decaying learning rate. The frozen two-layer Google BERT challenger uses rank-8 LoRA on query and value projections plus a trainable classification head. It ran for 32 epochs on CPU with seed 41, batch size 16 and AdamW at 0.002. The training script pins the base revision via `research/train.py`.

We selected the lowest cutoff in increments of 0.01 from 0.65 to 1.00 with zero incorrect suggestions on development data. Both models classified 28 of 30 development clauses correctly before thresholding. The portable model offered 16 correct suggestions versus 6 for LoRA, so it ships with the SDK and powers the playground. Scores are model outputs and do not estimate real-world reliability.

| Model | Cutoff | Raw correct on 45 test clauses | Correct suggestions | Wrong suggestions | Abstentions |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Portable](results/edits-v0.5.json) | 0.70 | 30 | 20 | 5 | 20 |
| [LoRA](../models/english-edit-lora-v0.5/evaluation.json) | 0.98 | 31 | 9 | 4 | 32 |

These are classifier-only results. Both models can misread a question or an invitation to run tests as permission to edit. All five wrong portable offers were on ambiguous or unrelated input. One failure, “edits to files may be fine”, prompted an additional compiler guard on “may be”. The test split is now diagnostic. We have kept the original scores. Some valid instructions also trigger the conservative guards.

## End-to-end checks

The [review replay](results/edit-replay-v0.5.json) uses the public SDK, compares proposals to labels and simulates confirmation only for exact matches. It checks the resulting contract in the original context and three other contexts. No real users were asked to approve a suggestion.

| Sentence set | Direct writes | Correct proposals before review | Correct clarification | Misses |
| --- | ---: | ---: | ---: | ---: |
| Known v0.4 cases, explicit compiler | 9 | 0 | 5 | 2 |
| Known v0.4 cases, portable fallback | 9 | 2 | 5 | 0 |
| New indirect and ambiguous examples, explicit compiler | 0 | 0 | 12 | 18 |
| New indirect and ambiguous examples, portable fallback | 0 | 18 | 12 | 0 |

No incorrect suggestions or unexpected writes occurred in these two replays. The 30 new English sentences were written for this feature, include familiar expressions and deliberately target the supported categories. They are a functional check, not a blind estimate of generalization. The 16 old cases are regressions. No model-generated permission is applied automatically.

## Reproduce

From the repository root with Python 3.12, run the portable checks.

```sh
pip install -e '.[api,test]'
python research/train_edits.py --out /tmp/portable --test
cmp /tmp/portable/english_edit.json models/english-edit-v0.5/english_edit.json
python research/edit_replay.py
pytest -q
```

To repeat the CPU experiment, install the ML extra. The base snapshot needs the configuration, vocabulary and safetensors from the pinned [Google BERT revision](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f). Omit `--base` for an initial download from Hugging Face. For local weight checks set the snapshot path.

```sh
pip install -e '.[api,ml,test]'
export INTENTOS_BASE_SNAPSHOT=/path/to/snapshot
python research/train_edits.py --lora --base "$INTENTOS_BASE_SNAPSHOT" --out /tmp/edit-lora --test
HF_HUB_OFFLINE=1 pytest -q
```

To evaluate the challenger as an SDK provider, construct `EnglishEditLoRA(Path("models/english-edit-lora-v0.5"), snapshot)` from `intentos.learned` and pass it as `edit_provider`. The optional [scope adapter](MODEL_CARD.md) has its own labels and weights.
