# Mandarin edit permissions · v0.9

The SDK compiles one Mandarin permission or prohibition concerning tests or documentation. It requires an explicit task or project scope, one target and a matching full-clause syntax pattern. The classifier and the pattern must agree on the permission. Every proposal requires review through the existing correction interface. The host supplies the task identity and checks the current contract before acting.

## Training and selection

The alpha classifier trained on 317 template clauses. The follow-up starts with 309 clauses from the same template families after excluding normalized matches to all three evaluation sets. Commit `39afc89` reserved 18 development cases and 48 new audit cases, and recorded the alpha SDK's audit results. The 36 earlier cases serve as known regressions.

The follow-up fits a three-class linear classifier to character unigrams, bigrams and trigrams for 22 epochs with seed 91. In each of four mining rounds, it takes the 25 remaining examples with the lowest assigned-class score per label and refits on all accumulated examples. The source pool includes permission, refusal, conditional, question and reported-speech templates. The confidence cutoff stays at 0.82.

Selection considers candidates with zero wrong offers on development and historical cases. It ranks candidates by correct development offers, raw development classifications, historical correct offers, smaller vocabulary and then earlier round. Rounds three and four tied on the first three metrics. The [selected round](results/chinese-rounds-v0.9.json) used 534 clauses. The model and parser were frozen at `1d7bb9b` before the follow-up audit replay. Changes to the training data and scope and syntax parsing contribute jointly to the SDK results.

## Reviewed decisions

| Set | Actionable | Correct proposals in alpha | Correct proposals in v0.9 | Appropriate clarifications in v0.9 | Missed permissions in v0.9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 36 known regressions | 24 | 14 | 24 | 12 of 12 | 0 |
| 48 reserved audit instructions | 24 | 3 | 20 | 24 of 24 | 4 |

The [alpha audit](results/chinese-audit-alpha.json) and the [v0.9 audit](results/chinese-audit-v0.9.json) scored the whole instruction through the SDK. Each correct proposal was explicitly confirmed, then checked in the originating task, another task and another project. Both versions recorded zero wrong offers, unreviewed writes and scope errors on the 48 cases.

The four remaining misses use “可以对说明文档做修改”, “请把说明文档保持原样”, “先原封不动地留着” and “留着别动”. The benchmark contains project-authored wording and shares authorship with the templates. Independent developers' instructions would provide a separate estimate of generalization. The English local training feature continues to accept consented English labels.

## Reproduce

Use the repository's Python 3.12 development installation and run the commands from the repository root. To reproduce the alpha audit, run its replay in a checkout of `39afc89`.

```sh
work=$(mktemp -d)
python research/train_chinese.py --out "$work"
cmp "$work/chinese_edit.json" src/intentos/chinese_edit.json
cmp "$work/chinese-rounds.json" research/results/chinese-rounds-v0.9.json
python research/chinese_replay.py --chinese --split eval > "$work/old.json"
cmp "$work/old.json" research/results/chinese-regression-v0.9.json
python research/chinese_replay.py --chinese --split audit > "$work/audit.json"
cmp "$work/audit.json" research/results/chinese-audit-v0.9.json
python research/chinese_report.py > "$work/report.html"
cmp "$work/report.html" research/results/IntentOS-v0.9.0-zh.html
pytest -q tests/test_chinese.py
```
