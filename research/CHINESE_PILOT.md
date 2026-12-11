# Mandarin edit-permission pilot · 0.9.0a1

This page records the original alpha experiment at `45ab545`. The follow-up and current reproduction commands are in the [v0.9 evaluation](CHINESE_V09.md). Use the playground or opt in with `ScopeMem(chinese_provider=ChineseEditModel())`. English remains independently configurable. The classifier distinguishes permissions, prohibitions and unclear statements about tests and documentation. Every Chinese proposal requires review. The only accepted scopes are the current project and current task.

## Experiment and results

The [protocol and 36 labeled examples](data/chinese/PROTOCOL.md) were committed at `b8c90e6` before fitting the classifier. The [training program](train_chinese.py) creates 317 distinct synthetic clauses across three labels. Target categories become one placeholder. The generator excludes evaluation clauses after removing the target and scope. A linear softmax classifier learns character unigrams, bigrams and trigrams with seed 91 and 22 epochs. A cutoff of 0.82 and a full-clause syntax check determine which model predictions can become proposals. The syntax check must agree with the predicted polarity. These measurements cover the combined system.

| 36 authored cases | v0.8 English SDK | Mandarin pilot |
| --- | ---: | ---: |
| Correct review proposals out of 24 actionable instructions | 0 | 14 |
| Missed actionable instructions | 24 | 10 |
| Appropriate clarifications out of 12 unclear cases | 12 | 12 |
| Wrong suggestions, unreviewed writes or scope leaks | 0 | 0 |

The [full replay](results/chinese-pilot.json) and [baseline](results/chinese-baseline-v0.8.json) show every outcome. The data share authorship and use a narrow vocabulary. Some genuine permissions such as “文档随你改” still prompt a question. There has been no independent blind study. The numbers do not measure unrestricted Mandarin comprehension.

## Try the workflow

Turn on continuous preview with **项目禁改** in the Chinese section. Confirm “当前项目，不要修改测试文件。” and then try “本次任务，允许修改它们。” Confirm the second proposal separately. A new task keeps the project restriction. Pronoun resolution requires one applicable, immediately preceding committed target for the same identity. If the earlier rule requires verified evidence, a Chinese task permission goes through the same checks. The tests cover stale observations, competing targets and cross-tenant isolation. Free-form Chinese conditions and mixed-scope instructions are outside this pilot. Interactive training from Chinese user labels is not implemented.

## Reproduce

Run these historical commands in a checkout of `45ab545` with its Python 3.12 development installation.

```sh
out=$(mktemp -d)
python research/train_chinese.py --out "$out"
cmp "$out/chinese_edit.json" src/intentos/chinese_edit.json
python research/chinese_replay.py > "$out/baseline.json"
cmp "$out/baseline.json" research/results/chinese-baseline-v0.8.json
python research/chinese_replay.py --chinese > "$out/pilot.json"
cmp "$out/pilot.json" research/results/chinese-pilot.json
pytest -q tests/test_chinese.py
```
