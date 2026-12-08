# English scope classifier (v0.2 pilot)

**Task.** Predict task, project, domain, global, or unknown from one English scope clause. This adapter does not predict the target action, resolve pronouns, handle multi-clause corrections or interpret open-ended human intent. The SDK uses predicted scopes to focus clarification. A learned guess alone cannot authorize a memory write.

**Data.** 80 manually authored English clauses for training and 25 separate authored paraphrases for testing, balanced by label. No private chats or account profile data. Related wording occurs across splits. There are no independent annotators or external blind test. The dataset is a development pilot.

**Training.** Frozen Google BERT, two layers, 128 hidden units; pinned revision in the training script. LoRA uses rank 8 on query/value attention plus a trainable sequence-classification head. CPU, seed 41, batch 16, 36 epochs, AdamW at 0.002. Base weights are obtained separately. See the training extra for the exact library versions used.

**Results.** 22/25 clauses correct after training. The same encoder with a fresh random classification head scored 4/25; this is an initialization check. One project clause was mistaken for global, and two ambiguous clauses were mistaken for task. See the complete per-example output in `models/english-scope-v0.2/evaluation.json`. These figures measure clause classification only. They do not measure task success or safety in production.

**Reproduce.**

```sh
pip install -e '.[ml,api,test]'
python research/train.py --out /tmp/intentos-retrained
# Use --base PATH if you have a local snapshot of the pinned revision.
INTENTOS_BASE_SNAPSHOT=/path/to/snapshot pytest -q
```

**Use the trained adapter.** From the repository root:

```python
from pathlib import Path
from intentos import Context, ScopeMem
from intentos.learned import EnglishScopeModel

model = EnglishScopeModel(Path("models/english-scope-v0.2"))
memory = ScopeMem(provider=model)
ctx = Context(project="checkout", task="fix-1", domain="engineering")
print(memory.compile("In future changes to this project, keep docs unchanged.", ctx))
```

Adapter weights and label metadata are in the Git repository. The optional provider downloads the pinned base at first load, or accepts a local snapshot for offline use.
