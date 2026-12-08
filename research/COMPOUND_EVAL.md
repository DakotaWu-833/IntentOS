# Whole-sentence evaluation of English edit preferences

The evaluator sends each original sentence to `ScopeMem.correct` with an empty history and the default reference compiler. It compares the complete returned action set, scope, clarification decision, revision, and resulting contract to the annotated outcome. It then changes the task, project, domain, and all three together in four separate probes. Both versions use the same 32 rows and scoring code.

## Samples

The development split contains eight IntentOS and eight Django cases. The test split contains eight CPython and eight Fedora python-pytest-notebook cases. Each case carries a project context, original text, expected scope and rules, or an explanation for seeking clarification. The harness fixes the starting task and domain across cases to isolate scope behavior. The splits and v0.3.0 results were committed in `8975c12` before changing the compiler.

Twenty-nine examples are authored scenarios. Their project labels identify replay contexts, not actual project policies. Three additional examples are short excerpts of public review feedback, with source URLs on the corresponding rows. They ask for concrete deliverables such as regression coverage, release notes, or packaging a README. Each requires clarification in the current edit-permission vocabulary. The test split contains two of these excerpts. Scoring an excerpt as correct here means that the compiler avoided committing an inadequate permission rule. It does not measure fulfillment of the request.

There was no model training for this comparison. The same author prepared the fixtures and implemented the grammar. Project grouping prevents project overlap, but familiar vocabulary occurs in both splits. These results measure regression behavior on a small pilot set. Independent annotation and a blind sample of naturally occurring permissions remain future work.

## Results

| Split and expected decision | v0.3.0 | v0.4.0 |
| --- | ---: | ---: |
| Development, two rules | 0/8 | 8/8 |
| Development, one rule | 2/2 | 2/2 |
| Development, clarify | 6/6 | 6/6 |
| **Development, all** | **8/16** | **16/16** |
| Held-out projects, two rules | 0/9 | 7/9 |
| Held-out projects, one rule | 2/2 | 2/2 |
| Held-out projects, clarify | 5/5 | 5/5 |
| **Held-out projects, all** | **7/16** | **14/16** |

Neither version wrote just one rule for an expected pair, committed a rule for a clarification case, or leaked a rule into an excluded context on this dataset. v0.3.0 deferred all pairs. The v0.4.0 misses were `cpython-5` (“fair game” and “off limits”) and `fedora-pytest-notebook-4` (“as they are” and “edits to tests are fine”). Both returned questions and left memory at revision zero. Indirect permissions and prohibitions are candidates for a separately labeled training set.

## Reproduce

Run from the repository root in the SDK environment. The evaluator imports whichever SDK source is on `PYTHONPATH`.

```sh
baseline_dir=$(mktemp -d)
git archive v0.3.0 src | tar -x -C "$baseline_dir"
PYTHONPATH="$baseline_dir/src" python research/compound_replay.py > /tmp/intent-v03.json
diff -u research/results/compound-v0.3.json /tmp/intent-v03.json
PYTHONPATH=src python research/compound_replay.py > /tmp/intent-v04.json
diff -u research/results/compound-v0.4.json /tmp/intent-v04.json
```
