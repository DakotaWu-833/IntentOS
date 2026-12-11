# IntentOS

IntentOS compiles English user corrections into scoped, verifiable contracts for AI agents. **ScopeMem** updates and retrieves only the preferences applicable to a task. The first host is a coding agent.

## Mandarin task and project permissions

Use “本项目的测试文件一律不动。” to propose a project prohibition. After confirming it, try “本次任务，允许修改它们。” to review a task-only exception. The playground enables Mandarin by default. SDK callers can opt in with `ScopeMem(chinese_provider=ChineseEditModel())`. The [v0.9 evaluation](research/CHINESE_V09.md) includes a 48-instruction audit and the four actionable instructions that still prompted questions.

## Run locally

Use Python 3.12 and Git. From the repository root:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e '.[api,test]'
intentos demo
pytest -q
python research/replay.py
```

The demo creates a temporary Git worktree. A fixture host changes a protected test file. The verifier reports the real path and violated rule ID. A new task no longer inherits this exception.

For an interactive local demo, run `python examples/playground.py` from the repository root with the environment active. Open [the playground](http://127.0.0.1:8765/) to try English corrections, answer scope questions, and compare the resulting contract across four contexts. The playground enables the portable edit model. Select **口语表达** to review a suggestion and **确认并应用** to apply it. Check **连续试验** to replay up to 20 applied instructions together. Undo restores the previous result. Reloading the page or leaving this mode clears the history. Each request uses a fresh in-memory store and checks simulated edits. Set `INTENTOS_BASE_SNAPSHOT` with the ML extra installed to also load the optional scope adapter. The [API explorer](http://127.0.0.1:8765/docs) also exposes the standard corrections and contract endpoints, which share a separate in-memory store until the server stops.

## Embed in a host

```python
from pathlib import Path
from intentos import Context, Identity, ScopeMem
from intentos.coding import snapshot, verify

memory = ScopeMem("sqlite:///pilot.sqlite")
# Bind this identity from the authenticated host session.
who = Identity(tenant="team-a", user="developer-7")
ctx = Context(project="checkout", task="issue-12", domain="engineering")
version = memory.contract(who, ctx).revision
intent, revision = memory.correct(who, ctx, "For this patch, do not edit tests.",
                                  request_id="feedback-182", expected=version)
if intent.question:
    print(intent.question)
else:
    contract = memory.contract(who, ctx)
    if contract.conflicts:
        raise ValueError(f"Clarify competing rules: {contract.conflicts}")
    before = snapshot(Path("."))
    # Here the host consumes contract.rules and performs its normal task.
    evidence = verify(contract, before, snapshot(Path(".")))
    print(evidence)
```

The REST factory `intentos.api.create_app(memory, identify)` accepts the host's authenticated identity dependency. Clients cannot choose a tenant or user in the request body. Local calls are trusted application code. Scope matching is independent of tool authorization: a preference to allow edits never grants access to a file.

## Scope and evidence

The reference compiler accepts an explicit scope and one or two tests/docs edit preferences. It can also ask for a missing scope. An ambiguous sentence returns a question and leaves the revision unchanged. Revocation targets an active rule ID and includes a request ID and expected revision. Reuse the same request ID when retrying a committed correction.

### Apply two preferences together

```python
text = "For this patch, leave the tests alone, but you can update the docs."
revision = memory.contract(who, ctx).revision
intent, committed = memory.correct(who, ctx, text, "feedback-184", revision)
if committed is not None:
    assert [(a.key, a.value) for a in intent.actions] == [
        ("tests.edit", False), ("docs.edit", True)
    ]
    contract = memory.contract(who, ctx)
    docs_rule_id = contract.rules["docs.edit"].id
```

The existing corrections endpoint accepts the same text. For a pair, the response contains two ordered entries in `intent.actions` and a shared `intent.scope`. The single-action `key` and `value` fields are null on the pair. In the contract each rule has its own key, value, and integer ID. Both retain the complete source sentence. Use a rule's ID to revoke it and the contract revision for optimistic locking. These numbers can differ.

Use an explicit verb for each artifact and join the clauses with “and” or “but”. Both must share one scope. One event commits both preferences, and retrying that request returns the original revision. An unsupported clause, a conditional exception, or competing scopes prompts clarification before either preference takes effect.

### Answer a scope question

```python
text = "Leave the tests alone."
expected = memory.contract(who, ctx).revision
args = (who, ctx, text, "feedback-183", expected)
prompt, revision = memory.correct(*args)
if prompt.accepts_scope_reply:
    print(prompt.question)
    # In an interactive host this string comes from the user's next message.
    intent, revision = memory.correct(*args, scope_reply="Just this task.")
```

The host keeps the original text, identity, context, request ID, and expected revision while the question is open. Pending turns live in the host. A REST client sends the same body to `POST /v1/corrections` with an added `scope_reply` field. The initial response includes `intent.accepts_scope_reply = true` and `revision = null`. A committed rule retains both `intent.source` and `intent.scope_reply`.

Users can answer “this task”, “this project”, “this domain”, or “all projects”. “This domain” refers to the host's original context. If the model suggests a scope, the user can select any explicit scope. The same reply flow works when both recognized actions lack a shared scope. On a revision conflict, re-read the contract and review the pending correction before resubmitting it.

The replay dataset contains labeled context probes grouped by correction history. The baselines use the latest preference per key everywhere, or remember it only in the originating context. These are deterministic engineering baselines. No human study has been run.

See the [compound correction evaluation](research/COMPOUND_EVAL.md), [release notes](RELEASES.md), and [delivery plan](ROADMAP.md).

## Review indirect permissions

Opt into the bundled offline English model with `edit_provider=EnglishEditModel()`. The default SDK still uses explicit rules. A question mark now triggers clarification even for a single scoped permission. For a model suggestion, show the original text, scope and all proposed actions to the user. Leave memory unchanged until they accept the full set.

```python
from intentos import Context, EnglishEditModel, Identity, ScopeMem

memory = ScopeMem(edit_provider=EnglishEditModel())
who = Identity(tenant="team", user="developer")
ctx = Context(project="checkout", task="patch-1", domain="engineering")
text = "For this task, the docs are fair game but the tests are off limits."
args = (who, ctx, text, "review-1", memory.contract(who, ctx).revision)
pending, revision = memory.correct(*args)
if pending.proposal:
    print(pending.proposal.model_dump_json(indent=2))
    if input("Apply these permissions? [y/N] ").strip().lower() == "y":
        saved, revision = memory.correct(*args, confirmation=pending.proposal)
```

REST clients send the returned `intent.proposal` object as `confirmation` on the original request. Keep any `scope_reply` and the same expected revision. A changed proposal or stale revision returns HTTP 409. Unknown scope, missing targets and unsupported conditions require clarification. A trusted host must bind the authenticated user and present the confirmation UI. The echoed object checks consistency, it does not authenticate a human.

### Project exceptions and local feedback

Try **项目例外** with **连续试验** enabled. Confirm “In this project, don't edit tests unless I explicitly ask.” Then select **本次授权** and compare the current task with a new task in the same project. Only a later task permission overrides this project default. The SDK exposes `requires_explicit_request` on the proposal and saved intent. For a project condition backed by a host check, try the following example.

### Try a conditional task approval

1. Click **01 条件禁改**, then **确认并应用**. The project now prohibits editing tests unless the implementation is verified broken and you separately approve an exception.
2. Click **02 允许修改 them**. Without a matching observation, the default holds. Under **模拟验证结果** choose **已验证实现故障**. Check the referenced target and click **确认并应用**.
3. Click **03 切换到新任务**. The project prohibition still applies to the new task. Return to the original task and choose **尚未验证**. Selecting the same fault again requires fresh approval.
4. Click **评测回放** to inspect 90 recorded decisions without changing your session. Click **清空** before trying the local training examples below.

The playground simulates checks and file changes. For the trusted host evidence interface, model metrics and reproduction commands see [v0.8 methods](research/SEMANTICS.md).

### Try multiple learning rounds

If the default port is in use, run `python -m uvicorn examples.playground:app --host 127.0.0.1 --port 8769` and open [the alternate playground](http://127.0.0.1:8769/). Look for **本地运行 · v0.9.0**.

1. Select **试跑示例训练**. Review the before and after decisions, then click **试用本轮**. The playground tests a different wording, “For this task, I veto updates to the docs.” Expect a proposed task prohibition.
2. Select **试跑第二组示例** and **试用本轮**. A new sentence about changing tests should produce a project permission. You can leave both suggestions unconfirmed.
3. Select **试跑回归拦截示例**. The third example fits its label but worsens one existing decision. The second round stays active. Select **退回上一轮** to see the project sentence prompt for clarification again.

To teach your own expression, run a single English instruction mentioning tests or docs. Expand **训练反馈**, review the normalized clause, choose its meaning, opt in and select **收录本条**. Click **用我的标注训练** to compare results. Each trial checks up to 24 samples against 1,098 fixed cases and all earlier accepted labels. A tab can try up to five accepted rounds. Clear any confirmed **连续试验** history before switching models.

Only **试用本轮** changes the suggestions in this tab after a successful trial. Confirming a permission never opts a sample into training. Refreshing clears labels and restores the bundled model. Use **导出已试用轮次** before refreshing to keep a copy. **导入学习记录** shows the samples for review and reruns the checks after confirmation. These local JSON files contain plaintext clauses. Keep them private.

See [training, distillation and evaluation](research/REFINEMENT.md) for v0.7 and [the v0.6 audit and offline JSONL experiment](research/GENERALIZATION.md) for the previous model.

## English intent training

The optional LoRA adapter suggests the scope of unfamiliar English clauses. See the [model card and SDK example](research/MODEL_CARD.md) for installation, weights, evaluation and limitations.
