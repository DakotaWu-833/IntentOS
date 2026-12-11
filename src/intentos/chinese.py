"""Opt-in Mandarin tests/docs permissions. Every supported instruction needs review."""
from importlib.resources import files
import json
import re
import unicodedata

from .edits import probabilities
from .types import Context, EditAction, EditProposal, Intent, Scope

LABELS = ("allow", "deny", "unknown")
CJK = re.compile(r"[\u3400-\u9fff]")
TARGET = re.compile(r"说明文档|项目文档|文档|单元测试|测试用例|测试文件|测试")
TASK_NAME = r"(?:本次|这次|当前|这个|该)(?:任务|补丁)"
PROJECT_NAME = r"(?:本|这个|当前|该)(?:项目|仓库)"
QUALIFIER = r"(?:仅限?|只限|限于)?"
SCOPE_NAME = rf"{QUALIFIER}(?:(?P<task>{TASK_NAME})|(?P<project>{PROJECT_NAME}))"
PREFIX_SCOPE = re.compile(rf"^(?:在)?{SCOPE_NAME}(?:中|里)?(?:的)?\s*[,、]?\s*")
ABOUT_SCOPE = re.compile(rf"^就{SCOPE_NAME}而言\s*,?\s*")
SUFFIX_SCOPE = re.compile(rf"\s*,\s*{SCOPE_NAME}$")
THIS_TIME = re.compile(r"^就这次而言\s*,?\s*")

VERB = r"(?:修改|更改|编辑|更新|改动|调整|改|动|碰)"
ALLOW = r"(?:可以|允许|准许|同意|许可|可)"
DENY = r"(?:不要|不许|不能|不准|不得|禁止|不可以|不可|不允许|请勿|别|不)"
MODIFIER = r"(?:直接|按需|再)?"
ALLOW_PATTERNS = (
    rf"(?:我|你)?(?:请)?(?:先)?{ALLOW}(?:你)?{MODIFIER}{VERB}X",
    rf"X{ALLOW}{MODIFIER}{VERB}",
    rf"X(?:随你|尽管|放开|放手){VERB}(?:吧)?",
    rf"(?:你)?{VERB}X(?:没问题|我没意见)",
    rf"我不反对你{VERB}X",
)
DENY_PATTERNS = (
    rf"(?:我)?(?:请)?(?:先|暂时)?{DENY}(?:你)?{MODIFIER}{VERB}X",
    rf"X(?:请)?(?:先|一律|谁也|谁都|都)?{DENY}{MODIFIER}{VERB}",
    r"(?:请)?(?:保持|保留)X(?:不变|原样)",
    r"X(?:请)?(?:先)?(?:保持|保留)(?:不变|原样)",
)
REVIEW_PATTERNS = {
    "allow": re.compile("|".join(ALLOW_PATTERNS)),
    "deny": re.compile("|".join(DENY_PATTERNS)),
}


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().removesuffix("。").strip()


def _scope_and_body(value: str):
    for pattern in (ABOUT_SCOPE, PREFIX_SCOPE):
        match = pattern.match(value)
        if match:
            scope = Scope.TASK if match["task"] else Scope.PROJECT
            return scope, value[match.end():]
    match = THIS_TIME.match(value)
    if match:
        return Scope.TASK, value[match.end():]
    match = SUFFIX_SCOPE.search(value)
    if match:
        scope = Scope.TASK if match["task"] else Scope.PROJECT
        return scope, value[:match.start()]
    return None, value


def parts(text: str):
    scope, body = _scope_and_body(normalized(text))
    targets = TARGET.findall(body)
    key = None
    if len(targets) == 1:
        key = "docs.edit" if "文档" in targets[0] else "tests.edit"
    return scope, key, TARGET.sub("X", body)


def features(text: str):
    padded = "^" + text + "$"
    return ["#"] + [padded[i:i+n] for n in (1,2,3) for i in range(len(padded)-n+1)]


def task_reference(text: str):
    match = re.fullmatch(r"(?:仅限?|只限)?(?:本次|这次|当前)任务[,、]?(可以|允许|不许|不要|禁止)(?:修改|改动|改)它们", normalized(text))
    return None if not match else match[1] in {"可以", "允许"}


class ChineseEditModel:
    def __init__(self):
        data = json.loads(files("intentos").joinpath("chinese_edit.json").read_text(encoding="utf-8"))
        self.weights, self.threshold = data["weights"], data["threshold"]

    def classify(self, body):
        scores = probabilities(self.weights, features(body))
        idx = scores.index(max(scores))
        return LABELS[idx], scores[idx]

    def compile(self, text: str, context: Context, *, scope_reply=None):
        raw = text.strip()
        if not 0 < len(raw) <= 4096:
            raise ValueError("Feedback must contain 1 to 4096 characters.")
        scope, key, body = parts(raw)
        if not scope or not key or scope_reply is not None or len(body) > 80:
            return Intent(source=raw, question="请在同一句中明确当前任务或项目，以及要修改的测试或文档。")
        label, score = self.classify(body)
        pattern = REVIEW_PATTERNS.get(label)
        if score < self.threshold or not pattern or not pattern.fullmatch(body):
            return Intent(source=raw, question="请明确说明允许还是禁止修改；疑问、转述和条件指令需要澄清。")
        p = EditProposal(source=raw, scope=scope, context=context, actions=(EditAction(key=key,value=label=="allow"),))
        return Intent(source=raw, scope=scope, proposal=p, question="请核对文件类别、适用范围和权限，再确认。")
