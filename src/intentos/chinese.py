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
SCOPE = re.compile(r"^(?:在)?(?:(?P<task>(?:仅限?|只限)?(?:本次|这次|当前|这个)(?:任务|补丁))|"
                   r"(?P<project>(?:本|这个|当前)(?:项目|仓库)))(?:中|里)?[,、]?")
VERB = r"(?:修改|更改|编辑|更新|改动|调整|改|动|碰)"
ALLOW = r"(?:可以|可|允许|准许|同意|许可)"
DENY = r"(?:不要|不许|不能|不准|不得|禁止|不可|不允许|不可以|请勿|别)"
PREFIX = r"(?:我)?(?:请)?(?:先)?"
REVIEW_PATTERNS = {label: re.compile(
    rf"{PREFIX}(?:{op})(?:你)?(?:直接|按需|再)?{VERB}X|X(?:{op})(?:直接|按需)?{VERB}"
    + (r"|(?:请)?(?:保持|保留)X(?:不变|原样)|X(?:保持|保留)(?:不变|原样)" if label == "deny" else "")
) for label, op in [("allow", ALLOW), ("deny", DENY)]}


def normalized(text: str) -> str:
    return unicodedata.normalize("NFKC", text).strip().removesuffix("。").strip()


def parts(text: str):
    value = normalized(text)
    match = SCOPE.match(value)
    body = value[match.end():] if match else value
    targets = TARGET.findall(body)
    key = ("docs.edit" if "文档" in targets[0] else "tests.edit") if len(targets) == 1 else None
    return (Scope.TASK if match and match["task"] else Scope.PROJECT if match else None,
            key, TARGET.sub("X", body))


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
