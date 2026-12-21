"""反思与修复使用同一份提案协议。"""

import json
import re
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError


class Proposal(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    analysis: str = Field(
        min_length=1,
        description="Markdown analysis with paths and solver steps when available.",
    )
    decision: Literal["keep", "update"]
    updated_read_skill: str | None = None
    updated_write_skill: str | None = None
    change_reason: str | None = None
    expected_improvement: str | None = None

    @field_validator("updated_read_skill", "updated_write_skill")
    @classmethod
    def check_skill(cls, text, info: ValidationInfo):
        """分别校验两侧的长度及与固定协议的冲突。"""
        if not text:
            return None
        limit = (info.context or {}).get("skill_max_chars", 4000)
        if len(text) > limit:
            raise PydanticCustomError(
                "skill_too_long",
                "Shorten from {actual_length} to at most {max_length} characters (remove at least {excess}).",
                dict(
                    actual_length=len(text), max_length=limit, excess=len(text) - limit
                ),
            )
        # 策略只能影响记忆管理，不能覆盖框架的提交要求。
        if re.search(
            r"\b(?:never|do not|don't|must not|avoid)\b[^.\n]{0,60}\b(?:finish|tool calls?|function calls?)\b|(?:不要|禁止|不得).{0,24}(?:finish|工具调用)",
            text,
            re.I,
        ):
            raise ValueError(
                "Remove termination instructions. The framework requires a native finish call."
            )
        return text

    @model_validator(mode="after")
    def validate_update(self):
        """允许单侧更新，保留策略时无需填写变更理由。"""
        changed = self.updated_read_skill or self.updated_write_skill
        if self.decision == "keep" and changed:
            raise ValueError("Omit replacement skills for keep")
        if self.decision == "update" and not (
            changed and self.change_reason and self.expected_improvement
        ):
            raise ValueError(
                "Update requires a replacement skill, change_reason and expected_improvement"
            )
        return self


def validate_proposal(args, settings):
    """将旧版证据合并进分析文本，以便离线回放历史提案。"""
    data = args.copy()
    if (
        isinstance(data.get("analysis"), dict)
        and "evidence" in data
        and data["analysis"]
    ):
        data["analysis"] = json.dumps(data["analysis"], ensure_ascii=False)
    if (
        "evidence" in data
        and isinstance(data.get("analysis"), str)
        and data["analysis"].strip()
    ):
        data["analysis"] += "\n\nEvidence\n" + json.dumps(
            data.pop("evidence"), ensure_ascii=False
        )
    return Proposal.model_validate(data, context=settings)


def validation_details(exc):
    """保留所有字段错误和长度差值，避免在错误提示中复制大段原文。"""
    if isinstance(exc, ValidationError):
        return [
            dict(
                field=".".join(map(str, e["loc"])) or "proposal",
                error_type=e["type"],
                message=e["msg"],
                **(e["ctx"] if e["type"] == "skill_too_long" else {}),
            )
            for e in exc.errors(include_input=False)
        ]
    return [
        dict(
            field="arguments",
            error_type=type(exc).__name__,
            message=str(exc)[:300]
            if isinstance(exc, ValueError)
            else type(exc).__name__,
        )
    ]
