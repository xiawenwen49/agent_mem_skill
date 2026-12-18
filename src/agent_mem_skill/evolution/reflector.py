"""用后一题的实际记忆使用情况评价前一题的写入策略。"""

import re
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict, model_validator


class Evidence(BaseModel):
    path: str | None = None
    trajectory_steps: list[int]
    effect: Literal["helpful", "harmful", "unused", "uncertain"]
    reason: str


class Analysis(BaseModel):
    write_quality: str
    read_quality: str
    memory_utilization: str
    missed_opportunities: str


class Proposal(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    analysis: Analysis
    evidence: list[Evidence]
    decision: Literal["keep", "update"]
    updated_read_skill: str | None = Field(default=None, max_length=3000)
    updated_write_skill: str | None = Field(default=None, max_length=3000)
    change_reason: str
    expected_improvement: str

    @model_validator(mode="after")
    def validate_update(self):
        """更新需要完整策略文本和修改理由。"""
        if self.decision == "update" and not (
            self.change_reason and (self.updated_read_skill or self.updated_write_skill)
        ):
            raise ValueError("Incomplete skill update")
        # 拒绝已观察到的协议冲突，允许模型在剩余轮次内重新提案。
        for text in (self.updated_read_skill, self.updated_write_skill):
            if text and re.search(
                r"\b(?:never|do not|don't|must not|avoid)\b[^.\n]{0,60}\b(?:finish|tool calls?|function calls?)\b|(?:不要|禁止|不得).{0,24}(?:finish|工具调用)",
                text,
                re.I,
            ):
                raise ValueError(
                    "Remove termination instructions. The framework requires a native finish call."
                )
        return self


class Reflector:
    def __init__(self, agent, prompt):
        """配置独立的只读反思会话。"""
        self.agent, self.prompt = agent, prompt

    def reflect(self, previous, current, skills, workspace):
        """用前题写入和本题检索轨迹验证策略，允许按需查阅本题写入前的文件。"""

        def finish(args):
            """检查提案所引用的文件和本轮解题步号。"""
            result = Proposal.model_validate(args)
            known = set(workspace.files()) | set(previous["changes"]["deleted"])
            steps = current["trajectory"]["result"]["steps"]
            for item in result.evidence:
                if item.path and workspace.name(workspace.path(item.path)) not in known:
                    raise ValueError("Unknown evidence file")
                if any(s < 1 or s > steps for s in item.trajectory_steps):
                    raise ValueError("Unknown solver step")
            return result

        return self.agent.run(
            "reflect",
            self.prompt,
            dict(previous=previous, current=current, skills=skills),
            workspace,
            [],
            Proposal,
            finish,
        )
