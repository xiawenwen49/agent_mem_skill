"""用后一题的实际记忆使用情况评价前一题的写入策略。"""

from .validation import Proposal, validate_proposal


class Reflector:
    def __init__(self, agent, prompt, settings):
        """配置策略长度和额外校验重试次数。"""
        self.agent, self.settings = agent, settings
        target, limit = settings["skill_target_chars"], settings["skill_max_chars"]
        if not 0 < target <= limit:
            raise ValueError("Require 0 < skill_target_chars <= skill_max_chars")
        bounds = f"\nEach replacement skill should be within {target} characters. Hard limit per skill: {limit} characters."
        self.prompt = prompt + bounds
        self.retries = settings["max_validation_retries"]
        if type(self.retries) is not int or self.retries < 0:
            raise ValueError("max_validation_retries must be a nonnegative integer")

    def reflect(self, previous, current, skills, workspace):
        """在同一反思会话内校验提案，记录每次被拒的提交。"""
        operations = []
        self.stats = dict(failures=[], warnings=[])

        def finish(args):
            """按本次实验的配置校验反思提案。"""
            return validate_proposal(args, self.settings)

        try:
            proposal = self.agent.run(
                "reflect",
                self.prompt,
                dict(previous=previous, current=current, skills=skills),
                workspace,
                operations,
                Proposal,
                finish,
                max_validation_retries=self.retries,
            )
        finally:
            # 即使最终回退，也保留每次校验的完整反馈。
            self.stats["failures"] = [
                dict(
                    phase="reflect",
                    step=op["step"],
                    candidate=op["candidate"],
                    errors=op["errors"],
                )
                for op in operations
                if "candidate" in op
            ]
        for side in ("read", "write"):
            text = getattr(proposal, f"updated_{side}_skill") or ""
            if len(text) > self.settings["skill_target_chars"]:
                warning = f"{side} skill length {len(text)} exceeds target {self.settings['skill_target_chars']}"
                self.stats["warnings"].append(warning)
                print(f"[reflect] {warning}", flush=True)
        return proposal
