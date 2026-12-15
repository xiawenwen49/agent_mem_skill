"""最小跨题记忆。可独立替换 retrieve 和 update。"""

import json


class Memory:
    def __init__(self):
        self.records = []

    def retrieve(self, issue_id, prompt):
        # 示例策略：只取同仓库最近一条成功记录。
        repo = issue_id.rsplit("-", 1)[0]
        for record in reversed(self.records):
            if record["id"].rsplit("-", 1)[0] == repo:
                return [record]
        return []

    def update(self, issue_id, messages, verdict):
        if not verdict.startswith("Submission PASSED"):
            return
        commands = [
            json.loads(m["content"])["command"]
            for m in messages
            if m["role"] == "assistant"
        ]
        # 最后一条是提交命令。这里只记操作示例，不自动重放。
        self.records.append(
            {"id": issue_id, "commands": [c[:200] for c in commands[:-1][-3:]]}
        )
