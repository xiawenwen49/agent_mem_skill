"""实验内的只追加策略版本库。"""


class SkillLibrary:
    def __init__(self, folder):
        """从输入目录加载不可变的起始版本。"""
        self.versions = [
            dict(
                version="v0",
                parent=None,
                **{
                    key: (folder / f"{key}.md").read_text().strip()
                    for key in ("read", "write")
                },
            )
        ]

    def current(self):
        """返回当前生效的策略对。"""
        return self.versions[-1]

    def commit(self, proposal, previous, current, final):
        """仅在实际文本改变时创建新版本。"""
        old = self.current()
        if proposal.decision != "update":
            return
        # 单独更新一侧时继承另一侧，拒绝无内容的变更。
        pair = {
            k: getattr(proposal, f"updated_{k}_skill") or old[k]
            for k in ("read", "write")
        }
        if all(old[k] == pair[k] for k in pair):
            return
        self.versions.append(
            dict(
                **pair,
                version=f"v{len(self.versions)}",
                parent=old["version"],
                evidence_instances=[previous, current],
                reason=proposal.change_reason,
                effective_from_write=current,
                awaiting_downstream_at_end=final,
            )
        )

    def save(self, logs):
        """为新版本保存两份可读 Markdown 和一条历史记录。"""
        current = self.current()
        folder = logs.root / "skill_library" / current["version"]
        if folder.exists():
            return
        folder.mkdir(parents=True)
        for name in ("read", "write"):
            (folder / f"{name}.md").write_text(current[name] + "\n")
        history = {k: v for k, v in current.items() if k not in ("read", "write")}
        with (folder.parent / "history.jsonl").open("a") as stream:
            stream.write(logs.encode(history) + "\n")
