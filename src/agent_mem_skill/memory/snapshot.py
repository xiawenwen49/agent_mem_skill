"""记录实际提交的变化，不把未提交的尝试计入指标。"""

from difflib import unified_diff
from shutil import copytree


def contents(view):
    """读取当前分支的完整文件内容供框架比对。"""
    return {name: view.path(name).read_text() for name in view.files()}


def snapshot(logs, bank, before):
    """保存可回看的文件树与逐文件差异。"""
    after = contents(bank.view())
    copytree(bank.root, logs.root / "memory_snapshots" / logs.issue)
    changes = {
        "created": sorted(after.keys() - before.keys()),
        "deleted": sorted(before.keys() - after.keys()),
        "modified": sorted(
            k for k in before.keys() & after.keys() if before[k] != after[k]
        ),
    }
    patches = {}
    for paths in changes.values():
        for name in paths:
            patches[name] = list(
                unified_diff(
                    before.get(name, "").splitlines(True),
                    after.get(name, "").splitlines(True),
                    name,
                    name,
                )
            )
    logs.dump(f"memory_diffs/{logs.issue}.json", dict(**changes, patches=patches))
    return dict(
        **changes,
        file_count=len(after),
        size_bytes=sum(len(text.encode()) for text in after.values()),
    )
