"""分支独立的文件记忆库，写操作在临时副本中完成。"""

from contextlib import contextmanager
from shutil import copytree
from pathlib import Path
from tempfile import TemporaryDirectory
from .workspace import Workspace


class MemoryBank:
    def __init__(self, root, source=None):
        """初始化空库，分叉时复制共享预热结束时的文件。"""
        self.root = root
        root.parent.mkdir(parents=True, exist_ok=True)
        if source:
            source.view().files()
            copytree(source.root, root, symlinks=True)
        else:
            root.mkdir(mode=0o700)

    def view(self):
        """创建新的只读视图，隔离本次检索的引用集合。"""
        return Workspace(self.root)

    @contextmanager
    def transaction(self):
        """仅当代理正常 finish 时替换整个目录，异常时丢弃副本。"""
        self.view().files()
        with TemporaryDirectory(dir=self.root.parent) as tmp:
            work = Path(tmp) / "work"
            backup = work.parent / "previous"
            copytree(self.root, work, symlinks=True)
            workspace = Workspace(work, writable=True)
            yield workspace
            workspace.files()
            # 同一文件系统内重命名，失败则恢复原目录。
            self.root.rename(backup)
            try:
                work.rename(self.root)
            except BaseException:
                backup.rename(self.root)
                raise
