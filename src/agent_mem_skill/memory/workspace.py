"""文件工具只接受虚拟根 /memory_bank 下的普通文本路径。"""

from pathlib import Path, PurePosixPath


class Workspace:
    def __init__(self, root: Path, *, writable=False):
        """将虚拟根绑定到单个阶段的独立目录。"""
        if root.is_symlink() or not root.is_dir():
            raise ValueError("Invalid memory root")
        self.root = root.resolve()
        self.writable = writable
        self.viewed = set()

    def path(self, name):
        """逐段检查路径，禁止越界、链接和特殊文件。"""
        if not isinstance(name, str) or not name or "\x00" in name or "\\" in name:
            raise ValueError("Invalid path")
        path = PurePosixPath(name)
        if len(path.parts) > 64:
            raise ValueError("Too many path components")
        if path.is_absolute():
            path = path.relative_to("/memory_bank")
        if ".." in path.parts:
            raise ValueError("Parent paths are forbidden")
        current = self.root
        for part in path.parts:
            current = current / part
            if current.is_symlink():
                raise ValueError("Links are forbidden")
            if current.exists() and not current.is_dir():
                if not current.is_file() or current.stat().st_nlink != 1:
                    raise ValueError("Only plain files are allowed")
        return current

    def name(self, path):
        """返回对模型可见的稳定文件名。"""
        return "/memory_bank/" + path.relative_to(self.root).as_posix()

    def files(self, directory="/memory_bank"):
        """列出指定目录所有已检查的文件。"""
        folder = self.path(directory)
        if not folder.is_dir():
            raise ValueError("Directory not found")
        result = []
        for entry in sorted(folder.rglob("*")):
            checked = self.path(self.name(entry))
            if checked.is_file():
                result.append(self.name(checked))
        return result

    def read(self, path, offset=0):
        """分页读取文本，记录实际查看过的来源。"""
        file = self.path(path)
        if not file.is_file() or offset < 0:
            raise ValueError("Invalid file or offset")
        text = file.read_text(encoding="utf-8")
        if offset >= len(text) and offset:
            raise ValueError("Offset outside file")
        self.viewed.add(self.name(file))
        return dict(
            path=self.name(file), content=text[offset : offset + 8000], length=len(text)
        )

    def search(self, query, path="/memory_bank"):
        """在文件中做字面量搜索，返回带行号的匹配片段。"""
        if not query:
            raise ValueError("Empty query")
        matches = []
        for name in self.files(path):
            for number, line in enumerate(self.path(name).read_text().splitlines(), 1):
                pos = line.casefold().find(query.casefold())
                if pos >= 0:
                    self.viewed.add(name)
                    matches.append(
                        dict(
                            path=name,
                            line=number,
                            text=line[max(0, pos - 80) : pos + 160],
                        )
                    )
                    if len(matches) >= 24:
                        return matches
        return matches

    def change(self, tool, path, **args):
        """在写入副本内执行文件变更，自动创建父目录。"""
        if not self.writable:
            raise ValueError("Read-only workspace")
        file = self.path(path)
        if file == self.root or file.is_dir():
            raise ValueError("Expected a file")
        if tool != "write_file" and not file.is_file():
            raise ValueError("File not found")
        if tool == "delete_file":
            file.unlink()
        elif tool == "move_file":
            target = self.path(args["destination"])
            if target.exists():
                raise ValueError("Destination exists")
            target.parent.mkdir(parents=True, exist_ok=True)
            file.rename(target)
        elif tool in ("write_file", "edit_file"):
            if tool == "edit_file":
                text = file.read_text()
                old = args["old"]
                if not old or text.count(old) != 1:
                    raise ValueError("Expected exactly one match")
                content = text.replace(old, args["new"], 1)
            else:
                content = args["content"]
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(content, encoding="utf-8")
        else:
            raise ValueError("Unknown tool")
        return dict(ok=True, path=self.name(file))
