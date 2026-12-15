"""只读监控 tablib 第 8 层。工作目录由 download_tablib.sh 设置。"""

import json
import math
import sys
import time
from pathlib import Path

MIB = 1024 * 1024
WINDOW = 600


def snapshot(layer, now):
    size = layer["size"]
    count = math.ceil(size / MIB)
    full = Path(layer["digest"].split(":")[1])
    completed = []
    for i in range(count):
        try:
            stat = Path(f"chunk-{i:03d}").stat()
        except FileNotFoundError:
            continue
        if stat.st_size == min(MIB, size - i * MIB):
            completed.append((stat.st_mtime, stat.st_size))

    done = sum(n for _, n in completed)
    if full.is_file() and full.stat().st_size == size:
        done = size
    # 只统计窗口内新增的完整分段，避免把启动前的全部缓存当成刚下载的数据。
    recent = sorted((t, n) for t, n in completed if now - WINDOW < t <= now)
    if len(recent) < len(completed):
        rate = sum(n for _, n in recent) / WINDOW
    elif len(recent) >= 2:
        # 刚开始下载时，用首个分段作为时间起点，扣除该段字节数。
        rate = sum(n for _, n in recent[1:]) / max(1, now - recent[0][0])
    else:
        rate = 0

    speed = f"{rate / 1024:.1f} KiB/s" if rate else "等待新分段"
    eta = "--:--:--"
    if rate or done == size:
        seconds = math.ceil((size - done) / rate) if done < size else 0
        hours, rest = divmod(seconds, 3600)
        eta = f"{hours:02}:{rest // 60:02}:{rest % 60:02}"
    return (
        f"第 8 层 {count if done == size else len(completed)}/{count} "
        f"({done / size:.1%})  {done / MIB:.1f}/{size / MIB:.1f} MiB  "
        f"平均 {speed}  预计剩余 {eta}",
        done == size,
    )


def main():
    layer = json.loads(Path("amd64.json").read_text())["layers"][7]
    while True:
        line, finished = snapshot(layer, time.time())
        once = "--status" in sys.argv
        redraw = sys.stdout.isatty() and not (finished or once)
        print(line, end="\033[K\r" if redraw else "\n", flush=True)
        if finished or once:
            return
        time.sleep(5 if redraw else 30)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
