"""兼容原有 python run_debug.py --count 1 入口。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from agent_mem_skill.benchmark.runner import main

if __name__ == "__main__":
    main()
