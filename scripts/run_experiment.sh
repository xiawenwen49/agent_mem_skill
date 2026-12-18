#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# 在加载 Python 依赖前生成统一 ID，日志与两个实验目录共用。
mkdir -p output/log
RUN_ID="experiment_$(date +%Y%m%d_%H%M%S_%6N)"
export RUN_ID
log_file="output/log/${RUN_ID}.log"
# 独占创建私有日志，遇到同名文件时退出，保护已有记录。
(umask 077; set -C; : > "$log_file")
printf 'Log: %s\n' "$PWD/$log_file"

# 合并标准输出和错误输出，实时显示并保存。pipefail 保留实验失败状态。
.venv/bin/python -u -m agent_mem_skill.experiment "$@" 2>&1 | tee -a "$log_file"
