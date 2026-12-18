#!/usr/bin/env bash
# 补齐本机已有的 tablib 镜像缓存，校验后导入 Docker。
# 依赖 .tools/docker-prep 中的 amd64.json 和包含前 6 层的 tablib.tar。

# 命令失败、变量未定义或管道中任一步失败时退出，避免导入未通过校验的镜像。
set -euo pipefail
cd "$(dirname "$0")/../.tools/docker-prep"

# 不继承当前终端的代理设置。监控模式只读本地文件，不联网、不占下载锁。
direct=(env -i PATH=/usr/bin:/bin HOME="$PWD" NO_PROXY='*' no_proxy='*')
monitor=("${direct[@]}" ../../.venv/bin/python ../../tablib_progress.py)
case "${1:-}" in
    --watch|--status) exec "${monitor[@]}" "$1" ;;
    "") ;;
    *) echo "用法: bash scripts/download_tablib.sh [--watch|--status]" >&2; exit 2 ;;
esac

# 文件描述符 9 持有独占锁，避免重复下载。
exec 9>tablib.lock
flock -n 9 || { echo '已有下载脚本在运行，可用 --watch 查看进度。'; exit 1; }

# 后台监控不继承锁。完成、失败或中断时只结束本脚本启动的监控进程。
"${monitor[@]}" --watch 9>&- &
monitor_pid=$!
# 停止后台进度监控并恢复终端输出。
stop_monitor() {
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" 2>/dev/null || true
    printf '\n'
}
trap stop_monitor EXIT

# 之前单独启动的 fetch.py 不持有上述锁，等它结束后再检查是否需要续传。
while pgrep -u "$(id -u)" -f '^\.\./\.\./\.venv/bin/python fetch\.py$' >/dev/null; do
    sleep 5
done

# 只有 fetch.py 联网，直连 docker.1ms.run，复用大小匹配的分段。
if [[ ! -s a6a42655d7df7adabf2dfd881569f34bc6998b8a1b8bf4d36d598c67a7312700 ]]; then
    "${direct[@]}" ../../.venv/bin/python fetch.py
fi
stop_monitor
trap - EXIT
"${monitor[@]}" --status

# 本地校验镜像清单、配置和全部 9 层，打包为 tablib-verified.tar。
"${direct[@]}" ../../.venv/bin/python assemble.py

# 临时以 docker 组权限导入本地归档，成功后打印镜像 ID。不会执行 docker pull。
sg docker -c 'docker load -i tablib-verified.tar && docker image inspect pgasawa2/continual-learning-bench:tablib --format "{{.Id}}"'
