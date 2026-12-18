#!/usr/bin/env bash
# 限制 mini-swe-agent 只使用本地镜像。
set -euo pipefail
case "$1" in
    run) shift; exec docker run --pull=never "$@" ;;
    pull) exit 1 ;;
    *) exec docker "$@" ;;
esac
