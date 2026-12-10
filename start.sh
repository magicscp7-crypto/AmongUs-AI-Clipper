#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=================================================="
echo "  AU Studio — Among Us AI 智能剪辑工作台 (macOS/Linux)"
echo "=================================================="

if [ ! -x ".venv/bin/python" ]; then
  echo "[首次运行] 正在创建 Python 虚拟环境并启动硬件体检安装向导..."
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 .venv
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m venv .venv
  else
    echo "[错误] 未检测到 python3，请先安装 Python 3.10 ~ 3.12。"
    exit 1
  fi
  .venv/bin/python scripts/setup_wizard.py
fi

echo "正在启动 AU Studio：http://127.0.0.1:8765（按 Ctrl+C 停止）"
exec .venv/bin/python run_web.py
