#!/bin/bash
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then
  exec python3 server.py
elif command -v python >/dev/null 2>&1; then
  exec python server.py
else
  echo "未找到 Python，请先安装 Python 3：https://www.python.org/downloads/"
  read -r -p "按回车关闭…" _
fi
