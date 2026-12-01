#!/usr/bin/env bash
# 一键初始化 macOS 运行环境：ADB、Python 虚拟环境、离线单元测试与手机中文输入法（ADB Keyboard）。可重复执行。
set -u
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
chmod +x ppa scripts/setup_mac.sh scripts/run_ablation.sh 2>/dev/null || true

step() { printf "\n=== %s ===\n" "$1"; }

step "1/5 安装或检查 ADB（安卓调试桥）"
if ! command -v adb >/dev/null 2>&1 && [ -x "$HOME/platform-tools/adb" ]; then
  export PATH="$HOME/platform-tools:$PATH"
fi
if ! command -v adb >/dev/null 2>&1 && command -v brew >/dev/null 2>&1; then
  echo "使用 Homebrew 安装 android-platform-tools..."
  brew install --cask android-platform-tools || true
fi
if ! command -v adb >/dev/null 2>&1; then
  echo "尝试直接下载 Google 官方 platform-tools..."
  curl -fL -o /tmp/platform-tools.zip https://dl.google.com/android/repository/platform-tools-latest-darwin.zip \
    && unzip -q -o /tmp/platform-tools.zip -d "$HOME" \
    && export PATH="$HOME/platform-tools:$PATH" \
    && (grep -q 'platform-tools' "$HOME/.zshrc" 2>/dev/null || echo 'export PATH="$HOME/platform-tools:$PATH"' >> "$HOME/.zshrc")
fi
if command -v adb >/dev/null 2>&1; then
  adb version | head -1
else
  echo "[!!] adb 安装失败，请手动安装 Android Platform-Tools 后重试"
  exit 1
fi

step "2/5 准备 Python 虚拟环境（.venv）"
PY=""
for c in python3.13 python3.12 python3.11 python3.10 python3; do
  if command -v "$c" >/dev/null 2>&1; then PY=$(command -v "$c"); break; fi
done
if [ -z "$PY" ]; then
  echo "[!!] 未找到 python3，请先运行 xcode-select --install 或安装 Python 3.11+"
  exit 1
fi
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -m pip install -q --upgrade pip >/dev/null 2>&1 || true
.venv/bin/python -m pip install -q -r requirements.txt \
  || .venv/bin/python -m pip install -q -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
  || { echo "[!!] Python 依赖安装失败，请检查网络连接后重试"; exit 1; }
.venv/bin/python -c "import yaml, PIL, requests; print('Python 依赖检查通过')"

step "3/5 初始化本地密钥模板与离线自测"
if [ ! -f keys.env ]; then
  cp keys.env.example keys.env
  echo "已生成本地 keys.env（已被 .gitignore 忽略，不会被提交到 Git）"
fi
.venv/bin/python -m unittest discover -s tests -v

step "4/5 检查真机连接与中文输入法（ADB Keyboard）"
STATE=$(adb get-state 2>/dev/null || true)
if [ "$STATE" != "device" ]; then
  adb devices
  echo "当前尚未检测到已授权手机：请在手机开发者选项开启 USB 调试、连接数据线并允许授权，再重跑 bash scripts/setup_mac.sh"
else
  if adb shell ime list -a -s 2>/dev/null | grep -q com.android.adbkeyboard; then
    echo "ADB Keyboard 中文输入法已安装"
  else
    [ -f ADBKeyboard.apk ] || curl -fL -o ADBKeyboard.apk https://github.com/senzhk/ADBKeyBoard/raw/master/ADBKeyboard.apk \
      || echo "[WARN] ADBKeyboard.apk 自动下载失败，可手动下载后运行 adb install -r ADBKeyboard.apk"
    if [ -f ADBKeyboard.apk ]; then
      echo "正在给手机安装 ADB Keyboard，请留意手机屏幕上的允许安装弹窗..."
      adb install -r ADBKeyboard.apk || echo "[WARN] 安装被拦截：请在手机开发者选项开启“USB 安装”后重跑 bash scripts/setup_mac.sh"
    fi
  fi
  adb shell ime enable com.android.adbkeyboard/.AdbIME >/dev/null 2>&1 || true
fi

step "5/5 完成提示"
echo "下一步请依次执行："
echo "  1. 填入火山引擎方舟 API Key：open -e keys.env"
echo "  2. 真机与模型连通体检：./ppa doctor --model ark_plan_doubao_pro"
echo "  3. 检查评测应用包名：./ppa check-apps"
echo "  4. 启动交互式个人智能体：./ppa chat --model ark_plan_doubao_pro"
