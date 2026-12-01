#!/usr/bin/env bash
set -uo pipefail

# 三组真机消融实验一键复现脚本（执行 -> Kimi 3.1 Pro 统一盲评 -> 汇总报告）
# 用法：
#   bash scripts/run_ablation.sh          # 默认每题 2 遍（共 60 条轨迹，含 pass^2）
#   bash scripts/run_ablation.sh 1        # 每题 1 遍（共 30 条轨迹）
# macOS 长时间批量运行时可加 caffeinate -dimsu 防止系统休眠：
#   caffeinate -dimsu bash scripts/run_ablation.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
export PATH="$HOME/platform-tools:$PATH"

# 清除终端代理变量，确保火山方舟北京接口直连稳定
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY

RUNS="${1:-2}"
OUT_ROOT="${2:-runs/ablation_20261201}"
mkdir -p "$OUT_ROOT"
LOG="$OUT_ROOT/ablation.log"

cleanup() {
  adb shell svc power stayon false >/dev/null 2>&1 || true
}
trap cleanup EXIT

{
  echo "============================================================"
  echo "[开始时间] $(date '+%Y-%m-%d %H:%M:%S')"
  echo "[实验配置] 3 组 × 10 题 × 每题 ${RUNS} 遍｜统一盲评裁判：ark_plan_kimi"
  echo "[输出目录] ${OUT_ROOT}"
  echo "============================================================"

  adb shell svc power stayon usb >/dev/null 2>&1 || true

  echo ""
  echo ">>> 0/5 真机应用检查"
  ./ppa check-apps

  echo ""
  echo ">>> 1/5 组 1：v0 基线框架 + doubao-seed-2.1-pro（$(date '+%H:%M:%S')）"
  ./ppa batch --config v0 --model ark_plan_doubao_pro --runs "$RUNS" --out-dir "$OUT_ROOT/g1_v0_doubao" --resume

  echo ""
  echo ">>> 2/5 组 2：v1 加强框架 + doubao-seed-2.1-pro（$(date '+%H:%M:%S')）"
  ./ppa batch --config v1 --model ark_plan_doubao_pro --runs "$RUNS" --out-dir "$OUT_ROOT/g2_v1_doubao" --resume

  echo ""
  echo ">>> 3/5 组 3：v1 加强框架 + deepseek-v4.1-flash（$(date '+%H:%M:%S')）"
  ./ppa batch --config v1 --model ark_plan_deepseek --runs "$RUNS" --out-dir "$OUT_ROOT/g3_v1_deepseek" --resume

  echo ""
  echo ">>> 4/5 统一第三方多模态盲评：kimi-k3.1-pro（$(date '+%H:%M:%S')）"
  ./ppa grade --runs-dir "$OUT_ROOT" --judge-model ark_plan_kimi

  echo ""
  echo ">>> 5/5 生成消融对比报告（$(date '+%H:%M:%S')）"
  ./ppa report --runs-dir "$OUT_ROOT" --out-md reports/ablation_report.md --out-csv reports/results.csv

  echo ""
  echo "============================================================"
  echo "[全部完成] $(date '+%Y-%m-%d %H:%M:%S')"
  echo "报告文件：reports/ablation_report.md 与 reports/results.csv"
  echo "人工抽检校准：./ppa review --runs-dir ${OUT_ROOT} --sample 12"
  echo "============================================================"
} 2>&1 | tee -a "$LOG"
