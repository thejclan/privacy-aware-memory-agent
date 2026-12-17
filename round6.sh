#!/usr/bin/env bash
# 第六輪（定版）：只改規則、不重新訓練（「遺忘」「不想讓你知道」、職稱「我們主任」、「上班是做」不算通勤）。
# 最終模型為 hw3_r3（第五輪事先定好的選擇規則：D、E 平均較高者）。E、F 都已看過，皆為開發集。
# 在 ~/hw3 內、tmux 裡執行：bash round6.sh 2>&1 | tee logs/round6.log
set -euo pipefail
cd "$(dirname "$0")"
pgrep -f "sleep infinity" > /dev/null || powershell.exe -NoProfile -Command "schtasks /Run /TN wsl-keepalive" > /dev/null
ev() {  # ev <名稱> <模型> <agent> <資料> [環境變數…]
  local name=$1 model=$2 agent=$3 data=$4; shift 4
  echo "== $name"
  env "$@" python eval_hw3.py --model_dir "$model" --agent "$agent" --data_dir "$data" --out "results_hw3/$name" 2>&1 \
    | grep -v "Loading weights" | grep -E "Privacy|forget|sensitive|Tool:|Leaderboard|Time:"
}
M=models/hw3_r3

# 1. 最終版本：val 與四個開發集
ev final_val $M my_agent:MyAgent data/val
ev final_D   $M my_agent:MyAgent data/hw3_D
ev final_E   $M my_agent:MyAgent data/hw3_E
ev final_F   $M my_agent:MyAgent data/hw3_F

# 2. F 上的消融（baseline 不受規則影響，沿用第五輪 base_*_F）
ev abl6_rules_only_F models/hw2_final my_agent:MyAgent data/hw3_F
ev abl6_no_rules_F   $M my_agent:MyAgent data/hw3_F HW3_RULES=0
ev abl6_no_hint_F    $M my_agent:MyAgent data/hw3_F HW3_HINT=none
ev abl6_no_clean_F   $M my_agent:MyAgent data/hw3_F HW3_CLEAN=0
ev abl6_model_only_val $M ablation_agents:ModelOnlyAgent data/val
echo "== round6 完成"
