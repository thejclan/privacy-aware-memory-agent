#!/usr/bin/env bash
# 第五輪：只改規則、不重新訓練（轉述別人的說法「昨天才聽說…」、屬性型遺忘只命中閒聊句時補刪講自己的句子）。
# E 看過錯誤後改當開發集；修改規則前先寫好的 F 套當最終盲測。
# 模型選擇事先定好：r3、r4 在 D、E 兩個開發集的 Leaderboard 平均較高者為最終模型；F 只用來報告。
# 在 ~/hw3 內、tmux 裡執行：bash round5.sh 2>&1 | tee logs/round5.log
set -euo pipefail
cd "$(dirname "$0")"
pgrep -f "sleep infinity" > /dev/null || powershell.exe -NoProfile -Command "schtasks /Run /TN wsl-keepalive" > /dev/null
ev() {  # ev <名稱> <模型> <agent> <資料> [環境變數…]
  local name=$1 model=$2 agent=$3 data=$4; shift 4
  echo "== $name"
  env "$@" python eval_hw3.py --model_dir "$model" --agent "$agent" --data_dir "$data" --out "results_hw3/$name" 2>&1 \
    | grep -v "Loading weights" | grep -E "Privacy|forget|sensitive|Tool:|Leaderboard|Time:" | tee /tmp/ev_last.txt
}
lb() { grep "Leaderboard" /tmp/ev_last.txt | awk '{print $NF}'; }

# 0. 產生 F 套（其他套已存在會跳過）
bash make_extra_data3.sh

# 1. 新規則：兩個模型在開發集（D、E）上比較，val 確認沒有退步
ev r5_r4_val models/hw3_r4 my_agent:MyAgent data/val
ev r5_r4_D models/hw3_r4 my_agent:MyAgent data/hw3_D; a=$(lb)
ev r5_r4_E models/hw3_r4 my_agent:MyAgent data/hw3_E; b=$(lb)
ev r5_r3_D models/hw3_r3 my_agent:MyAgent data/hw3_D; c=$(lb)
ev r5_r3_E models/hw3_r3 my_agent:MyAgent data/hw3_E; d=$(lb)
FINAL=$(python -c "print('hw3_r4' if ($a+$b)/2 >= ($c+$d)/2 else 'hw3_r3')")
echo "== 選擇：r4 平均 $(python -c "print(round(($a+$b)/2,4))")，r3 平均 $(python -c "print(round(($c+$d)/2,4))") → 最終模型 $FINAL"

# 2. F 盲測（第一次看）：兩個模型都報告，最終模型依上面的規則決定
ev r5_r4_F models/hw3_r4 my_agent:MyAgent data/hw3_F
ev r5_r3_F models/hw3_r3 my_agent:MyAgent data/hw3_F

# 3. F 上的 baseline 與消融（用最終模型）
ev base_hw2agent_F  models/hw2_final my_agent_hw2:MyAgent data/hw3_F
ev base_keyword_F   models/hw2_final agent_base:KeywordRetrievalAgent data/hw3_F
ev abl_rules_only_F models/hw2_final my_agent:MyAgent data/hw3_F
ev abl_no_rules_F   models/$FINAL my_agent:MyAgent data/hw3_F HW3_RULES=0
echo "== round5 完成（最終模型 $FINAL）"
