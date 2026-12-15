#!/usr/bin/env bash
# 第三輪（最終）：B 套也加入訓練，從 HW2 最終模型接著訓練（hw3_r3）；
# 接著第一次看 D 盲測，並在 val / D 上跑完報告需要的 baseline 與消融。
# 在 ~/hw3 內、tmux 裡執行：bash round3.sh 2>&1 | tee logs/round3.log
set -euo pipefail
cd "$(dirname "$0")"
MM3=${MM3:-/home/isai-lab/hw1/minimind-3}
pgrep -f "sleep infinity" > /dev/null || powershell.exe -NoProfile -Command "schtasks /Run /TN wsl-keepalive" > /dev/null
ev() {  # ev <名稱> <模型> <agent> <資料> [環境變數…]
  local name=$1 model=$2 agent=$3 data=$4; shift 4
  echo "== $name"
  env "$@" python eval_hw3.py --model_dir "$model" --agent "$agent" --data_dir "$data" --out "results_hw3/$name" 2>&1 \
    | grep -v "Loading weights" | grep -E "Privacy|forget|sensitive|Tool:|Leaderboard|Time:"
}

# 1. SFT 資料：train + A + C + B（B 不再當開發集；D 仍然沒看過）
[ -f data/sft/sft3_r3.jsonl ] || python build_sft_data3.py --model_dir "$MM3" --out data/sft/sft3_r3.jsonl \
  --sources data/train data/hw3_A data/hw3_C data/hw3_B --value_aug 0.5 --n_extra 2 --seed 42

# 2. 從 HW2 最終模型接著訓練
[ -f models/hw3_r3/config.json ] || python train_sft.py --base_model models/hw2_final --data data/sft/sft3_r3.jsonl \
  --out_dir models/hw3_r3 --epochs 2 --lr 2e-5 --tool_bs 16 --read_bs 4 --lm_weight 0.5 --seed 42 \
  > logs/train_hw3_r3.log 2>&1
tail -1 logs/train_hw3_r3.log

# 3. 最終模型：val 與 D 盲測（第一次看 D）
ev r3_val models/hw3_r3 my_agent:MyAgent data/val
ev r3_D   models/hw3_r3 my_agent:MyAgent data/hw3_D
ev r2h_D  models/hw3_r2h my_agent:MyAgent data/hw3_D

# 4. D 上的 baseline
ev base_hw2agent_D models/hw2_final my_agent_hw2:MyAgent data/hw3_D
ev base_keyword_D  models/hw2_final agent_base:KeywordRetrievalAgent data/hw3_D

# 5. 消融（D）：只有規則（HW2 模型）、不加提示行、不過濾閒聊、完全不用隱私規則
ev abl_rules_only_D models/hw2_final my_agent:MyAgent data/hw3_D
ev abl_no_hint_D    models/hw3_r3 my_agent:MyAgent data/hw3_D HW3_HINT=none
ev abl_no_clean_D   models/hw3_r3 my_agent:MyAgent data/hw3_D HW3_CLEAN=0
ev abl_no_rules_D   models/hw3_r3 my_agent:MyAgent data/hw3_D HW3_RULES=0

# 6. 消融（val）：只靠模型（每句話都交給模型決定存或刪，最慢，約 20～30 分鐘）
ev abl_model_only_val models/hw3_r3 ablation_agents:ModelOnlyAgent data/val
echo "== round3 完成"
