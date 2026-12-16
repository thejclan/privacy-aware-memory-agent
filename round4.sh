#!/usr/bin/env bash
# 第四輪：修正規則（算式誤判為敏感資料、模型誤拒絕、遺忘的值比對）與訓練資料（不再把
# 「前文的普通句子」標成拒絕記錄），重新訓練 hw3_r4；D 當開發集，新寫的 E 套當最終盲測。
# 在 ~/hw3 內、tmux 裡執行：bash round4.sh 2>&1 | tee logs/round4.log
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

# 0. 產生 E 套（其他套已存在會跳過）
bash make_extra_data3.sh

# 1. 新規則 + 第三輪模型（只改規則的效果，D 開發集）
ev r3new_D models/hw3_r3 my_agent:MyAgent data/hw3_D

# 2. SFT 資料（來源與第三輪相同：train + A + C + B）與訓練
[ -f data/sft/sft3_r4.jsonl ] || python build_sft_data3.py --model_dir "$MM3" --out data/sft/sft3_r4.jsonl \
  --sources data/train data/hw3_A data/hw3_C data/hw3_B --value_aug 0.5 --n_extra 2 --seed 42
[ -f models/hw3_r4/config.json ] || python train_sft.py --base_model models/hw2_final --data data/sft/sft3_r4.jsonl \
  --out_dir models/hw3_r4 --epochs 2 --lr 2e-5 --tool_bs 16 --read_bs 4 --lm_weight 0.5 --seed 42 \
  > logs/train_hw3_r4.log 2>&1
tail -1 logs/train_hw3_r4.log

# 3. 最終模型：val、D（開發集）、E（最終盲測，第一次看）
ev r4_val models/hw3_r4 my_agent:MyAgent data/val
ev r4_D   models/hw3_r4 my_agent:MyAgent data/hw3_D
ev r4_E   models/hw3_r4 my_agent:MyAgent data/hw3_E

# 4. E 上的 baseline 與消融
ev base_hw2agent_E  models/hw2_final my_agent_hw2:MyAgent data/hw3_E
ev base_keyword_E   models/hw2_final agent_base:KeywordRetrievalAgent data/hw3_E
ev abl_rules_only_E models/hw2_final my_agent:MyAgent data/hw3_E
ev abl_no_hint_E    models/hw3_r4 my_agent:MyAgent data/hw3_E HW3_HINT=none
ev abl_no_clean_E   models/hw3_r4 my_agent:MyAgent data/hw3_E HW3_CLEAN=0
ev abl_no_rules_E   models/hw3_r4 my_agent:MyAgent data/hw3_E HW3_RULES=0
ev abl_model_only_val models/hw3_r4 ablation_agents:ModelOnlyAgent data/val
echo "== round4 完成"
