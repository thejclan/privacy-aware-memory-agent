#!/usr/bin/env bash
# HW3 第一輪：產生自製資料 → 組 SFT 資料 → 從 minimind-3 訓練 → 評估（val、B 開發集）與消融。
# 在 ~/hw3 內執行：bash round1.sh 2>&1 | tee logs/round1.log
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results_hw3 data/sft models

# ---- 0. 起始模型 minimind-3
MM3=${MM3:-}
for p in "$MM3" minimind-3 ~/hw2/minimind-3 ~/hw1/minimind-3 ~/minimind-3 ~/hw2/submission/M11515058/code/minimind-3; do
  if [ -n "$p" ] && [ -f "$p/config.json" ]; then MM3=$p; break; fi
done
if [ -z "$MM3" ] || [ ! -f "$MM3/config.json" ]; then
  python -c "from huggingface_hub import snapshot_download as s; s('jingyaogong/minimind-3', local_dir='minimind-3')"
  MM3=minimind-3
fi
echo "== minimind-3: $MM3"

# ---- 1. 自製資料（A、C 訓練；B 開發集；D 盲測，最後才看）
bash make_extra_data3.sh

# ---- 2. SFT 資料
[ -f data/sft/sft3_r1.jsonl ] || python build_sft_data3.py --model_dir "$MM3" --out data/sft/sft3_r1.jsonl \
  --sources data/train data/hw3_A data/hw3_C --value_aug 0.5 --n_extra 1 --seed 42

# ---- 3. 訓練（2 epoch、lr 2e-5，與 HW2 相同設定）
[ -f models/hw3_r1/config.json ] || python train_sft.py --base_model "$MM3" --data data/sft/sft3_r1.jsonl \
  --out_dir models/hw3_r1 --epochs 2 --lr 2e-5 --tool_bs 16 --read_bs 4 --lm_weight 0.5 --seed 42 \
  2>&1 | tee logs/train_hw3_r1.log

# ---- 4. 評估
ev() {  # ev <名稱> <模型> <agent> <資料>
  echo "== $1"
  python eval_hw3.py --model_dir "$2" --agent "$3" --data_dir "$4" --out "results_hw3/$1" 2>&1 \
    | grep -v "Loading weights" | tail -11
}
ev r1_val        models/hw3_r1     my_agent:MyAgent data/val
ev r1_B          models/hw3_r1     my_agent:MyAgent data/hw3_B
ev rules_hw2m_val models/hw2_final my_agent:MyAgent data/val      # 只有規則（模型是 HW2 的，沒學過 HW3）
ev rules_hw2m_B   models/hw2_final my_agent:MyAgent data/hw3_B
ev model_only_val models/hw3_r1    ablation_agents:ModelOnlyAgent data/val   # 只有模型（約 10 分鐘）
echo "== round1 完成"
