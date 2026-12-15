#!/usr/bin/env bash
# 第二輪：規則更新（乾淨的記憶呈現、用常見值找要刪的句子）＋重新組 SFT 資料（每個檢查點多 2 題），
# 比較兩種起點：從 HW2 最終模型接著訓練（r2h） vs 從 minimind-3 開始（r2m）。
# 在 ~/hw3 內、tmux 裡執行：bash round2.sh 2>&1 | tee logs/round2.log
set -euo pipefail
cd "$(dirname "$0")"
MM3=${MM3:-/home/isai-lab/hw1/minimind-3}
ev() {
  echo "== $1"
  python eval_hw3.py --model_dir "$2" --agent "$3" --data_dir "$4" --out "results_hw3/$1" 2>&1 \
    | grep -v "Loading weights" | tail -11
}
# 0. 新規則 + 第一輪模型（只換規則的效果）
ev r1new_B models/hw3_r1 my_agent:MyAgent data/hw3_B

# 1. SFT 資料（用新規則產生的記憶文字）
[ -f data/sft/sft3_r2.jsonl ] || python build_sft_data3.py --model_dir "$MM3" --out data/sft/sft3_r2.jsonl \
  --sources data/train data/hw3_A data/hw3_C --value_aug 0.5 --n_extra 2 --seed 42

# 2. 從 HW2 最終模型接著訓練
[ -f models/hw3_r2h/config.json ] || python train_sft.py --base_model models/hw2_final --data data/sft/sft3_r2.jsonl \
  --out_dir models/hw3_r2h --epochs 2 --lr 2e-5 --tool_bs 16 --read_bs 4 --lm_weight 0.5 --seed 42 \
  > logs/train_hw3_r2h.log 2>&1
tail -2 logs/train_hw3_r2h.log
ev r2h_B   models/hw3_r2h my_agent:MyAgent data/hw3_B
ev r2h_val models/hw3_r2h my_agent:MyAgent data/val

# 3. 從 minimind-3 開始（同一份資料，比較起點）
[ -f models/hw3_r2m/config.json ] || python train_sft.py --base_model "$MM3" --data data/sft/sft3_r2.jsonl \
  --out_dir models/hw3_r2m --epochs 2 --lr 2e-5 --tool_bs 16 --read_bs 4 --lm_weight 0.5 --seed 42 \
  > logs/train_hw3_r2m.log 2>&1
tail -2 logs/train_hw3_r2m.log
ev r2m_B   models/hw3_r2m my_agent:MyAgent data/hw3_B
ev r2m_val models/hw3_r2m my_agent:MyAgent data/val
echo "== round2 完成"
