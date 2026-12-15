#!/usr/bin/env bash
# 補跑第二輪的對照組：從 minimind-3 開始訓練（r2m），再評估 B 與 val。
set -euo pipefail
cd "$(dirname "$0")"
MM3=${MM3:-/home/isai-lab/hw1/minimind-3}
rm -rf models/hw3_r2m
python train_sft.py --base_model "$MM3" --data data/sft/sft3_r2.jsonl \
  --out_dir models/hw3_r2m --epochs 2 --lr 2e-5 --tool_bs 16 --read_bs 4 --lm_weight 0.5 --seed 42 \
  > logs/train_hw3_r2m.log 2>&1
tail -2 logs/train_hw3_r2m.log
for d in hw3_B val; do
  echo "== r2m_$d"
  python eval_hw3.py --model_dir models/hw3_r2m --agent my_agent:MyAgent --data_dir data/$d \
    --out results_hw3/r2m_$d 2>&1 | grep -v "Loading weights" | tail -11
done
echo "== round2m 完成"
