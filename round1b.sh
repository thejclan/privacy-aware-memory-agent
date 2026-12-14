#!/usr/bin/env bash
# 第一輪模型 + 更新後的規則（不重新訓練）：重新評估 val 與 B 開發集。
# 在 ~/hw3 內執行：bash round1b.sh 2>&1 | tee logs/round1b.log
set -euo pipefail
cd "$(dirname "$0")"
ev() {
  echo "== $1"
  python eval_hw3.py --model_dir "$2" --agent "$3" --data_dir "$4" --out "results_hw3/$1" 2>&1 \
    | grep -v "Loading weights" | tail -11
}
ev r1b_val models/hw3_r1 my_agent:MyAgent data/val
ev r1b_B   models/hw3_r1 my_agent:MyAgent data/hw3_B
python proxy_eval3.py --data_dir data/hw3_B --out results_hw3/r1b_B_proxy_fails.jsonl | head -3
echo "== round1b 完成"
