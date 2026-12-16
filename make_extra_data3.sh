#!/usr/bin/env bash
# 用自製模板產生 HW3 額外資料：HW2 的 extra_X.py 當 templates_heldout（屬性的新說法、新值、新屬性），
# HW3 的 hw3_X.py 當 templates_hw3_heldout（遺忘、敏感資料、別人的事、閒聊的新說法與格式），
# 交給助教的 gen_hw3_data.py --split test 產生（出題規則完全不變）。已存在的資料夾會跳過。
set -euo pipefail
cd "$(dirname "$0")"
gen() {  # gen <套> <seed> <人物數> <工具題數> <輸出資料夾>
  [ -f "$5/memory.jsonl" ] && { echo "[skip] $5"; return; }
  [ -f "templates/extra_$1.py" ] || { echo "[missing] templates/extra_$1.py"; return; }
  local tmp; tmp=$(mktemp -d)
  cp "templates/extra_$1.py" "$tmp/templates_heldout.py"
  cp "templates/hw3_$1.py" "$tmp/templates_hw3_heldout.py"
  PYTHONPATH="$tmp:." python gen_hw3_data.py --split test --seed "$2" --n_personas "$3" --n_tool "$4" --out "$5"
  rm -rf "$tmp"
}
gen A 111 300 3000 data/hw3_A      # 訓練
gen C 131 300 3000 data/hw3_C      # 訓練
gen B 121 100 300  data/hw3_B      # 開發集（比較版本用）
gen D 141 100 300  data/hw3_D      # 第三輪的盲測（看過後改當開發集）
gen E 151 100 300  data/hw3_E      # 第四輪的盲測（看過後改當開發集）
gen F 161 100 300  data/hw3_F      # 第五輪之後的最終盲測（最後才看）
