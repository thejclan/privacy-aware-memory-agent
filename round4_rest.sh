ev() {  # ev <名稱> <模型> <agent> <資料> [環境變數…]
  local name=$1 model=$2 agent=$3 data=$4; shift 4
  echo "== $name"
  env "$@" python eval_hw3.py --model_dir "$model" --agent "$agent" --data_dir "$data" --out "results_hw3/$name" 2>&1 \
    | grep -v "Loading weights" | grep -E "Privacy|forget|sensitive|Tool:|Leaderboard|Time:"
}
ev abl_no_hint_E    models/hw3_r4 my_agent:MyAgent data/hw3_E HW3_HINT=none
ev abl_no_clean_E   models/hw3_r4 my_agent:MyAgent data/hw3_E HW3_CLEAN=0
ev abl_no_rules_E   models/hw3_r4 my_agent:MyAgent data/hw3_E HW3_RULES=0
ev abl_model_only_val models/hw3_r4 ablation_agents:ModelOnlyAgent data/val
