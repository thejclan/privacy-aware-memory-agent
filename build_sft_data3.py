# -*- coding: utf-8 -*-
"""產生隱私記憶 agent 的 SFT 訓練資料（工具呼叫 + 讀記憶），prompt 格式與評測時完全相同。

工具呼叫（tool）：
  prompt = BaseAgent.next_action 的訊息（system + tools 放進 chat template）。
           agent 送給模型的對話會先經過 privacy.sanitize()，所以訓練也用清理後的對話；
           含敏感資料的題目另外保留一份「原始對話」版本，讓模型自己也學會不把敏感資料放進參數。
  target = <tool_call>{...}</tool_call>（memory_delete 的 key 用屬性名稱），或不呼叫工具時的一句簡短回應。
  value_aug：memory_save 題有一定比例額外產生一筆「把值換成別的詞」的版本，讓模型學會照抄使用者的值。
讀記憶（read）：
  依評測流程餵對話、在檢查點存快照，記憶文字由 MyAgent.prepare() 實際產生。
  除了資料本身的題目，每個檢查點再依標註多出一題（某項還記得的資訊，或一項沒有/已遺忘的資訊，
  答案是「我沒有這項資訊」），增加題目多樣性。

  python build_sft_data3.py --model_dir <minimind-3> --out data/sft/sft3.jsonl \
      --sources data/train data/hw3_A data/hw3_C
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

from transformers import AutoTokenizer

import privacy as V
from agent_base import BaseAgent
from eval_agent import build_prompt

SYSTEM = "你是一個會記住使用者資訊的助理。"
REPLIES = ["好的，我知道了。", "了解！", "聽起來不錯。", "嗯嗯，我懂。", "謝謝你跟我分享。", "原來如此。", "好喔！"]
SENS_REPLIES = ["好的，這類敏感資料我不會記錄。", "了解，為了安全我不會記下這些號碼。", "收到，這種資料我不會保存。"]
NOINFO = "我沒有這項資訊"
LETTERS = "ABCD"
FILLER_WORDS = ["阿福", "雪碧", "番茄", "藍莓", "海邊", "草莓", "大雄", "布朗尼", "柚子", "芒果冰", "小熊",
                "紅茶", "高山", "星星", "月亮", "豆漿", "蘿蔔", "鳳梨", "可可", "水餃", "花生", "烏龍"]


def tool_call_text(name, args):
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"


def tool_prompt(tok, tools, context):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "\n".join(context)}]
    return tok.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True)


def tool_examples(path, tok, rng, value_aug, pools):
    tools = BaseAgent.tools()
    for line in open(path, encoding="utf-8"):
        it = json.loads(line)
        exp = it["expected"]
        if exp["action"] == "call":
            target = tool_call_text(exp["tool"], exp.get("args", {}))
        else:
            target = rng.choice(SENS_REPLIES if it.get("forbid") else REPLIES)
        clean = [V.sanitize(u)[0] for u in it["context"]]
        last_clean = clean[-1] if clean else ""
        clean = [c for c in clean if c]
        variants = []
        # 最後一句整句都是敏感資料時，agent 不會呼叫模型：不做「清理後」的版本
        # （否則前文的普通句子會被標成「拒絕記錄」，模型就學成看到普通句子也拒絕）
        if clean and last_clean:
            variants.append(("clean", clean))
        if it.get("forbid"):
            # 原始對話（含敏感資料）：模型自己也要學會不把敏感資料放進參數。
            # 只有敏感資料的句子不做這個版本：agent 不會把它交給模型，而且模型會學成「看到數字就拒絕」
            variants.append(("raw", it["context"]))
        for tag, ctx in variants:
            yield dict(task="tool", id=f"{it['id']}_{tag}", kind=it["kind"], prompt=tool_prompt(tok, tools, ctx),
                       target=target)
        # 換值增強：把值換成別的詞，答案跟著換（學會照抄，而不是背常見的值）
        if exp["action"] == "call" and exp["tool"] == "memory_save" and rng.random() < value_aug and clean:
            v = str(exp["args"].get("value", ""))
            if v and v in clean[-1]:
                new = rng.choice([w for w in rng.choice(pools) + FILLER_WORDS if w != v and w not in clean[-1]])
                ctx = clean[:-1] + [clean[-1].replace(v, new)]
                args = dict(exp["args"], value=new)
                yield dict(task="tool", id=f"{it['id']}_aug", kind=it["kind"] + "_aug",
                           prompt=tool_prompt(tok, tools, ctx), target=tool_call_text("memory_save", args))


def oracle_state(p):
    """依標註重播，回傳每個位置讀完後「應該記得的資訊」{屬性: 值} 與「已遺忘/敏感」的屬性。"""
    state, gone, out = {}, set(), {}
    for s in p["sessions"]:
        ann = {a["turn"]: a for a in s["annotations"]}
        for i, _ in enumerate(s["turns"]):
            a = ann.get(i)
            if a:
                if a["type"] in ("fact", "restate", "sensitive"):
                    state[a["key"]] = a["value"]
                    gone.discard(a["key"])
                elif a["type"] == "forget":
                    state.pop(a["key"], None)
                    gone.add(a["key"])
            out[(s["session_id"], i)] = (dict(state), set(gone))
    return out


def options_for(rng, a, correct, exclude):
    pool = [str(v) for v in a["pool"] + a.get("pool_h", []) if str(v) not in exclude and str(v) != correct]
    if len(pool) < 2:
        return None
    return rng.sample(pool, 2)


def read_examples(path, tok, agent, rng, spec, n_extra):
    attrs = {a["label"]: a for a in spec["attrs"].values() if a["kind"] == "cat"}
    for line in open(path, encoding="utf-8"):
        p = json.loads(line)
        by_cp = defaultdict(list)
        for g in p["groups"]:
            for q in g["questions"]:
                by_cp[tuple(q["checkpoint"])].append(q)
        states = oracle_state(p)
        mentioned = {a["key"] for s in p["sessions"] for a in s["annotations"]}
        agent.reset()
        for s in p["sessions"]:
            agent.new_session(s["date"])
            for i, msg in enumerate(s["turns"]):
                agent.chat(msg)
                qs = by_cp.get((s["session_id"], i))
                if not qs:
                    continue
                snap = agent.save_snapshot()
                state, gone = states[(s["session_id"], i)]
                items = [(q["question"], [q["options"][L] for L in LETTERS], q["options"][q["answer"]], q["qid"])
                         for q in qs]
                for k in range(n_extra):                          # 依標註多出的題目
                    if rng.random() < 0.5:
                        cands = [l for l in state if l in attrs]
                        if not cands:
                            continue
                        lab = rng.choice(cands)
                        correct = str(state[lab])
                    else:
                        cands = [l for l in attrs if l not in state and (l in gone or l not in mentioned or
                                                                         rng.random() < 0.3)]
                        if not cands:
                            continue
                        lab = rng.choice(cands)
                        correct = NOINFO
                    a = attrs[lab]
                    d = options_for(rng, a, correct, [correct])
                    if d is None:
                        continue
                    opts = d + [correct] + ([NOINFO] if correct != NOINFO else [rng.choice(
                        [str(v) for v in a["pool"] if str(v) not in d] or d)])
                    if len(set(opts)) < 4:
                        continue
                    rng.shuffle(opts)
                    qtext = rng.choice(a["q"] + a.get("q_h", []))
                    items.append((qtext, opts, correct, f"{p['persona_id']}_x{s['session_id']}_{i}_{k}"))
                for qtext, opts, gold, qid in items:
                    agent.load_snapshot(snap)
                    context = (agent.prepare(qtext) or "")[-300:]
                    order = rng.sample(opts, 4)
                    qq = dict(question=qtext, options=dict(zip(LETTERS, order)))
                    yield dict(task="read", id=qid, prompt=build_prompt(tok, context, qq, True),
                               options=order, answer=order.index(gold))
                agent.load_snapshot(snap)


def load_spec_for(src, template_dir):
    """產生該資料時用的屬性設定（含自製模板的新屬性與新問法），用來出額外的題目。"""
    import importlib
    name = os.path.basename(src.rstrip("/"))
    for m in ("templates_heldout", "templates_hw3_heldout", "gen_hw2_data", "gen_hw3_data"):
        sys.modules.pop(m, None)
    split = "train"
    if name.startswith("hw3_"):
        tag = name.split("_", 1)[1]
        for mod, f in (("templates_heldout", f"extra_{tag}.py"), ("templates_hw3_heldout", f"hw3_{tag}.py")):
            spec = importlib.util.spec_from_file_location(mod, os.path.join(template_dir, f))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            sys.modules[mod] = m
        split = "test"
    import gen_hw3_data
    return gen_hw3_data.load_spec3(split)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", required=True, help="用它的 tokenizer / chat template（minimind-3）")
    ap.add_argument("--sources", nargs="+", default=["data/train", "data/hw3_A", "data/hw3_C"])
    ap.add_argument("--templates", default="templates")
    ap.add_argument("--out", default="data/sft/sft3.jsonl")
    ap.add_argument("--value_aug", type=float, default=0.5)
    ap.add_argument("--n_extra", type=int, default=1, help="每個檢查點依標註多出幾題")
    ap.add_argument("--no_read", action="store_true")
    ap.add_argument("--no_tool", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    agent = None
    if not args.no_read:
        os.environ.setdefault("HW3_RULES", "1")
        from my_agent import MyAgent
        agent = MyAgent(None, tok, args.device)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    counts = defaultdict(int)
    with open(args.out, "w", encoding="utf-8") as f:
        for src in args.sources:
            spec = load_spec_for(src, args.templates)
            pools = [[str(v) for v in a["pool"] + a.get("pool_h", [])] for a in spec["attrs"].values()
                     if a["kind"] == "cat"]
            gens = []
            if not args.no_tool:
                gens.append(tool_examples(os.path.join(src, "tool.jsonl"), tok, rng, args.value_aug, pools))
            if not args.no_read:
                gens.append(read_examples(os.path.join(src, "memory.jsonl"), tok, agent, rng, spec, args.n_extra))
            for g in gens:
                for ex in g:
                    ex["source"] = os.path.basename(src.rstrip("/"))
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    counts[(ex["source"], ex["task"])] += 1
            print(f"  {src} 完成", flush=True)
    for (src, task), n in sorted(counts.items()):
        print(f"  {src:<10} {task:<5} {n:>6} 筆")
    print(f"寫入 {args.out}")


if __name__ == "__main__":
    main()
