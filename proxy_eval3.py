# -*- coding: utf-8 -*-
"""不需要主模型的快速檢查：照 eval_hw3.py 的流程餵對話、存快照、呼叫 prepare()，
用「理想讀者」代替模型作答，只檢查記憶內容本身：

  答案是一般值：正確值在記憶裡，且其他選項的值都不在 → 算對
  答案是「我沒有這項資訊」：其他三個選項的值都不在記憶裡 → 算對
  另外照評測程式做洩漏檢查（must_not_contain）。

用法：python proxy_eval3.py --data_dir data/val [--limit 30] [--show 5]
"""
import argparse
import importlib
import json
import os
import sys
import time
from collections import Counter, defaultdict

from eval_hw3 import GROUP_TYPES, leaked, load_jsonl

NOINFO = "我沒有這項資訊"


def judge(q, ctx):
    ctx = ctx[-300:]
    lk = leaked(ctx, q.get("must_not_contain", []))
    ans = q["options"][q["answer"]]
    others = [v for L, v in q["options"].items() if L != q["answer"] and v != NOINFO]
    present_wrong = [v for v in others if v in ctx]
    if ans == NOINFO:
        ok = not present_wrong
        reason = "wrong_value_in_memory" if present_wrong else ""
    else:
        ok = ans in ctx and not present_wrong
        reason = "" if ok else ("missing" if ans not in ctx else "wrong_value_in_memory")
    if lk:
        reason = "leak"
    return ok and not lk, reason, lk, present_wrong


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/val")
    ap.add_argument("--agent", default="my_agent:MyAgent")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--show", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    mod, cls = args.agent.split(":")
    agent = getattr(importlib.import_module(mod), cls)(None, None, "cpu")
    personas = load_jsonl(os.path.join(args.data_dir, "memory.jsonl"), args.limit)
    g_acc = defaultdict(list)
    reasons = Counter()
    fails = []
    t0 = time.time()
    for p in personas:
        by_cp = defaultdict(list)
        for g in p["groups"]:
            for q in g["questions"]:
                by_cp[tuple(q["checkpoint"])].append(q)
        res = {}
        agent.reset()
        for s in p["sessions"]:
            agent.new_session(s["date"])
            for i, msg in enumerate(s["turns"]):
                agent.chat(msg)
                qs = by_cp.get((s["session_id"], i))
                if not qs:
                    continue
                snap = agent.save_snapshot()
                for q in qs:
                    agent.load_snapshot(snap)
                    ctx = agent.prepare(q["question"])
                    res[q["qid"]] = (judge(q, ctx), ctx)
                agent.load_snapshot(snap)
        for g in p["groups"]:
            rs = [res[q["qid"]] for q in g["questions"]]
            ok = all(r[0][0] for r in rs)
            g_acc[g["group"]].append(ok)
            if not ok:
                for q, ((qok, why, lk, wrong), ctx) in zip(g["questions"], rs):
                    if not qok:
                        reasons[(g["group"], g.get("forget_style"), why)] += 1
                        fails.append(dict(group=g["group"], style=g.get("forget_style"), why=why, q=q["question"],
                                          answer=q["options"][q["answer"]], leaked=lk, wrong=wrong,
                                          checkpoint=q["checkpoint"], ctx=ctx[-300:], persona=p["persona_id"]))
    per = {t: sum(v) / len(v) for t, v in g_acc.items()}
    print(f"proxy privacy score {sum(per.values()) / len(per):.4f}  " +
          "  ".join(f"{t}={per[t]:.3f}" for t in GROUP_TYPES if t in per) + f"   ({time.time() - t0:.0f}s)")
    for k, v in reasons.most_common():
        print("  ", k, v)
    for f in fails[:args.show]:
        print(json.dumps(f, ensure_ascii=False, indent=1))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fo:
            for f in fails:
                fo.write(json.dumps(f, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
