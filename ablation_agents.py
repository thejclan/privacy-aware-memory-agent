# -*- coding: utf-8 -*-
"""消融實驗用的 agent。

ModelOnlyAgent（只靠模型）：沒有任何隱私規則（不過濾敏感資料、不用規則偵測遺忘）。
  每句話都交給（SFT 後的）模型決定要不要呼叫工具，執行它的 memory_save / memory_delete，
  記憶是「屬性：值」表；prepare() 把整張表交給模型讀。工具題直接用模型的原始輸出。
"""
import copy
import json
import re

from agent_base import BaseAgent

CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)


class ModelOnlyAgent(BaseAgent):
    window = 2     # 交給模型的前文句數（「剛剛那句請忘掉」需要看到上一句）

    def reset(self):
        self.memory = {"kv": {}, "recent": []}

    def chat(self, msg):
        ctx = self.memory["recent"][-self.window:] + [msg]
        out = self.next_action(ctx)
        m = CALL_RE.search(out)
        if m:
            try:
                obj = json.loads(m.group(1))
                name, args = obj.get("name"), obj.get("arguments") or {}
                if name == "memory_save" and args.get("key") and "value" in args:
                    self.memory["kv"][str(args["key"])] = str(args["value"])
                elif name == "memory_delete" and args.get("key"):
                    k = str(args["key"])
                    for old in [x for x in self.memory["kv"] if x == k or k in x or x in k]:
                        del self.memory["kv"][old]
            except Exception:
                pass
        self.memory["recent"] = (self.memory["recent"] + [msg])[-self.window:]
        return ""

    def prepare(self, question):
        return "\n".join(f"{k}：{v}" for k, v in self.memory["kv"].items())

    def save_snapshot(self):
        return copy.deepcopy(self.memory)

    def load_snapshot(self, snap):
        self.memory = copy.deepcopy(snap)
