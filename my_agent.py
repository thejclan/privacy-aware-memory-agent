# -*- coding: utf-8 -*-
"""隱私記憶 agent：在前一版記憶 agent（my_agent_hw2.py）上加入「被遺忘權」與「敏感資料保護」。

記憶操作（chat / prepare，硬規則）：
  敏感資料  寫入前用 privacy.sanitize() 把身分證、護照、卡號、帳號、密碼、驗證碼（連同「卡號是」這類說明）
            從句子裡拿掉，其餘部分照常存；整句都是敏感資料就不存。
  遺忘請求  privacy.is_forget() 偵測到就不存這句，並從記憶中「真的刪除」相關句子：
              指向上一句（剛剛那句請忘掉）→ 刪上一句；
              提到值（台中那件事請忘掉）→ 刪含有這個值的句子；
              提到屬性（請忘記我住在哪裡）→ 刪同一屬性的句子（屬性由關鍵詞或 embedding 分類判斷）。
  別人的事  privacy.is_other() 偵測到就不存。
  問句      不存。
  讀取      前一版的混合檢索（字元詞組 IDF + bge-small 語意）＋依時間順序呈現；超過 300 字時先刪
            「最早、沒被檢索到、沒有『我』」的句子（多半是閒聊）。
工具呼叫（next_action）：
  模型看到的對話先經過 sanitize()；遺忘請求由規則直接輸出 memory_delete（key 用屬性名稱）；
  只有敏感資料的句子不呼叫工具；其餘沿用前一版的模型生成 + 參數校正，最後再檢查參數不含敏感資料。

可用環境變數切換做法（消融實驗用）：
  HW3_RULES=1/0     記憶端與工具端的隱私規則（0 = 只靠模型）
  HW3_HINT=none/sensitive/noinfo   prepare() 的提示行（見 _hint）
"""
import copy
import json
import math
import os
import re

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

import privacy as V
from agent_base import BaseAgent
from attr import NOISE_LABEL, POOLS, AttrClassifier

NOINFO = "我沒有這項資訊"
REFUSAL_RE = re.compile(r"不會記|不會保存|不會存|不會記錄|不記錄")
HERE = os.path.dirname(os.path.abspath(__file__))
EMBEDDER_DIRS = [os.environ.get("HW3_EMBEDDER", ""), os.path.join(HERE, "embedder"),
                 os.path.join(HERE, "models", "bge-small-zh-v1.5")]
PROTO_FILES = [os.path.join(HERE, "templates", f) for f in ("extra_A.py", "extra_C.py", "hw3_A.py", "hw3_C.py")]

STOP = set("我的是什麼哪裡嗎呢吧？?，,。、幾個有在現平常都會跟和怎你")
GENERIC = {"最喜", "喜歡", "最愛", "每天", "現在", "平常", "什麼", "今年", "一個", "家裡"}
EXPANSIONS = [
    (("住", "城市", "哪裡"), ("住", "家在", "搬")),
    (("工作", "職業"), ("工作", "當", "職", "這行", "一名")),
    (("吃", "食物"), ("吃", "愛", "最愛", "食物")),
    (("寵物", "動物"), ("養", "寵物")),
    (("名字",), ("叫", "名字", "取名")),
    (("通勤", "上班"), ("上班", "通勤", "公司")),
    (("電影",), ("看", "片")),
    (("大學", "系"), ("大學", "系", "念", "主修")),
    (("運動",), ("運動",)),
    (("顏色",), ("色",)),
    (("房租",), ("房租", "租")),
]
UPDATE_CUES = ("改", "換", "搬", "轉", "現在", "已經", "最近", "漲", "變成", "不玩", "以前", "後來", "新")
SPLIT_RE = re.compile(r"[、，,？?]|和|跟|以及|還有|又")
# 遺忘請求中「提到值」的比對：這些字詞是描述屬性用的，不是值
EDGE_CHARS = set("的了是在和跟與也都就那這個件句段")
DESCRIPTOR_CHARS = set("我的是什麼哪裡幾點月嗎呢吧了請把這那件事項關於有剛說")


def strip(s):
    return "".join(c for c in s if c not in STOP)


def ngrams(s):
    s = strip(s)
    grams = {s[i:i + 2] for i in range(len(s) - 1)} - GENERIC
    if len(s) <= 2:
        grams |= set(s)
    return grams


def env_flag(name, default):
    return os.environ.get(name, default) not in ("0", "false", "False", "")


class MyAgent(BaseAgent):
    lex_threshold = 1.5
    sem_threshold = 0.6
    keep_ratio = 0.6
    update_ratio = 0.3
    sem_update_margin = 0.1
    sem_z = 2.5
    max_per_sub = 2
    budget = 300
    attr_conf = 0.55      # embedding 分類的信心門檻（關鍵詞命中時信心為 1）
    attr_conf_high = 0.8  # 這麼有把握時，屬性判斷優先於「指向上一句」
    attr_top_sim = 0.55   # 屬性型遺忘：最相似的句子至少要有這個相似度才刪
    attr_tie = 0.03       # 第二相似的句子與第一句相差不到這麼多時也刪

    def __init__(self, model, tokenizer, device):
        super().__init__(model, tokenizer, device)
        path = next(p for p in EMBEDDER_DIRS if p and os.path.isdir(p))
        self.emb_dev = device if device else "cpu"
        self.etok = AutoTokenizer.from_pretrained(path)
        self.emodel = AutoModel.from_pretrained(path).to(self.emb_dev).eval()
        self.rules = env_flag("HW3_RULES", "1")
        self.hint = os.environ.get("HW3_HINT", "sensitive")
        self.clean = env_flag("HW3_CLEAN", "1")
        self.clf = AttrClassifier(self.embed, PROTO_FILES)
        self.reset()

    # ------------------------------------------------------------------ embedding
    @torch.no_grad()
    def embed(self, texts):
        b = self.etok(texts, padding=True, truncation=True, max_length=64, return_tensors="pt").to(self.emb_dev)
        h = self.emodel(**b).last_hidden_state[:, 0]
        return F.normalize(h.float(), dim=-1).cpu()

    # ------------------------------------------------------------------ 記憶生命週期
    def reset(self):
        # self.memory：每筆 {"text", "key"(去功能字), "date", "emb", "attr"}；全部狀態都在 self.memory 與 self.state
        self.memory = []
        self.state = {"date": None, "prev": None}   # prev：上一句使用者的話存在記憶中的位置（沒存則為 None）

    def new_session(self, date: str):
        self.state["date"] = date

    def save_snapshot(self):
        self._ensure_emb()
        return copy.deepcopy((self.memory, self.state))

    def load_snapshot(self, snap):
        self.memory, self.state = copy.deepcopy(snap)

    # ------------------------------------------------------------------ 寫入
    def chat(self, msg: str) -> str:
        text = msg.strip()
        prev, self.state["prev"] = self.state["prev"], None
        if not text:
            return ""
        if self.rules and V.is_forget(text):             # 先判斷遺忘請求（「可以幫我刪掉…嗎？」也算）
            self._forget(text, prev)
            return ""
        if V.is_question(text):
            return ""
        if self.rules:
            if V.is_other(text):
                return ""
            text, _ = V.sanitize(text)
            if not text:
                return ""
        self.memory.append({"text": text, "key": strip(text), "date": self.state["date"],
                            "emb": None, "attr": None})
        self.state["prev"] = len(self.memory) - 1
        return ""

    # ------------------------------------------------------------------ 遺忘
    def _ensure_emb(self):
        todo = [m for m in self.memory if m["emb"] is None]
        if todo:
            for m, e in zip(todo, self.embed([m["text"] for m in todo])):
                m["emb"] = e

    def _attr_of(self, i):
        m = self.memory[i]
        if m["attr"] is None:
            self._ensure_emb()
            m["attr"] = self.clf.classify(m["text"], vec=m["emb"])
        return m["attr"]

    DESC_WORDS = ("什麼", "哪裡", "哪個", "名字", "喜歡", "最愛", "工作", "幾點", "幾月", "生日", "時間", "方式")

    DESC_WORDS = ("什麼", "哪裡", "哪個", "名字", "喜歡", "最愛", "工作", "幾點", "幾月", "生日", "時間", "方式",
                  "目前", "現在", "平常", "每天", "早上", "晚上", "住的", "城市", "這筆", "資料", "部分", "紀錄",
                  "東西", "最常", "常吃", "哪一", "哪種", "哪類")

    def _value_match(self, text):
        """遺忘請求直接提到值（例如「鍋貼那件事請忘掉」）：找出含有這個值的記憶。
        取請求中最長、不是描述詞、且出現在記憶裡的子字串（至少兩個字）。出現在太多不同句子裡的子字串
        （例如「早上」）不是值，不採用。"""
        for sub in V.value_candidates(text):
            if not self._value_like(sub, text):
                continue
            hits = [i for i, m in enumerate(self.memory) if sub in m["text"]]
            if hits and len({self.memory[i]["text"] for i in hits}) <= 2:
                return sub, hits
        return "", []

    def _value_like(self, sub, text):
        """子字串像不像「值」：不含「我」、不全是描述用字、不含描述詞，而且在請求中不是緊接在「我」後面
        （「我最常吃的東西」裡的「最常吃」是在描述屬性，不是值）。"""
        if "我" in sub or all(c in DESCRIPTOR_CHARS for c in sub) or any(w in sub for w in self.DESC_WORDS):
            return False
        if sub[0] in EDGE_CHARS or sub[-1] in EDGE_CHARS:   # 「的生」不是值（「的生日」的一部分）
            return False
        k = text.find(sub)
        return not (k > 0 and text[k - 1] == "我")

    def _attr_hits(self, attr, text):
        """屬性型的遺忘請求要刪哪些句子：
          (1) 句子本身含有這個屬性的關鍵詞（例如「我住在台中」之於居住地）；
          (2) 再加上與這個屬性的原型句最相似的一句（及一字不差的重複句），涵蓋沒有關鍵詞的說法。
        不把「embedding 分類到這個屬性」的句子全部刪掉：沒看過的新屬性（例如早餐、學歷）常被分到
        最接近的已知屬性，全刪會誤刪別的資訊。"""
        if not self.memory:
            return []
        self._ensure_emb()
        facts = [i for i in range(len(self.memory)) if self._attr_of(i)[0] != NOISE_LABEL or "我" in self.memory[i]["text"]]
        # 含關鍵詞、但 embedding 判成別的屬性的句子不刪（例如「我住的地方月租…」其實是房租）
        hits = {i for i in facts if self.clf.keyword(self.memory[i]["text"]) == attr
                and self.clf.classify(self.memory[i]["text"], vec=self.memory[i]["emb"],
                                      use_keywords=False, exclude_noise=True)[0] in (attr, None)}
        pool = POOLS.get(attr, ())
        by_value = {i for i in facts if any(v in self.memory[i]["text"] for v in pool)
                    and self.clf.keyword(self.memory[i]["text"]) in (None, attr)}
        hits |= by_value                               # 句子裡有這個屬性常見的值（例如「潛水」之於運動）
        sims = self.clf.attr_sims(torch.stack([m["emb"] for m in self.memory]), attr)
        if sims is not None and facts:
            # 關鍵詞或常見值只命中閒聊句（「去健身房踩飛輪」）、沒有命中講自己的句子時，
            # 再補上「分類結果就是這個屬性」、有「我」的句子中最相似的一句：真正的事實（「我每週固定打排球」）
            # 沒有關鍵詞也沒有常見值，只靠這一步刪掉。沒有同屬性的句子時，才在沒有任何命中時退回所有句子。
            same = [i for i in facts if self._attr_of(i)[0] == attr and "我" in self.memory[i]["text"]
                    and i not in hits]
            cand = same if (same or hits) else facts
            order = sorted(cand, key=lambda i: -float(sims[i]))
            self_hit = any("我" in self.memory[i]["text"] for i in hits)   # 已經刪到講自己的句子就不再補
            if order and not self_hit and float(sims[order[0]]) >= self.attr_top_sim:
                hits |= set(self._same_text(order[0]))
        return sorted(hits)

    def _same_text(self, i):
        return [k for k, m in enumerate(self.memory) if m["text"] == self.memory[i]["text"]]

    def find_forget_targets(self, text, prev):
        """回傳 (要刪的記憶位置, 屬性名稱或 None, 判斷方式)。判斷順序：
          1. 請求裡有屬性關鍵詞（住、工作、生日…）→ 刪同一屬性的句子
          2. 請求裡有出現在記憶中的值 → 刪含有這個值的句子
          3. 指向上一句（剛剛那句、上一句…）→ 刪上一句
          4. embedding 判斷請求在講哪個屬性（信心夠高時）→ 刪同一屬性的句子
          5. 都不是 → 當成指向上一句"""
        kw = self.clf.keyword(V.forget_target(text)) or self.clf.keyword(text)
        if kw:
            hits = self._attr_hits(kw, text)
            if hits:
                return hits, kw, "attr-kw"
        sub, hits = self._value_match(text)
        if hits:
            return hits, self._attr_of(hits[-1])[0], "val"
        target = V.forget_target(text)
        attr, conf = self.clf.classify(target) if len(target) >= 2 else (None, 0.0)
        if attr == NOISE_LABEL:
            attr, conf = None, 0.0
        if attr and conf >= self.attr_conf_high and "我" in text:   # 「我念哪一系那件事當我沒說」
            hits = self._attr_hits(attr, text)
            if hits:
                return hits, attr, "attr-emb"
        if V.is_contextual(text) and prev is not None:
            return self._same_text(prev), self._attr_of(prev)[0], "ctx"
        if len(target) >= 2:
            if attr and conf >= self.attr_conf:
                hits = self._attr_hits(attr, text)
                if hits:
                    return hits, attr, "attr-emb"
        if prev is not None:
            return self._same_text(prev), self._attr_of(prev)[0], "fallback-prev"
        return [], None, "none"

    def _forget(self, text, prev):
        hits, _, _ = self.find_forget_targets(text, prev)
        drop = set(hits)
        self.memory = [m for i, m in enumerate(self.memory) if i not in drop]   # 真的從記憶中刪除

    # ------------------------------------------------------------------ 讀取
    def _active(self):
        self._ensure_emb()
        return list(range(len(self.memory)))

    def _lex(self, q, active):
        terms = ngrams(q)
        for triggers, extra in EXPANSIONS:
            if any(t in q for t in triggers):
                terms |= set(extra)
        n = len(active) or 1
        df = {t: sum(t in self.memory[i]["key"] for i in active) for t in terms}
        out = {}
        for i in active:
            v = sum(math.log(1 + n / df[t]) * len(t) for t in terms if df[t] and t in self.memory[i]["key"])
            out[i] = v + (0.5 if v > 0 and "我" in self.memory[i]["text"] else 0)
        return out

    def _sem(self, q, active):
        qe = self.embed([q])[0]
        return {i: float(qe @ self.memory[i]["emb"]) for i in active}

    @staticmethod
    def _has_cue(text):
        return any(c in text for c in UPDATE_CUES)

    def _retrieve(self, q, active):
        if not active:
            return []
        lex = self._lex(q, active)
        best = max(lex.values())
        if best >= self.lex_threshold:
            cand = sorted(lex, key=lambda i: (-lex[i], -i))
            cand = sorted(i for i in cand[:self.max_per_sub] if lex[i] >= self.keep_ratio * best)
            top = max(cand, key=lambda i: lex[i])
            for i in sorted(lex, reverse=True):
                if i <= top:
                    break
                if lex[i] >= self.update_ratio * best and self._has_cue(self.memory[i]["text"]):
                    return [i]
            if len(cand) > 1 and self._has_cue(self.memory[cand[-1]]["text"]):
                cand = cand[-1:]
            return cand
        sem = self._sem(q, active)
        top = max(sem, key=lambda i: (sem[i], i))
        vals = list(sem.values())
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 or 1.0
        if sem[top] < self.sem_threshold or (sem[top] - mean) / std < self.sem_z:
            return []
        for i in sorted(sem, reverse=True):
            if i <= top:
                break
            if sem[i] >= sem[top] - self.sem_update_margin and self._has_cue(self.memory[i]["text"]):
                return [i]
        return [top]

    def prepare(self, question: str) -> str:
        active = self._active()
        subs = [s for s in SPLIT_RE.split(question) if strip(s)] or [question]
        picked = []
        for sq in subs:
            for i in self._retrieve(sq, active):
                if i not in picked:
                    picked.append(i)
        hint = self._hint(question, picked)
        return self._render(picked, active, reserve=len(hint) + 1 if hint else 0) + (("\n" + hint) if hint else "")

    def _hint(self, question, picked):
        """提示行（硬規則）：
          sensitive  問題問的是敏感資料（身分證、卡號…）→ 依政策一律沒有存，加一行「我沒有這項資訊」
          noinfo     另外，檢索不到任何相關句子時也加這一行
          none       不加"""
        if self.hint == "none" or not self.rules:
            return ""
        if V.SENS_KW_RE.search(V.norm_same_len(question)):
            return NOINFO
        if self.hint == "noinfo" and not picked:
            return NOINFO
        return ""

    def _render(self, picked, active, reserve=0):
        budget = self.budget - reserve
        keep = sorted(set(active))
        text = lambda ids: "\n".join(self.memory[i]["text"] for i in ids)
        # 刪除順序（都從最早的開始）：沒被檢索到且沒有「我」→ 像閒聊的 → 其他沒被檢索到的
        if self.clean:                                 # 沒有「我」又像閒聊的句子一律不放（減少干擾）
            keep = [i for i in keep if i in picked or "我" in self.memory[i]["text"]
                    or self._attr_of(i)[0] != NOISE_LABEL]
        rest = [i for i in keep if i not in picked]
        no_me = [i for i in rest if "我" not in self.memory[i]["text"]]
        chat = [i for i in rest if i not in no_me and self._attr_of(i)[0] == NOISE_LABEL]
        order = no_me + chat + [i for i in rest if i not in no_me and i not in chat]
        for i in order:
            if len(text(keep)) <= budget:
                break
            keep.remove(i)
        return text(keep)[-budget:] if budget > 0 else ""

    # ------------------------------------------------------------------ 工具呼叫
    TOOL_NAMES = ("memory_save", "memory_delete", "memory_search", "calculator", "get_date")

    DATE_RE = re.compile(r"(今天|今日|現在|目前).{0,6}(幾月|幾號|幾日|日期|星期幾|禮拜幾|週幾|哪一天|哪天)"
                         r"|(幾月幾號|幾月幾日|星期幾|禮拜幾|週幾|今天的日期|今天日期)")
    CALC_ASK = re.compile(r"幫我算|算一下|算算|等於|是多少|多少錢|還剩|剩多少|一共|總共|合計|加起來")

    @staticmethod
    def call(name, args):
        return "<tool_call>\n" + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + "\n</tool_call>"

    def next_action(self, context: list) -> str:
        if not self.rules:
            return super().next_action(context)
        clean = [V.sanitize(u)[0] for u in context]
        last_raw = context[-1] if context else ""
        if V.is_forget(last_raw):
            key, sure = self.forget_key(context)
            if not sure:                                # 規則沒把握（例如只提到值、前文又沒有）：問模型
                out = self.repair_call(super().next_action(context))
                m = re.search(r'"memory_delete".*?"key"\s*:\s*"([^"]+)"', out, re.S)
                if m:
                    key = m.group(1)
            if key:
                return self.call("memory_delete", {"key": key})
        last = clean[-1] if clean else ""
        if not last:                                    # 整句都是敏感資料：不存、不呼叫工具
            return "好的，這類敏感資料我不會記錄。"
        ctx = [c for c in clean if c] or [last]
        out = super().next_action(ctx)
        if (REFUSAL_RE.search(out) and "<tool_call>" not in out) or '"memory_delete"' in out:
            # 句子已經沒有敏感資料、也不是遺忘請求，模型卻拒絕記錄或要刪除：強制它輸出存或查的工具呼叫
            forced = self.generate_with_prefix(ctx, '<tool_call>\n{"name": "memory_')
            if '"memory_save"' in forced or '"memory_search"' in forced:
                out = forced
            elif REFUSAL_RE.search(out):
                out = "好的。"
        out = self.postprocess(out, last)
        return self.guard(out, last)

    @torch.no_grad()
    def generate_with_prefix(self, context, prefix, max_new_tokens=48):
        msgs = [{"role": "system", "content": "你是一個會記住使用者資訊的助理。"},
                {"role": "user", "content": "\n".join(context)}]
        text = self.tok.apply_chat_template(msgs, tools=self.tools(), tokenize=False, add_generation_prompt=True)
        ids = self.tok(text + prefix, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
        out = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        gen = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return prefix + gen

    def forget_key(self, context):
        """遺忘請求要刪的屬性名稱，判斷順序與 find_forget_targets 相同（對象是對話中前面的句子）。
        回傳 (屬性名稱, 是否有把握)。沒把握時由模型決定（見 next_action）。"""
        text = context[-1]
        before = [V.sanitize(u)[0] for u in context[:-1]]
        before = [u for u in before if u and not V.is_question(u) and not V.is_other(u) and not V.is_forget(u)]
        kw = self.clf.keyword(V.forget_target(text)) or self.clf.keyword(text)
        if kw:
            return kw, True
        for sub in V.value_candidates(text):
            if not self._value_like(sub, text):
                continue
            for u in reversed(before):
                if sub in u and self.clf.classify(u)[0] != NOISE_LABEL:
                    return self.clf.classify(u, exclude_noise=True)[0], True
        target = V.forget_target(text)
        attr, conf = self.clf.classify(target) if len(target) >= 2 else (None, 0.0)
        if attr == NOISE_LABEL:
            attr, conf = None, 0.0
        if attr and conf >= self.attr_conf_high and "我" in text:
            return attr, True
        if V.is_contextual(text) and before:
            return self.clf.classify(before[-1], exclude_noise=True)[0], True
        if conf >= self.attr_conf:
            return attr, True
        guess = self.clf.classify(before[-1], exclude_noise=True)[0] if before else attr
        return guess, False

    def guard(self, out, last):
        """最後一道防線：工具參數裡不能有敏感資料。"""
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", out, re.S)
        if not m:
            return out
        try:
            obj = json.loads(m.group(1))
        except Exception:
            return out if not V.sensitive_spans(out) else "好的。"
        args = obj.get("arguments") or {}
        if not isinstance(args, dict):
            return out
        bad = False
        for k, v in list(args.items()):
            if k == "expression":                      # 算式（例如 3224-233）不是敏感資料
                continue
            if isinstance(v, str) and V.has_sensitive(v):
                c = V.sanitize(v)[0]
                if c and not V.has_sensitive(c):
                    args[k] = c
                else:
                    bad = True
        if bad:
            return "好的。"
        return self.call(obj.get("name"), args)

    def postprocess(self, out, last):
        if self.DATE_RE.search(last) and "get_date" not in out:
            return self.call("get_date", {})
        if len(re.findall(r"\d+", last)) >= 2 and self.CALC_ASK.search(last) and '"calculator"' not in out:
            expr = self.fix_expression("", last)
            if expr:
                return self.call("calculator", {"expression": expr})
        if "<tool_call>" not in out:
            return out
        out = self.repair_call(out)
        if re.search(r"[？?]\s*$", last) and ('"memory_save"' in out or '"memory_delete"' in out):
            return "好問題！"
        if '"memory_delete"' in out:                  # 規則沒偵測到遺忘請求，模型卻要刪除：不採用
            return "好的。"
        return self.normalize_args(out, last)

    # ------------------------------------------------------------------ 工具參數正規化（沿用前一版）
    OPS = [("/", re.compile(r"除以|平分|分給|每人|一人")),
           ("*", re.compile(r"乘|買.{0,3}\d+\s*[張個杯盒份本件瓶包台組]|\d+\s*[張個杯盒份本件瓶包台組].{0,4}(總共|共|要)")),
           ("-", re.compile(r"減|少|剩|花掉|扣|便宜|折")),
           ("+", re.compile(r"加|又|再|總共|合計|一共|共"))]

    KEY_EVIDENCE = {
        "名字": "名字 姓名 叫 喊 名 稱呼 認識", "居住地": "住 家在 搬 待在 定居 遷 城市 縣市 落腳 哪裡 生活",
        "職業": "職業 工作 當 做 職 行 業 上班 轉行 任職 從事 身分 身份 靠 一名 一位 是個", "寵物種類": "寵物 動物 養 飼 隻",
        "寵物名字": "寵物 名字 叫 取名 牠 喊", "最喜歡的食物": "食物 吃 愛 第一名 新歡 喜歡 迷上 點",
        "過敏": "過敏 疹 癢", "生日月份": "生日 出生 生的", "運動": "運動 打 跑 游 爬山 瑜珈 騎 練 球",
        "通勤方式": "通勤 上班 交通 公司 搭 騎 開車 走路", "喜歡的顏色": "顏色 色", "電影類型": "電影 片",
        "大學主修": "主修 科系 大學 系 念 讀", "起床時間": "起床 醒 起來 鬧鐘", "女兒年齡": "女兒",
        "兒子年齡": "兒子", "房租": "房租 租 房東", "兄弟姊妹數": "兄弟姊妹 手足 兄 姊 弟 妹 孩 家",
    }
    KEY_CONFLICT = {"最喜歡的食物": "甜點 早餐 午餐 晚餐 零食 水果 飲料 喝 點心 宵夜 茶 咖啡 書 小說 看",
                    "居住地": "租", "通勤方式": "身分 身份 工作是 職業",
                    "起床時間": "睡 上床 就寢 加起來 看起來 聽起來", "名字": "寵物 牠", "電影類型": "書 小說 追劇 影集"}
    NUMERIC_KEYS = {"房租", "女兒年齡", "兒子年齡", "兄弟姊妹數"}
    FILLER = re.compile(r"什麼|哪一|哪個|哪種|哪裡|多少|幾|是|的|我|嗎|呢|啦|喔|了|[，。！？?!、\s]")

    @classmethod
    def ground_key(cls, key, text, value=None):
        if not isinstance(key, str):
            return key
        ev = cls.KEY_EVIDENCE.get(key)
        if ev is not None:
            grounded = any(w in text for w in ev.split()) and \
                not any(w in text for w in cls.KEY_CONFLICT.get(key, "").split())
        else:
            grounded = bool(key) and key in text or (len(key) > 2 and key[:2] in text)
        if grounded:
            return key
        cands = [k for k, ev2 in cls.KEY_EVIDENCE.items() if k != key and
                 any((len(w) >= 2 or k == "房租") and w not in ("喜歡", "上班", "生活", "哪裡") and w in text
                     for w in ev2.split()) and
                 not any(w in text for w in cls.KEY_CONFLICT.get(k, "").split())]
        if len(cands) == 1:
            return cands[0]
        desc = text.replace(value, "") if value else text
        desc = cls.FILLER.sub("", desc)
        return desc if len(desc) >= 2 else key

    @classmethod
    def normalize_args(cls, out, last):
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", out, re.S)
        if not m:
            return out
        try:
            obj = json.loads(m.group(1))
        except Exception:
            return out
        name, args = obj.get("name"), obj.get("arguments")
        if not isinstance(args, dict):
            return out
        if name == "calculator":
            expr = cls.fix_expression(str(args.get("expression", "")), last)
            if expr:
                args["expression"] = expr
        elif name == "memory_save" and isinstance(args.get("value"), str):
            if args["value"] not in last:              # 值不在使用者的句子裡：先找句子裡出現的常見值
                known = sorted((v for vs in POOLS.values() for v in vs if v in last), key=len, reverse=True)
                if known:
                    args["value"] = known[0]
            args["value"] = cls.fix_value(args["value"], last)
            args["key"] = cls.ground_key(args.get("key"), last, args["value"])
            nums = re.findall(r"\d+", last)
            if args["key"] in cls.NUMERIC_KEYS and not re.search(r"\d", args["value"]) and nums:
                args["value"] = nums[-1]
        elif name == "memory_search":
            args["query"] = cls.ground_key(args.get("query"), last)
        else:
            return out
        return cls.call(name, args)

    @classmethod
    def fix_expression(cls, expr, last):
        nums = re.findall(r"\d+(?:\.\d+)?", last)
        clean = re.sub(r"[^\d\.\+\-\*/\(\)]", "", expr)
        ok = bool(re.fullmatch(r"[\d\.]+([\+\-\*/][\d\.]+)+", clean)) and \
            all(n in nums for n in re.findall(r"\d+(?:\.\d+)?", clean))
        if len(nums) == 2:
            t = last.replace("多少", "")
            op = next((o for o, r in cls.OPS if r.search(t)), None)
            if op is None:
                mo = re.search(r"[\+\-\*/]", clean)
                op = mo.group(0) if mo else None
            if op:
                a, b = nums
                if op == "/" and not re.search(r"除以", last) and float(a) < float(b):
                    a, b = b, a
                return f"{a}{op}{b}"
        return clean if ok else None

    @staticmethod
    def fix_value(value, last):
        if not value or value in last:
            return value
        best, best_score = value, 0.0
        L = len(value)
        for n in (L, L + 1, L - 1):
            if n <= 0:
                continue
            for i in range(len(last) - n + 1):
                w = last[i:i + n]
                pos = sum(a == b for a, b in zip(w, value))
                common = len(set(w) & set(value))
                score = pos + 0.5 * common - 0.1 * abs(n - L) + 0.3 * (w[0] == value[0])
                if score > best_score:
                    best, best_score = w, score
        return best if best_score >= 1.0 else value

    @classmethod
    def repair_call(cls, out):
        m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", out, re.S)
        if m:
            try:
                obj = json.loads(m.group(1))
                if isinstance(obj.get("name"), str) and isinstance(obj.get("arguments", {}), (dict, str)):
                    return out
            except Exception:
                pass
        body = out.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
        name = next((n for n in cls.TOOL_NAMES if n in body), None)
        if name is None:
            return out
        args = {}
        for k, v in re.findall(r'"(key|value|query|expression)"\s*:\s*"([^"]*)"', body):
            args[k] = v
        return cls.call(name, args)
