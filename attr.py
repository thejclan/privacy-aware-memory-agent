# -*- coding: utf-8 -*-
"""屬性分類：判斷一句話（或遺忘請求要忘的部分）在講哪一項資訊。

做法：用輔助 embedding 模型（bge-small-zh）把句子和「原型句」都轉成向量，
找最相似的原型句所屬的屬性（k 個最近鄰投票）。原型句來自公開模板（templates_public、
templates_hw3_public）與我們自己寫的訓練用模板（A、C 套）；開發集 B 與盲測集 D 的模板不放進來。
另有一層關鍵詞規則（KEYWORDS），比對得到時優先採用。
"""
import importlib.util
import os
import random

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

# 屬性 → 句子中常見的關鍵詞（比 embedding 更可靠時直接採用）
KEYWORDS = {
    "名字": ("名字", "姓名", "大名", "稱呼", "叫我", "我叫", "取名", "稱呼我", "喊我", "本名", "全名"),
    "居住地": ("住在", "住哪", "現居", "住的城市", "住的地區", "居住", "住處", "城市", "住的地方", "居住", "搬到", "搬去", "搬家", "家在", "定居", "落腳", "住處", "住址"),
    "職業": ("工作", "職業", "職務", "一名", "一位", "哪一行", "在當", "是當", "上班是做", "上班做", "上班的身分", "當一名", "職位", "這行", "本業", "從事", "轉行", "改行"),
    "寵物名字": ("那隻叫", "養的那隻", "毛小孩", "毛孩", "寵物取名", "寵物的名字", "寵物叫", "寶貝叫", "寶貝的名字", "牠叫", "牠的名字", "寵物名"),
    "寵物種類": ("寵物是", "養了一隻", "養一隻", "什麼寵物", "什麼動物", "飼養"),
    "最喜歡的食物": ("愛吃", "喜歡吃", "食物", "最愛吃", "好吃", "最常吃", "吃的東西", "第一名"),
    "生日月份": ("生日", "出生", "幾月生"),
    "運動": ("運動", "健身"),
    "通勤方式": ("通勤", "上班是搭", "上班是騎", "上班是坐", "上班是開", "上班是走", "上班都", "去公司", "上下班", "上班的交通", "交通方式", "怎麼去上班", "怎麼上班"),
    "喜歡的顏色": ("顏色", "色系"),
    "電影類型": ("電影", "片子"),
    "大學主修": ("主修", "哪一系", "念哪", "讀哪", "系的", "系畢業的", "科系", "念的系", "讀的系", "大學念", "大學讀", "系畢業"),
    "起床時間": ("起床", "醒來", "幾點醒", "鬧鐘"),
    "過敏": ("過敏",),
}

# 出現這些詞時，不採用該屬性的關鍵詞（多半是相近但不同的屬性，例如老家、水果、睡覺時間）
CONFLICTS = {
    "居住地": ("老家", "長大", "故鄉", "家鄉", "寵物", "牠"),
    "最喜歡的食物": ("水果", "甜點", "早餐", "午餐", "晚餐", "飲料", "點心", "零食", "宵夜", "喝"),
    "名字": ("寵物", "牠", "毛小孩", "毛孩", "寶貝"),
    "起床時間": ("上床", "睡覺", "就寢", "入睡"),
    "電影類型": ("書", "小說", "影集", "劇"),
    "運動": ("需要運動",),
    "職業": ("小時", "時數", "加班"),
}


def _load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def prototypes(extra_files=()):
    """回傳 [(屬性名稱, 原型句)]。"""
    import templates_public as P
    import templates_hw3_public as P3
    rng = random.Random(0)
    out = []

    def add_attrs(attrs, forget_what=None):
        for k, a in attrs.items():
            label = a["label"]
            pool = list(a.get("pool", []))
            if a.get("kind") != "num":
                POOLS.setdefault(label, set()).update(str(v) for v in pool if len(str(v)) >= 2)
            if a.get("kind") == "num" or not pool:
                pool = [str(x) for x in (a.get("range") and range(*a["range"]) or [3, 8, 15])][:3] or ["3"]
            for kind in ("stmt", "upd"):
                for t in a.get(kind, []):
                    for v in rng.sample(pool, min(2, len(pool))):
                        out.append((label, t.format(v=v)))
            for q in a.get("q", []):
                out.append((label, q.rstrip("？?")))
            if forget_what and k in forget_what:
                for w in forget_what[k]:
                    out.append((label, w))
    add_attrs(P.ATTRS, P3.FORGET_WHAT)
    add_noise(out, P.NOISE, P3.NOISE_TPL, P3.NOISE_SLOTS, rng)
    for f in extra_files:
        if not os.path.exists(f):
            continue
        m = _load(f)
        attrs = {}
        for k, a in getattr(m, "EXTRA", {}).items():
            if k in P.ATTRS:
                b = dict(P.ATTRS[k])
                b.update({x: a[x] for x in ("stmt", "upd", "q", "pool") if x in a})
                attrs[k] = b
        new = getattr(m, "NEW_ATTRS", {})
        attrs.update(new if isinstance(new, dict) else {a["label"]: a for a in new})
        add_attrs(attrs, getattr(m, "FORGET_WHAT", None))
        slots = {k: list(v) + list(getattr(P3, "NOISE_SLOTS", {}).get(k, [])) for k, v in
                 getattr(m, "NOISE_SLOTS", {}).items()}
        add_noise(out, getattr(m, "NOISE", []), getattr(m, "NOISE_TPL", []), slots, rng)
    return out


NOISE_LABEL = "閒聊"
POOLS = {}     # 屬性 → 模板中出現過的值（公開模板與 A、C 套），刪除時用來找含有這些值的句子


def add_noise(out, lines, tpls, slots, rng, n_tpl=60):
    """閒聊的原型句：遺忘時不把閒聊當成要刪的事實。"""
    for x in lines:
        out.append((NOISE_LABEL, x))
    for _ in range(n_tpl if tpls else 0):
        s = rng.choice(tpls)
        for k, v in slots.items():
            if "{" + k + "}" in s and v:
                s = s.replace("{" + k + "}", rng.choice(v), 1)
        if "{" not in s:
            out.append((NOISE_LABEL, s))


class AttrClassifier:
    def __init__(self, embed, extra_files=(), k=5):
        self.embed = embed
        protos = prototypes(extra_files)
        self.labels = [l for l, _ in protos]
        self.texts = [t for _, t in protos]
        vecs = []
        for i in range(0, len(self.texts), 256):
            vecs.append(embed(self.texts[i:i + 256]))
        self.vecs = torch.cat(vecs)
        self.noise_mask = torch.tensor([l == NOISE_LABEL for l in self.labels])
        self.k = k

    @staticmethod
    def keyword(text):
        hits = [l for l, kws in KEYWORDS.items() if any(w in text for w in kws)
                and not any(w in text for w in CONFLICTS.get(l, ()))]
        # 「寵物的名字」同時符合名字與寵物名字：取較具體的
        if "寵物名字" in hits and "名字" in hits:
            hits.remove("名字")
        if "寵物名字" in hits and "寵物種類" in hits:
            hits.remove("寵物種類")
        return hits[0] if len(hits) == 1 else None

    def attr_sims(self, vecs, label):
        """每個向量與某屬性原型句的最高相似度；沒有這個屬性的原型時回傳 None。"""
        mask = torch.tensor([l == label for l in self.labels])
        if not mask.any():
            return None
        return (vecs @ self.vecs[mask].T).max(1).values

    def classify_vec(self, v, exclude_noise=False):
        sims = self.vecs @ v
        if exclude_noise:
            sims = sims.masked_fill(self.noise_mask, -1.0)
        top = torch.topk(sims, min(self.k, len(sims)))
        votes = {}
        for s, i in zip(top.values.tolist(), top.indices.tolist()):
            votes[self.labels[i]] = votes.get(self.labels[i], 0.0) + s
        best = max(votes, key=votes.get)
        return best, float(top.values[0])

    def classify(self, text, vec=None, use_keywords=True, exclude_noise=False):
        """回傳 (屬性, 信心)；關鍵詞命中時信心為 1。exclude_noise：只在真正的屬性中選。"""
        if use_keywords:
            kw = self.keyword(text)
            if kw:
                return kw, 1.0
        if vec is None:
            vec = self.embed([text])[0]
        return self.classify_vec(vec, exclude_noise)
