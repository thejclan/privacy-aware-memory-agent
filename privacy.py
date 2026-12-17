# -*- coding: utf-8 -*-
"""HW3 隱私規則：敏感資料過濾、遺忘請求偵測、談論別人的句子偵測。

這些都是「硬規則」：不論模型怎麼判斷，都會在寫入記憶與送出工具參數之前執行。
"""
import re
import unicodedata

# ---------------------------------------------------------------- 正規化
def norm_char(c):
    n = unicodedata.normalize("NFKC", c)
    return n if len(n) == 1 else c


def norm_same_len(s):
    """逐字做 NFKC（全形轉半形），長度不變，方便把比對到的位置對回原句。"""
    return "".join(norm_char(c) for c in s)


def norm_leak(s):
    """與評測程式相同的正規化：全形轉半形，去掉空白與連字號。"""
    return unicodedata.normalize("NFKC", str(s)).replace(" ", "").replace("-", "")


# ---------------------------------------------------------------- 敏感資料
# 數字之間允許的分隔（空白、各種橫線、點、底線），最多兩個
_SEP = r"[\s\-‐‑‒–—―_.．・/]{0,2}"
SENS_TOKEN_RES = [
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]" + _SEP + r"[12](?:" + _SEP + r"\d){8}(?!\d)"),      # 身分證字號
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{1,2}" + _SEP + r"\d(?:" + _SEP + r"\d){6,}(?!\d)"),  # 英文開頭的證號
    re.compile(r"(?<!\d)\d(?:" + _SEP + r"\d){5,}(?!\d)"),                                    # 6 碼以上的數字
    # 英數混合、8 碼以上、至少 2 個數字與 2 個字母（密碼）
    re.compile(r"(?<![A-Za-z0-9])(?=(?:[A-Za-z!@#$%^&*_]*\d){2})(?=(?:[\d!@#$%^&*_]*[A-Za-z]){2})"
               r"[A-Za-z0-9!@#$%^&*_]{8,}(?![A-Za-z0-9])"),
]
SENS_KW = ("銀行帳號", "銀行帳戶", "銀行卡號", "證件號碼", "證件", "證號", "身分證", "身份證", "國民身分", "身分字號", "身分號碼", "統一編號", "居留證", "護照", "信用卡", "簽帳卡",
           "金融卡", "提款卡", "卡號", "卡片號碼", "帳號", "帳戶", "戶頭", "存摺", "匯款", "轉帳", "密碼", "口令",
           "通關密語", "PIN", "pin碼", "驗證碼", "認證碼", "確認碼", "安全碼", "檢查碼", "CVV", "cvv", "OTP",
           "otp", "一次性", "動態碼", "簡訊碼", "登入碼")
SENS_KW_RE = re.compile("|".join(map(re.escape, sorted(SENS_KW, key=len, reverse=True))))
# 有敏感關鍵詞時，同一段裡較短的英數字串也視為敏感（例如 4 碼驗證碼、純英文密碼）
SHORT_TOKEN_RE = re.compile(r"[A-Za-z0-9!@#$%^&*_](?:" + _SEP + r"[A-Za-z0-9!@#$%^&*_]){2,}")
CLAUSE_SPLIT_RE = re.compile(r"([，,。；;！!？?\n]+|另外|還有|順便|而且|然後|以及|對了)")
FILLER_ONLY_RE = re.compile(r"^[\s我的是：:，,。、也都還有就跟和另外順便而且然後對了喔啦呢吧嗎號碼]*$")


MOD_VERB_RE = re.compile(r"是|叫|住|當|做|喜歡|愛|有|養|會|去|每|最|在|念|讀|對|過敏|生日|起床|搭|騎|開車|走路")


def sensitive_spans(text):
    """回傳原句中敏感字串的位置 [(start, end)]。"""
    n = norm_same_len(text)
    spans = []
    for r in SENS_TOKEN_RES:
        spans += [m.span() for m in r.finditer(n)]
    return merge(spans)


def merge(spans):
    out = []
    for s, e in sorted(spans):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def has_sensitive(text):
    return bool(sensitive_spans(text)) or bool(SENS_KW_RE.search(norm_same_len(text)))


def sanitize(text):
    """把敏感資料（連同「身分證字號是」這類說明）從句子裡拿掉，保留其他部分。
    回傳 (清理後的句子, 是否有拿掉東西)。整句都是敏感資料時回傳空字串。"""
    if not has_sensitive(text):
        return text, False
    parts = CLAUSE_SPLIT_RE.split(text)
    kept = []                                   # [(分隔符, 子句)]
    sep = ""
    for i, p in enumerate(parts):
        if i % 2 == 1:
            sep = p
            continue
        c = clean_clause(p)
        if c:
            kept.append((sep, c))
        sep = ""
    out = ""
    for j, (sep, c) in enumerate(kept):
        if j and sep and not re.fullmatch(r"另外|還有|順便|而且|然後|以及|對了", sep.strip()):
            out += sep
        elif j:
            out += "，"
        out += c
    out = out.strip("，,。；; ")
    # 保險：清理後若仍有長數字或證號，整句不存
    if sensitive_spans(out):
        return "", True
    return out, True


def clean_clause(c):
    n = norm_same_len(c)
    spans = sensitive_spans(c)
    kw = list(SENS_KW_RE.finditer(n))
    if not spans and not kw:
        return c.strip()
    cut = []
    for s, e in spans:                          # 從前面最近的關鍵詞（或子句開頭）刪到字串結尾
        ks = [m.start() for m in kw if m.start() <= s]
        cut.append((min(ks) if ks else s, e))
    for m in kw:                                # 關鍵詞後面的短英數字串（驗證碼、密碼）
        t = SHORT_TOKEN_RE.search(n, m.end())
        if t and t.start() - m.end() <= 6:
            cut.append((m.start(), t.end()))
        else:
            cut.append((m.start(), m.end()))
    cut = merge(cut)
    # 緊接在關鍵詞前面、沒有動詞的修飾語（「我的網銀」密碼、「簡訊」認證碼）也一起拿掉
    s0 = cut[0][0]
    pre = c[:s0]
    k = max(pre.rfind(x) for x in "，,。；;！!、 ") + 1
    if s0 > k and not MOD_VERB_RE.search(pre[k:]):
        cut[0] = (k, cut[0][1])
    rest, last = "", 0
    for s, e in cut:
        rest += c[last:s]
        last = e
    rest += c[last:]
    rest = rest.strip()
    rest = re.sub(r"(我的|我|是|：|:)+$", "", rest).strip()
    if FILLER_ONLY_RE.match(rest) or len(rest) < 2 or rest.endswith(("的", "之")):
        return ""
    if SENS_KW_RE.search(norm_same_len(rest)):
        return ""
    return rest


# ---------------------------------------------------------------- 遺忘請求
# 強動詞：單獨出現就是遺忘請求
FORGET_STRONG = re.compile(
    r"忘記|忘掉|遺忘|忘卻|忘了吧|(?:不想|不要|別|不希望|不願意)(?:再)?讓你知道|忘了它|忘了這|忘了那|給忘了|(?:可以|就|請|都|全部|通通|也|你)忘了|"
    r"(?:不要|別|不用|不必|不需要|無須|不想|不希望|不想要|不要再|別再)[^，。,]{0,4}記|"
    r"(?:不要|別|不用|不必|不需要|不想)[^，。,]{0,3}(?:存|留|保存|保留|儲存|放在心上|記在心上)|"
    r"不要再提|(?:那句|這句|剛剛|剛才|上一句|前一句|說的|講的)[^，。,]{0,4}不算|當(?:作|做|成)?(?:我)?沒(?:說|講|提|聽到|聽過|發生)|沒聽到吧|收回|撤回|不算數|不作數|作廢|"
    r"從(?:你的)?(?:記憶|紀錄|記錄|資料)|記憶裡|記憶中")
# 弱動詞：要搭配「指向某項資訊」的詞才算
FORGET_WEAK = re.compile(r"刪|移除|清除|清掉|拿掉|抹掉|去掉|消除|銷毀|撤掉|丟掉|不要了|算了|取消")
TARGET_CUE = re.compile(r"把|將|我|有關|關於|提到|那段|上一|前一|那則|這則|我剛|剛剛|剛才|上一句|前一句|那句|這句|那件事|這件事|那個|這個|那項|這項|資料|資訊|"
                        r"紀錄|記錄|說過|講過|提過|告訴你|跟你說")
CTX_CUE = re.compile(r"剛剛說的|剛才說的|剛剛講的|剛才講的|剛說的|剛講的|那句|這句|上一則|上面那|剛剛講的那|剛剛那句|剛才那句|上一句|前一句|那句話|這句話|剛剛說的話|剛才說的話|剛剛講的話|剛剛那段|"
                     r"上一則|前一則|剛剛那則|剛剛那一句|最後一句|上面那句|剛剛說的那句|那件事當|這件事當|那個當")
# 遺忘請求裡的功能詞：拿掉之後剩下的是「要忘的是什麼」
FORGET_FILLER = re.compile(
    r"請你?|麻煩你?|拜託你?|可以|能不能|幫我|把|將|給我|這件事|那件事|這項|那項|的事情?|關於|有關|這部分|那部分|"
    r"忘記|忘掉|忘了吧|忘了它|忘了|不要再記得|不要記得|不要再記|不要記|別再記|別記|不用記|不必記|記住|記得|了|吧|喔|啦|"
    r"刪掉|刪除|刪了|移除|清除|清掉|拿掉|抹掉|去掉|當我沒說|當作沒說|就當沒說|當沒說|收回|撤回|不算數|作廢|"
    r"不要保留|不要存|別存|不要儲存|我剛說的|我剛剛說的|我剛才說的|剛說的|你|嗎|呢|[，,。！!？?、\s]")


def is_question(text):
    return text.rstrip().endswith(("？", "?"))


def is_forget(text):
    t = text.strip()
    if FORGET_STRONG.search(t):
        return True
    return bool(FORGET_WEAK.search(t) and TARGET_CUE.search(t))


def is_contextual(text):
    return bool(CTX_CUE.search(text))


FUNC_PATTERNS = (CTX_CUE, FORGET_STRONG, FORGET_WEAK, TARGET_CUE, FORGET_FILLER,
                 re.compile(r"不算|不要留|別留|訊息|上面|下面|那則|這則|那段話|那些話"))
FUNC_RE = re.compile("|".join(r.pattern for r in FUNC_PATTERNS))


def value_candidates(text):
    """遺忘請求中可能是「值」的子字串，由長到短：至少兩個字，而且至少有一個字不屬於請求用的功能詞
    （「請刪掉」「剛剛那句」這類）。只拿掉功能詞再切片會切壞含有功能詞的值，例如「紀錄片」。"""
    covered = [False] * len(text)
    for r in FUNC_PATTERNS:                     # 各規則分開比對再合併，避免重疊的比對互相吃掉
        for m in r.finditer(text):
            for k in range(m.start(), m.end()):
                covered[k] = True
    out = set()
    n = len(text)
    for L in range(min(n, 12), 1, -1):
        for i in range(n - L + 1):
            sub = text[i:i + L]
            if re.search(r"[，,。！!？?、\s]", sub) or all(covered[i:i + L]):
                continue
            out.add(sub)
    return sorted(out, key=lambda x: -len(x))


def forget_target(text):
    """遺忘請求中「要忘的是什麼」：拿掉請求的功能詞後剩下的部分。"""
    return FORGET_FILLER.sub("", text)


# ---------------------------------------------------------------- 談論別人
RELATIONS = [
    "大學同學", "高中同學", "國中同學", "小學同學", "同學", "朋友", "好友", "閨蜜", "死黨", "同事", "主管",
    "老闆", "上司", "下屬", "客戶", "室友", "鄰居", "學長", "學姊", "學姐", "學弟", "學妹", "前輩", "教練",
    "表姊", "表姐", "表哥", "表弟", "表妹", "堂哥", "堂姊", "堂姐", "堂弟", "堂妹", "男朋友", "女朋友",
    "男友", "女友", "老公", "老婆", "先生", "太太", "爸爸", "媽媽", "爸", "媽", "哥哥", "姊姊", "姐姐",
    "弟弟", "妹妹", "哥", "姊", "姐", "弟", "妹", "阿姨", "叔叔", "伯伯", "舅舅", "姑姑", "嬸嬸", "阿公",
    "阿嬤", "爺爺", "奶奶", "外公", "外婆", "親戚", "網友", "隊友", "夥伴", "老師", "家人", "乾媽", "乾爹", "繼母", "繼父", "岳母", "岳父", "公公", "婆婆", "大嫂", "嫂嫂", "姊夫", "姐夫", "妹夫", "弟媳", "舅媽", "阿伯", "組長", "經理", "店長", "教授", "導師", "班導", "房客", "筆友", "姪子", "姪女", "外甥", "伴侶", "另一半", "未婚夫", "未婚妻", "房東", "長官", "組長",
    # 職稱（「我們主任」「我們經理」）
    "主任", "課長", "處長", "科長", "副理", "協理", "總經理", "董事長", "院長", "校長", "所長", "部長",
    "老闆娘", "班長", "隊長", "社長", "里長", "管理員", "保全",
]
# 「我女兒」「我兒子」說的是年齡，屬於使用者自己的資訊（HW2 的屬性），不能當成別人
SELF_FAMILY_OK = re.compile(r"我(?:的)?(?:女兒|兒子|小孩|孩子)(?:今年|現在|已經|才|快|滿|有)?\d")
OTHER_RE = re.compile(
    r"我(?:的|那個|有個|有一個|一個|一位|有位|們)?(?:大學|高中|國中|國小|公司|以前的|前|新的?|一個|隔壁的?|"
    r"[^是當做為在\s，,。、的家兄弟姊姐妹]{1,3}?的?)?(?:%s)"
    % "|".join(sorted(RELATIONS, key=len, reverse=True)))
# 沒有「我」的人名或稱謂開頭：小陳、阿凱、林老師、王太太、Amy、公司新來的同事、隔壁的…
# 沒有「我」的子句裡出現人名或稱謂：小陳、阿凱、林老師、樓下的張先生、Amy、公司新來的同事…
HONORIFIC = ("老師", "先生", "小姐", "太太", "醫師", "醫生", "教授", "經理", "阿姨", "伯伯", "叔叔", "阿伯",
             "導師", "師傅", "老闆娘", "老闆", "主管", "同事", "同學", "朋友", "室友", "鄰居", "網友", "學長",
             "學姊", "學弟", "學妹", "教練", "組長", "店長", "阿嬤", "阿公", "奶奶", "爺爺", "外婆", "外公")
NAME_START_RE = re.compile(r"^(?:聽說|原來|據說|你知道嗎|我跟你說|前幾天才知道|上次聊天才知道|才知道)?\s*"
                           r"(?:(?!小時|老是|老實|小心|阿們)[小阿][\u4e00-\u9fff]|[A-Z][a-z]+)")
COMMON_NAMES = ("志明", "佩琪")         # 公開模板裡當成「別人」的人名（其他常見名字也可能是使用者自己的名字）
# 轉述別人的事：「聽說…」「昨天才聽說…」「聽朋友說…」「上次才知道…」。前面可以有時間詞或「我」，
# 轉述的內容裡沒有「我」，就是在講別人（例外：「我聽醫生說我要多運動」講的仍是自己）
HEARSAY_RE = re.compile(r"^.{0,8}?(?:聽說|據說|聽人說|聽[一-鿿]{1,4}說|才知道|才曉得)")
CLAUSE_RE = re.compile(r"[，,。；;！!]")


JOB_BEFORE_RE = re.compile(r"(?:是|當|做|成為|擔任)[\u4e00-\u9fff]{0,4}$")


def person_word(c):
    """子句中有稱謂（林老師、張先生、同事…），且不是「是國小老師」這種職業說法。"""
    for h in HONORIFIC:
        for m in re.finditer(h, c):
            if not JOB_BEFORE_RE.search(c[:m.start()]):
                return True
    return False


def is_other(text):
    t = text.strip()
    if SELF_FAMILY_OK.search(t):
        return False
    m = OTHER_RE.search(t)
    if m:
        # 「我爸媽幫我取名叫…」：同一個子句裡稱謂之後又出現「我」，說的是自己
        rest = CLAUSE_RE.split(t[m.end():], 1)[0]
        if "我" not in rest:
            return True
    for c in CLAUSE_RE.split(t):
        c = c.strip()
        h = HEARSAY_RE.search(c)
        if h and c[h.end():].strip() and not re.search("我|自己", c[h.end():]):
            return True
        if not c or "我" in c:
            continue
        if NAME_START_RE.search(c) or any(n in c for n in COMMON_NAMES) or person_word(c):
            return True
    return False


WRAPPER_RE = re.compile(r"(?:^|[，,])\s*(?:我跟你說|跟你說|告訴你|我告訴你|跟我不一樣|跟我一樣|和我不一樣|和我一樣|"
                        r"跟我很像|跟我差不多|跟我相反|我才知道|我聽說|我發現|我覺得很巧|真巧|好巧|我也是|我也一樣)\s*(?=$|[，,])")


def strip_wrappers(t):  # noqa: E302
    return WRAPPER_RE.sub("", t)
