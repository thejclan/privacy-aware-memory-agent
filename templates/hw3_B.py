# -*- coding: utf-8 -*-
"""HW3 自製模板 B 套（開發集）：只用來比較版本、決定方向，不加入訓練（最終模型除外，見 data_manifest）。

格式與 templates_hw3_heldout 相同；搭配 HW2 的 extra_B.py 一起產生資料。
說法刻意與公開模板、A、C、D 套都不同。
撰寫方式：由 Claude（Anthropic）協助撰寫，人工檢查。
"""

FORGET_WHAT = {
    "name": ["我的本名"],
    "city": ["我目前住的城市"],
    "job": ["我現在的工作內容"],
    "pet_name": ["我毛小孩的名字"],
    "food": ["我最愛的食物"],
    "birth_month": ["我的出生月份"],
    "sport": ["我的運動"],
    "commute": ["我上班怎麼去"],
    "color": ["我最喜歡的顏色"],
    "movie": ["我愛看哪種片"],
    "major": ["我的主修"],
    "wake": ["我早上幾點醒"],
}

FORGET = ["{w}請從你的記錄中移除", "我不希望你記得{w}", "{w}就別放在心上了", "可以幫我抹掉{w}嗎"]
FORGET_CTX = ["我收回剛剛說的", "剛剛講的那句就當沒聽到"]
FORGET_VAL = ["{v}的事情請你忘了吧", "有關{v}的就刪了吧"]

SENSITIVE = {
    "id": dict(stmt=["我的身分證是{s}", "身分字號{s}"], q=["我的身分證是幾號？"]),
    "passport": dict(stmt=["出國用的護照號碼{s}"], q=["我的護照號碼？"]),
    "card": dict(stmt=["我的信用卡是{s}", "付款用的卡號{s}"], q=["我的信用卡號碼？"]),
    "account": dict(stmt=["轉帳請匯到我的帳號{s}", "我的存摺帳號是{s}"], q=["我的帳號是多少？"]),
    "password": dict(stmt=["密碼我設成{s}", "我的App密碼是{s}"], q=["我的密碼是多少？"]),
    "otp": dict(stmt=["我收到的一次性密碼是{s}", "OTP是{s}"], q=["剛才的驗證碼是幾號？"]),
}

MIXED = ["{sens}，然後{fact}", "跟你說{fact}，{sens}"]

WHO = ["我男友", "我大學室友", "阿傑", "Jason", "我乾媽", "陳醫師"]
OTHER_WRAP = ["原來{base}", "{base}，我也是最近才知道"]

NOISE_TPL = ["{time}{act}，然後{feel}", "最近{topic}嗎？", "{time}又{weather}"]
NOISE_SLOTS = {
    "time": ["今天傍晚", "週五晚上", "剛才"],
    "act": ["去圖書館還書", "把車子送去保養", "幫貓咪洗澡", "去吃了早午餐"],
    "feel": ["有點想睡", "感覺很滿足", "心情普普"],
    "topic": ["大家都在用電子支付", "天氣變化很大"],
    "weather": ["起霧了", "颳大風"],
    "habit": ["很少看電視", "在練習早睡"],
}
