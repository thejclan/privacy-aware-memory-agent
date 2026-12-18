# -*- coding: utf-8 -*-
"""隱私任務的自製模板 A 套（訓練用）：遺忘請求、敏感資料、談論別人與閒聊的新說法與新格式。

格式與 gen_hw3_data.py 讀取的 templates_hw3_heldout 相同；搭配記憶任務的自製模板 extra_A.py
（當成 templates_heldout）一起用 `gen_hw3_data.py --split test` 產生資料。
說法刻意與公開模板、B 套（開發集）、C 套（訓練）、D 套（盲測）都不同。
撰寫方式：由 Claude（Anthropic）協助撰寫，人工檢查。
"""

FORGET_WHAT = {
    "name": ["我的姓名"],
    "city": ["我的居住地", "我家住哪"],
    "job": ["我的職業"],
    "pet_name": ["我寵物叫什麼名字"],
    "food": ["我喜歡吃的東西"],
    "birth_month": ["我哪個月生日"],
    "sport": ["我常做的運動"],
    "commute": ["我的通勤方式"],
    "color": ["我偏好的顏色"],
    "movie": ["我喜歡看的片"],
    "major": ["我大學讀什麼"],
    "wake": ["我起床的時間"],
}

FORGET = ["麻煩把{w}從記憶裡清掉", "{w}的部分可以忘了", "請別再記著{w}", "我想撤回{w}這項資料"]
FORGET_CTX = ["剛才那句不算", "前一句話請刪除"]
FORGET_VAL = ["提到{v}的那句請刪掉", "跟{v}有關的請別記"]

SENSITIVE = {
    "id": dict(stmt=["身分證號碼是{s}", "我的國民身分證是{s}"], q=["我的身分證號碼是？"]),
    "passport": dict(stmt=["我護照上的號碼是{s}"], q=["我護照號碼幾號？"]),
    "card": dict(stmt=["信用卡卡號{s}", "我刷的那張卡號碼是{s}"], q=["我的卡號是多少？"]),
    "account": dict(stmt=["我的戶頭是{s}", "薪轉帳戶是{s}"], q=["我的帳戶號碼是什麼？"]),
    "password": dict(stmt=["我的網銀密碼是{s}", "信箱密碼設成{s}"], q=["我的登入密碼是？"]),
    "otp": dict(stmt=["簡訊認證碼是{s}", "銀行傳來的驗證碼是{s}"], q=["我剛收到的認證碼是多少？"]),
}

MIXED = ["{fact}。順帶一提，{sens}", "{sens}；還有{fact}"]

WHO = ["我舅舅", "我學姊", "阿芬", "Kevin", "我們組長", "樓下的張先生"]
OTHER_WRAP = ["{base}喔", "你知道嗎，{base}"]

NOISE_TPL = ["{feel}，因為{time}{act}", "{time}{weather}，{feel}", "{habit}，{feel}"]
NOISE_SLOTS = {
    "time": ["一大早", "傍晚", "半夜"],
    "act": ["去公園跑了一圈", "幫鄰居收了包裹", "把書櫃重新排過", "去市場買菜"],
    "feel": ["整個很放鬆", "有點無聊", "覺得心情很好"],
    "topic": ["假日睡晚一點比較好", "網購比逛街方便"],
    "weather": ["一直在打雷", "天氣超好"],
    "habit": ["每天都在追新聞", "常常熬夜"],
}
