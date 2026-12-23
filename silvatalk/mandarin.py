"""Common spoken Mandarin contexts shared by the third corpus and the desktop engine."""

import re

# Contextual readings only. Ambiguous occurrences keep the dictionary or human label.
phones = {
    "hai2": "h a -i",
    "xing2": "x i ng",
    "dei3": "d ee -i",
    "hang2": "h aa ng",
    "huan2": "h ua -n",
    "tiao2": "t iao",
    "diao4": "d iao",
    "chang2": "ch aa ng",
}


def tag(phrase, pron):
    p = list(pron)
    assert len(phrase) == len(p)
    for i, ch in enumerate(phrase):
        left = phrase[:i]
        right = phrase[i + 1 :]
        prev = left[-1:]
        nxt = right[:1]
        if ch == "得":
            if left.endswith(("获得", "取得", "赢得", "得到", "拍立")):
                continue
            if left.endswith(
                (
                    "怪不",
                    "恨不",
                    "舍不",
                    "要不",
                    "巴不",
                    "轮",
                    "办",
                    "听",
                    "看",
                    "找",
                    "追",
                    "买",
                    "说",
                    "够",
                    "顾",
                    "吃",
                    "懂",
                    "拿",
                    "读",
                    "写",
                    "猜",
                    "学",
                    "问",
                    "认",
                    "想",
                    "赶",
                    "算",
                    "做",
                    "合",
                    "借",
                    "带",
                    "走",
                )
            ) and right.startswith(
                (
                    "到",
                    "出",
                    "上",
                    "见",
                    "了",
                    "起",
                    "开",
                    "清",
                    "懂",
                    "好",
                    "动",
                    "来",
                    "下",
                    "过",
                    "住",
                    "对",
                    "完",
                )
            ):
                p[i] = "de5"
                continue
            if left.endswith(
                ("不过", "个字", "行字", "这字", "本书", "今天", "明天", "现在", "咱", "这回")
            ) and right.startswith(
                (
                    "去",
                    "先",
                    "等",
                    "由",
                    "分开",
                    "把",
                    "还",
                    "到",
                    "让",
                    "找",
                    "看",
                    "多",
                    "跟",
                    "再",
                    "给",
                    "用",
                    "从",
                    "做",
                )
            ):
                p[i] = "dei3"
                continue
            if left.endswith(("怪不", "恨不", "舍不", "巴不", "免不", "用不", "要不")):
                p[i] = "de5"
                continue
            if (
                left.endswith(
                    (
                        "改",
                        "喝",
                        "弄",
                        "送",
                        "收",
                        "害",
                        "量",
                        "到",
                        "累",
                        "小",
                        "洗",
                        "瘪",
                        "酸",
                        "暗",
                        "述",
                        "拾",
                        "织",
                        "踩",
                        "叠",
                        "拉",
                        "迈",
                        "切",
                        "急",
                        "闭",
                        "追",
                        "表现",
                        "吹",
                        "晒",
                        "冻",
                        "配合",
                        "隔",
                        "下",
                        "留",
                        "红",
                        "兴",
                    )
                )
                and p[i] != "dei3"
            ):
                p[i] = "de5"
                continue
            if prev and prev in "获取赢所心值觉记舍免怪显认晓懂使见来落懒忍":
                if prev in "觉记舍免怪显认晓懂使见来懒忍" and not right.startswith(("到", "奖", "分")):
                    p[i] = "de5"
            elif right.startswith(
                ("到", "奖", "分", "意", "失", "出", "知", "益", "力", "名", "当", "罪", "胜", "体")
            ):
                p[i] = "de2"
            elif (
                (
                    left.endswith(
                        (
                            "我",
                            "咱俩",
                            "咱们",
                            "大家",
                            "山山",
                            "你",
                            "他",
                            "她",
                            "你们",
                            "我们",
                            "他们",
                            "还",
                            "都",
                            "总",
                            "可",
                            "共",
                            "必须",
                            "非",
                            "就",
                            "也",
                            "又",
                            "只",
                            "这次",
                            "那",
                            "恐怕",
                        )
                    )
                    and right
                )
                or not left
                and right.startswith(
                    ("先", "等", "把", "去", "赶", "再", "要", "用", "看", "请", "想", "让")
                )
            ):
                p[i] = "dei3"
            elif (
                prev
                and prev
                in "说写听跑笑吃睡学唱看坐做讲问忙快慢离走念记想拍打摆找变好玩忘拿放靠过来站藏读吓长聊叫画跳起猜放认抱看落"
            ):
                p[i] = "de5"
        elif ch == "行":
            if left.endswith(("银行", "自行", "旅行", "飞行", "进步")):
                continue
            if prev != "银" and (
                right.startswith(("不行", "吗", "吧", "呀", "啊", "不通", "得通", "行好"))
                or left.endswith(("不", "可", "还", "才", "也", "就"))
            ):
                p[i] = "xing2"
            elif prev == "银" or (
                prev
                and prev in "这那几两每多某一二三四五六七八九十"
                and not right.startswith(("动", "走", "人", "程", "李", "为", "车", "不行", "星"))
                and not left.endswith("一不")
            ):
                p[i] = "hang2"
            elif left.endswith("不") or right.startswith("不行"):
                p[i] = "xing2"
        elif ch == "还":
            if re.match(
                "给(?:你|我|他|她|咱)(?:们)?(?:买|带|做|找|发|说|留|讲|画|拿|送|唱|录|准备|看|写|打|加|点)",
                right,
            ):
                p[i] = "hai2"
            elif right.startswith(
                ("给", "书", "钱", "回去", "回来", "人家", "到图书馆", "清欠款", "钥匙")
            ):
                p[i] = "huan2"
            elif right.startswith(
                ("没", "得", "在", "想", "要", "有", "是", "能", "会", "差", "记得", "真", "挺")
            ):
                p[i] = "hai2"
        elif ch == "长":
            if right.startswith(("大", "高", "出", "得", "起来", "胖")) and not left.endswith(
                ("很", "太", "多", "有点", "比较", "最")
            ):
                p[i] = "zhang3"
            elif right.startswith(
                ("时间", "椅", "短", "度", "方", "一点", "一些", "长的")
            ) or left.endswith(("这么", "那么", "有点", "更", "多", "很", "太", "比较", "挺")):
                p[i] = "chang2"
        elif ch == "调":
            if left.endswith(
                ("语", "音", "曲", "声", "腔", "强", "单", "低", "格", "跑", "论")
            ) and not right.startswith(("小", "大", "高", "低", "到", "成")):
                p[i] = "diao4"
            elif right.startswith(
                ("整", "试", "高", "低", "亮", "暗", "大", "小", "慢", "快", "成", "节", "回", "到")
            ):
                p[i] = "tiao2"
        elif ch == "不" and nxt and p[i + 1].endswith("4") and prev != nxt and p[i] == "bu4":
            p[i] = "bu2"
        elif (
            ch == "一"
            and nxt
            and nxt
            in "段次份张句边起直只口个遍下步杯块件天种定点眼会样路把行本位条颗场双声门层组首幅台袋朵枚片份封时遍"
            and prev not in ("第", "十", "百")
            and prev != nxt
        ):
            p[i] = "yi2" if p[i + 1].endswith("4") or nxt == "个" else "yi4"
    return p


def normalize(record):
    notes = [list(x) for x in record["chars"]]
    cursor = 0
    for phrase in re.findall("[\u3400-\u9fff]+", record["text"]):
        block = notes[cursor : cursor + len(phrase)]
        assert "".join(z[0] for z in block) == phrase
        for z, py in zip(block, tag(phrase, [x[1] for x in block])):
            z[1] = py
        cursor += len(phrase)
    assert cursor == len(notes)
    return dict(record, chars=notes)


def ease_falling_reading(row, anchors):
    """Recover a rising nucleus for disambiguated tone-2 words if the network predicts a fall."""
    import numpy as np

    for i, (char, py) in enumerate(row["chars"]):
        if (char, py) not in {
            ("行", "hang2"),
            ("调", "tiao2"),
            ("还", "huan2"),
            ("图", "tu2"),
            ("长", "chang2"),
        }:
            continue
        f = anchors[i]
        if f[-2] >= f[2] - 0.75:
            continue
        mid = float(np.median(f[3:9]))
        u = np.linspace(0.0, 1.0, len(f))
        target = np.interp(
            u, [0.0, 0.30, 0.52, 0.86, 1.0], [mid + 0.6, mid - 0.35, mid + 0.2, mid + 2.05, mid + 2.4]
        )
        # Preserve the approach to the vowel. Ease toward the corrected release.
        f[:] = f + (target - f) * np.interp(u, [0, 0.17, 0.44, 1], [0.12, 0.55, 0.86, 0.96])
    return anchors


def override(c, py):
    if (c, py) in {
        ("得", "dei3"),
        ("还", "hai2"),
        ("行", "xing2"),
        ("还", "huan2"),
        ("行", "hang2"),
        ("调", "tiao2"),
        ("调", "diao4"),
        ("长", "chang2"),
    }:
        return phones[py]
    return ""
