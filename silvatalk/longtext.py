"""Loss-checked normalization and sentence-aware splitting for long Mandarin text."""

import json
import re
from hashlib import sha256

HAN = re.compile(r"[\u3400-\u9fff]+")
TOKEN = re.compile(r"[a-zA-Z\u00c0-\u023f]+|[0-9×+=./]+")
PUNCT = str.maketrans("：、；—…～,!?;:", "，，，，。，，！？，，", "“”‘’《》（）· \t\"'()【】「」『』")
DIGITS = str.maketrans("0123456789.+×=/", "零一二三四五六七八九点加乘等除")


def letters(s):
    return "".join(HAN.findall(s))


def digest(text):
    return sha256(text.encode()).hexdigest()


def prepare(text, limit=5000, readings=None):
    if not 96 <= limit <= 20000:
        raise ValueError("每份工程上限应为 96–20000 字")
    table = {}
    if readings is not None:
        table = json.loads(readings.read_text(encoding="utf-8-sig"))
        if not isinstance(table, dict) or not all(
            TOKEN.fullmatch(k) and isinstance(v, str) and HAN.fullmatch(v) for k, v in table.items()
        ):
            raise ValueError("读法表需为 JSON 对象，键为外文或数字串，值为汉字")
        table = {k.lower(): v for k, v in table.items()}

    def expand(m):
        key = m[0].lower()
        if key in table:
            return table[key]
        if key == ".":
            return "。"
        if key[0] not in "0123456789×+=./":
            raise ValueError(f"请先将 {key[:32]!r} 转为中文，或用 --readings 提供读法")
        return key.translate(DIGITS)

    original = len(letters(text))
    normalized = TOKEN.sub(expand, text)
    expected = letters(normalized)
    if not expected:
        raise ValueError("输入为空或没有可生成的文字")
    blocks = []
    buf = []
    n = 0
    count = 0
    splits = 0

    def flush():
        nonlocal buf, n
        if buf:
            blocks.append("".join(buf))
        buf = []
        n = 0

    def emit(body, end):
        nonlocal n, count
        length = len(body) - body.count("，")
        if length + n > limit:
            flush()
        buf.append(body + end)
        n += length
        count += 1

    for number, line in enumerate(normalized.splitlines(), 1):
        line = line.strip().translate(PUNCT)
        bad = re.search(r"[^\u3400-\u9fff，。？！]", line)
        if bad:
            raise ValueError(f"第 {number} 行有未支持的字符 {bad[0]!r}，请先转换为中文读法")
        line = re.sub(r"[，。！？]{2,}", lambda m: next(p for p in "？！。，" if p in m[0]), line)
        for x, end in re.findall(r"([^。！？]+)([。！？]|$)", line):
            x = x.strip("，")
            if not x:
                continue
            start = 0
            remaining = len(x) - x.count("，")
            while remaining > 96:
                k = x.rfind("，", start, start + 97)
                if k <= start:
                    k = start + 96
                emit(x[start:k], "。")
                remaining -= k - start - x.count("，", start, k)
                start = k + int(x[k] == "，")
                splits += 1
            if start < len(x):
                emit(x[start:], end or "。")
    flush()
    if letters("".join(blocks)) != expected:
        raise ValueError("拆分时文字不一致")
    return blocks, dict(
        hanzi=original,
        expanded=len(expected) - original,
        notes=len(expected),
        expected_hash=digest(expected),
        sentences=count,
        extra_splits=splits,
        projects=len(blocks),
    )
