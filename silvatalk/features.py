import re
from collections import Counter

N = 12


def parts(s):
    m = re.fullmatch("(zh|ch|sh|[bpmfdtnlgkhjqxrzcswy])?([a-zv]*)([1-5])", s)
    if not m:
        raise ValueError(s)
    return m[1] or "_", m[2] or "_", m[3]


def vocab(rows):
    counters = [Counter() for _ in range(4)]
    for r in rows:
        for c, p, *_ in r["chars"]:
            for hist, label in zip(counters, (*parts(p), c)):
                hist[label] += 1
    return [
        {k: i + 1 for i, k in enumerate(sorted(k for k, v in count.items() if j != 3 or v >= 3))}
        for j, count in enumerate(counters)
    ]


def inputs(r, v):
    chars = r["chars"]
    text = r["text"]
    pieces = re.findall(r"([\u3400-\u9fff]+)([，。？！])", text)
    assert "".join(a + b for a, b in pieces) == text
    lex = []
    pos = []
    i = 0
    for phrase, k in pieces:
        for j, c in enumerate(phrase):
            assert c == chars[i][0]
            tags = (*parts(chars[i][1]), c)
            lex.append([a.get(b, 0) for a, b in zip(v, tags)])
            left = j
            right = len(phrase) - j - 1
            pos.append(
                [
                    float(left == 0),
                    float(right == 0),
                    float(i == 0),
                    float(i == len(chars) - 1),
                    1 / (1 + left),
                    1 / (1 + right),
                    min(len(phrase) / 18, 1.6),
                    j / max(1, len(phrase) - 1),
                    i / max(1, len(chars) - 1),
                    min(len(chars) / 24, 1.6),
                    float(k == "，"),
                    float(k == "？"),
                    float(k == "！"),
                    float(text[-1] == "？"),
                    float(text[-1] == "！"),
                    float(c in "吗呢呀啊吧嘛啦哦哎了的着过地得么"),
                ]
            )
            i += 1
    assert i == len(chars)
    return lex, pos
