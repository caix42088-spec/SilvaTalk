"""Editor-side emphasis, duration and loudness rules."""

import re

import numpy as np


def shape(row, f, d):
    s = row["text"]
    n = 0
    f = f.copy()
    d = d.copy()
    energy = np.zeros(len(d))
    u = np.linspace(0, 1, f.shape[1])
    for phrase, punc in re.findall("([^，。？！]+)([，。？！])", s):
        end = n + len(phrase)
        tail = end - 1
        # Keep the learned pitch. Adjust only the emphasis and the relative length of the repeated syllable.
        for m in re.finditer("山山(?!水水|岭岭)", phrase):
            a = n + m.start()
            b = a + 1
            if (a > n and phrase[m.start() - 1] == "山") or phrase[m.end() :].startswith("山"):
                continue
            initial = a == n
            final = b == tail
            call = initial and final and punc == "，"
            low = phrase[: m.start()].endswith(("找", "想", "喊")) and f[a, 2] < 60.5
            if call:
                d[b] = min(d[b] * 1.08, 235)
            elif low:
                d[a] = min(d[a], 157)
                d[b] = min(d[b], 170 if final else 144)
            elif not final:
                d[b] = min(d[b], max(140, d[a] * 0.96))
            energy[a] += 0.55
            energy[b] -= 0.25 if final else 0.8
        for m in re.finditer("妈妈|宝宝|听听|看看|抱抱|试试", phrase):
            a = n + m.start()
            b = a + 1
            d[b] = np.clip(d[a] * 0.82, 85, 145)
            energy[b] -= 1.15
            if m[0] == "宝宝":
                f[a] = np.interp(u, [0, 0.38, 1], [59.8, 58.6, 59.4])
                f[b] = np.interp(u, [0, 0.45, 1], [59.4, 59.9, 59.1])
            else:
                f[b] = 0.45 * f[b] + 0.55 * (np.median(f[a, -4:]) - 0.35 - 1.25 * u)
        for m in re.finditer("叫(?=你|我|他|她|声)|是(?=想|要|谁)", phrase):
            a = n + m.start()
            if f[a, -2] > f[a, 2] - 1:
                h = np.clip(f[a].mean() + 2, 61.5, 64.5)
                f[a] = np.interp(u, [0, 0.22, 0.95, 1], [h - 0.3, h, h - 3.3, h - 3.5])
        # Retort/focus then relax; punctuation alone does not imply a rising sentence.
        hit = re.search(
            "才不|才没|谁说|终于|哪有|明明|舍得|又来|不许|怎么可能|还真|就要|竟然|干嘛", phrase
        )
        if hit or punc == "？" or phrase.endswith(("呢", "呀", "啦")):
            # Repair a clearly inverted tone on the stressed vowel, keeping its approach.
            for i in range(n, end):
                c, py = row["chars"][i]
                if c in "得着了的还没一不":
                    continue
                middle = float(np.median(f[i, 3:9]))
                if py.endswith("2") and f[i, 9] < f[i, 3] - 0.85:
                    f[i] = np.interp(
                        u, [0, 0.32, 0.76, 1], [middle + 0.15, middle - 0.45, middle + 1.6, middle + 1.9]
                    )
                if py.endswith("4") and f[i, 9] > f[i, 3] + 0.85:
                    f[i] = np.interp(
                        u, [0, 0.27, 0.8, 1], [middle + 0.9, middle + 1.25, middle - 1.3, middle - 1.85]
                    )
        if hit:
            a = n + hit.start()
            if hit[0] == "终于" and "舍得" in phrase:
                a = n + phrase.index("舍得")
            f[a] += 2.2 - 0.65 * u
            d[a] = min(210, d[a] * 1.21)
            energy[a] += 1.65
            if hit[0] in ("才没", "才不", "谁说", "哪有", "明明"):
                f[a + 1 : tail] -= 0.45
                energy[a + 1 : tail] -= 0.4
            if a + 1 < tail:
                energy[a + 1] += 0.4
        if phrase in ("哼", "哎", "哎呀", "欸"):
            f[tail] = 65.1 - 5.1 * u if phrase == "哼" else 61.5 + 1.6 * np.sin(u * 3.14) - 0.4 * u
            d[tail] = min(165, d[tail])
        if phrase.endswith(("啦", "呀", "呢", "嘛", "啊", "吧", "吗", "哦")):
            d[tail] = min(158, d[tail])
            energy[tail] -= 0.55
            if punc == "？":
                wh = not hit and any(x in phrase for x in ("什么", "哪", "为什么", "谁", "怎么"))
                h = np.clip(float(f[tail].mean()), 58.7, 62.2)
                f[tail] = h + np.interp(
                    u, [0, 0.3, 0.76, 1], [0.1, 0.65, 0.35, -0.65] if wh else [-0.45, 0.25, 1.4, 1.12]
                )
            elif phrase.endswith("呢"):
                f[tail] = np.clip(f[tail].mean(), 58.6, 61.5) + 0.55 - u * 1.3
        if phrase.endswith(("暖暖", "看看", "听听", "摸摸", "抱抱")):
            energy[tail] -= 0.45
            d[tail] = min(154, d[tail])
        if phrase.startswith(("过来", "坐过来", "给你", "记得", "慢点", "别急")):
            energy[n:end] -= 0.65
            f[n:end] = 60.6 + 0.9 * (f[n:end] - 61)
        n = end
    return f, d, energy
