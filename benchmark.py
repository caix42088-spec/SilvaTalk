"""Reproducible CPU benchmark. Timings never include synthesizing audio."""

import argparse
import json
import os
import platform
import random
import re
import statistics
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

import psutil

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"


def corpus(size):
    # All combinations are equally long. Distinct 20-character sentences with varied punctuation.
    fields = [
        "今天 明天 昨天 后天 今晚 昨晚 早上 周末",
        "小王 小林 老张 小陈 小李 小吴 小赵 小周",
        "公园 学校 车站 码头 超市 书店 花店 河边",
        "小猫 小狗 小鸟 松鼠 蝴蝶 蜻蜓 麻雀 斑鸠",
    ]
    items = list(product(*(f.split() for f in fields)))
    random.Random(314159).shuffle(items)
    lines = []
    for i, (t, name, place, obj) in enumerate(items[: size // 20]):
        lines.append(
            [
                f"{t}{name}路过{place}，意外发现了一只可爱的{obj}。",
                f"{t}{name}走到{place}，有没有看到那只漂亮的{obj}？",
                f"{t}{name}刚到{place}，就看到那只特别可爱的{obj}！",
            ][i % 3]
        )
    text = "".join(lines)
    if len(re.findall("[\u3400-\u9fff]", text)) != size:
        raise ValueError("benchmark character count")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--mode", choices=["predict", "svp"], default="predict")
    ap.add_argument("--file", type=Path, help="Optional real, permission-cleared text for local checks.")
    ap.add_argument(
        "--cpu", type=int, help="Pin this process to one allowed logical CPU, e.g. 0 on Windows."
    )
    a = ap.parse_args()
    proc = psutil.Process()
    if a.cpu is not None:
        if not hasattr(proc, "cpu_affinity") or a.cpu not in proc.cpu_affinity():
            ap.error("CPU index unavailable")
        proc.cpu_affinity([a.cpu])
    if a.runs < 1:
        ap.error("runs must be positive")
    text = a.file.read_text(encoding="utf-8-sig") if a.file else corpus(10000)
    length = len(re.findall("[\u3400-\u9fff]", text))
    t = time.perf_counter()
    from silvatalk import Engine

    engine = Engine()
    providers = engine.net.model.get_providers()
    from importlib.metadata import version

    def run(folder):
        if a.mode == "predict":
            count = sum(len(r["chars"]) for r, *_ in engine.predict(text))
            if count != length:
                raise ValueError(count)
        else:
            return engine.generate(text, folder)

    durations = []
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp) / "first")
        first = time.perf_counter() - t
        for i in range(a.runs):
            begin = time.perf_counter()
            path = run(Path(tmp) / str(i))
            durations.append(time.perf_counter() - begin)
        mem = proc.memory_info()
        if path and len(json.loads(path.read_bytes())["library"][0]["notes"]) != length:
            raise ValueError("note count")
    median = statistics.median(durations)
    print(
        json.dumps(
            dict(
                mode=a.mode,
                providers=providers,
                cpu=a.cpu,
                characters=length,
                runs_s=durations,
                median_s=median,
                chars_per_second=round(length / median),
                first_including_import_s=first,
                rss_MiB=round(mem.rss / 2**20, 1),
                peak_working_set_MiB=round(mem.peak_wset / 2**20, 1)
                if hasattr(mem, "peak_wset")
                else None,
                platform=sys.platform,
                python=platform.python_version(),
                versions={
                    p: version(p) for p in ["pypinyin", "numpy", "onnxruntime", "scipy", "orjson"]
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
