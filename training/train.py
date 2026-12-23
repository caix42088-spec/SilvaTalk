"""Train from aligned Mandarin labels and export a standalone ONNX model."""

import argparse
import copy
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from silvatalk import Engine
from silvatalk.features import inputs, vocab
from silvatalk.mandarin import normalize

from .metrics import evaluate
from .network import Net, loss, pack


def read(path, seen):
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        text = row["text"]
        key = re.sub("[，。？！]", "", text)
        if not re.fullmatch(r"[\u3400-\u9fff]+(?:，[\u3400-\u9fff]+)*[。？！]", text) or len(key) > 96:
            raise ValueError("每条需为一句带句末标点的普通话文本，最多 96 字")
        if key in seen:
            raise ValueError("训练和验证中的句子必须互不重复")
        seen.add(key)
        chars = row["chars"]
        if "".join(n[0] for n in chars) != key:
            raise ValueError("标注文字与原句不符")
        last = 0
        for _, _, t, d in chars:
            if not isinstance(t, int) or not isinstance(d, int) or t < last or d <= 0:
                raise ValueError("时间标注错误")
            last = t + d
        pitch = row["pitch"]
        if len(pitch) < (last + 9) // 10 or any(x is not None and not math.isfinite(x) for x in pitch):
            raise ValueError("音高标注错误")
        if not any(
            v is not None for _, _, t, d in chars for v in pitch[(t + 9) // 10 : (t + d + 9) // 10]
        ):
            raise ValueError("缺少有声帧")
        row = normalize(row)
        inputs(row, [{}] * 4)
        rows.append(row)
    if not rows:
        raise ValueError("空数据集")
    return rows


def export(model, v, out, example):
    model.cpu().eval()
    path = out / "prosody.onnx"
    args = (torch.zeros((1, 10, 4), dtype=torch.int64), torch.zeros(1, 10, 16), torch.ones(1, 10))
    names = ["ids", "pos", "mask", "f0", "duration", "prob", "gap"]
    torch.onnx.export(
        model,
        args,
        str(path),
        dynamo=False,
        opset_version=17,
        input_names=names[:3],
        output_names=names[3:],
        dynamic_axes={k: {1: "length"} for k in names},
    )
    meta = dict(onnx=hashlib.sha256(path.read_bytes()).hexdigest(), vocab=v)
    (out / "model.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf8")
    x, y = inputs(example, v)
    sample = pack([example], v)
    with torch.inference_mode():
        f, d, p, g = model(*sample[:3])
    native = [f[0], 150 * d[0].exp(), p[0].sigmoid(), 270 * g[0].exp()]
    for a, b in zip(native, Engine(out).net.infer(x, y)):
        np.testing.assert_allclose(a.numpy(), b, rtol=1e-4, atol=1e-4)


def main():
    ap = argparse.ArgumentParser()
    for arg in ["train", "val", "out"]:
        ap.add_argument("--" + arg, type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    ap.add_argument("--lr", type=float, default=0.0018)
    a = ap.parse_args()
    if a.epochs < 1 or not math.isfinite(a.lr) or a.lr <= 0:
        ap.error("检查轮数和学习率")
    torch.manual_seed(73003)
    torch.set_num_threads(2)
    rng = random.Random(73003)
    seen = set()
    train = read(a.train, seen)
    val = read(a.val, seen)
    v = vocab(train)
    a.out.mkdir(parents=True, exist_ok=False)
    net = Net(v).to(a.device)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.012)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs, eta_min=a.lr * 0.1)

    def prepare(rows):
        return tuple(t.to(a.device) for t in pack(rows, v))

    data = prepare(val)
    # Pack each label once. Shuffle locally by length to avoid padding short utterances to 96.
    train.sort(key=lambda row: len(row["chars"]))
    n = len(train)
    buckets = [prepare(train[i : i + 512]) for i in range(0, n, 512)]
    del train
    if a.device == "cuda":
        torch.cuda.synchronize()
    best = float("inf")
    start = time.perf_counter()
    history = []
    for epoch in range(1, a.epochs + 1):
        net.train()
        order = [
            (bucket, idx)
            for bucket in buckets
            for idx in torch.randperm(len(bucket[0]), device=a.device).split(64)
        ]
        rng.shuffle(order)
        for bucket, idx in order:
            opt.zero_grad(set_to_none=True)
            value = loss(net, tuple(t.index_select(0, idx) for t in bucket))
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
            with torch.no_grad():
                for weight, p in zip(avg.parameters(), net.parameters()):
                    weight.lerp_(p, 0.022)
        scheduler.step()
        scores = evaluate(avg, data)
        score = (
            scores["f0_mae_st"]
            + 0.010 * scores["duration_mae_ms"]
            + 0.004 * scores["tail_mae_ms"]
            + 0.00025 * scores["comma_gap_mae_ms"]
        )
        if not math.isfinite(score):
            raise ValueError("非有限验证误差")
        history.append(
            dict(epoch=epoch, validation=scores, score=score, seconds=time.perf_counter() - start)
        )
        if score < best:
            best = score
            selected = copy.deepcopy(avg)
            best_epoch = epoch
        print("epoch", epoch, "score", round(score, 4), "best", best_epoch, flush=True)
        if epoch >= 18 and epoch - best_epoch >= 10:
            break
    (a.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf8")
    summary = dict(
        rows=n,
        validation_rows=len(val),
        device=a.device,
        threads=torch.get_num_threads(),
        parameters=sum(p.numel() for p in net.parameters()),
        epochs=epoch,
        best_epoch=best_epoch,
        train_and_validate_s=history[-1]["seconds"],
        torch=str(torch.__version__),
    )
    if a.device == "cuda":
        summary["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary, flush=True)
    torch.save(dict(vocab=v, state=selected.state_dict(), epoch=best_epoch), a.out / "best.pt")
    export(selected, v, a.out, val[0])


if __name__ == "__main__":
    main()
