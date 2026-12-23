"""Long-form Mandarin project generation, with optional shared CUDA inference."""

import csv
import json
import multiprocessing as mp
import os
import sys
from contextlib import nullcontext
from multiprocessing.connection import wait
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter as now

import orjson

from . import Engine, __version__
from .engine import ROOT, sha
from .longtext import digest, letters, prepare
from .project import B, generate


def verify(path, text):
    raw = path.read_bytes()
    group = orjson.loads(raw)["library"][0]
    notes = group["notes"]
    actual = "".join(n["lyrics"] for n in notes)
    if actual != letters(text) or len(actual) != len(notes):
        raise ValueError("工程文字回读不一致")
    last = 0
    for n in notes:
        if n["onset"] < last or n["duration"] <= 0:
            raise ValueError("音符时值或先后次序异常")
        last = n["onset"] + n["duration"]
    curves = group["pitchControls"]
    if len(curves) != sum(text.count(p) for p in "，。？！") or any(
        len(c["points"]) < 4 or len(c["points"]) % 2 for c in curves
    ):
        raise ValueError("音高曲线数量或格式异常")
    return (len(notes), len(raw), len(curves), last // B), actual


def worker(conn, folder, vocab, args, options):
    index = 0
    try:
        if vocab is None:
            engine = Engine(args.model_dir)
        else:
            from .accelerator import Batch

            engine = Batch(conn, vocab, args.batch_size)
        list(engine.predict("春天到了，天气真好。"))
        conn.send(("ready",))
        while (step := conn.recv()) is not None:
            index, text = step
            t = now()
            path = generate(engine, text, folder / f"part-{index:05d}", **options)
            dt = now() - t
            row, actual = verify(path, text)
            if args.benchmark:
                path.unlink()
                path.parent.rmdir()
            conn.send(("ok", (index, *row, round(dt, 6)), actual))
    except Exception as exc:
        conn.send(("fail", f"第 {index} 份" if index else "初始化", str(exc)))
    finally:
        conn.close()


def process(args, blocks, folder, options, backend, vocab):
    ctx = mp.get_context("spawn")
    procs = []
    alive = set()
    ready = set()
    rows = []
    verified = {}
    jobs = iter(enumerate(blocks, 1))
    count = min(args.workers, len(blocks))

    def dispatch(c):
        job = next(jobs, None)
        c.send(job)
        if job is None:
            alive.remove(c)
            c.close()

    try:
        for _ in range(count):
            c, b = ctx.Pipe()
            p = ctx.Process(target=worker, args=(b, folder, vocab, args, options))
            p.start()
            b.close()
            alive.add(c)
            procs.append(p)
        with (args.out / "chunks.csv").open("x", encoding="ascii", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                (
                    "part",
                    "notes",
                    "bytes",
                    "curves",
                    "last_note_end_ms",
                    "worker_generation_s",
                    "elapsed_s",
                )
            )
            while alive:
                for c in wait(list(alive)):
                    typ, *data = c.recv()
                    if typ == "batch":
                        c.send(backend(*data))
                    elif typ == "ready":
                        ready.add(c)
                        if len(ready) == count:
                            start = now()
                            for ch in ready:
                                dispatch(ch)
                    elif typ == "fail":
                        raise RuntimeError(" / ".join(data))
                    elif typ == "ok":
                        row, actual = data
                        rows.append(row)
                        verified[row[0]] = actual
                        writer.writerow((*row, round(now() - start, 6)))
                        f.flush()
                        if len(rows) % 50 == 0 or len(rows) == len(blocks):
                            print(f"{len(rows)}/{len(blocks)}", file=sys.stderr, flush=True)
                        dispatch(c)
            elapsed = now() - start
        if len(rows) != len(verified) or len(rows) != len(blocks):
            raise ValueError("缺少工程或分段重复")
        return rows, digest("".join(verified[i] for i in range(1, len(blocks) + 1))), elapsed
    finally:
        for c in alive:
            c.close()
        for p in procs:
            p.join(timeout=2)
            if p.is_alive():
                p.terminate()
                p.join()


def run(args):
    start = now()
    if args.out.exists():
        raise FileExistsError(f"请指定新目录，已存在 {args.out}")
    if not 1 <= args.workers <= 32 or not 1 <= args.batch_size <= 512:
        raise ValueError("进程数范围 1–32，每批句数范围 1–512")
    if args.benchmark and args.details:
        raise ValueError("测速不保存逐字详情")
    if args.device == "cuda" and args.model_dir:
        raise ValueError("CUDA 模式仅适用于内置第三版权重")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    backend = vocab = None
    device = "cpu"
    if args.device == "cuda":
        from .accelerator import cuda_backend

        backend, vocab, device = cuda_backend()
    t = now()
    blocks, stats = prepare(args.file.read_text(encoding="utf-8-sig"), args.chunk_size, args.readings)
    stats["prep_s"] = now() - t
    model = args.model_dir or ROOT / "model"
    stats.update(
        version=__version__,
        device=device,
        workers=min(len(blocks), args.workers),
        batch_size=args.batch_size if backend else 1,
        chunk_size=args.chunk_size,
        benchmark=args.benchmark,
        weights=sha(model / "prosody.onnx"),
    )
    options = {
        name: getattr(args, name)
        for name in (
            "rate",
            "gain",
            "gender",
            "pause",
            "style",
            "learned_pause",
            "voice_project",
            "unassigned",
            "details",
        )
    }
    args.out.mkdir(parents=True)
    where = TemporaryDirectory(dir=args.out) if args.benchmark else nullcontext(args.out)
    with where as folder:
        rows, checksum, seconds = process(args, blocks, Path(folder), options, backend, vocab)
    if stats["expected_hash"] != checksum or sum(r[1] for r in rows) != stats["notes"]:
        raise ValueError("回读工程与输入不匹配")
    stats.update(
        verified_hash=checksum,
        seconds=seconds,
        source_hanzi_s=stats["hanzi"] / seconds,
        notes_per_sec=stats["notes"] / seconds,
        svp_bytes=sum(r[2] for r in rows),
        curves=sum(r[3] for r in rows),
        sum_last_note_ms=sum(r[4] for r in rows),
        elapsed_including_init_s=now() - start,
    )
    (args.out / "results.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf8"
    )
    return stats


def main():
    from .__main__ import parser_for

    parser = parser_for(book=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument(
        "--workers", type=int, default=min(4, os.cpu_count() or 1), help="并行工作进程数，1–32"
    )
    parser.add_argument("--chunk-size", type=int, default=5000, help="每份工程上限，96–20000 字")
    parser.add_argument("--batch-size", type=int, default=128, help="CUDA 每批句数上限，1–512")
    parser.add_argument("--readings", type=Path, help="外文和数字的读法表 JSON")
    parser.add_argument(
        "--benchmark", action="store_true", help="测速，逐份回读后删除临时工程，仅保留统计"
    )
    args = parser.parse_args()
    try:
        stats = run(args)
    except (OSError, ValueError, RuntimeError, EOFError, ImportError) as exc:
        parser.error(str(exc) or "工作进程意外退出，请检查内存并减少 --workers")
    print(f"{stats['notes']:,} 字，{stats['projects']} 份工程，预热后 {stats['seconds']:.2f} 秒。")
    print("测速完成，仅保留统计。" if args.benchmark else "工程已保留。", args.out)


if __name__ == "__main__":
    mp.freeze_support()
    main()
