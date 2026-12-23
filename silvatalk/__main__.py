import argparse
import sys
from pathlib import Path

from . import Engine, __version__


def parser_for(book=False):
    parser = argparse.ArgumentParser(
        description="长篇普通话并行生成"
        if book
        else "普通话文本转可编辑的 Synthesizer V Studio 2 工程。长篇用 python -m silvatalk.book --help"
    )
    parser.add_argument("--version", action="version", version=__version__)
    if book:
        parser.add_argument("--file", type=Path, required=True, help="长篇普通话文本，UTF-8")
    else:
        src = parser.add_mutually_exclusive_group(required=True)
        src.add_argument("--text", help="中文台词，一句最多 96 字")
        src.add_argument("--file", type=Path, help="UTF-8 文本文件")
        src.add_argument("--stdin", action="store_true", help="从标准输入读 UTF-8 文本")
    parser.add_argument("--out", required=True, type=Path, help="新建的输出目录")
    parser.add_argument("--model-dir", type=Path, help="自定义模型目录")
    voice = parser.add_mutually_exclusive_group()
    voice.add_argument("--voice-project", type=Path, help="只取本机指定 SVP 的第一轨歌手配置")
    voice.add_argument("--unassigned", action="store_true", help="在 SV 中手动选择声库")
    parser.add_argument("--rate", type=float, default=0.90, help="语速 0.65–1.5")
    parser.add_argument("--gain", type=float, default=1.08, help="音高起伏倍数 0.5–1.7")
    parser.add_argument("--gender", type=float, default=-0.08, help="性别参数 −0.5–0.5")
    gap = parser.add_mutually_exclusive_group()
    gap.add_argument("--pause", type=int, default=330, help="逗号停顿毫秒数 110–750")
    gap.add_argument("--learned-pause", action="store_true", help="实验性预测逗号时长")
    parser.add_argument("--no-style", action="store_false", dest="style", help="关闭语气和重音修正")
    parser.add_argument("--details", action="store_true", help="额外保存 prediction.json")
    return parser


def main():
    parser = parser_for()
    a = vars(parser.parse_args())
    text, path, stdin = (a.pop(k) for k in ("text", "file", "stdin"))
    try:
        if path:
            text = path.read_text(encoding="utf-8-sig")
        if stdin:
            text = sys.stdin.buffer.read().decode("utf-8-sig")
        engine = Engine(a.pop("model_dir"))
        print(engine.generate(text, a.pop("out"), **a))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
