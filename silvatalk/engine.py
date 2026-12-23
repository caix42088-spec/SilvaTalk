"""Local Mandarin text to pitch and timing. The model only uses CPU."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np
from pypinyin import Style, lazy_pinyin

from .features import inputs, parts
from .mandarin import normalize

ROOT = Path(__file__).resolve().parent


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class SmallNet:
    def __init__(self, path):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 1
        opt.inter_op_num_threads = 1
        opt.enable_cpu_mem_arena = False
        opt.enable_mem_pattern = False
        self.model = ort.InferenceSession(
            str(path), sess_options=opt, providers=["CPUExecutionProvider"]
        )

    def infer(self, a, b):
        x, d, p, g = self.model.run(
            None,
            {
                "ids": np.array([a], dtype=np.int64),
                "pos": np.array([b], dtype=np.float32),
                "mask": np.ones((1, len(a)), np.float32),
            },
        )
        return x[0], 150 * np.exp(d[0]), 1 / (1 + np.exp(-p[0])), 270 * np.exp(g[0])


def sentences(text):
    text = re.sub(r"\s+", "", text.translate(str.maketrans(",!?.；;：:、", "，！？。，，，，，")))
    if not text:
        raise ValueError("请输入普通话文本")
    if text[-1] not in "。？！":
        text += "。"
    if not re.fullmatch(r"(?:[\u3400-\u9fff]+(?:，[\u3400-\u9fff]+)*[。？！])+", text):
        raise ValueError("仅支持汉字及逗号、句号、问号、感叹号。请将数字和缩写改成读法。")
    for sent in re.findall(r"[^。？！]+[。？！]", text):
        words = []
        for s in sent[:-1].split("，"):
            py = lazy_pinyin(s, style=Style.TONE3, neutral_tone_with_five=True)
            if len(s) != len(py):
                raise ValueError(s)
            for char, p in zip(s, py):
                try:
                    parts(p)
                except ValueError:
                    raise ValueError(f"无法自动注音，请替换生僻字 {char}") from None
                words.append((char, p))
        if len(words) > 96:
            raise ValueError("单句过长，建议用句号拆开")
        yield dict(text=sent, chars=words)


class Engine:
    """Keep one instance alive across requests. Only immutable weights are reused."""

    def __init__(self, model_dir=None):
        folder = Path(model_dir) if model_dir is not None else ROOT / "model"
        path = folder / "prosody.onnx"
        meta = json.loads((folder / "model.json").read_text(encoding="utf8"))
        if meta["onnx"] != sha(path):
            raise ValueError("模型校验失败，请重新获取完整的 model 目录")
        self.vocab = meta["vocab"]
        self.net = SmallNet(path)

    def predict(self, text):
        """Return (normalized sentence, F0 [semitones], ms, break probability, pause ms) per sentence."""
        for raw in sentences(text):
            r = normalize(raw)
            yield r, *self.net.infer(*inputs(r, self.vocab))

    def generate(self, text, output, **options):
        """Create a new directory with an SVP and an optional timing sidecar."""
        from .project import generate

        return generate(self, text, Path(output), **options)
