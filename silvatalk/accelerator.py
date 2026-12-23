"""Optional single-owner GPU inference. Workers never initialize CUDA."""

import json
from itertools import islice

import numpy as np

from .engine import ROOT, inputs, normalize, sentences, sha


def load_weights():
    """Read the exact bundled ONNX graph. MatMul stores transposed Linear weights."""
    import onnx
    import torch

    from .network import Net

    folder = ROOT / "model"
    path = folder / "prosody.onnx"
    meta = json.loads((folder / "model.json").read_text(encoding="utf8"))
    if sha(path) != meta["onnx"]:
        raise ValueError("模型校验失败")
    graph = onnx.load(path, load_external_data=False).graph
    arrays = {v.name: onnx.numpy_helper.to_array(v) for v in graph.initializer}
    matrices = [node.input[1] for node in graph.node if node.op_type == "MatMul"]
    for layer, key in zip(("first", "final.1", "final.4"), matrices, strict=True):
        arrays[layer + ".weight"] = arrays.pop(key).T
    net = Net(meta["vocab"])
    net.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in arrays.items()})
    return net.eval(), meta["vocab"]


def cuda_backend():
    try:
        import onnx  # noqa: F401
        import torch
    except ImportError as exc:
        raise RuntimeError("显卡模式需要支持 CUDA 的 PyTorch 和 onnx，也可用 --device cpu") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("PyTorch 无法使用 CUDA，请检查驱动和 PyTorch，或用 --device cpu")
    torch.set_num_threads(1)
    net, vocab = load_weights()
    net = net.cuda()
    torch.backends.cudnn.allow_tf32 = False

    @torch.inference_mode()
    def infer(*arrays):
        return tuple(t.cpu().numpy() for t in net(*(torch.from_numpy(a).cuda() for a in arrays)))

    return infer, vocab, torch.cuda.get_device_name()


class Batch:
    def __init__(self, conn, vocab, batch_size):
        self.conn = conn
        self.vocab = vocab
        self.batch_size = batch_size

    def predict(self, text):
        it = sentences(text)
        while records := [normalize(r) for r in islice(it, self.batch_size)]:
            lens = [len(r["chars"]) for r in records]
            n, k = len(records), max(lens)
            a = np.zeros((n, k, 4), np.int64)
            b = np.zeros((n, k, 16), np.float32)
            mask = np.zeros((n, k), np.float32)
            for i, r in enumerate(records):
                a[i, : lens[i]], b[i, : lens[i]] = inputs(r, self.vocab)
                mask[i, : lens[i]] = 1
            self.conn.send(("batch", a, b, mask))
            x, d, p, g = self.conn.recv()
            d = 150 * np.exp(d)
            p = 1 / (1 + np.exp(-p))
            g = 270 * np.exp(g)
            for i, r in enumerate(records):
                yield r, *(v[i, : lens[i]] for v in (x, d, p, g))
