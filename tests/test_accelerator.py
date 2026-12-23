"""Run the batched parity test when the optional CUDA dependencies are installed."""

import importlib.util
import unittest

import numpy as np

from silvatalk import Engine
from silvatalk.accelerator import Batch, cuda_backend


class AcceleratorTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torch") and importlib.util.find_spec("onnx"), "requires torch and onnx"
    )
    def test_padded_batch(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("requires CUDA")
        infer, vocab, _ = cuda_backend()

        class Loopback:
            def send(self, message):
                self.result = infer(*message[1:])

            def recv(self):
                return self.result

        s = "好。外面下雨了吗？风吹过，窗前的花开了。" + "一" * 96 + "！晴天。"
        cpu = list(Engine().predict(s))
        gpu = list(Batch(Loopback(), vocab, 4).predict(s))
        for a, b in zip(cpu, gpu, strict=True):
            self.assertEqual(a[0], b[0])
            for x, y, limit in zip(a[1:], b[1:], (0.001, 0.05, 0.001, 0.1), strict=True):
                np.testing.assert_allclose(x, y, rtol=0, atol=limit)
