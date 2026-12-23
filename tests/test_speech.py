import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from silvatalk import Engine


class SpeechTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_cpu(self):
        self.assertEqual(self.engine.net.model.get_providers(), ["CPUExecutionProvider"])

    def test_shapes(self):
        for n in (1, 15, 96):
            row, f, d, b, g = next(self.engine.predict("天" * n))
            self.assertEqual(f.shape, (n, 12))
            self.assertTrue(all(len(x) == n for x in (d, b, g)))
            self.assertTrue(all(map(math.isfinite, f.flat)))
            self.assertTrue((d > 0).all() and (g > 0).all())

    def test_readings(self):
        row, *_ = next(self.engine.predict("我得去银行还钱，帮我把这一行字调大。"))
        self.assertEqual(
            [p for c, p in row["chars"] if c in "得行还调"], ["dei3", "hang2", "huan2", "hang2", "tiao2"]
        )

    def test_invalid_input(self):
        for text in ("", "一" * 97, "，，", "好！ ？", "一二3", "abc", "语音🙂"):
            with self.assertRaises(ValueError):
                self.engine.generate(text, self.root / "invalid")
        self.assertFalse((self.root / "invalid").exists())

    def test_controls(self):
        for arg in (dict(rate=0), dict(gender=1), dict(pause=-2), dict(gain=float("nan"))):
            with self.assertRaises(ValueError):
                self.engine.generate("请稍等。", self.root / "bad", **arg)

    def test_curves_and_timing(self):
        folder = self.root / "语调 工程"
        path = self.engine.generate("下雨了,要带伞吗?记得带伞!", folder, details=True)
        doc = json.loads(path.read_bytes())
        (group,) = doc["library"]
        (track,) = doc["tracks"]
        self.assertEqual(track["groups"][0]["groupID"], group["uuid"])
        self.assertEqual(track["mainRef"]["groupID"], track["mainGroup"]["uuid"])
        self.assertEqual("".join(n["lyrics"] for n in group["notes"]), "下雨了要带伞吗记得带伞")
        self.assertEqual(group["parameters"]["gender"]["points"][1], -0.08)
        scale = 1411200
        phrases = json.loads((folder / "prediction.json").read_bytes())
        self.assertEqual([r["next_gap_ms"] for r in phrases], [330, 480, 480])
        self.assertEqual(len(group["pitchControls"]), 3)
        for ctrl, phrase in zip(group["pitchControls"], phrases):
            ticks = ctrl["points"][::2]
            self.assertEqual(ctrl["pos"], phrase["start_ms"] * scale)
            self.assertEqual(ticks[0], 0)
            self.assertTrue(all(b - a == 5 * scale for a, b in zip(ticks, ticks[1:])))
            self.assertEqual(ticks[-1] + ctrl["pos"], phrase["end_ms"] * scale)
            self.assertTrue(all(map(math.isfinite, ctrl["points"])))
        self.assertGreater(doc["loopEnd"], phrases[-1]["end_ms"] * scale)

    def test_voice(self):
        path = self.engine.generate("晴天。", self.root / "a", unassigned=True)
        doc = json.loads(path.read_bytes())
        self.assertEqual(doc["tracks"][0]["mainRef"]["database"]["name"], "")
        doc["tracks"][0]["mainRef"]["database"]["name"] = "LocalDB"
        doc["secret_test_marker"] = "DO_NOT_COPY"
        path.write_text(json.dumps(doc), encoding="utf8")
        copy = self.engine.generate("月亮。", self.root / "b", voice_project=path, gender=0, style=False)
        self.assertNotIn(b"DO_NOT_COPY", copy.read_bytes())
        self.assertEqual(
            json.loads(copy.read_bytes())["tracks"][0]["mainRef"]["database"]["name"], "LocalDB"
        )

    def test_no_overwrite(self):
        with self.assertRaises(FileExistsError):
            self.engine.generate("晴天。", self.root)

    def test_model_hash(self):
        (self.root / "model.json").write_text('{"onnx":"wrong"}')
        (self.root / "prosody.onnx").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "校验"):
            Engine(self.root)

    def test_stdin(self):
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "silvatalk",
            "--stdin",
            "--out",
            str(self.root / "stdin"),
        ]
        proc = subprocess.run(cmd, input="窗外晴天。".encode(), capture_output=True, check=True)
        self.assertTrue(Path(proc.stdout.decode().strip()).is_file())
