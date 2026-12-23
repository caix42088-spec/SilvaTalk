import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from silvatalk.book import verify
from silvatalk.longtext import letters, prepare


class BookTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.txt = self.root / "长篇 测试.txt"
        self.txt.write_text(
            "“小雨停了吗？”\n" + "风" * 97 + "，" + "云" * 30 + "！", encoding="utf-8-sig"
        )
        self.out = self.root / "结果"

    def invoke(self, *args, ok=True):
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-m",
            "silvatalk.book",
            "--file",
            str(self.txt),
            "--out",
            str(self.out),
            "--workers",
            "2",
            "--chunk-size",
            "96",
            *args,
        ]
        p = subprocess.run(cmd, capture_output=True, timeout=100, encoding="utf8")
        self.assertEqual(p.returncode == 0, ok, p.stderr)

    def test_text(self):
        table = self.root / "读法.json"
        table.write_text('{"id":"编号"}', encoding="utf8")
        chunks, stats = prepare("【ID】12！……\n你好？", readings=table)
        self.assertEqual(chunks, ["编号一二！你好？"])
        self.assertEqual(stats["expanded"], 4)
        for text in ["", "英文XYZ", "遗漏🌲", "……"]:
            with self.assertRaises(ValueError):
                prepare(text)

    def test_split(self):
        s = "春" * 95 + "，" + "花" * 4 + "。" + "雨" * 192 + "。"
        blocks, stats = prepare(s, 96)
        self.assertEqual([len(letters(b)) for b in blocks], [95, 4, 96, 96])
        self.assertEqual(stats["extra_splits"], 2)
        self.assertEqual(letters(s), letters("".join(blocks)))

    def test_cpu(self):
        self.invoke("--unassigned", "--details", "--rate", "1.1")
        parts = sorted(self.out.glob("part-*/SilvaTalk.svp"))
        blocks, _ = prepare(self.txt.read_text(encoding="utf-8-sig"), 96)
        self.assertGreater(len(parts), 1)
        for p, b in zip(parts, blocks, strict=True):
            self.assertTrue(p.with_name("prediction.json").is_file())
            verify(p, b)
        with self.assertRaises(ValueError):
            verify(parts[0], "故意改动。")
        report = json.loads((self.out / "results.json").read_text(encoding="utf8"))
        self.assertEqual(report["notes"], 132)
        self.assertEqual(report["expected_hash"], report["verified_hash"])
        self.invoke("--benchmark", ok=False)
        self.assertTrue(parts[0].is_file())

    def test_benchmark(self):
        self.invoke("--benchmark")
        self.assertEqual(sorted(f.name for f in self.out.iterdir()), ["chunks.csv", "results.json"])

    def test_error(self):
        self.invoke("--workers", "0", ok=False)
        self.assertFalse(self.out.exists())
        self.invoke("--rate", "0", ok=False)
        self.assertFalse((self.out / "results.json").exists())
