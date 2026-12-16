"""CLI checks for post-hoc linear probes, with inert stand-ins for training."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]


class ProbeCifarTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run_dir = self.root / "seed2" / "inside"
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        # Exercise the real CLIs without ever pointing a command at a real trainer.
        for script in ("run_cifar.py", "probe_cifar.py"):
            shutil.copyfile(ROOT / script, self.root / script)
        for script in ("main_moco.py", "main_lincls.py"):
            (self.root / script).write_text(
                "from pathlib import Path\n"
                "Path(__file__).with_suffix('.called').touch()\n"
                "raise SystemExit('unexpected launch')\n"
            )
        for split in ("train", "val"):
            for label in range(10):
                (self.root / "cifar10_imagefolder" / split / str(label)).mkdir(parents=True)
        preview = self.cli("run_cifar.py", "--data-root", self.root, "--output", self.run_dir,
                           "--cifar", "10", "--seed", "2", "--mlp", "--symmetric")
        self.assertEqual(preview.returncode, 0, preview.stderr)
        env = {
            "CUDA_VISIBLE_DEVICES": "0", "PYTHONHASHSEED": "2",
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONDONTWRITEBYTECODE": "1",
        }
        for line in preview.stdout.splitlines():
            if line.startswith("["):
                directory, cmd = line[1:].split("] ", 1)
                stage = Path(directory)
                self.assertEqual(stage.parent, self.run_dir)
                stage.mkdir(parents=True)
                config = {"cmd": shlex.split(cmd), "env": env}
                (stage / "config.json").write_text(json.dumps(config))
        self.final = self.run_dir / "linear_200"
        self.reference = json.loads((self.final / "config.json").read_text())["cmd"]
        (self.final / "run.log").write_text(
            "=> sanity check passed.\n" + " * Acc@1 80.100 Acc@5 95.200\n" * 100
        )
        for epoch in (30, 100, 200):
            torch.save({"epoch": epoch, "state_dict": {"x": torch.zeros(1)}},
                       self.checkpoint(epoch))

    def cli(self, script, *args):
        return subprocess.run(
            [sys.executable, str(self.root / script), *map(str, args)],
            cwd=self.root, env=self.env, text=True, capture_output=True, timeout=15,
        )

    def checkpoint(self, epoch):
        return self.run_dir / "pretrain" / f"checkpoint_{epoch - 1:04d}.pth.tar"

    def snapshot(self):
        return {p: p.read_bytes() if p.is_file() else None for p in self.root.rglob("*")}

    def test_preview_reuses_final_protocol_without_writes(self):
        before = self.snapshot()
        result = self.cli("probe_cifar.py", "--run", self.run_dir)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.snapshot(), before)
        for epoch in (30, 100):
            expected = self.reference.copy()
            expected[expected.index("--pretrained") + 1] = str(self.checkpoint(epoch))
            self.assertIn(shlex.join(expected), result.stdout)
            self.assertIn(str(self.run_dir / f"linear_{epoch:03d}"), result.stdout)
        self.assertEqual(result.stdout.count("--pretrained"), 2)
        self.assertNotIn("main_moco.py", result.stdout)

    def test_execute_uses_frozen_probes_only(self):
        (self.root / "main_lincls.py").write_text(
            "import os, sys\n"
            "from pathlib import Path\n"
            "assert os.environ['PYTHONHASHSEED'] == '2'\n"
            "assert Path.cwd().name in ('linear_030', 'linear_100')\n"
            "assert sys.argv[-2] == '--pretrained'\n"
            "print('=> sanity check passed.')\n"
            "for _ in range(100): print(' * Acc@1 57.000 Acc@5 80.000')\n"
        )
        before = self.snapshot()
        result = self.cli("probe_cifar.py", "--run", self.run_dir, "--execute")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.root / "main_moco.called").exists())
        self.assertEqual({p: p.read_bytes() if p.is_file() else None for p in before}, before)
        for epoch in (30, 100):
            output = self.run_dir / f"linear_{epoch:03d}"
            expected = json.loads((self.final / "config.json").read_text())
            expected["cmd"][-1] = str(self.checkpoint(epoch))
            self.assertEqual(json.loads((output / "config.json").read_text()), expected)
            self.assertEqual((output / "run.log").read_text().count("Acc@1 57.000"), 100)

    def assert_refused_before_launch(self):
        before = self.snapshot()
        result = self.cli("probe_cifar.py", "--run", self.run_dir, "--execute")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.snapshot(), before)

    def test_existing_output_blocks_both_probes(self):
        for epoch in (30, 100):
            with self.subTest(epoch=epoch):
                output = self.run_dir / f"linear_{epoch:03d}"
                output.mkdir()
                (output / "run.log").write_text("existing results")
                self.assert_refused_before_launch()
                shutil.rmtree(output)

    def test_missing_checkpoint_blocks_both_probes(self):
        for epoch in (30, 100):
            with self.subTest(epoch=epoch):
                checkpoint = self.checkpoint(epoch)
                contents = checkpoint.read_bytes()
                checkpoint.unlink()
                self.assert_refused_before_launch()
                checkpoint.write_bytes(contents)
