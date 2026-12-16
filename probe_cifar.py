"""Frozen probes for saved CIFAR checkpoints. Never run pretraining."""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV_KEYS = ("CUDA_VISIBLE_DEVICES", "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG",
            "PYTHONDONTWRITEBYTECODE")


def verify_scores(log):
    text = log.read_text()
    scores = re.findall(r"^\s*\* Acc@1 (\S+) Acc@5 ", text, re.M)
    if ("sanity check passed." not in text or len(scores) != 100
            or not all(math.isfinite(float(x)) and 0 <= float(x) <= 100 for x in scores)):
        raise ValueError(f"expected frozen encoder and 100 valid scores in {log}")
    return float(scores[-1])


def plan(run, nodes):
    cfg = json.loads((run / "linear_200/config.json").read_text())
    cmd = cfg["cmd"]
    env = {k: cfg["env"][k] for k in ENV_KEYS}
    if not env["CUDA_VISIBLE_DEVICES"].isdigit() or not env["PYTHONHASHSEED"].isdigit():
        raise ValueError("expected a single GPU and numeric seed")
    if (Path(cmd[2]).name != "main_lincls.py" or cmd[-2] != "--pretrained"
            or Path(cmd[-1]).resolve() != run / "pretrain/checkpoint_0199.pth.tar"
            or cmd[cmd.index("--epochs") + 1] != "100"
            or "--resume" in cmd or "--evaluate" in cmd):
        raise ValueError("expected the run_cifar.py final probe configuration")
    # Reuse the recorded linear arguments, never an arbitrary saved executable.
    base = [sys.executable, "-u", str(ROOT / "main_lincls.py"), *cmd[3:-1]]
    jobs = []
    for n in nodes:
        checkpoint = run / "pretrain" / f"checkpoint_{n-1:04d}.pth.tar"
        dest = run / f"linear_{n:03d}"
        if os.path.lexists(dest):
            raise FileExistsError(f"refusing existing output {dest}")
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        jobs.append((n, dest, base + [str(checkpoint)]))
    return jobs, env


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True, help="one seed/method directory")
    parser.add_argument("--nodes", type=int, nargs="+", choices=(30, 100), default=[30, 100])
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if len(set(args.nodes)) != len(args.nodes):
        parser.error("duplicate nodes")
    run = args.run.resolve()
    jobs, env = plan(run, args.nodes)
    if args.execute:
        verify_scores(run / "linear_200/run.log")
        import torch

        for n, _, cmd in jobs:
            saved = torch.load(cmd[-1], map_location="cpu", weights_only=True)
            if saved.get("epoch") != n or not saved.get("state_dict"):
                raise ValueError(f"wrong or empty checkpoint for epoch {n}")
            del saved
    else:
        print("Preview only. Add --execute to evaluate.")
    for n, dest, cmd in jobs:
        print(f"[{dest}] {shlex.join(cmd)}", flush=True)
        if not args.execute:
            continue
        dest.mkdir()
        with (dest / "config.json").open("x") as config:
            json.dump({"cmd": cmd, "env": env}, config, indent=2)
        with (dest / "run.log").open("x") as log:
            subprocess.run(cmd, cwd=dest, env={**os.environ, **env}, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        score = verify_scores(dest / "run.log")
        print(f"epoch {n} final frozen Acc@1 {score:.3f}", flush=True)


if __name__ == "__main__":
    main()
