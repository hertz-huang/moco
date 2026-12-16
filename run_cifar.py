"""Preview a single CIFAR pretrain and frozen linear probe. Use --execute to run."""

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--cifar", type=int, choices=(10, 100), default=100)
    parser.add_argument("--method", choices=("baseline", "inside"), default="inside")
    parser.add_argument("--mlp", action="store_true", help="two-layer MoCo v2 projection")
    parser.add_argument("--symmetric", action="store_true", help="train both view orders")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--port", type=int, default=30310)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.gpu < 0 or not 1024 <= args.port <= 65535 or not 0 <= args.seed < 2**32:
        parser.error("invalid GPU index, port or seed")

    data = (args.data_root / f"cifar{args.cifar}_imagefolder").resolve()
    train, val = data / "train", data / "val"
    if not train.is_dir() or not val.is_dir():
        parser.error(f"expected train and val under {data}")
    labels = {d.name for d in train.iterdir() if d.is_dir()}
    if len(labels) != args.cifar or labels != {d.name for d in val.iterdir() if d.is_dir()}:
        parser.error(f"expected {args.cifar} matching classes under {train} and {val}")

    output = args.output.absolute()
    if os.path.lexists(output):
        parser.error(f"refusing existing output {output}")
    pre = output / "pretrain"
    checkpoint = pre / "checkpoint_0199.pth.tar"
    env = {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "PYTHONHASHSEED": str(args.seed),
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    common = [
        str(data), "-a", "resnet18", "--cifar", str(args.cifar),
        "--batch-size", "256", "--workers", "4", "--momentum", "0.9",
        "--seed", str(args.seed), "--multiprocessing-distributed",
        "--world-size", "1", "--rank", "0", "--dist-url", f"tcp://127.0.0.1:{args.port}",
    ]
    mode = "off" if args.method == "baseline" else args.method
    pretrain = [
        sys.executable, "-u", str(ROOT / "main_moco.py"), *common,
        "--epochs", "200", "--lr", "0.1", "--cos", "--wd", "5e-4",
        "--moco-k", "4096", "--moco-t", "0.2", "--moco-m", "0.99",
        "--moco-dim", "128", "--aug-plus", "--save-epochs", "30", "50", "100", "150", "200",
        "--cosine-infonce", mode,
    ]
    if args.mlp:
        pretrain.append("--mlp")
    if args.symmetric:
        pretrain.append("--symmetric")
    probe = [
        sys.executable, "-u", str(ROOT / "main_lincls.py"), *common,
        "--epochs", "100", "--lr", "30", "--schedule", "60", "80",
        "--wd", "0", "--pretrained", str(checkpoint),
    ]
    if args.execute:
        output.mkdir(parents=True, exist_ok=False)
    else:
        print("Preview only. Add --execute to run.")
    for directory, cmd in ((pre, pretrain), (output / "linear_200", probe)):
        print(f"[{directory}] {shlex.join(cmd)}", flush=True)
        if not args.execute:
            continue
        directory.mkdir()
        with (directory / "config.json").open("x") as config:
            json.dump({"cmd": cmd, "env": env}, config, indent=2)
        with (directory / "run.log").open("x") as log:
            subprocess.run(
                cmd, cwd=directory, env={**os.environ, **env}, check=True,
                stdout=log, stderr=subprocess.STDOUT,
            )
        if directory == pre and (not checkpoint.is_file() or not checkpoint.stat().st_size):
            raise RuntimeError(f"missing or empty checkpoint {checkpoint}")


if __name__ == "__main__":
    main()
