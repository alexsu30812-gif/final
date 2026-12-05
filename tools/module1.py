#!/usr/bin/env python3
"""Portable commands for the cached Module 1 engineering pilot.

Run from any directory with a Python environment containing the core dependencies
and a separately installed PyTorch build suitable for the target computer.
Cached training and scoring do not load raw audio or MERT weights.
"""

import argparse
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE = REPO_ROOT / "research/2026-12-04/cross-era-module1/prototype"
DEFAULT_DATA_ROOT = (
    REPO_ROOT / "research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1"
)
SYSTEMS = {
    "mean_mlp_low": ("mean_mlp", 64, True),
    "mean_mlp_capacity_low": ("mean_mlp", 108, True),
    "cross_attention_low": ("cross_attention", 64, True),
    "mean_mlp_no_low": ("mean_mlp", 64, False),
}


def load_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is unavailable. Install the appropriate PyTorch build for "
            "this computer, then install requirements/module1-core.txt."
        ) from exc
    return torch


def resolve_device(torch, requested):
    mps = getattr(torch.backends, "mps", None)
    mps_available = mps is not None and mps.is_available()
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "mps" if mps_available else "cpu"
    try:
        device = torch.device(requested)
    except (ValueError, RuntimeError) as exc:
        raise ValueError(f"invalid device {requested!r}: {exc}") from exc
    if device.type not in {"cuda", "mps", "cpu"}:
        raise ValueError("device must be auto, cpu, mps, cuda, or cuda:<index>")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was explicitly requested but is unavailable; run doctor "
                "and check the NVIDIA driver and installed PyTorch build."
            )
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device index {device.index} does not exist")
    if device.type == "mps" and not mps_available:
        raise RuntimeError("MPS was explicitly requested but is unavailable")
    return str(device)


def load_scorer():
    sys.path.insert(0, str(PROTOTYPE))
    import seam_scorer

    return seam_scorer


def manifest_path(args):
    path = (
        args.manifest if args.manifest is not None
        else args.data_root / "seams.jsonl"
    ).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"manifest does not exist: {path}")
    return path


def check_feature_files(seam, manifest, require_labels):
    rows = seam.read_manifest(manifest, require_labels=require_labels)
    missing = [row["features"] for row in rows if not Path(row["features"]).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} feature files are missing; first missing file: {missing[0]}. "
            "Keep the manifest and its features directory together."
        )


def new_output(path):
    path = path.expanduser().resolve()
    if path.exists():
        raise FileExistsError(f"output already exists; choose a new path: {path}")
    return path


def doctor(args):
    receipt = {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "repo_root": str(REPO_ROOT),
    }
    for package in ["numpy", "scikit-learn"]:
        try:
            receipt[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            receipt[package] = None
    try:
        torch = load_torch()
    except (RuntimeError, OSError) as exc:
        receipt.update(torch=None, cuda_available=False, gpus=[], error=str(exc))
        print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)
        return 2
    receipt.update(
        torch=torch.__version__,
        cuda_build=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
        gpus=[
            {"index": i, "name": torch.cuda.get_device_name(i)}
            for i in range(torch.cuda.device_count())
        ],
        mps_available=(
            getattr(torch.backends, "mps", None) is not None
            and torch.backends.mps.is_available()
        ),
        requested_device=args.device,
    )
    print(json.dumps(receipt, indent=2, ensure_ascii=False), flush=True)
    device = resolve_device(torch, args.device)
    print(f"Resolved device: {device}")
    return 0


def check(args):
    script = PROTOTYPE / "check_pipeline.py"
    if not script.is_file():
        raise FileNotFoundError(f"pipeline check script does not exist: {script}")
    # The existing checks exercise CPU models. They do not certify CUDA support.
    return subprocess.run(
        [sys.executable, str(script), "--stage", args.stage],
        cwd=REPO_ROOT,
        check=False,
    ).returncode


def analyze_ratings(args):
    return subprocess.run(
        [sys.executable, str(PROTOTYPE / "analyze_ratings.py"),
         "--run", str(args.data_root.expanduser().resolve())],
        cwd=REPO_ROOT, check=False,
    ).returncode


def train_cached(args):
    if args.epochs < 1:
        raise ValueError("epochs must be positive")
    manifest = manifest_path(args)
    output = new_output(args.out)
    torch = load_torch()
    device = resolve_device(torch, args.device)
    torch.set_num_threads(2)
    seam = load_scorer()
    check_feature_files(seam, manifest, require_labels=True)
    systems = list(SYSTEMS) if args.system == "all" else [args.system]
    if args.system == "all":
        output.mkdir(parents=True, exist_ok=False)
    print(f"Training cached pilot on {device}; manifest: {manifest}", flush=True)
    for name in systems:
        architecture, width, use_low = SYSTEMS[name]
        destination = output / name if args.system == "all" else output
        report = seam.train(
            manifest,
            destination,
            architecture=architecture,
            width=width,
            use_low=use_low,
            epochs=args.epochs,
            seed=args.seed,
            device=device,
            split_policy="clip_only_pilot",
        )
        print(json.dumps({
            "system": name,
            "output": str(destination),
            "device": device,
            "run_kind": report["run_kind"],
            "best_epoch": report["best_epoch"],
            "test": report["test"],
        }, indent=2), flush=True)
    return 0


def score_cached(args):
    manifest = manifest_path(args)
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {checkpoint}")
    output = new_output(args.out)
    torch = load_torch()
    device = resolve_device(torch, args.device)
    torch.set_num_threads(2)
    seam = load_scorer()
    check_feature_files(seam, manifest, require_labels=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    scores = seam.score_manifest(checkpoint, manifest, output, device=device)
    print(json.dumps({
        "examples": len(scores), "output": str(output), "device": device,
    }, indent=2))
    return 0


def add_data_options(parser):
    parser.add_argument(
        "--data-root", type=Path, default=DEFAULT_DATA_ROOT,
        help="pilot directory containing seams.jsonl and features/ (defaults to the bundled pilot)",
    )
    parser.add_argument(
        "--manifest", type=Path,
        help="explicit manifest path; overrides --data-root/seams.jsonl",
    )
    parser.add_argument("--out", required=True, type=Path, help="new output path")
    parser.add_argument(
        "--device", default="auto", help="auto (CUDA, then MPS, then CPU), cpu, mps, cuda, or cuda:<index>",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor_parser = commands.add_parser("doctor", help="print Python, Torch and available accelerators")
    doctor_parser.add_argument("--device", default="auto", help="device to validate (default: auto)")
    doctor_parser.set_defaults(action=doctor)
    check_parser = commands.add_parser("check", help="run the existing synthetic CPU pipeline checks")
    check_parser.add_argument("--stage", choices=["data", "model", "all"], default="all")
    check_parser.set_defaults(action=check)
    ratings_parser = commands.add_parser("analyze-ratings", help="validate and summarize the filled A/B ratings")
    ratings_parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    ratings_parser.set_defaults(action=analyze_ratings)
    train_parser = commands.add_parser("train-cached", help="train scorer models from cached pilot features")
    add_data_options(train_parser)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--seed", type=int, default=7)
    train_parser.add_argument("--system", choices=["all", *SYSTEMS], default="all")
    train_parser.set_defaults(action=train_cached)
    score_parser = commands.add_parser("score-cached", help="score cached features using a scorer checkpoint")
    add_data_options(score_parser)
    score_parser.add_argument("--checkpoint", required=True, type=Path)
    score_parser.set_defaults(action=score_cached)
    args = parser.parse_args()
    try:
        return args.action(args)
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
