"""離線抽一個人工指定接點的左右 frame；沒有 low 特徵，不是正式訓練 cache。"""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import time
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--seam", type=float, default=15.0)
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.seconds <= 0 or args.seconds > 5:
        parser.error("smoke context must be in (0,5] seconds")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cache_home = Path(tempfile.gettempdir()) / "module1-mert-smoke-cache"
    os.environ.setdefault("HF_HOME", str(cache_home))
    os.environ.setdefault("HF_MODULES_CACHE", str(cache_home / "modules"))
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor

    torch.set_num_threads(2)
    y, sr = sf.read(args.audio, dtype="float32", always_2d=True)
    if sr != 24000:
        raise ValueError("smoke accepts existing 24k audio only; no silent resampling")
    y = y.mean(1)
    start, point, end = [round(t * sr) for t in [args.seam - args.seconds, args.seam, args.seam + args.seconds]]
    if start < 0 or end > len(y):
        raise ValueError("context exceeds audio")
    begun = time.monotonic()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(str(args.model), local_files_only=True)
    model = AutoModel.from_pretrained(str(args.model), trust_remote_code=True,
                                      local_files_only=True, attn_implementation="eager").eval()
    loaded = time.monotonic()
    frames, states_available = {}, []
    with torch.inference_mode():
        for side, signal in [("left", y[start:point]), ("right", y[point:end])]:
            batch = processor(signal, sampling_rate=sr, return_tensors="pt")
            result = model(**batch, output_hidden_states=True)
            frames[side] = result.last_hidden_state[0].cpu().numpy()
            states_available.append(result.hidden_states is not None)
            if not np.isfinite(frames[side]).all():
                raise ValueError("non-finite MERT frame")
    ended = time.monotonic()
    out = Path(__file__).resolve().parent.parent / "runs" / (datetime.now().strftime("mert_real_%Y%m%d_%H%M%S") + "_smoke")
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "frames_only_smoke.npz", **frames)
    receipt = {"run_kind": "offline_real_audio_extraction_smoke", "audio": str(args.audio.resolve()),
               "model": str(args.model.resolve()), "device": "cpu", "seam_seconds": args.seam,
               "context_per_side_seconds": args.seconds, "shapes": {k: list(v.shape) for k, v in frames.items()},
               "intermediate_hidden_states_available": states_available,
               "torch": torch.__version__, "load_seconds": loaded - begun, "forward_seconds": ended - loaded,
               "warning": "Manually chosen interior seam; no boundary annotation, no artists, no listening or model-quality evidence. Frames only, not a complete low-feature cache."}
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))
    print(out)


if __name__ == "__main__":
    main()
