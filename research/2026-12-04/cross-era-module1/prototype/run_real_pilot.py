"""官方 TRAIN 子集的 clip-only 真實音訊工程 pilot；不是正式自然度實驗。"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time
import tempfile

import numpy as np
import soundfile as sf
import torch

import seam_scorer as seam
import audio_features as audio


RECIPE = "mert95m_last_24k_nominal75hz_4s_separate_fade25_low6_guard8_v1"
PRODUCTION = {"clean": {"right": "identity"},
              "right_bandlimit": {"right": "butterworth_lowpass", "order": 4,
                                   "cutoff_hz": 4500, "wet": 0.5,
                                   "phase": "zero", "rms_match": "full_clip"}}


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))


def prepare_clip(record, manifest_dir):
    path = (manifest_dir / record["audio_path"]).resolve()
    signal, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != audio.SR or not np.isfinite(signal).all():
        raise ValueError("audio must be finite and 24kHz")
    signal = signal.mean(axis=1)
    grid = audio.estimate_grid(signal)
    points = np.asarray(grid["beats_seconds"])
    point = float(points[np.argmin(abs(points - 12.0))])
    period = grid["period"]
    cuts = {"natural": point, "native_same_clip_gap": point + 8 * period,
            "native_half_beat_offset": point + 0.5 * period}
    if point < 8 or max(cuts.values()) + 8 > len(signal) / sr:
        raise ValueError("insufficient eight-second beat context")
    sample_point = round(point * sr)
    starts = {kind: round(t * sr) for kind, t in cuts.items()}
    natural = signal[starts["natural"]:starts["natural"] + 4 * sr]
    gap = signal[starts["native_same_clip_gap"]:starts["native_same_clip_gap"] + 4 * sr]
    cosine = float(natural @ gap / max(float(np.linalg.norm(natural) * np.linalg.norm(gap)), 1e-12))
    if cosine >= 0.98:
        raise ValueError("near-identical raw continuation and gap")
    left = signal[sample_point - 4 * sr:sample_point]
    left_context = signal[sample_point - 8 * sr:sample_point]
    processed = {"clean": signal, "right_bandlimit": audio.bandlimit(signal)}
    cases = []
    for kind, start in starts.items():
        for view, full in processed.items():
            rendered_left, rendered_right = audio.render_sides(left, full[start:start + 4 * sr])
            low, detail = audio.low_features(rendered_left, rendered_right, left_context,
                                             full[start:start + 8 * sr])
            artifacts = audio.artifact_features(rendered_left, rendered_right)
            cases.append({"kind": kind, "view": view, "label": int(kind == "natural"),
                          "left": rendered_left, "right": rendered_right,
                          "low": low, "artifacts": artifacts, "details": detail,
                          "left_range_seconds": [(sample_point - 4 * sr) / sr, sample_point / sr],
                          "right_range_seconds": [start / sr, (start + 4 * sr) / sr]})
    return {"record": record, "audio_path": str(path), "source_grid": grid,
            "seam_seconds": sample_point / sr, "natural_gap_raw_cosine": cosine,
            "cases": cases}


class OfflineMert:
    def __init__(self, model_path, device="cpu"):
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_path), trust_remote_code=True,
                                               local_files_only=True, attn_implementation="eager").eval().to(device)
        self.device = device
        self.cache, self.calls = {}, 0

    @torch.inference_mode()
    def frames(self, key, waveform):
        if key not in self.cache:
            batch = self.processor(waveform, sampling_rate=audio.SR, return_tensors="pt")
            batch = {key: value.to(self.device) for key, value in batch.items()}
            frames = self.model(**batch).last_hidden_state[0].cpu().numpy().astype("float16")
            if frames.ndim != 2 or frames.shape[1] != 768 or not np.isfinite(frames).all():
                raise ValueError("unexpected MERT frames")
            self.cache[key] = frames
            self.calls += 1
        return self.cache[key]


def evaluate_scores(rows, scores):
    tests = [r for r in rows if r["split"] == "test"]
    scores = list(scores)
    selected = [s for r, s in zip(rows, scores) if r["split"] == "test"]
    report = seam.metrics(tests, selected)
    report["by_production_view"] = {
        view: seam.metrics([r for r in tests if r["production_view"] == view],
                           [s for r, s in zip(tests, selected) if r["production_view"] == view])
        for view in sorted({r["production_view"] for r in tests})}
    return report


def diagnostics(rows, output):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    train_indices = [i for i, r in enumerate(rows) if r["split"] == "train"]
    labels = np.asarray([r["label"] for r in rows])
    arrays = [seam.load_features(r) for r in rows]
    cosine = []
    for values in arrays:
        left = values["left"].mean(0)
        right = values["right"].mean(0)
        cosine.append(float(left @ right / max(float(np.linalg.norm(left) * np.linalg.norm(right)), 1e-12)))
    reports = {"mert_cosine": evaluate_scores(rows, cosine)}
    all_scores = {"mert_cosine": cosine}
    for name, values in [("low_only_logistic", np.stack([a["low"] for a in arrays])),
                         ("artifact_only_logistic", np.asarray([r["artifact_features"] for r in rows]))]:
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, class_weight="balanced",
                                                                    solver="liblinear", random_state=7,
                                                                    max_iter=1000))
        model.fit(values[train_indices], labels[train_indices])
        scores = model.predict_proba(values)[:, 1].tolist()
        reports[name] = evaluate_scores(rows, scores)
        all_scores[name] = scores
    save_json(output / "diagnostics.json", reports)
    (output / "diagnostic_scores.jsonl").write_text("".join(json.dumps({"id": r["id"],
        "scores": {name: values[i] for name, values in all_scores.items()}}) + "\n" for i, r in enumerate(rows)))
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cache_home = Path(tempfile.gettempdir()) / "module1-mert-real-pilot-cache"
    os.environ.setdefault("HF_HOME", str(cache_home))
    os.environ.setdefault("HF_MODULES_CACHE", str(cache_home / "modules"))
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    begun = time.monotonic()
    progress = {"status": "preparing", "run_kind": "real_audio_pilot", "split_policy": "clip_only_pilot",
                "device_requested": args.device,
                "official_validation_test_used": False, "artist_disjoint_verified": False,
                "started_at": datetime.now().isoformat(timespec="seconds")}
    save_json(output / "progress.json", progress)
    records = list(csv.DictReader(args.manifest.open()))
    candidates = sorted([r for r in records if r["split"] == "train" and r["label"] == "2010s"],
                        key=lambda r: r["sample_id"])
    random.Random(13).shuffle(candidates)
    accepted, rejected = [], []
    for record in candidates[:60]:
        try:
            clip = prepare_clip(record, args.manifest.resolve().parent)
        except ValueError as exc:
            rejected.append({"sample_id": record["sample_id"], "reason": str(exc)})
        else:
            accepted.append(clip)
        progress.update(accepted_clips=len(accepted), rejected_clips=len(rejected),
                        last_clip=record["sample_id"], elapsed_seconds=time.monotonic() - begun)
        save_json(output / "progress.json", progress)
        print(f'prepare: {len(accepted)}/18 clips, rejected {len(rejected)}', flush=True)
        if len(accepted) == 18:
            break
    save_json(output / "rejections.json", rejected)
    if len(accepted) < 18:
        progress.update(status="insufficient_valid_clips", elapsed_seconds=time.monotonic() - begun)
        save_json(output / "progress.json", progress)
        raise RuntimeError("fewer than 18 valid clips; gates were not relaxed")
    selected_sources = []
    for i, clip in enumerate(accepted):
        clip["split"] = "train" if i < 10 else "valid" if i < 14 else "test"
        selected_sources.append({k: v for k, v in clip.items() if k != "cases"})
    save_json(output / "selected_sources.json", selected_sources)
    progress.update(status="extracting_frames", examples_expected=108, extracted_examples=0)
    save_json(output / "progress.json", progress)
    model_begun = time.monotonic()
    encoder = OfflineMert(args.model.resolve(), args.device)
    model_loaded = time.monotonic()
    cache_dir = output / "features"
    cache_dir.mkdir()
    manifest = output / "seams.jsonl"
    with manifest.open("w") as stream:
        for clip in accepted:
            source = clip["record"]["sample_id"]
            anchor = source + "_at_" + str(round(clip["seam_seconds"] * audio.SR))
            for case in clip["cases"]:
                identity = source + "_" + case["kind"] + "_" + case["view"]
                left = encoder.frames((source, "left"), case["left"])
                right = encoder.frames((source, case["kind"], case["view"]), case["right"])
                np.savez_compressed(cache_dir / (identity + ".npz"), left=left, right=right, low=case["low"])
                row = {"id": identity, "split": clip["split"], "source_ids": [source, source],
                       "artist_ids": [None, None], "artist_identity_status": "unknown",
                       "anchor_id": anchor, "content_id": source + "_" + case["kind"],
                       "production_view": case["view"], "production_params": PRODUCTION[case["view"]],
                       "boundary_type": "interior", "domain": "real", "kind": case["kind"],
                       "label": case["label"], "features": "features/" + identity + ".npz",
                       "evidence": "real_audio_pilot", "feature_recipe": RECIPE,
                       "source_official_split": "train", "source_label": clip["record"]["label"],
                       "left_range_seconds": case["left_range_seconds"],
                       "right_range_seconds": case["right_range_seconds"],
                       "low_details": case["details"], "artifact_features": case["artifacts"].tolist(),
                       "renderer": {"type": "independent_cos2_fade_to_zero", "milliseconds": 25, "overlap": False},
                       "mert_frame_shapes": {"left": list(left.shape), "right": list(right.shape)}}
                stream.write(json.dumps(row) + "\n")
                progress["extracted_examples"] += 1
            progress.update(mert_forward_calls=encoder.calls, elapsed_seconds=time.monotonic() - begun)
            save_json(output / "progress.json", progress)
            print(f'frames: {progress["extracted_examples"]}/108 examples, MERT calls={encoder.calls}', flush=True)
    extraction_done = time.monotonic()
    calls = encoder.calls
    del encoder
    rows = seam.read_manifest(manifest)
    audited = seam.audit(rows, split_policy="clip_only_pilot")
    save_json(output / "data_audit.json", audited)
    baselines = diagnostics(rows, output)
    summary = {"run_kind": "real_audio_pilot", "source_manifest": str(args.manifest.resolve()),
               "device_requested": args.device,
               "model_path": str(args.model.resolve()), "selected_clips": len(accepted),
               "rejected_clips": len(rejected), "data_audit": audited,
               "mert_load_seconds": model_loaded - model_begun,
               "frame_extraction_seconds": extraction_done - model_loaded, "mert_forward_calls": calls,
               "cache_bytes": sum(p.stat().st_size for p in cache_dir.iterdir()),
               "diagnostics": baselines, "models": {},
               "limitations": ["Official validation/test untouched; all clips are originally TRAIN.",
                               "Only clip-disjoint; artist and recording-family identity unknown.",
                               "Interior seams; no verse/chorus annotations.",
                               "Native gap/half-beat crops are weak labels, not human truth.",
                               "18 clips and one seed cannot establish generalization or superiority.",
                               "Beat regularity gates do not establish beat correctness.",
                               "Mild processing invariance has not been checked by listeners."]}
    save_json(output / "summary.json", summary)
    if not args.prepare_only:
        systems = [("mean_mlp_low", "mean_mlp", 64, True),
                   ("mean_mlp_capacity_low", "mean_mlp", 108, True),
                   ("cross_attention_low", "cross_attention", 64, True),
                   ("mean_mlp_no_low", "mean_mlp", 64, False)]
        for name, architecture, width, use_low in systems:
            progress.update(status="training", current_model=name)
            save_json(output / "progress.json", progress)
            print("train: " + name, flush=True)
            started = time.monotonic()
            report = seam.train(manifest, output / name, architecture=architecture, epochs=5, seed=7,
                                width=width, use_low=use_low, device=args.device, split_policy="clip_only_pilot")
            summary["models"][name] = {"seconds": time.monotonic() - started,
                                      "parameters": report["parameters"], "best_epoch": report["best_epoch"],
                                      "test": report["test"]}
            save_json(output / "summary.json", summary)
    summary["total_seconds"] = time.monotonic() - begun
    summary["status"] = "prepared_only" if args.prepare_only else "completed"
    save_json(output / "summary.json", summary)
    progress.update(status=summary["status"], elapsed_seconds=summary["total_seconds"])
    save_json(output / "progress.json", progress)
    print(json.dumps({"status": summary["status"], "output": str(output),
                      "seconds": summary["total_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
