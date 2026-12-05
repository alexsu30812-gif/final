"""工程驗收用隨機特徵；本檔不產生可引用的音樂實驗結果。"""
import argparse
import json
from pathlib import Path
import tempfile
import random

import numpy as np
import torch
from copy import deepcopy
from datetime import datetime

import seam_scorer as seam


def fixture(out, seed=73):
    rng = np.random.default_rng(seed)
    rows = []
    for split in ["train", "valid", "test"]:
        for anchor in range(6):
            a = f"{split}_{anchor}"
            left = rng.normal(size=(11 + anchor, 16)).astype("float32")
            for label in [1, 0]:
                right = (left[-10:] if label else rng.normal(size=(10, 16))).astype("float32")
                for view in ["clean", "right_aged"]:
                    identity = f"{a}_{label}_{view}"
                    # 隨機的 +0.03 不是做舊模型；只用於驗證成對快取能否讀取。
                    delta = 0.03 if view == "right_aged" else 0
                    np.savez(out / f"{identity}.npz", left=left, right=right + delta,
                             low=rng.normal(size=6).astype("float32"))
                    row = {"id": identity, "split": split,
                           "source_ids": [a, a if label else f"{a}_other"],
                           "artist_ids": [a, a if label else f"{a}_other"],
                           "anchor_id": a, "content_id": f"{a}_{label}",
                           "production_view": view, "boundary_type": "boundary",
                           "domain": "synthetic", "kind": "natural" if label else "matched_jump",
                           "label": label, "features": f"{identity}.npz", "evidence": "synthetic_smoke",
                           "feature_recipe": "synthetic_16d_nominal75hz_v1"}
                    rows.append(row)
    manifest = out / "manifest_smoke.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return manifest


def check_data(out):
    manifest = fixture(out)
    rows = seam.read_manifest(manifest)
    assert seam.audit(rows)["examples"] == 72
    corrupted = [dict(r) for r in rows]
    corrupted[-1]["artist_ids"] = [rows[0]["artist_ids"][0], "irrelevant"]
    try:
        seam.audit(corrupted)
    except ValueError as exc:
        assert "cross-split leakage" in str(exc)
    else:
        raise AssertionError("artist leakage was not rejected")
    valid = [r for r in rows if r["split"] == "valid"]
    result = seam.metrics(valid, [r["label"] for r in valid])
    assert result["matched_pair_accuracy"] == 1.0
    assert seam.metrics(valid, [0.5] * len(valid))["matched_pair_accuracy"] == 0.5
    assert seam.metrics(valid, [1 - r["label"] for r in valid])["matched_pair_accuracy"] == 0.0
    # 只測匿名 pilot 的 schema 規則；不把這份隨機 copy 寫成真實音訊結果。
    pilot = deepcopy(rows)
    for row in pilot:
        row["artist_ids"] = [None, None]
        row["evidence"] = "real_audio_pilot"
    try:
        seam.audit(pilot)
    except ValueError as exc:
        assert "explicit clip_only_pilot" in str(exc)
    else:
        raise AssertionError("formal default accepted anonymous pilot")
    assert seam.audit(pilot, split_policy="clip_only_pilot")["split_claim"] == "clip_disjoint_only"
    pilot[-1]["source_ids"][1] = pilot[0]["source_ids"][0]
    try:
        seam.audit(pilot, split_policy="clip_only_pilot")
    except ValueError as exc:
        assert "cross-split leakage" in str(exc)
    else:
        raise AssertionError("clip-only policy silently ignored source leakage")
    return manifest


def check_model(manifest):
    torch.set_num_threads(2)
    rows = seam.read_manifest(manifest)
    train = [r for r in rows if r["split"] == "train"]
    scaler = seam.fit_scaler(train)
    batch = seam.collate(train[:3], scaler)
    for architecture in ["mean_mlp", "cross_attention"]:
        model = seam.Scorer(16, architecture, width=16).eval()
        expected = model(batch).detach()
        padded = deepcopy(batch)
        for side in ["left", "right"]:
            padded[side] = torch.nn.functional.pad(batch[side], (0, 0, 0, 7), value=999.0)
            padded[side + "_mask"] = torch.nn.functional.pad(batch[side + "_mask"], (0, 7), value=False)
        torch.testing.assert_close(expected, model(padded), atol=1e-6, rtol=1e-5)
        loss = seam.group_loss(model(batch), batch["label"], [r["content_id"] for r in train[:3]], 0.2)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def check_train(manifest, out):
    for architecture in ["mean_mlp", "cross_attention"]:
        folder = out / architecture
        report = seam.train(manifest, folder, architecture=architecture, epochs=2, width=16)
        assert report["run_kind"] == "pipeline_validation"
        assert report["test"]["matched_anchors"] == 6
        scores = seam.score_manifest(folder / "checkpoint.pt", manifest, folder / "all_scores_smoke.jsonl")
        rows = seam.read_manifest(manifest)
        saved = [json.loads(l) for l in (folder / "test_scores.jsonl").read_text().splitlines()]
        reloaded = [s for r, s in zip(rows, scores) if r["split"] == "test"]
        np.testing.assert_allclose([x["score"] for x in saved], reloaded, atol=1e-7)
        checkpoint = torch.load(folder / "checkpoint.pt", weights_only=True)
        train_rows = [r for r in rows if r["split"] == "train"]
        assert checkpoint["scaler"] == seam.fit_scaler(train_rows)
        unlabeled = []
        for row in rows:
            row = dict(row)
            row.pop("label")
            unlabeled.append(row)
        candidate_manifest = folder / "unlabeled_smoke.jsonl"
        candidate_manifest.write_text("".join(json.dumps(r) + "\n" for r in unlabeled))
        unlabeled_scores = seam.score_manifest(folder / "checkpoint.pt", candidate_manifest,
                                               folder / "unlabeled_scores_smoke.jsonl")
        np.testing.assert_allclose(scores, unlabeled_scores, atol=1e-7)

    # 模擬依賴初始化消耗全域RNG；固定seed的訓練不應因此改變。
    seam.train(manifest, out / "rng_control", epochs=1, width=16)
    original_scaler = seam.fit_scaler

    def scaler_after_external_initialization(rows):
        for _ in range(37):
            random.random()
        return original_scaler(rows)

    seam.fit_scaler = scaler_after_external_initialization
    try:
        seam.train(manifest, out / "rng_external_draws", epochs=1, width=16)
    finally:
        seam.fit_scaler = original_scaler
    control = torch.load(out / "rng_control/checkpoint.pt", weights_only=True)["state"]
    changed = torch.load(out / "rng_external_draws/checkpoint.pt", weights_only=True)["state"]
    for key in control:
        torch.testing.assert_close(control[key], changed[key], atol=0, rtol=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["data", "model", "all"], default="all")
    args = parser.parse_args()
    if args.stage == "all":
        out = Path(__file__).resolve().parent.parent / "runs" / (datetime.now().strftime("pipeline_%Y%m%d_%H%M%S") + "_smoke")
        out.mkdir(parents=True, exist_ok=False)
        inputs = out / "input_smoke"
        inputs.mkdir()
        manifest = check_data(inputs)
        check_model(manifest)
        check_train(manifest, out)
        (out / "CHECKS.json").write_text(json.dumps({"status": "passed", "stage": "all",
            "evidence": "synthetic_smoke", "fixture_seed": 73, "train_seed": 7,
            "checks": ["schema", "artist_leakage_rejection", "ranking_direction_and_ties",
            "formal_default_rejects_anonymous_pilot", "pilot_still_rejects_source_leakage",
            "padding_invariance", "finite_gradients", "train_only_scaler",
            "checkpoint_inference_roundtrip", "unlabeled_inference_roundtrip",
            "external_global_rng_draws_do_not_change_seeded_training"],
            "warning": "No music-effectiveness evidence; random frame arrays, no human listeners."}, indent=2))
        print(out)
    else:
        with tempfile.TemporaryDirectory(prefix="module1_data_smoke_") as folder:
            manifest = check_data(Path(folder))
            if args.stage == "model":
                check_model(manifest)
    print("PASS: " + args.stage + "; random-feature pipeline checks only")
