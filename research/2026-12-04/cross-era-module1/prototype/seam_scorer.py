"""接點評分器原型；spine 的數字是明示的 placeholder，不是研究結果。"""
import argparse
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
import torch.nn.functional as F
import random


LOW_NAMES = ["rms_jump_db", "centroid_delta_norm", "flux_at_seam",
             "onset_phase_gap", "bpm_log_ratio", "chroma_cosine_distance"]


def read_manifest(path, require_labels=True):
    path = Path(path).resolve()
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        required = ["id", "split", "source_ids", "artist_ids", "anchor_id",
                    "content_id", "production_view", "boundary_type", "domain",
                    "kind", "features", "evidence", "feature_recipe"]
        if require_labels:
            required.append("label")
        for key in required:
            if key not in row:
                raise ValueError(f"line {number}: missing {key}")
        row["features"] = str((path.parent / row["features"]).resolve())
        rows.append(row)
    if not rows:
        raise ValueError("empty manifest")
    return rows


def load_features(row):
    with np.load(row["features"], allow_pickle=False) as cache:
        arrays = {key: np.asarray(cache[key], dtype=np.float32)
                  for key in ["left", "right", "low"]}
    left, right, low = (arrays[k] for k in ["left", "right", "low"])
    if left.ndim != 2 or right.ndim != 2 or min(left.shape + right.shape) == 0:
        raise ValueError(f'{row["id"]}: left/right must be nonempty [T,D]')
    if left.shape[1] != right.shape[1] or low.shape != (len(LOW_NAMES),):
        raise ValueError(f'{row["id"]}: incompatible feature dimensions')
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError(f'{row["id"]}: non-finite feature')
    return arrays


def audit(rows, require_labels=True, split_policy="artist_disjoint"):
    if split_policy not in {"artist_disjoint", "clip_only_pilot", "music4all_metadata_groups"}:
        raise ValueError("unknown split policy")
    owners, contents, anchors, ids, views, dimensions = {}, {}, {}, set(), set(), set()
    production_params, unknown_artists = {}, False
    counts = defaultdict(int)
    for row in rows:
        if row["id"] in ids:
            raise ValueError("duplicate id")
        ids.add(row["id"])
        if row["split"] not in {"train", "valid", "test"} or (require_labels and row.get("label") not in {0, 1}):
            raise ValueError("split must be train/valid/test; label must be binary")
        if row["boundary_type"] not in {"boundary", "interior"}:
            raise ValueError("boundary_type must be boundary/interior")
        if row["evidence"] not in {"synthetic_smoke", "real_cached", "real_audio_pilot", "music4all_weak"}:
            raise ValueError("unknown evidence type")
        metadata_policy = split_policy == "music4all_metadata_groups"
        if (row["evidence"] == "music4all_weak") != metadata_policy:
            raise ValueError("music4all_weak requires explicit music4all_metadata_groups policy")
        if metadata_policy:
            if row.get("artist_identity_status") != "metadata_name_only" or row["artist_ids"] != [None, None]:
                raise ValueError("Music4All artist identity must remain explicitly unknown")
            for key in ["source_group_ids", "artist_name_keys", "source_audio_sha256"]:
                values = row.get(key)
                if not isinstance(values, list) or len(values) != 2 or not all(isinstance(v, str) and v.strip() for v in values):
                    raise ValueError(f"{key} requires two nonempty evidence values")
                for value in values:
                    identity = (key, value)
                    if identity in owners and owners[identity] != row["split"]:
                        raise ValueError(f"cross-split leakage: {identity}")
                    owners[identity] = row["split"]
        if row["evidence"] == "real_audio_pilot" and split_policy != "clip_only_pilot":
            raise ValueError("real_audio_pilot requires explicit clip_only_pilot policy")
        if split_policy == "clip_only_pilot" and row["evidence"] != "real_audio_pilot":
            raise ValueError("clip_only_pilot is only allowed for explicit real_audio_pilot data")
        for key in ["source_ids", "artist_ids"]:
            if not isinstance(row[key], list) or len(row[key]) != 2:
                raise ValueError(f"{key} must contain ordered left/right IDs")
            for item in row[key]:
                if key == "artist_ids" and item is None and split_policy in {"clip_only_pilot", "music4all_metadata_groups"}:
                    unknown_artists = True
                    continue
                if not isinstance(item, str) or not item.strip():
                    raise ValueError(f"{key} cannot have missing IDs")
                identity = (key, item)
                if identity in owners and owners[identity] != row["split"]:
                    raise ValueError(f"cross-split leakage: {identity}")
                owners[identity] = row["split"]
        for key in ["anchor_id", "content_id"]:
            identity = (key, row[key])
            if identity in owners and owners[identity] != row["split"]:
                raise ValueError(f"cross-split leakage: {identity}")
            owners[identity] = row["split"]
        provenance = (row.get("label"), row["kind"], tuple(row["source_ids"]),
                      tuple(row["artist_ids"]), row["anchor_id"],
                      row["boundary_type"], row["domain"])
        if row["content_id"] in contents and contents[row["content_id"]] != provenance:
            raise ValueError("inconsistent content variant labels/provenance")
        contents[row["content_id"]] = provenance
        anchor = (row["source_ids"][0], row["artist_ids"][0],
                  row["boundary_type"], row["domain"])
        if row["anchor_id"] in anchors and anchors[row["anchor_id"]] != anchor:
            raise ValueError("anchor changes left source/boundary/domain")
        anchors[row["anchor_id"]] = anchor
        if "production_params" in row:
            key = match_key(row)
            params = json.dumps(row["production_params"], sort_keys=True)
            if key in production_params and production_params[key] != params:
                raise ValueError("matched candidates have different production parameters")
            production_params[key] = params
        view = (row["content_id"], row["production_view"])
        if view in views:
            raise ValueError("duplicate content production view")
        views.add(view)
        features = load_features(row)
        dimensions.add(features["left"].shape[1])
        counts[(row["split"], row["kind"], row["production_view"])] += 1
    if len(dimensions) != 1:
        raise ValueError("feature dimensions differ between examples")
    recipes = {r["feature_recipe"] for r in rows}
    if len(recipes) != 1 or not all(isinstance(v, str) and v.strip() for v in recipes):
        raise ValueError("mixed or empty feature recipes")
    return {"examples": len(rows), "feature_dim": dimensions.pop(),
            "feature_recipe": recipes.pop(),
            "split_policy": split_policy,
            "split_claim": ("clip_disjoint_only" if split_policy == "clip_only_pilot"
                            else "metadata_name_and_known_audio_group_disjoint" if split_policy == "music4all_metadata_groups"
                            else "artist_disjoint_by_declared_ids"),
            "artist_identity_status": "unknown" if unknown_artists else "declared",
            "evidence": sorted({r["evidence"] for r in rows}),
            "counts": [{"split": k[0], "kind": k[1], "view": k[2], "n": v}
                       for k, v in sorted(counts.items())]}


def match_key(row):
    return (row["anchor_id"], row["production_view"],
            row["boundary_type"], row["domain"])


def metrics(rows, scores):
    """受控配對先在 anchor 內平均；整體 AUC 只當捷徑診斷。"""
    from sklearn.metrics import roc_auc_score
    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(rows),) or not np.isfinite(scores).all():
        raise ValueError("invalid scores")
    labels = np.array([r["label"] for r in rows])
    auc = float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None
    by_kind, anchor_wins, all_groups = {}, defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        all_groups[match_key(row)].append(i)
    for kind in sorted({r["kind"] for r in rows if r["label"] == 0}):
        negatives = [i for i, r in enumerate(rows) if r["label"] == 0 and r["kind"] == kind]
        keys = {match_key(rows[i]) for i in negatives}
        positives = [i for i, r in enumerate(rows) if r["label"] == 1 and match_key(r) in keys]
        matched_keys = {match_key(rows[i]) for i in positives}
        matched_negatives = [i for i in negatives if match_key(rows[i]) in matched_keys]
        selected = positives + matched_negatives
        kind_wins = defaultdict(list)
        for key in keys:
            pos = [i for i in all_groups[key] if rows[i]["label"] == 1]
            neg = [i for i in all_groups[key] if rows[i]["label"] == 0 and rows[i]["kind"] == kind]
            if pos and neg:
                diff = scores[pos, None] - scores[None, neg]
                kind_wins[key[0]].append(float(((diff > 0) + 0.5 * (diff == 0)).mean()))
        by_kind[kind] = {
            "auc_matched_positives": float(roc_auc_score(labels[selected], scores[selected])) if positives else None,
            "matched_pair_accuracy": float(np.mean([np.mean(v) for v in kind_wins.values()])) if kind_wins else None,
            "matched_anchors": len(kind_wins), "n_negative": len(negatives), "n_positive": len(positives)}
    for key, indices in all_groups.items():
        pos = [i for i in indices if rows[i]["label"] == 1]
        neg = [i for i in indices if rows[i]["label"] == 0]
        if pos and neg:
            diff = scores[pos, None] - scores[None, neg]
            anchor_wins[key[0]].append(float(((diff > 0) + 0.5 * (diff == 0)).mean()))
    by_content = defaultdict(list)
    for row, score in zip(rows, scores):
        by_content[row["content_id"]].append(float(score))
    spreads = [max(v) - min(v) for v in by_content.values() if len(v) > 1]
    return {"auc_pooled_diagnostic": auc,
            "matched_pair_accuracy": float(np.mean([np.mean(v) for v in anchor_wins.values()])) if anchor_wins else None,
            "matched_anchors": len(anchor_wins), "by_negative_kind": by_kind,
            "production_view_score_range_mean": float(np.mean(spreads)) if spreads else None}


def fit_scaler(rows):
    total, square, count = None, None, 0
    lows = []
    for row in rows:
        data = load_features(row)
        for key in ["left", "right"]:
            values = data[key].astype(np.float64)
            if total is None:
                total, square = np.zeros(values.shape[1]), np.zeros(values.shape[1])
            total += values.sum(0)
            square += (values * values).sum(0)
            count += len(values)
        lows.append(data["low"])
    mean = total / count
    std = np.sqrt(np.maximum(square / count - mean * mean, 1e-6))
    low = np.asarray(lows)
    return {"frame_mean": mean.tolist(), "frame_std": std.tolist(),
            "low_mean": low.mean(0).tolist(), "low_std": np.maximum(low.std(0), 1e-3).tolist()}


def collate(rows, scaler, device="cpu"):
    data = [load_features(r) for r in rows]
    output = {}
    for key in ["left", "right"]:
        arrays = [(x[key] - np.asarray(scaler["frame_mean"])) / np.asarray(scaler["frame_std"])
                  for x in data]
        tensors = [torch.as_tensor(x, dtype=torch.float32) for x in arrays]
        output[key] = pad_sequence(tensors, batch_first=True).to(device)
        lengths = torch.tensor([len(x) for x in tensors], device=device)
        output[key + "_mask"] = torch.arange(output[key].shape[1], device=device)[None] < lengths[:, None]
    output["low"] = torch.as_tensor(
        (np.stack([x["low"] for x in data]) - scaler["low_mean"]) / scaler["low_std"],
        dtype=torch.float32, device=device)
    if all("label" in r for r in rows):
        output["label"] = torch.tensor([r["label"] for r in rows], dtype=torch.float32, device=device)
    return output


def pool(x, mask):
    return (x * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)


class CrossBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, 4, dropout=0, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2),
                                nn.GELU(), nn.Linear(width * 2, width))

    def forward(self, left, right, lm, rm):
        l, r = self.norm(left), self.norm(right)
        # 同一層的左右更新都用更新前的輸入，避免先後順序不對稱。
        left = left + self.attention(l, r, r, key_padding_mask=~rm, need_weights=False)[0]
        right = right + self.attention(r, l, l, key_padding_mask=~lm, need_weights=False)[0]
        return left + self.ff(left), right + self.ff(right)


class Scorer(nn.Module):
    def __init__(self, feature_dim, architecture="mean_mlp", width=64, use_low=True):
        super().__init__()
        if width % 4 or architecture not in {"mean_mlp", "cross_attention"}:
            raise ValueError("width must divide by 4; unknown architecture")
        self.architecture, self.use_low = architecture, use_low
        self.project = nn.Linear(feature_dim, width)
        if architecture == "cross_attention":
            self.position = nn.Linear(2, width, bias=False)
            self.blocks = nn.ModuleList([CrossBlock(width) for _ in range(2)])
        self.head = nn.Sequential(nn.Linear(width * 4 + (len(LOW_NAMES) if use_low else 0), width),
                                  nn.GELU(), nn.Linear(width, 1))

    def forward(self, batch):
        lm, rm = batch["left_mask"], batch["right_mask"]
        l, r = self.project(batch["left"]), self.project(batch["right"])
        if self.architecture == "cross_attention":
            for side, x, mask in [("left", l, lm), ("right", r, rm)]:
                index = torch.arange(x.shape[1], device=x.device)[None].expand(x.shape[:2])
                seconds = ((index - mask.sum(1, keepdim=True)) if side == "left" else index) / 75.0
                position = torch.stack([seconds, torch.full_like(seconds, -1 if side == "left" else 1)], -1)
                if side == "left":
                    l = l + self.position(position)
                else:
                    r = r + self.position(position)
            for block in self.blocks:
                l, r = block(l, r, lm, rm)
        l, r = pool(l, lm), pool(r, rm)
        terms = [l, r, (l - r).abs(), l * r]
        if self.use_low:
            terms.append(batch["low"])
        return self.head(torch.cat(terms, -1)).squeeze(-1)


def group_loss(logits, labels, content_ids, invariance_weight):
    groups = defaultdict(list)
    for i, content in enumerate(content_ids):
        groups[content].append(i)
    bce = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    classification, invariance = [], []
    for indices in groups.values():
        classification.append(bce[indices].mean())
        invariance.append(logits[indices].sigmoid().var(unbiased=False))
    return torch.stack(classification).mean() + invariance_weight * torch.stack(invariance).mean()


@torch.no_grad()
def predict(model, rows, scaler, device="cpu", batch_size=32):
    model.eval()
    scores = []
    for start in range(0, len(rows), batch_size):
        scores.extend(model(collate(rows[start:start + batch_size], scaler, device)).sigmoid().cpu().tolist())
    return scores


def train(manifest, out, architecture="mean_mlp", epochs=5, seed=7, width=64,
          use_low=True, invariance_weight=0.2, device="cpu", batch_groups=8,
          split_policy="artist_disjoint"):
    random.seed(seed)
    # 專用RNG不受依賴首次載入時的全域random抽樣影響。
    shuffle_rng = random.Random(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rows = read_manifest(manifest)
    audited = audit(rows, split_policy=split_policy)
    splits = {s: [r for r in rows if r["split"] == s] for s in ["train", "valid", "test"]}
    if any(not group or {r["label"] for r in group} != {0, 1} for group in splits.values()):
        raise ValueError("train/valid/test each need both weak labels")
    # 無 valid 配對就拒絕選模；test 不會補作 valid。
    if metrics(splits["valid"], [0.5] * len(splits["valid"]))["matched_pair_accuracy"] is None:
        raise ValueError("no matched valid pairs")
    scaler = fit_scaler(splits["train"])
    config = {"feature_dim": audited["feature_dim"], "architecture": architecture,
              "width": width, "use_low": use_low}
    model = Scorer(**config).to(device)
    actual_device = next(model.parameters()).device
    runtime = {"torch_version": str(torch.__version__), "device_requested": str(device),
               "device_resolved": str(actual_device), "cuda_version": torch.version.cuda,
               "gpu_name": torch.cuda.get_device_name(actual_device) if actual_device.type == "cuda" else None}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    groups = defaultdict(list)
    for row in splits["train"]:
        groups[row["content_id"]].append(row)
    groups = list(groups.values())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    history, best = [], -float("inf")
    for epoch in range(epochs):
        shuffle_rng.shuffle(groups)
        losses = []
        model.train()
        for start in range(0, len(groups), batch_groups):
            batch_rows = [r for g in groups[start:start + batch_groups] for r in g]
            batch = collate(batch_rows, scaler, device)
            logits = model(batch)
            loss = group_loss(logits, batch["label"], [r["content_id"] for r in batch_rows], invariance_weight)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        valid_scores = predict(model, splits["valid"], scaler, device)
        valid = metrics(splits["valid"], valid_scores)
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "valid": valid})
        if valid["matched_pair_accuracy"] > best:
            best = valid["matched_pair_accuracy"]
            torch.save({"state": model.state_dict(), "config": config, "scaler": scaler,
                        "best_epoch": epoch + 1, "seed": seed, "invariance_weight": invariance_weight,
                        "feature_recipe": audited["feature_recipe"],
                        "split_policy": split_policy,
                        "runtime": runtime,
                        "evidence": audited["evidence"]}, out / "checkpoint.pt")
    checkpoint = torch.load(out / "checkpoint.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state"])
    test_scores = predict(model, splits["test"], scaler, device)
    test = metrics(splits["test"], test_scores)
    # 各邊界類型獨立報告；空分層不回填其它資料。
    test["by_boundary_type"] = {
        boundary: metrics([r for r in splits["test"] if r["boundary_type"] == boundary],
                          [s for r, s in zip(splits["test"], test_scores) if r["boundary_type"] == boundary])
        for boundary in sorted({r["boundary_type"] for r in splits["test"]})}
    run_kind = ("pipeline_validation" if "synthetic_smoke" in audited["evidence"]
                else "real_audio_pilot" if split_policy == "clip_only_pilot"
                else "music4all_group_training" if split_policy == "music4all_metadata_groups" else "weak_label_experiment")
    report = {"run_kind": run_kind,
              "runtime": runtime,
              "data_audit": audited, "config": config, "parameters": sum(p.numel() for p in model.parameters()),
              "best_epoch": checkpoint["best_epoch"], "history": history, "test": test,
              "warning": "Weak labels are not human naturalness. Synthetic smoke metrics are not research results."}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    (out / "test_scores.jsonl").write_text("".join(json.dumps({"id": r["id"], "score": s}) + "\n"
                                                  for r, s in zip(splits["test"], test_scores)))
    return report


def score_manifest(checkpoint_path, manifest, output, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = Scorer(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["state"])
    rows = read_manifest(manifest, require_labels=False)
    audited = audit(rows, require_labels=False, split_policy=checkpoint.get("split_policy", "artist_disjoint"))
    if audited["feature_recipe"] != checkpoint["feature_recipe"] or audited["feature_dim"] != checkpoint["config"]["feature_dim"]:
        raise ValueError("candidate feature recipe/dimension does not match checkpoint")
    scores = predict(model, rows, checkpoint["scaler"], device)
    Path(output).write_text("".join(json.dumps({"id": r["id"], "score": s,
                                                "split_policy": checkpoint.get("split_policy", "artist_disjoint"),
                                                "checkpoint_evidence": checkpoint["evidence"]}) + "\n"
                                    for r, s in zip(rows, scores)))
    return scores


def spine():
    out = Path(__file__).resolve().parent.parent / "runs" / "f0_smoke"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "input_smoke.jsonl"
    manifest.write_text(json.dumps({"id": "spine-only"}) + "\n")
    records = [json.loads(line) for line in manifest.read_text().splitlines()]
    # PLACEHOLDER: F0 僅驗證入口到輸出；F3 才加入真的評分模型。
    artifact = out / "spine_smoke.json"
    artifact.write_text(json.dumps({"placeholder": True, "records": len(records)}))
    print(artifact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["spine", "audit", "train", "score"])
    parser.add_argument("--manifest")
    parser.add_argument("--out")
    parser.add_argument("--checkpoint")
    parser.add_argument("--architecture", choices=["mean_mlp", "cross_attention"], default="mean_mlp")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--no-low", action="store_true")
    parser.add_argument("--invariance-weight", type=float, default=0.2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split-policy", choices=["artist_disjoint", "clip_only_pilot", "music4all_metadata_groups"], default="artist_disjoint")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.command == "spine":
        spine()
    elif args.command == "audit":
        print(json.dumps(audit(read_manifest(args.manifest), split_policy=args.split_policy), indent=2))
    elif args.command == "train":
        if args.epochs < 1:
            parser.error("epochs must be positive")
        result = train(args.manifest, args.out, args.architecture, args.epochs, args.seed,
                       args.width, not args.no_low, args.invariance_weight, args.device,
                       split_policy=args.split_policy)
        print(json.dumps({k: result[k] for k in ["run_kind", "parameters", "best_epoch", "test"]}, indent=2))
    else:
        score_manifest(args.checkpoint, args.manifest, args.out, args.device)
