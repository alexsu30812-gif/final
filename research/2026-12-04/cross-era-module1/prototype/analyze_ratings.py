"""核對既有 A/B 聽測表與七種已儲存分數，輸出探索性摘要；不改原始 CSV。"""

import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import random


MODEL_METHODS = (
    "mean_mlp_low", "mean_mlp_no_low", "mean_mlp_capacity_low", "cross_attention_low",
)
DIAGNOSTIC_METHODS = ("mert_cosine", "low_only_logistic", "artifact_only_logistic")
METHODS = MODEL_METHODS + DIAGNOSTIC_METHODS
NEGATIVE_KINDS = ("native_same_clip_gap", "native_half_beat_offset")
PREFERENCES = ("A", "B", "tie", "uncertain", "")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def indexed(rows, identity_key, description):
    result = {}
    for row in rows:
        identity = row.get(identity_key)
        require(isinstance(identity, str) and identity, f"{description}: missing {identity_key}")
        require(identity not in result, f"{description}: duplicate {identity_key} {identity}")
        result[identity] = row
    return result


def rebuild_pairs(tests):
    """Reproduce build_audit_pack.py's two independent seed-31 shuffles."""
    test_by_id = indexed(tests, "id", "test manifest")
    require(len(test_by_id) == 24, "current audit pack must contain 24 test rows")
    order = sorted(test_by_id)
    random.Random(31).shuffle(order)
    names = {identity: f"stim_{i:03d}.wav" for i, identity in enumerate(order, 1)}
    groups = {}
    for row in tests:
        key = (row["anchor_id"], row["production_view"])
        kinds = groups.setdefault(key, {})
        require(row["kind"] not in kinds, f"duplicate kind in test group {key}")
        kinds[row["kind"]] = row["id"]
        require(row["label"] == (1 if row["kind"] == "natural" else 0),
                f"unexpected weak label for {row['id']}")
    require(len(groups) == 8, "current audit pack must contain eight anchor/view groups")
    flips = [0, 1] * len(groups)
    random.Random(31).shuffle(flips)
    pairs = []
    for (anchor, view), candidates in sorted(groups.items()):
        require(set(candidates) == {"natural", *NEGATIVE_KINDS},
                f"unexpected candidate kinds for {anchor}/{view}")
        sources = {tuple(test_by_id[identity]["source_ids"]) for identity in candidates.values()}
        require(len(sources) == 1, f"source mismatch for {anchor}/{view}")
        source_ids = next(iter(sources))
        require(len(source_ids) == 2 and source_ids[0] == source_ids[1],
                f"expected same-clip pilot candidates for {anchor}/{view}")
        for kind in NEGATIVE_KINDS:
            pair = [candidates["natural"], candidates[kind]]
            if flips[len(pairs)]:
                pair.reverse()
            pairs.append({
                "pair_id": f"pair_{len(pairs) + 1:03d}", "anchor_id": anchor,
                "view": view, "negative_kind": kind, "A_id": pair[0], "B_id": pair[1],
                "weak_positive_position": "A" if pair[0] == candidates["natural"] else "B",
                "A": names[pair[0]], "B": names[pair[1]], "source_id": source_ids[0],
            })
    require(len({p["source_id"] for p in pairs}) == 4, "current audit pack must contain four clips")
    return pairs


def numeric_score(value, description):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f"nonfinite or nonnumeric score: {description}")
    return float(value)


def read_scores(run, manifest_by_id, test_ids):
    scores = {}
    for method in MODEL_METHODS:
        rows = indexed(read_jsonl(run / method / "test_scores.jsonl"), "id", method)
        require(set(rows) == test_ids, f"{method}: score row IDs differ from test manifest")
        scores[method] = {identity: numeric_score(row.get("score"), f"{method}/{identity}")
                          for identity, row in rows.items()}
    diagnostic = indexed(read_jsonl(run / "diagnostic_scores.jsonl"), "id", "diagnostics")
    require(set(diagnostic) == set(manifest_by_id), "diagnostic row IDs differ from full manifest")
    for identity, row in diagnostic.items():
        require(isinstance(row.get("scores"), dict)
                and set(row["scores"]) == set(DIAGNOSTIC_METHODS),
                f"diagnostic method columns differ for {identity}")
        for method in DIAGNOSTIC_METHODS:
            numeric_score(row["scores"][method], f"{method}/{identity}")
    for method in DIAGNOSTIC_METHODS:
        scores[method] = {identity: float(diagnostic[identity]["scores"][method]) for identity in test_ids}
    require(all(set(values) == test_ids for values in scores.values()),
            "the seven methods must score identical test row IDs")
    return scores


def compare_scores(a, b, human_preference):
    winner = "A" if a > b else "B" if b > a else "tie"
    agreement = None
    if human_preference in ("A", "B"):
        agreement = 0.5 if winner == "tie" else float(winner == human_preference)
    return {"A_score": a, "B_score": b, "prediction": winner, "agreement_points": agreement}


def summarize(pairs):
    counts = Counter(p["preference"] for p in pairs)
    decisive = [p for p in pairs if p["preference"] in ("A", "B")]
    positive = sum(p["preference"] == p["weak_positive_position"] for p in decisive)
    result = {
        "pairs": len(pairs),
        "raw_preference_counts": {"blank" if p == "" else p: counts[p] for p in PREFERENCES},
        "decisive_pairs": len(decisive),
        "weak_positive_preference": {
            "chosen": positive, "other_chosen": len(decisive) - positive,
            "denominator": len(decisive),
            "rate": positive / len(decisive) if decisive else None,
            "human_ties_excluded": counts["tie"], "uncertain_excluded": counts["uncertain"],
            "blank_excluded": counts[""],
        },
        "model_agreement": {},
    }
    for method in METHODS:
        comparisons = [p["methods"][method] for p in decisive]
        points = sum(p["agreement_points"] for p in comparisons)
        exact_matches = sum(p["agreement_points"] == 1 for p in comparisons)
        score_ties = sum(p["prediction"] == "tie" for p in comparisons)
        result["model_agreement"][method] = {
            "agreement_points": points, "denominator": len(decisive),
            "rate": points / len(decisive) if decisive else None,
            "exact_matches": exact_matches, "exact_score_ties": score_ties,
            "opposite_order": len(decisive) - exact_matches - score_ties,
            "human_ties_excluded": counts["tie"], "uncertain_excluded": counts["uncertain"],
            "blank_excluded": counts[""],
        }
    return result


def analyze_run(run):
    run = Path(run)
    audit = run / "listening_audit"
    manifest = indexed(read_jsonl(run / "seams.jsonl"), "id", "manifest")
    tests = [row for row in manifest.values() if row.get("split") == "test"]
    pairs = rebuild_pairs(tests)
    key = indexed(json.loads((audit / "answer_key.json").read_text(encoding="utf-8")),
                  "pair_id", "answer key")
    with (audit / "ratings_template.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)),
                "ratings CSV has missing or duplicate header columns")
        require(set(reader.fieldnames) == {"pair_id", "A", "B", "preference", "reason", "listener_id"},
                "ratings CSV columns differ from audit pack")
        ratings = indexed(list(reader), "pair_id", "ratings CSV")
    expected_ids = {p["pair_id"] for p in pairs}
    require(len(ratings) == 16 and set(ratings) == expected_ids,
            "ratings CSV must contain the 16 unique expected pair IDs")
    require(set(key) == expected_ids, "answer-key pair IDs differ from rebuilt audit pack")
    scores = read_scores(run, manifest, {r["id"] for r in tests})
    for pair in pairs:
        identity = pair["pair_id"]
        for field in ("anchor_id", "view", "negative_kind", "A_id", "B_id", "weak_positive_position"):
            require(key[identity].get(field) == pair[field],
                    f"{identity}: answer key {field} differs from seed-31 reconstruction")
        rating = ratings[identity]
        require(None not in rating and all(value is not None for value in rating.values()),
                f"{identity}: malformed CSV row")
        for side in ("A", "B"):
            require(rating[side] == pair[side],
                    f"{identity}: CSV {side} filename differs from seed-31 reconstruction")
            require((audit / pair[side]).is_file(), f"{identity}: missing stimulus {pair[side]}")
        preference = rating["preference"].strip()
        require(preference in PREFERENCES, f"{identity}: invalid preference {preference!r}")
        pair.update(preference=preference, reason=rating["reason"], listener_id=rating["listener_id"])
        pair["human_chose_weak_positive"] = (preference == pair["weak_positive_position"]
                                             if preference in ("A", "B") else None)
        pair["methods"] = {method: compare_scores(values[pair["A_id"]], values[pair["B_id"]], preference)
                           for method, values in scores.items()}
    overall = summarize(pairs)
    inputs = ["seams.jsonl", "listening_audit/ratings_template.csv", "listening_audit/answer_key.json",
              "diagnostic_scores.jsonl", *(f"{method}/test_scores.jsonl" for method in MODEL_METHODS)]
    return {
        "analysis_kind": "exploratory_single_submitted_form", "schema_version": 1,
        "status": "incomplete" if overall["raw_preference_counts"]["blank"] else "complete",
        "provenance": {
            "submitted_forms": 1, "rater_count_assumption": 1,
            "listener_id_nonempty_rows": sum(bool(p["listener_id"].strip()) for p in pairs),
            "listener_ids_as_submitted": sorted({p["listener_id"] for p in pairs}),
            "note": "一份使用者提交的表單；依本次提交按單一評分者摘要，空白 listener_id 保留原樣，不能視為16位聽眾。",
            "input_sha256": {name: hashlib.sha256((run / name).read_bytes()).hexdigest() for name in inputs},
        },
        "validation": {"seed31_stimulus_and_pair_mapping_verified": True,
                       "unique_expected_pair_ids": 16, "test_rows": len(tests),
                       "test_clips": len({p["source_id"] for p in pairs}),
                       "stimulus_files_present": len({p[s] for p in pairs for s in ("A", "B")}),
                       "seven_methods_share_test_row_ids": True, "audio_read_or_rerendered": False},
        "scoring_rules": {
            "higher_saved_score_is_preferred": True,
            "human_agreement_denominator": "Only human A/B decisions; exclude human tie, uncertain and blank.",
            "exact_model_score_tie_credit": 0.5,
            "weak_label_preference": "Only human A/B decisions; human ties reported separately, never as weak-label wins.",
        },
        "overall": overall,
        "by_negative_kind": {kind: summarize([p for p in pairs if p["negative_kind"] == kind])
                             for kind in NEGATIVE_KINDS},
        "by_view": {view: summarize([p for p in pairs if p["view"] == view])
                    for view in sorted({p["view"] for p in pairs})},
        "pairs": pairs,
        "limitations": [
            "一份表單、按一位評分者摘要，僅4個test clips；16對共用音檔及來源，不能當16個獨立樣本。",
            "這是探索性人工核對，沒有顯著性檢定、信賴區間或正式人耳品質主張。",
            "同曲跳接或半拍偏移只是弱負例，仍可能聽起來可接受；偏好自然接續不等於另一段一定難聽。",
            "本次人耳tie不進模型一致率分母；模型分數完全相等才算模型tie，對明確A/B決策給0.5分。",
            "所有比較重用既有分數，沒有依本表重新訓練、校準或選模，不能據此推論其他歌曲的效果。",
        ],
    }


def fraction(points, denominator):
    if not denominator:
        return "—（分母0）"
    return f"{points:g}/{denominator}（{points / denominator:.1%}）"


def render_markdown(result):
    overall = result["overall"]
    counts = overall["raw_preference_counts"]
    weak = overall["weak_positive_preference"]
    lines = ["# 模組一：人工 A/B 核對摘要", "",
             f"已填 {overall['pairs'] - counts['blank']}/{overall['pairs']} 對；"
             f"明確選 A/B 共 {overall['decisive_pairs']} 對，tie {counts['tie']} 對，"
             f"uncertain {counts['uncertain']} 對，未填 {counts['blank']} 對。", "",
             "這是一份使用者提交的評分表，依本次提交按單一評分者摘要。"
             "`listener_id` 依原表保留；16對來自4個 clips，且共用音檔，不能當成16位聽眾或16首獨立歌曲。", "",
             f"在明確選 A/B 的題目中，人耳選擇原始自然接續（弱正例）為 "
             f"**{fraction(weak['chosen'], weak['denominator'])}**。"
             f"人耳判定差不多的 {counts['tie']} 對另列，不算成弱正例勝出。", "",
             "原始填答計數：" + "、".join(f"{name}={counts[name]}" for name in ("A", "B", "tie", "uncertain", "blank")) + "。", "",
             "## 七種既有方法與明確人耳選擇的一致率", "",
             "只比較人耳明確選 A 或 B 的題目；高分代表方法較偏好。"
             "模型分數完全相等時給0.5分，並另列次數。人耳tie、uncertain及未填均排除。", "",
             "| 方法 | 一致分數／明確題數 | 完全同向 | 模型同分 | 反向 |",
             "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        item = overall["model_agreement"][method]
        lines.append(f"| `{method}` | {fraction(item['agreement_points'], item['denominator'])} | "
                     f"{item['exact_matches']} | {item['exact_score_ties']} | {item['opposite_order']} |")
    lines += ["", "## 依負例類型及製作版本檢查", "",
              "`native_same_clip_gap` 是同曲較後方片段的跳接；`native_half_beat_offset` 是右側偏移半拍。"
              "`right_bandlimit` 是右側套用頻帶限制。這些名稱是製作規則，不能保證每一個弱負例都難聽。", "",
              "| 分組 | 題數 | A/B明確 | 人耳tie | uncertain | 未填 | 明確題中偏好弱正例 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for category in ("by_negative_kind", "by_view"):
        for name, summary in result[category].items():
            c = summary["raw_preference_counts"]
            w = summary["weak_positive_preference"]
            lines.append(f"| `{name}` | {summary['pairs']} | {summary['decisive_pairs']} | {c['tie']} | "
                         f"{c['uncertain']} | {c['blank']} | {fraction(w['chosen'], w['denominator'])} |")
    lines += ["", "各分組的方法一致率（模型完全同分仍給0.5；分母只含人耳明確A/B）：", "",
              "| 方法 | 同曲跳接 | 半拍偏移 | clean | right_bandlimit |",
              "|---|---:|---:|---:|---:|"]
    groupings = [result["by_negative_kind"][kind] for kind in NEGATIVE_KINDS]
    groupings += [result["by_view"][view] for view in ("clean", "right_bandlimit")]
    for method in METHODS:
        values = [group["model_agreement"][method] for group in groupings]
        lines.append(f"| `{method}` | " + " | ".join(fraction(v["agreement_points"], v["denominator"]) for v in values) + " |")
    lines += ["", "## 逐題記錄", "",
              "完整A/B分數、各方法預測、原始reason與listener_id見 `human_ratings_analysis.json`。", "",
              "| 題號 | A音檔 | B音檔 | 人耳 | 弱正例位置 | 類型 | 版本 |",
              "|---|---|---|---|---|---|---|"]
    for p in result["pairs"]:
        lines.append(f"| {p['pair_id']} | {p['A']} | {p['B']} | {p['preference'] or '未填'} | "
                     f"{p['weak_positive_position']} | {p['negative_kind']} | {p['view']} |")
    lines += ["", "## 範圍與重跑", ""]
    lines += [f"- {limitation}" for limitation in result["limitations"]]
    lines += ["", "程式重新以seed 31核對24個test row的刺激檔名、A/B順序及answer key；"
              "確認16個pair_id唯一、24個WAV存在，以及七種方法對應相同test IDs。"
              "只讀既有表格與分數，沒有讀取或重新產生音訊，也沒有修改原始CSV。", "",
              "在final目錄重跑（`--run`可換成相同格式的資料夾）：", "", "```bash",
              "python research/2026-12-04/cross-era-module1/prototype/analyze_ratings.py \\",
              "  --run research/2026-12-05/module1-real-pilot/runs/real_audio_pilot_v1", "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = analyze_run(args.run)
    (args.run / "human_ratings_analysis.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.run / "HUMAN_RATINGS.md").write_text(render_markdown(result), encoding="utf-8")
    print(json.dumps({"status": result["status"], "counts": result["overall"]["raw_preference_counts"],
                      "weak_positive_preference": result["overall"]["weak_positive_preference"],
                      "agreement": result["overall"]["model_agreement"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
