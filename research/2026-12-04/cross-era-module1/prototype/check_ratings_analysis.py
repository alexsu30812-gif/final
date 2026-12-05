"""Small, self-contained checks for rating alignment and agreement denominators."""

import csv
import json
from pathlib import Path
import random
import tempfile
import unittest

import analyze_ratings as analysis


def save_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def save_ratings(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["pair_id", "A", "B", "preference", "reason", "listener_id"])
        writer.writeheader()
        writer.writerows(rows)


class RatingsAnalysisChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        self.audit = self.run / "listening_audit"
        self.audit.mkdir()
        tests = []
        groups = {}
        for source in range(4):
            for view in ("clean", "right_bandlimit"):
                kinds = {}
                for kind in ("natural", *analysis.NEGATIVE_KINDS):
                    identity = f"clip{source}_{kind}_{view}"
                    tests.append({"id": identity, "split": "test", "anchor_id": f"clip{source}_anchor",
                                  "production_view": view, "source_ids": [f"clip{source}"] * 2,
                                  "kind": kind, "label": int(kind == "natural")})
                    kinds[kind] = identity
                groups[(f"clip{source}_anchor", view)] = kinds
        self.tests = tests
        save_jsonl(self.run / "seams.jsonl", tests)
        order = sorted(row["id"] for row in tests)
        random.Random(31).shuffle(order)
        names = {identity: f"stim_{i:03d}.wav" for i, identity in enumerate(order, 1)}
        for name in names.values():
            (self.audit / name).touch()  # Existing filenames suffice; audio must never be read.
        flips = [0, 1] * len(groups)
        random.Random(31).shuffle(flips)
        self.key, self.ratings = [], []
        for (anchor, view), candidates in sorted(groups.items()):
            for kind in analysis.NEGATIVE_KINDS:
                pair = [candidates["natural"], candidates[kind]]
                if flips[len(self.key)]:
                    pair.reverse()
                pair_id = f"pair_{len(self.key) + 1:03d}"
                position = "A" if pair[0] == candidates["natural"] else "B"
                self.key.append({"pair_id": pair_id, "anchor_id": anchor, "view": view,
                                 "negative_kind": kind, "A_id": pair[0], "B_id": pair[1],
                                 "weak_positive_position": position})
                self.ratings.append({"pair_id": pair_id, "A": names[pair[0]], "B": names[pair[1]],
                                     "preference": position, "reason": "", "listener_id": ""})
        (self.audit / "answer_key.json").write_text(json.dumps(self.key), encoding="utf-8")
        self.csv_path = self.audit / "ratings_template.csv"
        save_ratings(self.csv_path, self.ratings)
        values = {row["id"]: float(row["label"]) for row in tests}
        for method in analysis.MODEL_METHODS:
            (self.run / method).mkdir()
            save_jsonl(self.run / method / "test_scores.jsonl",
                       [{"id": identity, "score": score} for identity, score in values.items()])
        save_jsonl(self.run / "diagnostic_scores.jsonl",
                   [{"id": identity, "scores": {method: score for method in analysis.DIAGNOSTIC_METHODS}}
                    for identity, score in values.items()])

    def test_human_tie_uncertain_and_blank_are_excluded_and_csv_unchanged(self):
        for row, preference in zip(self.ratings, ("tie", "uncertain", "")):
            row["preference"] = preference
        save_ratings(self.csv_path, self.ratings)
        before = self.csv_path.read_bytes()
        result = analysis.analyze_run(self.run)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["overall"]["decisive_pairs"], 13)
        self.assertEqual(result["overall"]["weak_positive_preference"]["chosen"], 13)
        for item in result["overall"]["model_agreement"].values():
            self.assertEqual((item["agreement_points"], item["denominator"]), (13, 13))
            self.assertEqual((item["human_ties_excluded"], item["uncertain_excluded"], item["blank_excluded"]),
                             (1, 1, 1))
        self.assertEqual(self.csv_path.read_bytes(), before)
        self.assertEqual(result["provenance"]["listener_ids_as_submitted"], [""])
        self.assertIn("未填 1 對", analysis.render_markdown(result))

    def test_exact_model_tie_gets_half_and_near_tie_is_not_tie(self):
        method = analysis.MODEL_METHODS[0]
        path = self.run / method / "test_scores.jsonl"
        rows = analysis.read_jsonl(path)
        pair = self.key[0]
        negative_id = pair["A_id"] if pair["weak_positive_position"] == "B" else pair["B_id"]
        for row in rows:
            if row["id"] == negative_id:
                row["score"] = 1.0
        save_jsonl(path, rows)
        item = analysis.analyze_run(self.run)["overall"]["model_agreement"][method]
        self.assertEqual((item["agreement_points"], item["denominator"], item["exact_score_ties"]),
                         (15.5, 16, 1))
        self.assertEqual(analysis.compare_scores(1.0, 1.0 + 1e-12, "A")["agreement_points"], 0)

    def test_swapped_stimulus_columns_are_rejected(self):
        row = self.ratings[0]
        row["A"], row["B"] = row["B"], row["A"]
        save_ratings(self.csv_path, self.ratings)
        with self.assertRaisesRegex(ValueError, "CSV A filename"):
            analysis.analyze_run(self.run)

    def test_duplicate_pair_ids_are_rejected(self):
        self.ratings[1]["pair_id"] = self.ratings[0]["pair_id"]
        save_ratings(self.csv_path, self.ratings)
        with self.assertRaisesRegex(ValueError, "duplicate pair_id"):
            analysis.analyze_run(self.run)

    def test_invalid_preference_is_rejected(self):
        self.ratings[0]["preference"] = "yes"
        save_ratings(self.csv_path, self.ratings)
        with self.assertRaisesRegex(ValueError, "invalid preference"):
            analysis.analyze_run(self.run)

    def test_model_score_ids_must_match_test_manifest(self):
        path = self.run / analysis.MODEL_METHODS[0] / "test_scores.jsonl"
        rows = analysis.read_jsonl(path)
        rows[0]["id"] = "unrelated"
        save_jsonl(path, rows)
        with self.assertRaisesRegex(ValueError, "score row IDs differ"):
            analysis.analyze_run(self.run)

    def test_diagnostic_ids_must_match_manifest(self):
        path = self.run / "diagnostic_scores.jsonl"
        save_jsonl(path, analysis.read_jsonl(path)[:-1])
        with self.assertRaisesRegex(ValueError, "diagnostic row IDs differ"):
            analysis.analyze_run(self.run)

    def test_answer_key_order_and_missing_audio_are_rejected(self):
        self.key[0]["A_id"], self.key[0]["B_id"] = self.key[0]["B_id"], self.key[0]["A_id"]
        key_path = self.audit / "answer_key.json"
        key_path.write_text(json.dumps(self.key), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "answer key A_id"):
            analysis.analyze_run(self.run)
        self.key[0]["A_id"], self.key[0]["B_id"] = self.key[0]["B_id"], self.key[0]["A_id"]
        key_path.write_text(json.dumps(self.key), encoding="utf-8")
        (self.audit / self.ratings[0]["A"]).unlink()
        with self.assertRaisesRegex(ValueError, "missing stimulus"):
            analysis.analyze_run(self.run)


if __name__ == "__main__":
    unittest.main(verbosity=2)
