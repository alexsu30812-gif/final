"""Leakage and evidence-policy regressions for real Music4All training."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'research/2026-12-04/cross-era-module1/prototype'))
import seam_scorer as seam


class SourceSelectionTests(unittest.TestCase):
    def test_relaunch_refuses_to_overwrite_existing_training_summary(self):
        from music4all_training import train_run
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            summary = directory / 'summary.json'
            summary.write_text('{"preserve":"existing results"}', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                train_run(SimpleNamespace(out=directory))
            self.assertEqual(summary.read_text(encoding='utf-8'), '{"preserve":"existing results"}')

    def test_ambiguous_groups_are_excluded_and_selection_is_order_independent(self):
        from music4all_training import select_candidate_sources
        records = [dict(source_id='bad', leakage_block_id='blocked'),
                   dict(source_id='bad_derivative', leakage_block_id='blocked'),
                   dict(source_id='a1', leakage_block_id='a'),
                   dict(source_id='a2', leakage_block_id='a')]
        records += [dict(source_id=str(i), leakage_block_id='g'+str(i)) for i in range(20)]
        plan = select_candidate_sources(records, {'blocked'}, seed=31)
        self.assertEqual(len(plan), 21)
        self.assertEqual(len({r['leakage_block_id'] for r in plan}), 21)
        self.assertFalse(any(r['source_id'].startswith('bad') for r in plan))
        self.assertEqual(plan, select_candidate_sources(list(reversed(records)), {'blocked'}, seed=31))
        self.assertEqual({r['split'] for r in plan}, {'train', 'valid', 'test'})


class Music4AllPolicyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        p = Path(self.tmp.name) / 'feature.npz'
        np.savez(p, left=np.ones((4, 8)), right=np.ones((4, 8)), low=np.ones(6))
        self.rows = []
        for split, suffix in [('train', 'a'), ('valid', 'b'), ('test', 'c')]:
            self.rows.append(dict(id=suffix, split=split, source_ids=[suffix, suffix],
                artist_ids=[None, None], source_group_ids=['group_'+suffix]*2,
                artist_name_keys=['credit_'+suffix]*2, source_audio_sha256=[suffix*64]*2,
                anchor_id='anchor_'+suffix, content_id='content_'+suffix,
                production_view='clean', boundary_type='interior', domain='real',
                kind='natural', label=1, features=str(p), evidence='music4all_weak',
                feature_recipe='test_recipe', artist_identity_status='metadata_name_only'))

    def test_metadata_groups_are_not_reported_as_verified_artists(self):
        report = seam.audit(self.rows, split_policy='music4all_metadata_groups')
        self.assertEqual(report['split_claim'], 'metadata_name_and_known_audio_group_disjoint')
        self.assertEqual(report['artist_identity_status'], 'unknown')

    def test_shared_block_cannot_cross_splits(self):
        self.rows[1]['source_group_ids'] = ['group_a'] * 2
        with self.assertRaisesRegex(ValueError, 'cross-split leakage'):
            seam.audit(self.rows, split_policy='music4all_metadata_groups')

    def test_shared_artist_name_cannot_cross_splits(self):
        self.rows[1]['artist_name_keys'] = ['credit_a'] * 2
        with self.assertRaisesRegex(ValueError, 'cross-split leakage'):
            seam.audit(self.rows, split_policy='music4all_metadata_groups')

    def test_identical_audio_cannot_cross_splits_even_if_metadata_differs(self):
        self.rows[1]['source_audio_sha256'] = ['a'*64] * 2
        with self.assertRaisesRegex(ValueError, 'cross-split leakage'):
            seam.audit(self.rows, split_policy='music4all_metadata_groups')

    def test_missing_group_evidence_is_rejected(self):
        del self.rows[0]['source_group_ids']
        with self.assertRaisesRegex(ValueError, 'source_group_ids'):
            seam.audit(self.rows, split_policy='music4all_metadata_groups')

    def test_new_data_cannot_pass_as_verified_artist_disjoint(self):
        with self.assertRaises(ValueError):
            seam.audit(self.rows)

    def test_original_anonymous_pilot_still_requires_explicit_pilot_policy(self):
        row = copy.deepcopy(self.rows[0])
        row['evidence'] = 'real_audio_pilot'
        with self.assertRaisesRegex(ValueError, 'explicit clip_only_pilot'):
            seam.audit([row])


if __name__ == '__main__':
    unittest.main()
