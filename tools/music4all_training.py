"""Reproducible Music4All weak-label training with explicit metadata-group limits.

Use the existing audio venv for prepare and the cached-training venv for train.
Archive credentials are read from stdin, never arguments or output files.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone, timedelta
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PROTOTYPE = ROOT / 'research/2026-12-04/cross-era-module1/prototype'
sys.path.insert(0, str(PROTOTYPE))
POLICY = 'music4all_metadata_groups'
RECIPE = 'mert95m_12af_tf447_batch7_24k4s_fade25_low6_guard8_music4all_v1'


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def select_candidate_sources(records, blocked_groups, seed=31):
    """One source per known group; freeze each candidate's split before audio QC."""
    groups = defaultdict(list)
    for r in records:
        if r['leakage_block_id'] not in blocked_groups:
            groups[r['leakage_block_id']].append(r)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_train, n_valid = int(len(keys) * .75), int(len(keys) * .125)
    plan = []
    for i, key in enumerate(keys):
        choices = sorted(groups[key], key=lambda r: r['source_id'])
        picker = random.Random(str(seed) + ':' + key)
        row = dict(choices[picker.randrange(len(choices))])
        row['split'] = 'train' if i < n_train else 'valid' if i < n_train + n_valid else 'test'
        plan.append(row)
    return plan


def source_plan(base):
    blocks = base / 'leakage_blocks_20261206'
    index = {r['source_id']: r for r in read_jsonl(blocks / 'source_leakage_index.jsonl')}
    block_rows = read_jsonl(blocks / 'leakage_blocks.jsonl')
    blocked = {r['leakage_block_id'] for r in block_rows if len(r['artist_name_keys']) > 1}
    for r in read_jsonl(blocks / 'spotify_identity_review_queue.jsonl'):
        if r['crosses_existing_leakage_blocks']:
            blocked.update(r['leakage_block_ids'])
    for r in read_jsonl(blocks / 'exact_audio_metadata_review.jsonl'):
        blocked.update(index[i]['leakage_block_id'] for i in r['source_ids'])
    records = []
    for row in read_jsonl(base / 'sources.jsonl'):
        if row['language'] != 'en' or not row['artist_name_key']:
            continue
        year = row['release_year_metadata']
        if not isinstance(year, int) or not 1960 <= year <= 2029:
            continue
        records.append({**row, 'leakage_block_id': index[row['source_id']]['leakage_block_id']})
    plan = select_candidate_sources(records, blocked)
    return plan, {'excluded_known_groups': len(blocked), 'eligible_source_rows': len(records),
                  'candidate_groups': len(plan), 'candidate_split_counts': dict(Counter(r['split'] for r in plan)),
                  'source_catalog_sha256': file_sha(base / 'sources.jsonl'),
                  'source_group_index_sha256': file_sha(blocks / 'source_leakage_index.jsonl'),
                  'artist_claim': 'metadata names only; aliases and recording families not certified'}


_WORKER_ARCHIVE = None
_WORKER_PASSWORD = None
_WORKER_DIR = None


def init_worker(archive, password, work):
    global _WORKER_ARCHIVE, _WORKER_PASSWORD, _WORKER_DIR
    _WORKER_ARCHIVE = zipfile.ZipFile(archive)
    _WORKER_PASSWORD = password
    _WORKER_DIR = Path(work).resolve()
    import torch
    torch.set_num_threads(1)


def prepare_source(record):
    import librosa
    import numpy as np
    import soundfile as sf
    from run_real_pilot import prepare_clip
    source = record['source_id']
    wav = _WORKER_DIR / (source + '.wav')
    assert wav.resolve().parent == _WORKER_DIR
    try:
        raw = _WORKER_ARCHIVE.read(record['archive_audio_member'], pwd=_WORKER_PASSWORD)
        y, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
        duration = len(y) / sr
        if not np.isfinite(y).all() or duration < 29:
            raise ValueError('non-finite or short source audio')
        mono = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=24000)
        sf.write(wav, mono, 24000, subtype='FLOAT')
        clip = prepare_clip({'audio_path': str(wav), 'sample_id': source}, _WORKER_DIR)
        return {'accepted': True, 'record': record, 'clip': clip, 'mp3': raw,
                'audio_sha256': hashlib.sha256(raw).hexdigest(), 'native_sr': sr,
                'native_channels': y.shape[1], 'seconds': duration}
    except (ValueError, RuntimeError) as e:
        return {'accepted': False, 'source_id': source, 'split': record['split'],
                'reason': type(e).__name__ + ': ' + str(e)}
    finally:
        if wav.exists():
            wav.unlink()


def prepare(args):
    import importlib.metadata
    import numpy as np
    import torch
    from run_real_pilot import OfflineMert, PRODUCTION
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for this registered run')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    for d in ['features', 'sources', 'work']:
        (out / d).mkdir()
    free = shutil.disk_usage(out).free
    if free < 12 * 1024**3:
        raise RuntimeError('at least 12 GiB free disk required')
    quotas = {'train': args.sources * 3 // 4, 'valid': args.sources // 8, 'test': args.sources // 8}
    if sum(quotas.values()) != args.sources or min(quotas.values()) < 1:
        raise ValueError('source count must be a positive multiple of eight')
    plan, selection = source_plan(args.data.resolve())
    (out / 'candidate_sources.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in plan), encoding='utf-8')
    config = {'started_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'source_quotas': quotas, 'seeds': [7, 17, 27], 'epochs': args.epochs,
              'batch_groups': 32, 'feature_recipe': RECIPE, 'split_policy': POLICY,
              'mert_revision': args.model.name, 'selection': selection,
              'runtime': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'transformers', 'librosa', 'soundfile', 'scipy']},
              'gpu': torch.cuda.get_device_name(0), 'free_disk_bytes_before': free,
              'limitations': ['Metadata-name and known audio groups, not certified real-world artist identities.',
                             'Interior seams with natural/gap/half-beat weak labels, not human ratings.',
                             'Release metadata is not verified original-recording era.',
                             'No full-song or generated-continuation evaluation in this run.']}
    write_json(out / 'config.json', config)
    password = sys.stdin.readline().rstrip('\r\n').encode('utf-8')
    if not password:
        raise RuntimeError('archive credential must be supplied on stdin')
    torch.set_num_threads(2)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_MODULES_CACHE'] = str(ROOT / '.cache/hf_modules')
    encoder = OfflineMert(args.model.resolve(), 'cuda')
    begun = time.monotonic()
    accepted = Counter()
    rejected = []
    sources = []
    hashes = set()
    progress = {'status': 'extracting', 'accepted': dict(accepted), 'quotas': quotas, 'examples': 0}
    write_json(out / 'progress.json', progress)
    with (out / 'seams.jsonl').open('w', encoding='utf-8') as manifest:
        with ProcessPoolExecutor(max_workers=3, initializer=init_worker,
                initargs=(str(args.archive), password, str(out / 'work'))) as pool:
            for split, quota in quotas.items():
                candidates = [r for r in plan if r['split'] == split]
                for start in range(0, len(candidates), 36):
                    if accepted[split] >= quota:
                        break
                    for item in pool.map(prepare_source, candidates[start:start + 36], chunksize=1):
                        if accepted[split] >= quota:
                            continue
                        if not item['accepted']:
                            rejected.append(item)
                            continue
                        if item['audio_sha256'] in hashes:
                            rejected.append({'source_id': item['record']['source_id'], 'split': split, 'reason': 'duplicate full MP3 SHA-256'})
                            continue
                        record, clip = item['record'], item['clip']
                        source = record['source_id']
                        cases = clip['cases']
                        waveforms = [cases[0]['left']] + [c['right'] for c in cases]
                        with torch.inference_mode():
                            batch = encoder.processor(waveforms, sampling_rate=24000, padding=True, return_tensors='pt')
                            batch = {k: v.to('cuda') for k, v in batch.items()}
                            frames = encoder.model(**batch).last_hidden_state.cpu().numpy().astype('float16')
                        if frames.shape != (7, 299, 768) or not np.isfinite(frames).all():
                            raise RuntimeError('unexpected/non-finite MERT batch frames')
                        anchor = source + '_at_' + str(round(clip['seam_seconds'] * 24000))
                        for j, case in enumerate(cases):
                            identity = source + '_' + case['kind'] + '_' + case['view']
                            filename = 'features/' + identity + '.npz'
                            np.savez_compressed(out / filename, left=frames[0], right=frames[j + 1], low=case['low'])
                            row = {'id': identity, 'split': split, 'source_ids': [source]*2,
                                   'artist_ids': [None, None], 'artist_identity_status': 'metadata_name_only',
                                   'source_group_ids': [record['leakage_block_id']]*2,
                                   'artist_name_keys': [record['artist_name_key']]*2,
                                   'source_audio_sha256': [item['audio_sha256']]*2,
                                   'anchor_id': anchor, 'content_id': source + '_' + case['kind'],
                                   'production_view': case['view'], 'production_params': PRODUCTION[case['view']],
                                   'boundary_type': 'interior', 'domain': 'real', 'kind': case['kind'],
                                   'label': case['label'], 'label_origin': 'controlled_weak_label_not_human',
                                   'features': filename, 'evidence': 'music4all_weak', 'feature_recipe': RECIPE,
                                   'left_range_seconds': case['left_range_seconds'], 'right_range_seconds': case['right_range_seconds'],
                                   'low_details': case['details'], 'artifact_features': case['artifacts'].tolist(),
                                   'renderer': {'type': 'independent_cos2_fade_to_zero', 'milliseconds': 25, 'overlap': False}}
                            manifest.write(json.dumps(row, ensure_ascii=False) + '\n')
                        manifest.flush()
                        (out / 'sources' / (source + '.mp3')).write_bytes(item['mp3'])
                        sources.append({**record, 'audio_sha256': item['audio_sha256'],
                                        'native_sample_rate': item['native_sr'], 'native_channels': item['native_channels'],
                                        'seconds': item['seconds'], 'seam_seconds': clip['seam_seconds'], 'source_grid': clip['source_grid'],
                                        'natural_gap_raw_cosine': clip['natural_gap_raw_cosine']})
                        hashes.add(item['audio_sha256'])
                        accepted[split] += 1
                        elapsed = time.monotonic() - begun
                        progress.update(accepted=dict(accepted), examples=len(sources)*6, rejected=len(rejected),
                                        elapsed_seconds=elapsed, seconds_per_source=elapsed/len(sources))
                        write_json(out / 'progress.json', progress)
                        if len(sources) % 8 == 0 or accepted[split] == quota:
                            write_json(out / 'selected_sources.json', sources)
                            write_json(out / 'rejections.json', rejected)
                            print('EXTRACT ' + json.dumps(progress), flush=True)
                if accepted[split] != quota:
                    raise RuntimeError('insufficient accepted sources in frozen ' + split + ' candidate pool; gates not relaxed')
    write_json(out / 'selected_sources.json', sources)
    write_json(out / 'rejections.json', rejected)
    progress.update(status='prepared', feature_bytes=sum(p.stat().st_size for p in (out / 'features').glob('*.npz')),
                    manifest_sha256=file_sha(out / 'seams.jsonl'))
    write_json(out / 'progress.json', progress)
    del encoder
    torch.cuda.empty_cache()
    if args.train_python:
        subprocess.run([str(args.train_python), '-X', 'utf8', str(Path(__file__).resolve()),
                        'train', '--out', str(out)], check=True, stdin=subprocess.DEVNULL)


def train_run(args):
    out = args.out.resolve()
    if (out / 'summary.json').exists():
        raise FileExistsError('training results already exist; refuse to overwrite summary or checkpoints')
    import numpy as np
    import torch
    import seam_scorer as seam
    config = json.loads((out / 'config.json').read_text(encoding='utf-8'))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.set_num_threads(2)
    original_load = seam.load_features
    @functools.lru_cache(maxsize=4096)
    def cached_features(path):
        return original_load({'features': path, 'id': path})
    seam.load_features = lambda row: cached_features(row['features'])
    manifest = out / 'seams.jsonl'
    rows = seam.read_manifest(manifest)
    audited = seam.audit(rows, split_policy=POLICY)
    write_json(out / 'data_audit.json', audited)
    systems = [('mean_mlp_low', 'mean_mlp', 64, True), ('mean_mlp_capacity_low', 'mean_mlp', 108, True),
               ('cross_attention_low', 'cross_attention', 64, True), ('mean_mlp_no_low', 'mean_mlp', 64, False)]
    summary = {'status': 'training', 'models': {}, 'manifest_sha256': file_sha(manifest),
               'run_kind': 'music4all_group_training', 'data_audit': audited,
               'source_counts': config['source_quotas'], 'seeds': config['seeds'],
               'epochs': config['epochs'], 'batch_groups': config['batch_groups'], 'limitations': config['limitations']}
    write_json(out / 'summary.json', summary)
    begun = time.monotonic()
    for name, architecture, width, use_low in systems:
        for seed in config['seeds']:
            identity = name + '_s' + str(seed)
            progress = {'status': 'training', 'current_model': identity, 'finished_models': len(summary['models']),
                        'total_models': len(systems)*len(config['seeds']), 'elapsed_seconds': time.monotonic()-begun}
            write_json(out / 'progress.json', progress)
            print('TRAIN_START ' + json.dumps(progress), flush=True)
            started = time.monotonic()
            report = seam.train(manifest, out / identity, architecture=architecture, width=width,
                                use_low=use_low, seed=seed, epochs=config['epochs'], device='cuda',
                                batch_groups=config['batch_groups'], invariance_weight=.2, split_policy=POLICY)
            summary['models'][identity] = {'seconds': time.monotonic()-started, 'seed': seed,
                                         'best_epoch': report['best_epoch'], 'parameters': report['parameters'],
                                         'test': report['test'], 'runtime': report['runtime']}
            checkpoint = out / identity / 'checkpoint.pt'
            prediction_path = out / identity / 'test_scores_reloaded.jsonl'
            test_manifest = out / 'test_seams.jsonl'
            if not test_manifest.exists():
                raw = [r for r in read_jsonl(manifest) if r['split'] == 'test']
                test_manifest.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in raw), encoding='utf-8')
            predicted = seam.score_manifest(checkpoint, test_manifest, prediction_path, device='cuda')
            saved = read_jsonl(out / identity / 'test_scores.jsonl')
            error = max(abs(a['score']-b) for a,b in zip(saved, predicted))
            if len(saved)!=len(predicted) or not np.isfinite(predicted).all() or error>1e-6:
                raise RuntimeError('checkpoint reload prediction mismatch')
            summary['models'][identity]['reload_max_abs_error'] = error
            write_json(out / 'summary.json', summary)
            print('TRAIN_DONE '+identity+' '+json.dumps(summary['models'][identity]), flush=True)
    aggregate = {}
    for name, _, _, _ in systems:
        runs = [summary['models'][name+'_s'+str(s)] for s in config['seeds']]
        rates = [r['test']['matched_pair_accuracy'] for r in runs]
        aggregate[name] = {'matched_pair_accuracy_seeds': rates, 'mean': float(np.mean(rates)),
                           'sample_std': float(np.std(rates, ddof=1))}
    summary.update(status='completed', aggregate=aggregate, training_seconds=time.monotonic()-begun)
    write_json(out / 'summary.json', summary)
    write_json(out / 'progress.json', {'status': 'completed', 'finished_models': len(summary['models']),
                                     'training_seconds': summary['training_seconds']})
    print('TRAINING_COMPLETE '+json.dumps(aggregate), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'train'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--sources', type=int, default=512)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--train-python', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        if not all([args.data, args.archive, args.model]):
            parser.error('prepare needs --data, --archive and --model')
        prepare(args)
    else:
        train_run(args)


if __name__ == '__main__':
    main()
