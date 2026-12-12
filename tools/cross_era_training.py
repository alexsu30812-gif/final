"""Cross-era seam scorer: negatives a-d of the research plan, with an ageing control.

Every anchor (one recording, one point) gives six seams, each in two views:
  natural                the recording goes on                                       label 1
  a_beats, a_half        same recording, 5 or 7 beats later / half a beat late       label 0
  b_same_era             another recording of the same era, on its beat              label 0
  c_cross_era            another recording of the other era, on its beat             label 0
  d_loud, d_skip, d_fade one of three defects on the natural seam (in turn)          label 0
The point: half of the anchors take the beat where the recording itself changes most between the
sides ("boundary", like a verse running into a chorus), half a steady one ("interior"); half of each
sit on the beat, half anywhere in it, because the songs' splices sit in vocal gaps, not on beats.
(v1 had only beats near 12 s, and skips of 8 beats, two whole bars, which often join well.)
Views: clean, and aged (one side, left or right per anchor, put through a random "old production"
chain; same parameters for all six seams, label unchanged). So a timbre gap alone is not evidence of
a bad seam. The test split adds natural seams with both sides aged: scoring those above one aged side
means rewarding a new part for sounding as old as the sample. Partners for b and c come from the same
split and kind of point, within 6 % in tempo and of the same genre family where the pool allows, then
by chroma; they start at the same place in the beat, and their level is set to the natural right side's, so loudness does not tell them apart.
d_loud: right side +-3-8 dB. d_skip: 80-250 ms missing before the seam. d_fade: the left side's last
1.5-2 s fade to -30 dB. The plan's "10 ms hard cut" is left out: between adjacent samples of one
recording a cut changes nothing.

MERT reads each seam two ways: the sides apart, as the plan draws it, and both sides in one 8 s pass.
Apart, its input scaling removes each side's level and it never hears the join: no v2 model noticed a
3-8 dB jump (AUC 0.50). In one pass a linear probe on 191 recordings of the 512-source run did better
with every layer tried (4 6 8 10 12; loudness jumps 0.50 -> 0.73-0.86), layer 4 best, the last layer
worst (check_joint_encoding.py in that pilot's folder). So layer 4, frames averaged in pairs, and nine
level features next to the six old ones: the right side's level against the left's over 0.4, 1.5 and
3.9 s, these without sign, and the old level, centroid and tempo differences without sign.

Steps (project audio environment ../final/.venv for all):
  select   freeze sources (era, decade, genre family, one per known group, unused groups only; modern ones
           only from artists without a release before 2005 and without old-decade tags, since reissues
           carry the reissue year; the artists of the rated English pilot left out)
  extract  decode them from the encrypted archive; asks for the password in the terminal, never stores it
  smoke    instead of select+extract: --per-era recordings per era already extracted for the 512-source run
  build    seams, low/MFCC features, frozen MERT frames
  train    models x seeds, baselines, report.json
Weak labels, not human ratings. Release year is metadata, not the recording year.
"""
import argparse
import functools
import getpass
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'research/2026-12-04/cross-era-module1/prototype')]
DATA = ROOT / 'data/local/music4all'
PREVIOUS = ROOT / 'outputs/music4all_training_512_20261206'
MERT = ROOT.parent / 'final/checkpoints/hf-hub/models--m-a-p--MERT-v1-95M/snapshots/12af15fef9d0ac838c3f475bfbbf26d2060dd4f5'
SR, SIDE, CONTEXT = 24000, 4, 8
GENRES = re.compile(r'pop|rock|soul|r&b|rnb|folk|country|singer-songwriter|new wave', re.I)
QUOTAS = {'train': {1960: 36, 1970: 96, 1980: 108, 1990: 144, 2010: 384},
          'valid': {1960: 6, 1970: 16, 1980: 18, 1990: 24, 2010: 64},
          'test': {1960: 12, 1970: 32, 1980: 36, 1990: 48, 2010: 128}}
SPARE = 1.25
OLD_TAGS = re.compile(r'\b(50s|60s|70s|80s|90s|19[5-9]0s|oldies|classic rock)\b', re.I)
RATED_ARTISTS = {'linkin park', 'paramore'}
FAMILIES = [('rock', r'rock|new wave|punk|metal'), ('soul', r'soul|r&b|rnb'), ('folk', r'folk|country|singer'), ('pop', r'pop')]
DEFECTS = ['d_loud', 'd_skip', 'd_fade']
RECIPE = 'cross_era_v3_mert95m_12af_layer4_24k4s_fade25_low15_mfcc20'
LAYER, FRAMES = 4, 149  # per 4 s side, after averaging pairs


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def rng_for(*key):
    return np.random.default_rng(int(hashlib.sha256(':'.join(map(str, key)).encode()).hexdigest()[:15], 16))


def cell(year):
    if 1960 <= year <= 1999:
        return year // 10 * 10
    return 2010 if 2010 <= year <= 2029 else None


def era(c):
    return 'modern' if c == 2010 else 'old'


def family(genres):
    return next((name for name, p in FAMILIES if re.search(p, (genres or '').split(',')[0], re.I)), 'other')


def first_years(records, index):
    """Earliest release year per known group, over the whole catalogue."""
    out = {}
    for r in records:
        if isinstance(r['release_year_metadata'], int) and r['release_year_metadata'] > 1900:
            out[index[r['source_id']]] = min(out.get(index[r['source_id']], 9999), r['release_year_metadata'])
    return out


def truly_modern(r, first):
    return first >= 2005 and not OLD_TAGS.search(r['tags'] or '')


def select(args):
    import music4all_training as m
    args.out.mkdir(parents=True, exist_ok=False)
    plan, info = m.source_plan(DATA)
    split = {r['leakage_block_id']: r['split'] for r in plan}
    index = {r['source_id']: r['leakage_block_id'] for r in m.read_jsonl(DATA / 'leakage_blocks_20261206/source_leakage_index.jsonl')}
    used = {r['leakage_block_id'] for r in read_json(PREVIOUS / 'selected_sources.json')}
    pilot = (DATA / 'english_length_sources_20261207/SOURCE_PREPARATION.json').read_text(encoding='utf-8')
    used |= {b for s, b in index.items() if s in pilot}
    pools, records = defaultdict(list), m.read_jsonl(DATA / 'sources.jsonl')
    first = first_years(records, index)
    for r in records:
        block, year = index[r['source_id']], r['release_year_metadata']
        if (r['language'] != 'en' or not r['artist_name_key'] or block not in split or block in used
                or not isinstance(year, int) or cell(year) is None or not GENRES.search((r['genres'] or '').split(',')[0])
                or r['artist_name_key'] in RATED_ARTISTS or cell(year) == 2010 and not truly_modern(r, first[block])):
            continue
        pools[split[block], cell(year)].append({**{k: r[k] for k in ('source_id', 'archive_audio_member', 'artist_name_key', 'song', 'genres')},
                                               'year': year, 'cell': cell(year), 'group': block, 'split': split[block]})
    taken, chosen = set(), []
    for s, cells in QUOTAS.items():
        for c, quota in cells.items():  # scarce decades first
            rows = sorted(pools[s, c], key=lambda r: r['source_id'])
            random.Random(f'31:{s}:{c}').shuffle(rows)
            picked = []
            for r in rows:
                if len(picked) < int(quota * SPARE) and r['group'] not in taken:
                    taken.add(r['group'])
                    picked.append(r)
            if len(picked) < quota:
                raise RuntimeError(f'{s} {c}: {len(picked)} sources for a quota of {quota}')
            chosen += picked
    write_json(args.out / 'config.json', dict(quotas=QUOTAS, excluded_used_groups=len(used), selection=info, recipe=RECIPE))
    write_json(args.out / 'candidates.json', chosen)
    print('selected', Counter((r['split'], r['cell']) for r in chosen))


def to_clip(raw):
    """(24 kHz mono, beat grid) of an encoded recording, or ValueError."""
    import audio_features as audio
    import librosa
    import soundfile as sf
    y, sr = sf.read(io.BytesIO(raw), dtype='float32', always_2d=True)
    if not np.isfinite(y).all() or len(y) / sr < 29:
        raise ValueError('non-finite or short')
    y = librosa.resample(y.mean(axis=1), orig_sr=sr, target_sr=SR)
    grid = audio.estimate_grid(y)
    beats, period = np.asarray(grid['beats_seconds']), grid['period']
    beats = beats[(beats >= CONTEXT + .3) & (beats + 8 * period + CONTEXT <= len(y) / SR)]  # up to a beat of phase and 7 beats of skip
    if len(beats) < 4:
        raise ValueError('not enough context around the seam')
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=480, n_mels=40))
    tone = 10 * librosa.feature.chroma_stft(y=y, sr=SR, n_fft=2048, hop_length=480, tuning=0.0)
    x = np.concatenate([mel, tone])
    side = lambda a, b: x[:, round(a * 50):round(b * 50)].mean(axis=1)  # noqa: E731
    change = np.array([np.sqrt(np.mean((side(b, b + SIDE) - side(b - SIDE, b)) ** 2)) for b in beats])
    steady = beats[change <= np.median(change)]
    g = rng_for('point', hashlib.sha256(raw).hexdigest())
    top, calm = int(np.argmax(change)), int(g.integers(len(steady)))
    return y, dict(period=period, points=dict(boundary=float(beats[top]), interior=float(steady[calm])),
                   change=dict(boundary=float(change[top]), interior=float(change[beats == steady[calm]][0])))


_ZIP = None


def open_zip(archive, password):
    global _ZIP
    _ZIP = zipfile.ZipFile(archive), password


def extract_one(job):
    row, clips = job
    try:
        raw = _ZIP[0].read(row['archive_audio_member'], pwd=_ZIP[1]) if 'local_mp3' not in row else Path(row['local_mp3']).read_bytes()
        y, grid = to_clip(raw)
    except ValueError as e:
        return dict(row, rejected=str(e))
    np.save(Path(clips) / f"{row['source_id']}.npy", y)
    return dict(row, sha256=hashlib.sha256(raw).hexdigest(), **grid)


def run_extract(args, rows, pool):
    clips = args.out / 'clips'
    clips.mkdir(exist_ok=True)
    done, hashes = [], set()
    for k, r in enumerate(pool.map(extract_one, [(r, str(clips)) for r in rows], chunksize=4), 1):
        if 'rejected' not in r:
            if r['sha256'] in hashes:
                r['rejected'] = 'duplicate audio'
            hashes.add(r['sha256'])
        done.append(r)
        if k % 100 == 0:
            print(f'{k}/{len(rows)}', flush=True)
    write_json(args.out / 'sources.json', done)
    print('decoded', sum('rejected' not in r for r in done), 'rejected', Counter(r['rejected'][:40] for r in done if 'rejected' in r))


def extract(args):
    rows = read_json(args.out / 'candidates.json')
    password = getpass.getpass('Music4All archive password (not shown, not stored): ').encode()
    with zipfile.ZipFile(args.archive) as z:
        try:
            z.read(rows[0]['archive_audio_member'], pwd=password)
        except RuntimeError as e:
            raise SystemExit(f'Cannot open the archive: {e}')
    with ProcessPoolExecutor(args.workers, initializer=open_zip, initargs=(str(args.archive), password)) as pool:
        run_extract(args, rows, pool)


def smoke(args):
    import music4all_training as m
    args.out.mkdir(parents=True, exist_ok=False)
    index = {r['source_id']: r['leakage_block_id'] for r in m.read_jsonl(DATA / 'leakage_blocks_20261206/source_leakage_index.jsonl')}
    first = first_years(m.read_jsonl(DATA / 'sources.jsonl'), index)
    n, rows, taken = args.per_era, [], Counter()
    valid, test = max(2, n // 8), max(2, n * 3 // 10)
    for r in read_json(PREVIOUS / 'selected_sources.json'):
        c = cell(r['release_year_metadata'])
        if c is None or taken[era(c)] == n or c == 2010 and not truly_modern(r, first[r['leakage_block_id']]):
            continue
        k = taken[era(c)]
        taken[era(c)] += 1
        rows.append(dict(source_id=r['source_id'], artist_name_key=r['artist_name_key'], song=r['song'], genres=r['genres'], year=r['release_year_metadata'],
                         cell=c, group=r['leakage_block_id'], split='valid' if k < valid else 'test' if k < valid + test else 'train',
                         local_mp3=str(PREVIOUS / 'sources' / f"{r['source_id']}.mp3")))
    print('local recordings', dict(taken))
    write_json(args.out / 'config.json', dict(smoke=True, recipe=RECIPE, note='recordings of the 512-source run, already looked at; engineering check only'))
    with ProcessPoolExecutor(args.workers) as pool:
        run_extract(args, rows, pool)


def age(y, p):
    """Old-production chain on a whole clip: band limits, shelves, compression, noise; level kept."""
    import pedalboard as pb
    from scipy import signal
    rms = np.sqrt(np.mean(y ** 2))
    x = y * (.1 / rms)
    x = pb.Pedalboard([pb.HighpassFilter(p['highpass_hz']), pb.LowShelfFilter(200, p['low_shelf_db']), pb.HighShelfFilter(3000, p['high_shelf_db']),
                       pb.Compressor(threshold_db=-22, ratio=p['ratio'], attack_ms=10, release_ms=150)])(x.astype(np.float32), SR)
    x = signal.sosfilt(signal.butter(4, p['lowpass_hz'], fs=SR, output='sos'), x)
    noise = signal.lfilter([1], [1, -.9], np.random.default_rng(p['noise_seed']).standard_normal(len(x)))
    x = x / np.sqrt(np.mean(x ** 2)) + noise / noise.std() * 10 ** (-p['snr_db'] / 20)
    return (x * rms / np.sqrt(np.mean(x ** 2))).astype(np.float32)


def age_params(source):
    g = rng_for('age', source)
    return dict(side=str(g.choice(['left', 'right'])), lowpass_hz=float(g.uniform(4500, 10000)), highpass_hz=float(g.uniform(40, 120)),
                low_shelf_db=float(g.uniform(-4, 2)), high_shelf_db=float(g.uniform(-6, 0)), ratio=float(g.uniform(1.5, 3)),
                snr_db=float(g.uniform(35, 55)), noise_seed=int(g.integers(2 ** 31)))


def clip_chroma(job):
    import librosa
    r, clips, spot = job
    k = round(r['points'][spot] * SR)
    y = np.load(Path(clips) / f"{r['source_id']}.npy")[k:k + SIDE * SR]
    v = librosa.feature.chroma_stft(y=y, sr=SR, n_fft=2048, hop_length=512, tuning=0.0, norm=None).mean(axis=1)
    return v / max(np.linalg.norm(v), 1e-9)


def partners(rows, spots, chromas):
    """Per anchor, the b and c partner: same split, another group, tempo within 6 % (else the nearest), same genre family if any is left,
    then chroma at the anchor's kind of point; each at most 3 times per role."""
    uses, out = Counter(), {}
    for i in sorted(range(len(rows)), key=lambda i: hashlib.sha256(rows[i]['source_id'].encode()).hexdigest()):
        a = rows[i]
        for kind in ('b_same_era', 'c_cross_era'):
            options = [j for j, r in enumerate(rows) if r['split'] == a['split'] and r['group'] != a['group']
                       and (era(r['cell']) == era(a['cell'])) == (kind == 'b_same_era')]
            free = [j for j in options if uses[kind, j] < 3] or options
            gap = {j: abs(rows[j]['period'] / a['period'] - 1) for j in free}
            near = [j for j in free if gap[j] <= .06] or sorted(free, key=gap.get)[:1]
            near = [j for j in near if family(rows[j]['genres']) == family(a['genres'])] or near
            like = {j: float(chromas[spots[i]][i] @ chromas[spots[i]][j]) for j in near}
            j = max(near, key=like.get)
            uses[kind, j] += 1
            out[i, kind] = dict(j=j, tempo_gap=gap[j], chroma=like[j], same_family=family(rows[j]['genres']) == family(a['genres']))
    return out


def with_levels(low, left, right):
    """The six low features plus level differences; 25 ms next to the seam (the render's fade) left out."""
    edge, jumps = round(.025 * SR), []
    for seconds in (.4, 1.5, 3.9):
        n = round(seconds * SR)
        a, b = left[-edge - n:-edge], right[edge:edge + n]
        jumps.append(10 * np.log10((np.mean(b ** 2) + 1e-10) / (np.mean(a ** 2) + 1e-10)))
    return [float(x) for x in [*low, *jumps, *np.abs(jumps), abs(low[0]), abs(low[1]), abs(low[4])]]


class Encoder:
    def __init__(self):
        os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_MODULES_CACHE=str(ROOT / '.cache/hf_modules'))
        from transformers import AutoModel, Wav2Vec2FeatureExtractor
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(str(MERT), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(MERT), trust_remote_code=True, local_files_only=True).eval().cuda()

    def hidden(self, waves):
        import torch
        with torch.inference_mode():
            batch = self.processor(list(waves), sampling_rate=SR, return_tensors='pt')
            return self.model(**{k: v.cuda() for k, v in batch.items()}, output_hidden_states=True).hidden_states[LAYER]

    def pack(self, h):  # [N, T, 768] -> [N, FRAMES, 768], float16
        h = h[:, :2 * FRAMES].reshape(len(h), FRAMES, 2, 768).mean(2).half().cpu().numpy()
        if not np.isfinite(h).all():
            raise RuntimeError('non-finite MERT frames')
        return h

    def apart(self, waves):
        return self.pack(self.hidden(waves))

    def joint(self, lefts, rights):
        """[N, 2 * FRAMES, 768]: the two sides of one 8 s pass."""
        h = self.hidden(np.concatenate([lefts, rights], axis=1))
        t = h.shape[1] // 2
        return np.concatenate([self.pack(h[:, t - 2 * FRAMES:t]), self.pack(h[:, -2 * FRAMES - h.shape[1] % 2:])], axis=1)


def seams(job):
    """All 12 seams of one anchor: rows and their rendered sides (deduplicated)."""
    import audio_features as audio
    import librosa
    a, partner, defect, spot, on_beat, clips = job
    load = functools.lru_cache(lambda s: np.load(Path(clips) / f'{s}.npy'))
    params, g = age_params(a['source_id']), rng_for('defect', a['source_id'])
    loud, skip, fade = float(g.choice([-1, 1]) * g.uniform(3, 8)), float(g.uniform(.08, .25)), float(g.uniform(1.5, 2))
    aged = functools.lru_cache(lambda s: age(load(s), params))
    place = rng_for('place', a['source_id'])
    phase, skipped = 0.0 if on_beat else float(place.uniform(.1, .9)), int(place.choice([5, 7]))
    start_of = lambda r: r['points'][spot] + phase * r['period']  # noqa: E731
    point, period = start_of(a), a['period']
    waves, keys, rows = [], {}, []

    def store(y):
        h = hashlib.sha1(y.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(y)
        return keys[h]

    def cut(signal, t):
        k = round(t * SR)
        return signal[k:k + CONTEXT * SR]
    try:
        for view in ('clean', 'aged', 'both') if a['split'] == 'test' else ('clean', 'aged'):
            left_of = aged if view == 'both' or view == 'aged' and params['side'] == 'left' else load
            right_of = aged if view == 'both' or view == 'aged' and params['side'] == 'right' else load
            before, after = left_of(a['source_id']), right_of(a['source_id'])
            end = round(point * SR)
            natural = cut(after, point)
            target = np.sqrt(np.mean(natural[:SIDE * SR] ** 2))
            for kind in ('natural',) if view == 'both' else ('natural', 'a_beats', 'a_half', 'b_same_era', 'c_cross_era', defect):
                lc, rc = before[end - CONTEXT * SR:end], natural
                if kind == 'a_beats':
                    rc = cut(after, point + skipped * period)
                elif kind == 'a_half':
                    rc = cut(after, point + period / 2)
                elif kind in partner:
                    rc = cut(right_of(partner[kind]['source_id']), start_of(partner[kind]))
                    rc = rc * (target / np.sqrt(np.mean(rc[:SIDE * SR] ** 2)))
                elif kind == 'd_loud':
                    rc = rc * 10 ** (loud / 20)
                elif kind == 'd_skip':
                    k = end - round(skip * SR)
                    lc = before[k - CONTEXT * SR:k]
                elif kind == 'd_fade':
                    n, lc = round(fade * SR), lc.copy()
                    lc[-n:] *= 10 ** (np.linspace(0, -30, n) / 20)
                if len(lc) < CONTEXT * SR or len(rc) < CONTEXT * SR:
                    raise ValueError('short context')
                left, right = audio.render_sides(lc[-SIDE * SR:], rc[:SIDE * SR])
                low, _ = audio.low_features(left, right, lc, rc)
                rows.append(dict(id=f"{a['source_id']}_{kind}_{view}", split=a['split'], anchor_id=a['source_id'], content_id=f"{a['source_id']}_{kind}",
                                 production_view=view, kind=kind, label=int(kind == 'natural'), boundary_type=spot, domain='real', on_beat=on_beat,
                                 era=era(a['cell']), cell=a['cell'], aged_side=params['side'], partner=partner.get(kind, {}).get('source_id'),
                                 left=store(left), right=store(right), low=with_levels(low, left, right), artifact=audio.artifact_features(left, right).tolist()))
    except ValueError as e:
        return dict(source_id=a['source_id'], rejected=str(e))
    mfcc = [librosa.feature.mfcc(y=w, sr=SR, n_mfcc=20).mean(axis=1) for w in waves]
    return dict(source_id=a['source_id'], rows=rows, waves=np.stack(waves), mfcc=np.stack(mfcc).astype(np.float32),
                defects=dict(loud_db=loud, skip_s=skip, fade_s=fade, skipped_beats=skipped, phase=phase), age=params)


def build(args):
    if (args.out / 'seams.json').exists():
        raise SystemExit('seams.json exists; refusing to overwrite')
    begun, clips = time.monotonic(), str(args.out / 'clips')
    is_smoke = read_json(args.out / 'config.json').get('smoke')
    sources = [r for r in read_json(args.out / 'sources.json') if 'rejected' not in r]
    encoder = Encoder()
    rated = rated_seams(encoder)
    np.savez(args.out / 'rated.npz', **rated)
    counts, rows, rejected, offset, mfcc, meta = Counter(), [], [], 0, [], {}
    with ProcessPoolExecutor(args.workers) as pool, open(args.out / 'frames.f16', 'wb') as frames, open(args.out / 'joint.f16', 'wb') as joint:
        seen, turns = Counter(), []
        for r in sources:  # defect, kind of point and beat position rotate within split and era: all 12 combinations in turn
            turns.append(seen[r['split'], era(r['cell'])])
            seen[r['split'], era(r['cell'])] += 1
        spots = ['boundary' if t // 3 % 2 else 'interior' for t in turns]
        match = partners(sources, spots, {s: list(pool.map(clip_chroma, [(r, clips, s) for r in sources], chunksize=8)) for s in ('boundary', 'interior')})
        jobs = []
        for i, r in enumerate(sources):
            jobs.append((r, {k: dict(sources[match[i, k]['j']], **match[i, k]) for k in ('b_same_era', 'c_cross_era')},
                         DEFECTS[turns[i] % 3], spots[i], turns[i] // 6 % 2 == 0, clips))
        for lo in range(0, len(jobs), 64):  # bounded memory
            chunk = jobs[lo:lo + 64]
            for (a, partner, *_), item in zip(chunk, pool.map(seams, chunk)):
                if 'rejected' in item:
                    rejected.append(item)
                    continue
                if not is_smoke and counts[a['split'], a['cell']] >= QUOTAS[a['split']][a['cell']]:
                    continue
                counts[a['split'], a['cell']] += 1
                f = encoder.apart(item['waves'])
                f.tofile(frames)
                encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                mfcc.append(item['mfcc'])
                rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                offset += len(f)
                meta[a['source_id']] = dict(defects=item['defects'], age=item['age'],
                                            partners={k: {x: p[x] for x in ('source_id', 'tempo_gap', 'chroma', 'same_family')} for k, p in partner.items()})
            print(f'anchors {len(meta)} of {min(lo + 64, len(jobs))} tried, {time.monotonic() - begun:.0f} s', flush=True)
    if not is_smoke:
        short = {f'{s} {c}': (counts[s, c], q) for s, cells in QUOTAS.items() for c, q in cells.items() if counts[s, c] < q}
        if short:
            print('QUOTA NOT MET (accepted, wanted):', short, flush=True)
    np.save(args.out / 'mfcc.npy', np.concatenate(mfcc))
    write_json(args.out / 'anchors.json', meta)
    write_json(args.out / 'rejected.json', rejected)
    owner, group = {}, {r['source_id']: r['group'] for r in sources}
    for r in rows:  # no known group on two sides of a split
        for s in (r['anchor_id'], r['partner']):
            if s and owner.setdefault(group[s], r['split']) != r['split']:
                raise RuntimeError(f'group of {s} crosses splits')
    write_json(args.out / 'seams.json', rows)
    for k in ('b_same_era', 'c_cross_era'):
        p = [m['partners'][k] for m in meta.values()]
        print(k, f"tempo within 6 %: {np.mean([x['tempo_gap'] <= .06 for x in p]):.2f}, same family {np.mean([x['same_family'] for x in p]):.2f}, "
              f"median chroma similarity {np.median([x['chroma'] for x in p]):.3f}")
    print(dict(anchors=len(meta), rows=len(rows), rejected=[r['rejected'][:60] for r in rejected][:8], n_rejected=len(rejected), unique_sides=offset,
               frames_gb=round((offset + 2 * len(rows)) * FRAMES * 768 * 2 / 1e9, 2), seconds=round(time.monotonic() - begun)))
    print(dict(Counter(f"{r['split']} {r['kind']}" for r in rows)))


SYSTEMS = {'mfcc_mlp': dict(arch='mfcc'),
           'apart_mlp': dict(arch='mean_mlp', width=108, input='apart'), 'apart_attention': dict(arch='cross_attention', width=64, input='apart'),
           'joint_mlp': dict(arch='mean_mlp', width=108, input='joint'), 'joint_attention': dict(arch='cross_attention', width=64, input='joint'),
           'joint_attention_no_aged': dict(arch='cross_attention', width=64, input='joint', clean_only=True)}
MAIN = 'joint_attention'


def rated_seams(encoder):
    """The 16 generated seams of the English listening pack with one listener's clear A/B choices: only ever scored, never trained or tuned on."""
    import audio_features as audio
    import librosa
    pack = ROOT / 'outputs/english_blind_pilot_20261206'
    lines = lambda p: [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]  # noqa: E731
    table, waves, low = lines(pack / 'candidate_features.jsonl'), [], []
    for r in table:
        y, _ = librosa.load(pack / f"candidates/{r['candidate_id']}.wav", sr=SR, mono=True)
        k = round(r['seam_seconds'] * SR)
        y = y * r['pool_gain']
        left, right = audio.render_sides(y[k - SIDE * SR:k], y[k:k + SIDE * SR])
        low.append(with_levels(audio.low_features(left, right, y[k - CONTEXT * SR:k], y[k:k + CONTEXT * SR])[0], left, right))
        waves += [left, right]
    waves = np.stack(waves)
    answers = [r for r in lines(next(pack.glob('human_ratings_*')) / 'interpreted_ratings.jsonl') if r['interpreted_preference'] in ('A', 'B')]
    at = {(r['candidate_id'], r['boundary']): i for i, r in enumerate(table)}
    pairs = [(at[r['preferred_candidate'], r['boundary']],
              at[r['candidate_b' if r['preferred_candidate'] == r['candidate_a'] else 'candidate_a'], r['boundary']]) for r in answers]
    return dict(frames=encoder.apart(waves), joint=encoder.joint(waves[::2], waves[1::2]), low=np.array(low, dtype=np.float32), pairs=np.array(pairs),
                mfcc=np.stack([librosa.feature.mfcc(y=w, sr=SR, n_mfcc=20).mean(axis=1) for w in waves]).astype(np.float32))


def train(args):
    import seam_scorer as seam
    import torch
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    if (args.out / 'report.json').exists():
        raise SystemExit('report.json exists; refusing to overwrite')
    rows = read_json(args.out / 'seams.json')
    seam.LOW_NAMES = list(range(len(rows[0]['low'])))  # the scorer sizes its head by this list
    extra = np.load(args.out / 'rated.npz')
    pairs = extra['pairs']
    read = lambda name, t: np.fromfile(args.out / name, dtype=np.float16).reshape(-1, t, 768)  # noqa: E731
    frames, rated = read('frames.f16', FRAMES), list(range(len(rows), len(rows) + len(extra['low'])))
    n_sides = len(frames)
    frames = torch.from_numpy(np.concatenate([frames, extra['frames']])).cuda()
    joint = torch.from_numpy(np.concatenate([read('joint.f16', 2 * FRAMES), extra['joint']])).cuda()
    mfcc = torch.from_numpy(np.concatenate([np.load(args.out / 'mfcc.npy'), extra['mfcc']])).cuda()
    low = torch.tensor(np.concatenate([np.array([r['low'] for r in rows], dtype=np.float32), extra['low']])).cuda()
    left, right = (torch.tensor([r[k] for r in rows] + [n_sides + 2 * i + j for i in range(len(rated))]).cuda() for j, k in enumerate(('left', 'right')))
    label = torch.tensor([r['label'] for r in rows], dtype=torch.float32).cuda()
    index = {s: [i for i, r in enumerate(rows) if r['split'] == s] for s in ('train', 'valid', 'test')}

    def stats(x):
        return x.mean(0), x.std(0).clamp_min(1e-3)

    def frame_stats(ids, source):
        n, total, square = 0, 0, 0
        for part in (ids if source is joint else torch.unique(torch.cat([left[ids], right[ids]]))).split(64):
            x = source[part].double().reshape(-1, 768)
            n, total, square = n + len(x), total + x.sum(0), square + (x ** 2).sum(0)
        return (total / n).float(), (square / n - (total / n) ** 2).clamp_min(1e-6).sqrt().float()

    class Mfcc(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(80, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1))

        def forward(self, b):
            l, r = b['left'], b['right']
            return self.net(torch.cat([l, r, (l - r).abs(), l * r], -1)).squeeze(-1)
    logits, history, human = {}, {}, {}
    for name, spec in SYSTEMS.items():
        for seed in args.seeds:
            started = time.monotonic()
            torch.manual_seed(seed)
            shuffle = random.Random(seed)
            keep, select_on = ([i for i in index[s] if not spec.get('clean_only') or rows[i]['production_view'] == 'clean'] for s in ('train', 'valid'))
            t = torch.tensor(keep).cuda()
            (lm, ls), is_mfcc = stats(low[t]), spec['arch'] == 'mfcc'
            fm, fs = stats(mfcc[torch.cat([left[t], right[t]])]) if is_mfcc else frame_stats(t, joint if spec['input'] == 'joint' else frames)
            model = (Mfcc() if is_mfcc else seam.Scorer(768, spec['arch'], spec['width'])).cuda()

            def batch(ids):
                if spec.get('input') == 'joint':
                    x = (joint[ids].float() - fm) / fs
                    b = dict(left=x[:, :FRAMES], right=x[:, FRAMES:])
                else:
                    b = {k: ((mfcc if is_mfcc else frames)[x[ids]].float() - fm) / fs for k, x in (('left', left), ('right', right))}
                if not is_mfcc:
                    b.update({k + '_mask': torch.ones(b[k].shape[:2], dtype=torch.bool, device='cuda') for k in ('left', 'right')}, low=(low[ids] - lm) / ls)
                return b

            @torch.no_grad()
            def score(ids):
                model.eval()
                return torch.cat([model(batch(p)) for p in torch.tensor(ids).cuda().split(128)]).cpu().numpy()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
            contents = defaultdict(list)
            for i in keep:
                contents[rows[i]['content_id']].append(i)
            contents, best, log = list(contents.values()), (-1, None, None), []
            for epoch in range(1, args.epochs + 1):
                shuffle.shuffle(contents)
                model.train()
                losses = []
                for lo in range(0, len(contents), 32):
                    group = contents[lo:lo + 32]
                    ids = torch.tensor([i for c in group for i in c]).cuda()
                    z, y = model(batch(ids)), label[ids]
                    w = 1 + 4 * y  # one natural seam against five negatives
                    loss = (w * nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')).sum() / w.sum()
                    if not spec.get('clean_only'):
                        loss = loss + args.consistency * z.sigmoid().reshape(len(group), 2).var(1, unbiased=False).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    losses.append(loss.item())
                value = seam.metrics([rows[i] for i in select_on], score(select_on))['matched_pair_accuracy']
                log.append([round(float(np.mean(losses)), 4), round(value, 4)])
                if value > best[0]:
                    best = value, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(best[2])
            key = f'{name}_s{seed}'
            torch.save(dict(state=best[2], spec=spec, recipe=RECIPE, best_epoch=best[1], seed=seed, frame_mean=fm, frame_std=fs, low_mean=lm, low_std=ls),
                       args.out / f'{key}.pt')
            logits[key] = score(index['test'])
            human[key] = score(rated)
            history[key] = dict(best_epoch=best[1], valid=round(best[0], 4), log=log, seconds=round(time.monotonic() - started, 1),
                                parameters=sum(p.numel() for p in model.parameters()))
            print(key, {k: history[key][k] for k in ('best_epoch', 'valid', 'seconds', 'parameters')}, 'loss', log[0][0], '->', log[-1][0], flush=True)
    y = label.cpu().numpy()
    for key, x in (('low_only', low.cpu().numpy()), ('artifact_only', np.array([r['artifact'] for r in rows] + [[0, 0, 0]] * len(rated)))):
        head = make_pipeline(StandardScaler(), LogisticRegression(class_weight='balanced', max_iter=2000)).fit(x[index['train']], y[index['train']])
        logits[key] = head.decision_function(x[index['test']])
        if key == 'low_only':
            human[key] = head.decision_function(x[rated])
    mean = torch.cat([p.float().mean(1) for p in frames.split(256)])
    cosine = torch.cosine_similarity(mean[left], mean[right]).cpu().numpy()
    logits['mert_cosine'], human['mert_cosine'] = cosine[index['test']], cosine[rated]
    test = [rows[i] for i in index['test']]
    report = dict(config=read_json(args.out / 'config.json'), epochs=args.epochs, seeds=args.seeds, consistency=args.consistency, history=history, test=summarize(test, logits, seam),
                  one_listener_agreement={k: f'{sum(z[a] > z[b] for a, b in pairs)}/{len(pairs)}' for k, z in human.items()},
                  peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
    write_json(args.out / 'report.json', report)
    write_json(args.out / 'test_logits.json', dict(ids=[r['id'] for r in test], logits={k: np.round(v, 5).tolist() for k, v in logits.items()}))
    for k, v in report['test']['systems'].items():
        print(f'{k:28s}', json.dumps(v))
    print('one listener, clear choices:', report['one_listener_agreement'])
    print(json.dumps(report['test']['differences']), 'peak GPU GB', report['peak_gpu_gb'])


def summarize(test, logits, seam):
    """Per system, averaged over seeds: AUC per negative kind and the two era-bias checks; paired source bootstrap for the main comparisons."""
    anchors = sorted({r['anchor_id'] for r in test})
    place = {(r['anchor_id'], r['kind'], r['production_view']): i for i, r in enumerate(test)}
    families = defaultdict(list)
    for k in logits:
        families[re.sub(r'_s\d+$', '', k)].append(k)
    systems, wins = {}, {}
    for name, keys in families.items():
        reports = [seam.metrics(test, logits[k]) for k in keys]
        bias, rate = defaultdict(list), defaultdict(list)
        for k in keys:
            z = (logits[k] - logits[k].mean()) / max(logits[k].std(), 1e-9)
            for a in anchors:
                bias['c_minus_b'].append(z[place[a, 'c_cross_era', 'clean']] - z[place[a, 'b_same_era', 'clean']])
                bias['one_side_aged_minus_clean'].append(z[place[a, 'natural', 'aged']] - z[place[a, 'natural', 'clean']])
                bias['both_aged_minus_one_side'].append(z[place[a, 'natural', 'both']] - z[place[a, 'natural', 'aged']])
            for r, v in zip(test, z):
                if r['label'] == 0:
                    n = z[place[r['anchor_id'], 'natural', r['production_view']]]
                    rate[r['anchor_id']].append(float(n > v) + .5 * float(n == v))
        systems[name] = dict(pair_accuracy=round(float(np.mean([r['matched_pair_accuracy'] for r in reports])), 4),
                             auc={k: round(float(np.mean([r['by_negative_kind'][k]['auc_matched_positives'] for r in reports])), 3)
                                  for k in reports[0]['by_negative_kind']},
                             era_bias_sd={k: round(float(np.mean(v)), 3) for k, v in bias.items()})
        wins[name] = np.array([np.mean(rate[a]) for a in anchors])
        for field in ('boundary_type', 'on_beat'):  # pair accuracy by where the seam sits
            values = {r['anchor_id']: str(r[field]) for r in test}
            systems[name][field] = {v: round(float(np.mean([w for a, w in zip(anchors, wins[name]) if values[a] == v])), 3) for v in sorted(set(values.values()))}
    draw = np.random.default_rng(0).integers(len(anchors), size=(5000, len(anchors)))
    differences = {}
    for other in ('joint_mlp', 'apart_attention', 'apart_mlp', 'low_only', 'mfcc_mlp', 'joint_attention_no_aged'):
        d = wins[MAIN] - wins[other]
        differences[f'{MAIN} minus {other}'] = dict(mean=round(float(d.mean()), 4), ci95=np.percentile(d[draw].mean(1), [2.5, 97.5]).round(4).tolist())
    return dict(anchors=len(anchors), systems=systems, differences=differences)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('step', choices=['select', 'extract', 'smoke', 'build', 'train'])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--archive', type=Path, default=Path.home() / 'Downloads/music4all.zip')
    parser.add_argument('--per-era', type=int, default=8, help='smoke: recordings per era')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--consistency', type=float, default=.2, help='weight of the clean/aged score variance')
    parser.add_argument('--seeds', type=int, nargs='+', default=[7, 17, 27])
    args = parser.parse_args()
    args.out = args.out.resolve()
    globals()[args.step](args)


if __name__ == '__main__':
    main()
