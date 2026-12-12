r"""Scorer v2 (2026-12-12): v1's recipe without the rows that reward "the same recording goes on".

v1 (key_tempo_seams.py train) learned to tell a recording's own continuation from other recordings matched for chroma, tempo, level and
beat (b_same_era, c_cross_era). What is left to tell them apart is who plays, which instruments, and how it was mixed, and v1 learned it
(paired win rates .97-1.00). Every seam of the project joins two recordings, so that cue can only say how much a new part sounds like B:
on the listening batch v1's network score follows Module 3's tone-balance RRI (within-seam Spearman .22, song-cluster CI .12-.32),
and between two other recordings it does not prefer the one whose chroma fits (.53; chroma alone .80).
v2 = the same recipe on the same rows (loss, schedule, ageing views, epoch choice), with b_same_era and c_cross_era left out of training
and validation. They stay in the test split, where they show how well another recording can still be told apart. Each head of v2, and
each head of v1 again ("v1-recal"), is scaled by its scores on the same valid rows (R_cal); frozen v1 keeps its own scaling.
Whether v2 replaces v1 is decided on the valid split only (V1-V3), before any test or listening-batch output of v2 exists; then everything
is frozen and evaluated once. Plan, review and rule: research/2026-12-12/scorer-v2/refine-logs/FINAL_PROPOSAL.md. Nothing here reads
anyone's answers (no pilot, pick sheet or test answer).

From module1-gpu/ with ..\final\.venv\Scripts\python.exe:
  tools\identity_blind.py check           v1's heads on cached frames give v1's stored valid criterion and test logits again
  tools\identity_blind.py train           v2 heads, valid logits only                                         -> outputs/identity_blind_20261212/v2
  tools\identity_blind.py controls        between-recording seams of the valid and test anchors, clean view     -> .../controls
  tools\identity_blind.py counterfactual  the listening batch's 256 modern takes EQ'd toward / away from B       -> .../counterfactual
  tools\identity_blind.py decide          R_cal calibration of v2 and v1-recal; V1-V3 on the valid split        -> .../calibration.json, decision.json
  tools\identity_blind.py freeze          SHA-256 of models, controls, renders, decision and code               -> .../freeze.json
  tools\identity_blind.py evaluate        once: synthetic test (C1) and the listening batch with its renders (C2) -> .../evaluation.json
  tools\identity_blind.py posthoc         after the evaluation, two sensitivity analyses it could not give (posthoc.json): intervals that resample
                                          partner recordings (the anchor-partner graph is one component), and EQ renders levelled on the
                                          scorer's own window (the batch's LUFS levelling moved that window by about 2.7 dB between conditions)
"""
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import cross_era_training as c
import generator_faults as g_faults
import key_tempo_seams as key_tempo

OUT = c.ROOT / 'outputs/identity_blind_20261212'
V1 = key_tempo.OUT  # the frozen scorer's heads (outputs/key_tempo_20261207)
FOLDERS = (g_faults.RUN, key_tempo.OUT)  # v1's training rows, in v1's order
CONTROLS = OUT / 'controls'
RENDERS = OUT / 'counterfactual'
DROP = ('b_same_era', 'c_cross_era')  # the identity contrasts
SYSTEMS = {'joint_attention': dict(arch='cross_attention', width=64, input='joint'), 'joint_mlp': dict(arch='mean_mlp', width=108, input='joint'),
           'apart_attention': dict(arch='cross_attention', width=64, input='apart')}
WITHIN = ('a_beats', 'a_half', 'd_loud', 'd_skip', 'd_fade', 'f_key', 'f_tempo', 'f_off')  # faults inside one recording
BETWEEN = ('partner_key', 'partner_tempo', 'partner_off')  # faults between two recordings
THIRDS = 1000 * 2. ** (np.arange(-13, 13) / 3)  # 50 Hz to 16 kHz, as english_match.py and Module 3's production RRI
CODE = [c.ROOT / 'tools' / n for n in ('identity_blind.py', 'cross_era_training.py', 'key_tempo_seams.py', 'generator_faults.py', 'score_seams.py',
                                       'listening_batch.py', 'compare_measures.py')] + \
       [c.ROOT / 'research/2026-12-04/cross-era-module1/prototype' / n for n in ('seam_scorer.py', 'audio_features.py')]
R_CAL = lambda r: r['split'] == 'valid' and r['production_view'] != 'both' and r['kind'] not in DROP  # noqa: E731


def read_frames(d, name, t):
    return np.memmap(d / name, dtype=np.float16, mode='r').reshape(-1, t, 768)


def load_rows(folders):
    """All rows of the folders in order, with their side indices shifted past the earlier folders' sides; joint frames follow row order."""
    rows, shift = [], 0
    for n, d in enumerate(folders):
        new = c.read_json(d / 'seams.json')
        rows += [dict(r, left=r['left'] + shift, right=r['right'] + shift, folder=n) for r in new]
        shift += len(read_frames(d, 'frames.f16', c.FRAMES))
    return rows


def bank(folders, source):
    """Every folder's joint (one per row) or apart (one per side) frames in one tensor, on the GPU if they fit a 16 GB card."""
    import torch
    t = 2 * c.FRAMES if source == 'joint' else c.FRAMES
    files = [read_frames(d, 'joint.f16' if source == 'joint' else 'frames.f16', t) for d in folders]
    n = sum(map(len, files))
    home = 'cuda' if n * t * 768 * 2 < 11.5e9 else 'cpu'
    out, at = torch.empty(n, t, 768, dtype=torch.half, device=home), 0
    for f in files:
        for lo in range(0, len(f), 512):
            part = torch.from_numpy(np.array(f[lo:lo + 512]))
            out[at:at + len(part)] = part.to(home)
            at += len(part)
    return out


# ---- training ------------------------------------------------------------------------------------------------------------------------------

def train(out=OUT / 'v2', folders=FOLDERS):
    """generator_faults.train with balance_each=True (v1's call in key_tempo_seams.py), except that DROP kinds are not trained or validated on.
    Rows stay in place (joint frames are stored in row order); only the train and valid index lists leave them out."""
    import seam_scorer as seam
    import torch
    from torch import nn
    if (out / 'report.json').exists():
        raise SystemExit('report.json exists; refusing to overwrite')
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(folders)
    groups = [r['folder'] for r in rows]
    seam.LOW_NAMES = list(range(len(rows[0]['low'])))
    low = torch.tensor(np.array([r['low'] for r in rows], dtype=np.float32)).cuda()
    label = torch.tensor([r['label'] for r in rows], dtype=torch.float32).cuda()
    left, right = (np.array([r[k] for r in rows]) for k in ('left', 'right'))
    index = {s: [i for i, r in enumerate(rows) if r['split'] == s and r['production_view'] != 'both' and r['kind'] not in DROP] for s in ('train', 'valid')}
    valid_logits, history = {}, {}
    for source in ('joint', 'apart'):  # one input in GPU memory at a time
        frames = bank(folders, source)
        home = frames.device
        take = lambda ids: frames[ids.to(home)].cuda()  # noqa: E731
        L, R = torch.tensor(left).cuda(), torch.tensor(right).cuda()
        for name, spec in SYSTEMS.items():
            if spec['input'] != source:
                continue
            for seed in (7, 17, 27):
                started = time.monotonic()
                torch.manual_seed(seed)
                shuffle, keep = random.Random(seed), torch.tensor(index['train']).cuda()
                lm, ls = low[keep].mean(0), low[keep].std(0).clamp_min(1e-3)
                n, total, square = 0, 0, 0
                for part in (keep if source == 'joint' else torch.unique(torch.cat([L[keep], R[keep]]))).split(64):
                    x = take(part).double().reshape(-1, 768)
                    n, total, square = n + len(x), total + x.sum(0), square + (x ** 2).sum(0)
                fm, fs = (total / n).float(), (square / n - (total / n) ** 2).clamp_min(1e-6).sqrt().float()
                model = seam.Scorer(768, spec['arch'], spec['width']).cuda()

                def batch(ids):
                    x = (take(ids).float() - fm) / fs if source == 'joint' else torch.cat([(take(s[ids]).float() - fm) / fs for s in (L, R)], 1)
                    mask = torch.ones(len(ids), c.FRAMES, dtype=torch.bool, device='cuda')
                    return dict(left=x[:, :c.FRAMES], right=x[:, c.FRAMES:], left_mask=mask, right_mask=mask, low=(low[ids] - lm) / ls)

                @torch.no_grad()
                def score(ids):
                    model.eval()
                    return torch.cat([model(batch(p)) for p in torch.tensor(ids).cuda().split(128)]).cpu().numpy()
                optimizer, contents = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3), defaultdict(list)
                for i in index['train']:
                    contents[rows[i]['content_id']].append(i)
                contents, best = list(contents.values()), (-1, None, None)
                group, weight = torch.tensor(groups).cuda(), torch.ones(len(rows)).cuda()
                for n in set(groups):  # good and bad seams count the same within every folder
                    here, good = keep[group[keep] == n], label[keep[group[keep] == n]].sum()
                    weight[group == n] = (len(here) - good) / good
                for epoch in range(1, 21):
                    shuffle.shuffle(contents)
                    model.train()
                    for lo in range(0, len(contents), 32):
                        ids = torch.tensor([i for g in contents[lo:lo + 32] for i in g]).cuda()
                        z, y = model(batch(ids)), label[ids]
                        w = 1 + (weight[ids] - 1) * y
                        loss = (w * nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')).sum() / w.sum() + z.sigmoid().reshape(-1, 2).var(1, unbiased=False).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                    value = np.mean(list(g_faults.families([rows[i] for i in index['valid']], score(index['valid'])).values()))
                    if value > best[0]:
                        best = value, epoch, {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(best[2])
                key = f'{name}_s{seed}'
                torch.save(dict(state=best[2], spec=spec, recipe=c.RECIPE + '_identity_blind', best_epoch=best[1], seed=seed, frame_mean=fm, frame_std=fs, low_mean=lm, low_std=ls,
                                dropped=list(DROP)), out / f'{key}.pt')
                valid_logits[key] = score(index['valid'])
                history[key] = dict(best_epoch=best[1], valid=round(float(best[0]), 4), seconds=round(time.monotonic() - started))
                print(key, history[key], flush=True)
        del frames
        torch.cuda.empty_cache()
    valid = [rows[i] for i in index['valid']]  # no test-split output before the freeze (evaluate does that once)
    c.write_json(out / 'valid_logits.json', dict(ids=[r['id'] for r in valid], logits={k: np.round(v, 5).tolist() for k, v in valid_logits.items()}))
    report = {name: {k: round(float(np.mean([g_faults.families(valid, valid_logits[s])[k] for s in valid_logits if s.startswith(name + '_s')])), 3)
                     for k in g_faults.families(valid, valid_logits[f'{name}_s7'])} for name in SYSTEMS}
    c.write_json(out / 'report.json', dict(folders=[d.name for d in folders], dropped=list(DROP), history=history, valid_auc=report))
    for name, v in report.items():
        print(name, json.dumps(v))


# ---- scoring -------------------------------------------------------------------------------------------------------------------------------

def heads(models):
    """{head_seed: saved dict} of a model folder (no mfcc heads)."""
    import torch
    out = {}
    for path in sorted(models.glob('*_s*.pt')):
        saved = torch.load(path, map_location='cuda', weights_only=False)
        if saved['spec']['arch'] != 'mfcc':
            out[path.stem] = saved
    return out


def run_head(s, x, low):
    """Logits of one saved head for frames x ([n, 2 FRAMES, 768], float, on the GPU, not yet scaled) and raw low features."""
    import seam_scorer as seam
    import torch
    seam.LOW_NAMES = list(range(low.shape[1]))
    model = seam.Scorer(768, s['spec']['arch'], s['spec']['width']).cuda().eval()
    model.load_state_dict(s['state'])
    x = (x - s['frame_mean']) / s['frame_std']
    mask = torch.ones(len(x), c.FRAMES, dtype=torch.bool, device='cuda')
    with torch.inference_mode():
        return model(dict(left=x[:, :c.FRAMES], right=x[:, c.FRAMES:], left_mask=mask, right_mask=mask, low=(low - s['low_mean']) / s['low_std'])).cpu().numpy()


def score_cached(models, folders, keep, low_of=lambda r: r['low']):
    """The rows of `folders` that keep(row) accepts, and {model name: {head_seed: logits}} for every folder of `models` ({name: folder}),
    from the rows' cached MERT frames; each frame bank is loaded once. low_of: a row's 15 low features (default: its own)."""
    import torch
    rows = load_rows(folders)
    ids = [i for i, r in enumerate(rows) if keep(r)]
    low = torch.tensor(np.array([low_of(rows[i]) for i in ids], dtype=np.float32)).cuda()
    saved = {name: heads(d) for name, d in models.items()}
    out = {name: {} for name in models}
    for source in ('joint', 'apart'):
        frames = bank(folders, source)
        for name, hs in saved.items():
            for key, s in hs.items():
                if s['spec']['input'] != source:
                    continue
                z = []
                for lo in range(0, len(ids), 128):
                    part = ids[lo:lo + 128]
                    if source == 'joint':
                        x = frames[torch.tensor(part).to(frames.device)].cuda().float()
                    else:
                        x = torch.cat([frames[torch.tensor([rows[i][k] for i in part]).to(frames.device)].cuda().float() for k in ('left', 'right')], 1)
                    z.append(run_head(s, x, low[lo:lo + 128]))
                out[name][key] = np.concatenate(z)
        del frames
        torch.cuda.empty_cache()
    return [rows[i] for i in ids], out


def scaling(z):
    """{head_seed: (mean, SD)} of logits (population SD, as score_seams.py)."""
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in z.items()}


def frozen_scaling():
    """Frozen v1: each head in SDs of its synthetic test logits (score_seams.py)."""
    return scaling(c.read_json(V1 / 'test_logits.json')['logits'])


def ensemble(z, cal):
    """The network score: mean of the three systems, each the mean of its seeds' logits in SDs of cal (score_seams.final without the beat rule)."""
    by = defaultdict(list)
    for key, v in z.items():
        m, s = cal[key]
        by[re.sub(r'_s\d+$', '', key)].append((np.asarray(v, dtype=np.float64) - m) / s)
    assert sorted(by) == sorted(SYSTEMS) and all(len(v) == 3 for v in by.values()), sorted(by)
    return np.mean([np.mean(by[k], 0) for k in SYSTEMS], 0)


def check():
    """v1's checkpoints scored here on cached frames must give v1's stored valid criterion (training's epoch choice) and test logits again."""
    rows, z = score_cached(dict(v1=V1), FOLDERS, lambda r: r['split'] in ('valid', 'test'))
    z = z['v1']
    valid = [i for i, r in enumerate(rows) if r['split'] == 'valid' and r['production_view'] != 'both']
    history = c.read_json(V1 / 'report.json')['history']
    stored = c.read_json(V1 / 'test_logits.json')
    at = {r['id']: i for i, r in enumerate(rows)}
    out = {}
    for key, v in z.items():
        criterion = float(np.mean(list(g_faults.families([rows[i] for i in valid], v[valid]).values())))
        test = np.array([v[at[i]] for i in stored['ids']])
        out[key] = dict(valid=round(criterion, 4), stored_valid=history[key]['valid'], test_max_diff=float(np.max(np.abs(test - np.array(stored['logits'][key])))))
        print(key, out[key], flush=True)
    worst = max(max(abs(x['valid'] - x['stored_valid']), x['test_max_diff']) for x in out.values())
    c.write_json(OUT / 'check.json', dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), heads=out, worst=worst))
    assert worst < 2e-3, worst
    print('v1 reproduced on cached frames; worst difference', worst)


# ---- between-recording controls ------------------------------------------------------------------------------------------------------------

def thirds(y, sr):
    """Band centres below Nyquist, and third-octave power (dB) of a mono signal at 0 dB total: english_match.spectrum at any rate (85 ms window)."""
    import torch
    n = round(4096 * sr / 48000)
    p = (torch.stft(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), n, n // 4, window=torch.hann_window(n), return_complex=True).abs() ** 2).mean(1).numpy()
    f = np.fft.rfftfreq(n, 1 / sr)
    centres = THIRDS[THIRDS * 2 ** (1 / 6) <= sr / 2]
    t = 10 * np.log10(np.array([p[(f >= b / 2 ** (1 / 6)) & (f < b * 2 ** (1 / 6))].sum() for b in centres]) + 1e-9)
    return centres, t - 10 * np.log10((10 ** (t / 10)).sum())


def ltas_distance(a, b, sr):
    """Module 3's tone-balance distance (listening_test.leak): mean absolute band difference where either band is above -50 dB."""
    _, ta = thirds(a, sr)
    _, tb = thirds(b, sr)
    keep = (ta > -50) | (tb > -50)
    return float(np.abs(ta - tb)[keep].mean())


def eq(x, sr, centres, gain_db):
    """Zero-phase gain over the whole signal (samples, or samples x channels, all alike): gain_db at the band centres, linear in log frequency
    between them and constant beyond the edge bands; 1 s reflect padding on each side, trimmed after."""
    x = np.asarray(x, dtype=np.float64)
    pad = min(sr, len(x) - 1)
    z = np.pad(x, [(pad, pad)] + [(0, 0)] * (x.ndim - 1), mode='reflect')
    f = np.fft.rfftfreq(len(z), 1 / sr)
    g = 10 ** (np.interp(np.log2(np.maximum(f, 1.)), np.log2(centres), gain_db) / 20)
    out = np.fft.irfft(np.fft.rfft(z, axis=0) * (g[:, None] if z.ndim == 2 else g), n=len(z), axis=0)
    return out[pad:pad + len(x)].astype(np.float32)


def chroma(x):
    """As cross_era_training.clip_chroma: mean chroma of a 24 kHz clip, unit length."""
    import librosa
    v = librosa.feature.chroma_stft(y=x, sr=c.SR, n_fft=2048, hop_length=512, tuning=0.0, norm=None).mean(axis=1)
    return v / max(np.linalg.norm(v), 1e-9)


def control_job(job):
    """The partner seams of one valid or test anchor, clean view. The left side is the anchor's natural_moved left (half of its key_tempo draw);
    the right side is its c_cross_era partner from the same kind of point and beat phase, stretched to the anchor's beat period and moved alike;
    partner_key / partner_tempo move the partner the other way, partner_off starts it late; every right side at the RMS of the anchor's own
    natural right side over 4 s. partner_toward / partner_away: the control with its left side EQ'd half way toward / away from the partner."""
    import audio_features as audio
    a, p, meta, spot, on_beat, drawn = job
    g, phase = c.rng_for('key and tempo', a['source_id']), meta['defects']['phase']
    semitones, jump = int(g.choice(np.arange(1, 7), p=[.25, .25, .15, .15, .1, .1])), float(g.uniform(.05, .12))  # key_tempo_seams.seams' draw
    pitch, tempo = g.choice([-1, 1]) * semitones / 2, g.choice([-1, 1]) * np.log(1 + jump) / 2
    flipped, late = str(g.choice(['left', 'right'])), float(g.uniform(.25, .75))
    if (semitones, round(jump, 3), round(late, 2), flipped) != (drawn['semitones'], drawn['jump'], drawn['late'], drawn['flipped']):
        raise RuntimeError(f"{a['source_id']}: the key_tempo draw is not reproduced")
    load = lambda s: np.load(key_tempo.RUN / 'clips' / f'{s}.npy').astype(np.float32)  # noqa: E731
    y, yp = load(a['source_id']), load(p['source_id'])
    at, at_p, match = a['points'][spot] + phase * a['period'], p['points'][spot] + phase * p['period'], p['period'] / a['period']
    near, k = c.SIDE * c.SR, round(at * c.SR)
    level = float(np.sqrt(np.mean(y[k:k + near] ** 2)))
    waves, keys, rows = [], {}, []

    def store(x):
        h = hashlib.sha1(x.tobytes()).hexdigest()
        if h not in keys:
            keys[h] = len(waves)
            waves.append(x)
        return keys[h]

    def add(kind, lc, rc, label, **more):
        left, right = audio.render_sides(lc[-near:], rc[:near])
        low, _ = audio.low_features(left, right, lc, rc)
        rows.append(dict(id=f"{a['source_id']}_{kind}_clean", split=a['split'], anchor_id=a['source_id'], content_id=f"{a['source_id']}_{kind}", production_view='clean', kind=kind,
                         label=label, boundary_type=spot, domain='real', on_beat=on_beat, era=c.era(a['cell']), cell=a['cell'], aged_side=None, partner=p['source_id'],
                         left=store(left), right=store(right), low=c.with_levels(low, left, right), artifact=audio.artifact_features(left, right).tolist(),
                         semitones=semitones, jump=round(jump, 3), late=round(late, 2), tempo_gap=round(abs(match - 1), 4), **more))
    try:
        lc = key_tempo.moved(y, at, 'left', pitch, float(np.exp(tempo)))
        rights = dict(partner_moved=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(tempo))),
                      partner_key=key_tempo.moved(yp, at_p, 'right', -pitch, float(match * np.exp(tempo))),
                      partner_tempo=key_tempo.moved(yp, at_p, 'right', pitch, float(match * np.exp(-tempo))),
                      partner_off=key_tempo.moved(yp, at_p + late * p['period'], 'right', pitch, float(match * np.exp(tempo))))
        if min(np.sqrt(np.mean(x[:near] ** 2)) for x in rights.values()) < 1e-5:
            raise ValueError('silent partner')
        rights = {kind: (x * (level / np.sqrt(np.mean(x[:near] ** 2)))).astype(np.float32) for kind, x in rights.items()}
        end = chroma(lc[-near:])
        like = {kind: float(end @ chroma(rights[kind][:near])) for kind in ('partner_moved', 'partner_key')}
        centres, t_left = thirds(lc, c.SR)
        _, t_right = thirds(rights['partner_moved'], c.SR)
        d = np.clip(t_right - t_left, -12, 12)
        lefts = {}
        for kind, sign in (('partner_toward', 1), ('partner_away', -1)):
            x = eq(lc, c.SR, centres, sign * d / 2)
            lefts[kind] = (x * np.sqrt(np.mean(lc[-near:] ** 2) / np.mean(x[-near:] ** 2))).astype(np.float32)
        add('partner_moved', lc, rights['partner_moved'], 1, chroma=round(like['partner_moved'], 4))
        if like['partner_key'] < like['partner_moved']:  # the shift must make the partner fit the anchor's harmony worse
            add('partner_key', lc, rights['partner_key'], 0, chroma=round(like['partner_key'], 4))
        add('partner_tempo', lc, rights['partner_tempo'], 0)
        add('partner_off', lc, rights['partner_off'], 0)
        for kind, x in lefts.items():
            add(kind, x, rights['partner_moved'], None, ltas_to_partner=round(ltas_distance(x, rights['partner_moved'], c.SR), 3))
    except ValueError as e:
        return dict(source_id=a['source_id'], split=a['split'], rejected=str(e))
    return dict(source_id=a['source_id'], rows=rows, waves=np.stack(waves), key_dropped=like['partner_key'] >= like['partner_moved'],
                ltas_control=round(ltas_distance(lc, rights['partner_moved'], c.SR), 3))


def controls():
    if (CONTROLS / 'seams.json').exists():
        raise SystemExit('controls/seams.json exists; refusing to overwrite')
    CONTROLS.mkdir(parents=True, exist_ok=True)
    begun, run = time.monotonic(), key_tempo.RUN
    meta, first = c.read_json(run / 'anchors.json'), {r['anchor_id']: r for r in reversed(c.read_json(run / 'seams.json'))}
    sources = {r['source_id']: r for r in c.read_json(run / 'sources.json') if 'rejected' not in r}
    drawn = {r['anchor_id']: r for r in c.read_json(key_tempo.OUT / 'seams.json') if r['kind'] == 'natural_moved' and r['production_view'] == 'clean'}
    jobs, counts = [], Counter()
    for s, m in meta.items():
        a = sources[s]
        if a['split'] not in ('valid', 'test'):
            continue
        counts[a['split'] + ' anchors'] += 1
        partner = m['partners']['c_cross_era']
        if partner['tempo_gap'] > .06:
            counts[a['split'] + ' partner tempo gap over 6 %'] += 1
        elif s not in drawn:
            counts[a['split'] + ' no key_tempo draw (rejected there)'] += 1
        else:
            jobs.append((a, sources[partner['source_id']], m, first[s]['boundary_type'], first[s]['on_beat'], drawn[s]))
    encoder, rows, offset, ltas = c.Encoder(), [], 0, []
    with ProcessPoolExecutor(10) as pool, open(CONTROLS / 'frames.f16', 'wb') as frames, open(CONTROLS / 'joint.f16', 'wb') as joint:
        for lo in range(0, len(jobs), 64):
            for item in pool.map(control_job, jobs[lo:lo + 64]):
                if 'rejected' in item:
                    counts[f"{item['split']} rejected: {item['rejected'][:50]}"] += 1
                    continue
                split = item['rows'][0]['split']
                counts[split + ' partner_key dropped (shift did not lower chroma similarity)'] += item['key_dropped']
                f = encoder.apart(item['waves'])
                f.tofile(frames)
                encoder.joint(*(item['waves'][[r[k] for r in item['rows']]] for k in ('left', 'right'))).tofile(joint)
                rows += [dict(r, left=r['left'] + offset, right=r['right'] + offset) for r in item['rows']]
                offset += len(f)
                ltas.append(item['ltas_control'])
            print(f'{min(lo + 64, len(jobs))} of {len(jobs)} anchors, {time.monotonic() - begun:.0f} s', flush=True)
    c.write_json(CONTROLS / 'seams.json', rows)
    at = {(r['anchor_id'], r['kind']): r for r in rows}
    level, eq_ok = {}, {}
    for kind in ('partner_key', 'partner_tempo', 'partner_off', 'partner_toward', 'partner_away'):
        gap = np.array([np.abs(np.array(r['low'][6:9]) - at[r['anchor_id'], 'partner_moved']['low'][6:9]) for r in rows if r['kind'] == kind])
        level[kind] = dict(within_half_db=round(float(np.mean(gap.max(1) <= .5)), 3), median_db=round(float(np.median(gap.max(1))), 3), max_db=round(float(gap.max()), 2))
    for split in ('valid', 'test'):
        both = [(at[a, 'partner_toward']['ltas_to_partner'], at[a, 'partner_away']['ltas_to_partner']) for (a, kind), r in at.items() if kind == 'partner_moved' and r['split'] == split]
        eq_ok[split] = round(float(np.mean([t < w for t, w in both])), 3)
    report = dict(counts=dict(sorted(counts.items())), rows=dict(sorted(Counter(f"{r['split']} {r['kind']}" for r in rows).items())), unique_sides=offset,
                  level_features_vs_control=level, eq_toward_closer_than_away=eq_ok, ltas_control_median=round(float(np.median(ltas)), 3), seconds=round(time.monotonic() - begun))
    c.write_json(CONTROLS / 'report.json', report)
    print(json.dumps(report, indent=1))


# ---- the listening batch's matched EQ renders ------------------------------------------------------------------------------------------------

def batch_split(y, part, k=None):
    """The new part and B in a 16 s listening-batch file (seam in the middle), 0.3 s away from the seam, as listening_test.leak."""
    import listening_batch as lb
    k, edge = lb.SIDE * lb.SR if k is None else k, lb.at(.3)
    return (y[:k - edge], y[k + edge:]) if part == 'entry' else (y[k + edge:], y[:k - edge])


def counterfactual():
    """Every modern take made again as listening_batch.seams makes it, with its new part EQ'd half way toward / away from B's tone balance
    (third octaves of the 7.7 s next to the seam on each side, as Module 3's production RRI, clipped to +-12 dB): taken, EQ, level, join, 16 s,
    then the unprocessed take's own output gain for both, no limiter (one common extra reduction if either would clip). PCM16, 48 kHz."""
    import soundfile as sf
    import listening_batch as lb
    if (RENDERS / 'renders.json').exists():
        raise SystemExit('counterfactual/renders.json exists; refusing to overwrite')
    RENDERS.mkdir(parents=True, exist_ok=True)
    begun, made, half = time.monotonic(), [], lb.SIDE * lb.SR
    for r in [r for r in c.read_json(lb.OUT / 'seams.json') if r['kind'] == 'modern']:
        s, part = lb.SONGS[r['song']], r['part']
        b = lb.read(lb.OUT / f"canvas/{r['song']}_B.wav")
        x0 = lb.taken(s, 'modern', part, lb.read(lb.OUT / f"raw/{r['song']}_{part}_modern{r['k']}.wav"))

        def render(x):
            x, need = lb.level(part, b, x)
            y, seam = (lb.join(x, b), len(x) - lb.at(lb.FADE)) if part == 'entry' else (lb.join(b, x), len(b))
            return y[seam - half:seam + half], need
        y0, _ = render(x0)
        g0 = min(10 ** ((-18 - lb.lufs(y0)) / 20), .97 / np.abs(y0).max())
        stored = lb.read(c.ROOT / r['path'])
        new, old = batch_split(stored, part)
        centres, t_new = thirds(new.mean(1), lb.SR)
        _, t_b = thirds(old.mean(1), lb.SR)
        d = np.clip(t_b - t_new, -12, 12)
        ys, needs = {}, {}
        for name, sign in (('toward', 1), ('away', -1)):
            ys[name], needs[name] = render(eq(x0, lb.SR, centres, sign * d / 2))
        peak = max(float(np.abs(y).max()) for y in ys.values()) * g0
        g = g0 * min(1., .999 / peak)
        for name, y in ys.items():
            sf.write(RENDERS / f"{r['id']}_{name}.wav", (y * g).astype(np.float32), lb.SR, subtype='PCM_16')
        made.append(dict(id=r['id'], song=r['song'], part=part, k=r['k'], reproduced_max_diff=round(float(np.max(np.abs(y0 * g0 - stored))), 6), gain_db=round(20 * np.log10(g0), 3),
                         extra_reduction_db=round(20 * np.log10(g / g0), 3), level_needed_db=needs, curve_db=np.round(d, 2).tolist()))
        if len(made) % 32 == 0:
            print(len(made), 'takes', f'{time.monotonic() - begun:.0f} s', flush=True)
    worst = max(m['reproduced_max_diff'] for m in made)
    c.write_json(RENDERS / 'renders.json', made)
    print(len(made), 'takes;', 'unprocessed take made again within', worst, '; clipped pairs reduced:', sum(m['extra_reduction_db'] < 0 for m in made))
    assert worst < 2e-3, f'the unprocessed takes are not reproduced ({worst})'


# ---- decision on the valid split ------------------------------------------------------------------------------------------------------------

def pairs(rows):
    """{kind: [(good row, bad row, anchor)]} within one anchor and view: a_ and d_ kinds against natural, f_ against natural_moved, partner_ against
    partner_moved, b_same_era / c_cross_era against natural; 'eq': partner_toward (first) against partner_away; 'harmony': b_same_era against b_clash."""
    at = {(r['anchor_id'], r['kind'], r['production_view']): i for i, r in enumerate(rows)}
    out = defaultdict(list)
    for (a, kind, view), i in at.items():
        if kind in WITHIN or kind in BETWEEN or kind in DROP:
            good = 'natural_moved' if kind.startswith('f_') else 'partner_moved' if kind.startswith('partner_') else 'natural'
            if (a, good, view) in at:
                out[kind].append((at[a, good, view], i, a))
        elif kind == 'partner_away' and (a, 'partner_toward', view) in at:
            out['eq'].append((at[a, 'partner_toward', view], i, a))
        elif kind == 'b_clash' and (a, 'b_same_era', 'clean') in at:
            out['harmony'].append((at[a, 'b_same_era', 'clean'], i, a))
    return dict(out)


def wins(z, p):
    """1 where the first seam of a pair scores higher, .5 for a tie."""
    g, b = np.array([x[0] for x in p], dtype=int), np.array([x[1] for x in p], dtype=int)
    return (z[g] > z[b]) + .5 * (z[g] == z[b])


def level_matched(rows, p):
    """The pairs whose two seams have the scorer's level features (jumps over .4, 1.5 and 3.9 s) within 0.5 dB of each other: a sensitivity
    analysis for the between-recording and EQ pairs, where only the 4 s RMS is matched by construction. Reported; the rule does not use it."""
    return [x for x in p if np.max(np.abs(np.array(rows[x[0]]['low'][6:9]) - np.array(rows[x[1]]['low'][6:9]))) <= .5]


def rule(kinds):
    """V1-V3 of FINAL_PROPOSAL.md on {kind: dict(pairs, v2, v1)} (valid matched-pair win rates; v1 = v1-recal)."""
    between = [kinds[k] for k in BETWEEN]
    v1 = dict(macro=float(np.mean([k['v2'] for k in between])), floors={n: kinds[n]['v2'] >= .70 for n in BETWEEN if kinds[n]['pairs'] >= 60})
    v1['ok'] = bool(v1['macro'] >= .80 and all(v1['floors'].values()))
    within = {n: kinds[n] for n in WITHIN}
    v2 = dict(macro=float(np.mean([k['v2'] for k in within.values()])), v1_macro=float(np.mean([k['v1'] for k in within.values()])),
              floors={n: bool(k['v2'] >= k['v1'] - (.05 if k['pairs'] >= 100 else .12)) for n, k in within.items()})
    v2['ok'] = bool(v2['macro'] >= v2['v1_macro'] - .03 and all(v2['floors'].values()))
    v3 = dict(win=kinds['eq']['v2'])
    v3['ok'] = bool(.40 <= v3['win'] <= .60)
    if v1['ok'] and v2['ok'] and v3['ok']:
        verdict = 'adopt the deletion model'
    elif v2['ok'] and v3['ok']:
        verdict = 'escalate (deletion passes V2 and V3, fails V1)'
    else:
        verdict = 'adopt nothing: v1 stays the operational scorer; v2 is reported as exploratory'
    return dict(V1=v1, V2=v2, V3=v3, verdict=verdict)


def decide():
    if (OUT / 'decision.json').exists():
        raise SystemExit('decision.json exists; refusing to overwrite')
    models = dict(v2=OUT / 'v2', v1=V1)
    base, zb = score_cached(models, FOLDERS, R_CAL)
    ctrl, zc = score_cached(models, (CONTROLS,), lambda r: r['split'] == 'valid')
    saved = c.read_json(OUT / 'v2/valid_logits.json')  # training scored the same rows the same way
    assert saved['ids'] == [r['id'] for r in base], 'R_cal rows differ from training'
    worst = max(float(np.max(np.abs(np.array(saved['logits'][k]) - zb['v2'][k]))) for k in saved['logits'])
    assert worst < 1e-3, worst
    cal = {name: scaling(z) for name, z in zb.items()}
    c.write_json(OUT / 'calibration.json', dict(rows='valid rows of the kinds v2 keeps, clean and aged (R_cal)', n=len(base),
                                                ids_sha256=hashlib.sha256('\n'.join(r['id'] for r in base).encode()).hexdigest(), heads=cal))
    rows = base + ctrl
    net = {name: np.concatenate([ensemble(zb[name], cal[name]), ensemble(zc[name], cal[name])]) for name in models}
    p, kinds = pairs(rows), {}
    for kind in WITHIN + BETWEEN + ('eq',):
        w = {name: wins(z, p[kind]) for name, z in net.items()}
        kinds[kind] = dict(pairs=len(p[kind]), anchors=len({a for *_, a in p[kind]}), v2=round(float(w['v2'].mean()), 4), v1=round(float(w['v1'].mean()), 4),
                           v2_wins_v1_not=int(np.sum(w['v2'] > w['v1'])), v1_wins_v2_not=int(np.sum(w['v1'] > w['v2'])))
    for kind in BETWEEN + ('eq',):
        m = level_matched(rows, p[kind])
        kinds[kind]['level_matched'] = dict(pairs=len(m), **{name: round(float(wins(z, m).mean()), 4) for name, z in net.items()}) if m else dict(pairs=0)
    spread = {}
    for name, z in net.items():  # V3's displacement against how far apart the scores of one anchor's control seams lie
        by = defaultdict(list)
        for i, r in enumerate(rows):
            if r['kind'].startswith('partner_'):
                by[r['anchor_id']].append(z[i])
        disp = np.array([z[g] - z[b] for g, b, _ in p['eq']])
        spread[name] = dict(mean_toward_minus_away=round(float(disp.mean()), 4), mean_within_anchor_sd=round(float(np.mean([np.std(v) for v in by.values()])), 4))
        spread[name]['ratio'] = round(spread[name]['mean_toward_minus_away'] / spread[name]['mean_within_anchor_sd'], 3)
    out = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), rule='FINAL_PROPOSAL.md, validation decision rule (V1-V3); v1 = v1-recal on the same rows',
               kinds=kinds, eq_displacement=spread, v1_recal_same_rule=rule({k: dict(v, v2=v['v1']) for k, v in kinds.items()}), **rule(kinds))
    c.write_json(OUT / 'decision.json', out)
    print(json.dumps(out, indent=1))


def freeze():
    if (OUT / 'freeze.json').exists():
        raise SystemExit('freeze.json exists; refusing to overwrite')
    decision = c.read_json(OUT / 'decision.json')
    files = sorted((OUT / 'v2').glob('*')) + [OUT / n for n in ('check.json', 'calibration.json', 'decision.json')] + \
        [CONTROLS / n for n in ('seams.json', 'report.json', 'frames.f16', 'joint.f16')] + [RENDERS / 'renders.json'] + sorted(RENDERS.glob('*.wav')) + CODE
    out = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), verdict=decision['verdict'], sha256={f.relative_to(c.ROOT).as_posix(): sha256(f) for f in files})
    c.write_json(OUT / 'freeze.json', out)
    print(out['at'], out['verdict'], len(out['sha256']), 'files')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


# ---- evaluation, once, after the freeze ----------------------------------------------------------------------------------------------------

def components(edges):
    """{recording: component} of the graph whose edges join each anchor to the recordings its seams use."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in edges:
        parent[find(a)] = find(b)
    return {x: find(x) for x in list(parent)}


def boot(per_unit, n, seed):
    """per_unit: {system: (sums per unit, counts per unit)}; bootstrap replicates of each system's pooled mean, resampling units (paired)."""
    first = next(iter(per_unit.values()))
    idx = np.random.default_rng(seed).integers(0, len(first[1]), size=(n, len(first[1])))
    return {name: s[idx].sum(1) / k[idx].sum(1) for name, (s, k) in per_unit.items()}


def pair_stats(p, net, unit_of, n=10000, seed=0):
    """Win rates of every system on the pairs p and their paired bootstrap replicates over units (unit_of(anchor))."""
    units = sorted({unit_of(a) for *_, a in p})
    u = {x: j for j, x in enumerate(units)}
    where = np.array([u[unit_of(a)] for *_, a in p])
    count = np.bincount(where, minlength=len(units)).astype(float)
    per = {name: (np.bincount(where, weights=wins(z, p), minlength=len(units)), count) for name, z in net.items()}
    return {name: float(s.sum() / k.sum()) for name, (s, k) in per.items()}, boot(per, n, seed), len(units)


def q(x, ps=(2.5, 5, 95, 97.5)):
    return {f'p{v:g}': round(float(np.percentile(x, v)), 4) for v in ps}


def batch_frames(paths):
    """MERT frames and low features of 16 s files with the seam in the middle, read as listening_batch.score reads them (48 kHz -> 24 kHz mono)."""
    import librosa
    import listening_batch as lb
    from compare_measures import rendered
    lefts, rights, low = map(np.array, zip(*(rendered(librosa.resample(lb.read(p).mean(1), orig_sr=lb.SR, target_sr=c.SR)) for p in paths)))
    encoder, parts = c.Encoder(), [slice(i, i + 16) for i in range(0, len(lefts), 16)]
    frames = dict(joint=np.concatenate([encoder.joint(lefts[p], rights[p]) for p in parts]),
                  apart=np.concatenate([np.concatenate([encoder.apart(lefts[p]), encoder.apart(rights[p])], axis=1) for p in parts]))
    return frames, low, lefts, rights


def batch_logits(models, frames, low):
    import torch
    lo = torch.tensor(np.asarray(low, dtype=np.float32)).cuda()
    out = {}
    for name, d in models.items():
        out[name] = {}
        for key, s in heads(d).items():
            x = frames[s['spec']['input']]
            out[name][key] = np.concatenate([run_head(s, torch.from_numpy(x[i:i + 128]).cuda().float(), lo[i:i + 128]) for i in range(0, len(x), 128)])
    return out


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0]) if np.std(a) > 0 and np.std(b) > 0 else float('nan')


def evaluate():
    import listening_batch as lb
    from scipy.stats import rankdata
    frozen = c.read_json(OUT / 'freeze.json')
    if (OUT / 'evaluation.json').exists():
        raise SystemExit('evaluation.json exists; the evaluation runs once')
    changed = [f for f, h in frozen['sha256'].items() if sha256(c.ROOT / f) != h]
    assert not [f for f in changed if not f.startswith('tools/')], f'frozen files changed: {changed}'  # code changes are listed below, not hidden
    began = time.monotonic()
    models = dict(v2=OUT / 'v2', v1=V1)
    cal, fixed = c.read_json(OUT / 'calibration.json')['heads'], frozen_scaling()
    scale = dict(v2=('v2', cal['v2']), v1=('v1', cal['v1']), v1_frozen=('v1', fixed))

    # C1: synthetic test split
    base, zb = score_cached(models, FOLDERS, lambda r: r['split'] == 'test' and r['production_view'] != 'both')
    ctrl, zc = score_cached(models, (CONTROLS,), lambda r: r['split'] == 'test')
    stored, at = c.read_json(V1 / 'test_logits.json'), {r['id']: i for i, r in enumerate(base)}
    v1_again = max(float(np.max(np.abs(np.array([zb['v1'][k][at[i]] for i in stored['ids'] if i in at]) -
                                       np.array([x for i, x in zip(stored['ids'], stored['logits'][k]) if i in at])))) for k in zb['v1'])
    assert v1_again < 2e-3, v1_again
    rows = base + ctrl
    net = {n: np.concatenate([ensemble(zb[m], s), ensemble(zc[m], s)]) for n, (m, s) in scale.items()}
    p = pairs(rows)
    meta = c.read_json(key_tempo.RUN / 'anchors.json')
    group = components([(r['anchor_id'], r['partner']) for r in rows if r['partner']] + [(a, m['partners'][k]['source_id']) for a, m in meta.items() for k in DROP])
    c1, units = {}, dict(anchor=lambda a: a, component=lambda a: group.get(a, a))
    for kind in WITHIN + BETWEEN + DROP + ('eq', 'harmony'):
        c1[kind] = dict(pairs=len(p[kind]))
        for unit, f in units.items():
            point, reps, n_units = pair_stats(p[kind], net, f, seed=len(kind))
            c1[kind][unit] = dict(units=n_units, win={k: round(v, 4) for k, v in point.items()},
                                  v2_minus_v1=dict(point=round(point['v2'] - point['v1'], 4), **q(reps['v2'] - reps['v1'])),
                                  v2_minus_v1_frozen=dict(point=round(point['v2'] - point['v1_frozen'], 4), **q(reps['v2'] - reps['v1_frozen'])))
            if kind == 'eq':
                c1[kind][unit]['abs_win_minus_half_v2_minus_v1'] = dict(point=round(abs(point['v2'] - .5) - abs(point['v1'] - .5), 4), **q(np.abs(reps['v2'] - .5) - np.abs(reps['v1'] - .5)))
    for unit, f in units.items():  # C1b: the macro over the three between-recording faults, paired
        stats = [pair_stats(p[k], net, f, seed=len(k)) for k in BETWEEN]
        macro = {n: np.mean([s[1][n] for s in stats], 0) for n in net}
        c1.setdefault('between_macro', {})[unit] = dict(win={n: round(float(np.mean([s[0][n] for s in stats])), 4) for n in net},
                                                         v2_minus_v1=dict(point=round(float(np.mean([s[0]['v2'] - s[0]['v1'] for s in stats])), 4), **q(macro['v2'] - macro['v1'])))
    for kind in BETWEEN + ('eq',):
        m = level_matched(rows, p[kind])
        if m:
            point, reps, n_units = pair_stats(m, net, units['anchor'], seed=len(kind) + 100)
            c1[kind]['level_matched'] = dict(pairs=len(m), win={k: round(v, 4) for k, v in point.items()}, v2_minus_v1=dict(point=round(point['v2'] - point['v1'], 4), **q(reps['v2'] - reps['v1'])))
    disp = {n: np.array([z[g] - z[b] for g, b, _ in p['eq']]) for n, z in net.items()}
    c1['eq']['mean_toward_minus_away'] = {n: round(float(v.mean()), 4) for n, v in disp.items()}
    eq_anchor = np.array([a for *_, a in p['eq']])
    idx = np.random.default_rng(1).integers(0, len(eq_anchor), size=(10000, len(eq_anchor)))
    c1['eq']['displacement_v2_minus_v1'] = dict(point=round(float(disp['v2'].mean() - disp['v1'].mean()), 4), **q((disp['v2'] - disp['v1'])[idx].mean(1)))
    claims = {}
    h = c1['harmony']['anchor']
    claims['C1a harmony between recordings: v2 - v1-recal, 95% CI lower bound > 0'] = h['v2_minus_v1']['p2.5'] > 0
    b = c1['between_macro']['anchor']
    claims['C1b between-recording faults: macro >= .80, each >= .70, macro v2 - v1-recal one-sided 95% bound > -.05'] = bool(
        b['win']['v2'] >= .80 and all(c1[k]['anchor']['win']['v2'] >= .70 for k in BETWEEN) and b['v2_minus_v1']['p5'] > -.05)
    for k in WITHIN:
        d = c1[k]['anchor']['v2_minus_v1']
        claims[f'C1c keeps {k}: one-sided 95% bound of v2 - v1-recal > -.05'] = 'holds' if d['p5'] > -.05 else 'fails' if d['p95'] < -.05 else 'inconclusive'
    e = c1['eq']['anchor']['abs_win_minus_half_v2_minus_v1']
    claims['C1d less EQ preference (|win - .5| smaller than v1-recal, 95% CI below 0)'] = e['p97.5'] < 0

    # C2: the listening batch
    batch = c.read_json(lb.OUT / 'scores.json')
    seams_of = {r['id']: r for r in c.read_json(lb.OUT / 'seams.json')}
    rri, picks = c.read_json(lb.OUT / 'production_rri.json'), c.read_json(lb.OUT / 'picks.json')
    frames, low, lefts, rights = batch_frames([c.ROOT / seams_of[r['id']]['path'] for r in batch])
    zr = batch_logits(models, frames, low)
    real = {n: ensemble(zr[m], s) for n, (m, s) in scale.items()}
    again = float(np.max(np.abs(real['v1_frozen'] - np.array([r['key+tempo mean'] for r in batch]))))
    assert again < .02, f'frozen v1 is not reproduced on the listening batch ({again})'
    renders = c.read_json(RENDERS / 'renders.json')
    paths = [RENDERS / f"{m['id']}_{side}.wav" for m in renders for side in ('toward', 'away')]
    frames_eq, low_eq, lefts_eq, rights_eq = batch_frames(paths)
    ze = batch_logits(models, frames_eq, low_eq)
    eqs = {n: ensemble(ze[m], s).reshape(-1, 2) for n, (m, s) in scale.items()}
    seams = defaultdict(list)
    for i, r in enumerate(batch):
        seams[r['song'], r['part']].append(i)
    order = sorted(seams)
    modern = {key: sorted([i for i in seams[key] if batch[i]['kind'] == 'modern'], key=lambda i: batch[i]['k']) for key in order}
    passed = np.array([-r['same_tempo'] <= 2 for r in batch])  # score_seams.BROKEN
    ltas = np.array([rri[r['id']]['ltas'] for r in batch])
    songs = sorted({s for s, _ in order})
    pick_idx = np.random.default_rng(2).integers(0, len(songs), size=(20000, len(songs)))
    seam_rows = [[j for j, key in enumerate(order) if key[0] == s] for s in songs]

    def by_song(values):  # bootstrap replicates of the mean over seams, resampling songs with all their seams
        values = np.asarray(values, dtype=float)
        sums, counts = np.array([values[r].sum() for r in seam_rows]), np.array([len(r) for r in seam_rows], dtype=float)
        return sums[pick_idx].sum(1) / counts[pick_idx].sum(1)
    c2 = dict(v1_frozen_reproduced_max_diff=round(again, 4), v1_test_logits_reproduced_max_diff=round(v1_again, 5))
    rho = {n: np.array([spearman(z[modern[k]], ltas[modern[k]]) for k in order]) for n, z in real.items()}
    collapsed = {n: int(np.sum(np.isnan(v))) for n, v in rho.items()}
    for n in rho:
        rho[n] = np.where(np.isnan(rho[n]), rho['v1'] if n == 'v2' else 0., rho[n])  # a constant-score seam gets no credit (FINAL_PROPOSAL.md)
    c2['C2a'] = dict(mean_rho={n: round(float(v.mean()), 4) for n, v in rho.items()}, positive_seams={n: int(np.sum(v > 0)) for n, v in rho.items()}, constant_score_seams=collapsed,
                     v2=dict(**q(by_song(rho['v2']))), v2_minus_v1=dict(point=round(float((rho['v2'] - rho['v1']).mean()), 4), **q(by_song(rho['v2'] - rho['v1']))),
                     v2_minus_v1_frozen=dict(point=round(float((rho['v2'] - rho['v1_frozen']).mean()), 4), **q(by_song(rho['v2'] - rho['v1_frozen']))))
    gated = {n: z - 100 * ~passed for n, z in real.items()}
    c2['C2a']['beat_gated_mean_rho'] = {n: round(float(np.nanmean([spearman(z[modern[k]], ltas[modern[k]]) for k in order])), 4) for n, z in gated.items()}
    at_take = {r['id']: i for i, r in enumerate(batch)}
    take_seam = np.array([order.index((m['song'], m['part'])) for m in renders])
    sd = {n: np.array([np.std(z[modern[k]]) for k in order]) for n, z in real.items()}
    delta = {n: v[:, 0] - v[:, 1] for n, v in eqs.items()}
    seam_delta = {n: np.array([d[take_seam == j].mean() for j in range(len(order))]) for n, d in delta.items()}
    c2['C2b'] = dict(mean_delta={n: round(float(d.mean()), 4) for n, d in delta.items()},
                     toward_wins={n: round(float(np.mean((v[:, 0] > v[:, 1]) + .5 * (v[:, 0] == v[:, 1]))), 4) for n, v in eqs.items()},
                     delta_in_within_seam_sd={n: round(float(delta[n].mean() / sd[n].mean()), 3) for n in delta},
                     v1_delta=q(by_song(seam_delta['v1'])), v1_frozen_delta=q(by_song(seam_delta['v1_frozen'])),
                     v2_minus_v1=dict(point=round(float((delta['v2'] - delta['v1']).mean()), 4), **q(by_song(seam_delta['v2'] - seam_delta['v1']))),
                     v2_minus_v1_frozen=dict(point=round(float((delta['v2'] - delta['v1_frozen']).mean()), 4), **q(by_song(seam_delta['v2'] - seam_delta['v1_frozen']))))
    # per-pair render checks: level of the new part next to the seam (the scorer's windows), crest factor, achieved tone balance
    edge, checks = round(.025 * c.SR), []
    for j, m in enumerate(renders):
        levels = []
        for i in (2 * j, 2 * j + 1):
            x = lefts_eq[i] if m['part'] == 'entry' else rights_eq[i]
            levels.append([10 * np.log10(np.mean((x[-edge - round(t * c.SR):-edge] if m['part'] == 'entry' else x[edge:edge + round(t * c.SR)]) ** 2) + 1e-10) for t in (.4, 1.5, 3.9)])
        ys = [lb.read(paths[i]) for i in (2 * j, 2 * j + 1)]
        parts = [batch_split(y, m['part']) for y in ys]
        crest = [20 * np.log10(np.abs(a.mean(1)).max() / np.sqrt(np.mean(a.mean(1) ** 2))) for a, _ in parts]
        dist = [ltas_distance(a.mean(1), o.mean(1), lb.SR) for a, o in parts]
        checks.append(dict(id=m['id'], part=m['part'], level_gap_db=round(float(np.max(np.abs(np.subtract(*levels)))), 3), crest_gap_db=round(float(crest[0] - crest[1]), 3),
                           ltas_toward=round(dist[0], 3), ltas_away=round(dist[1], 3), ltas_unprocessed=round(ltas_distance(*[x.mean(1) for x in batch_split(lb.read(c.ROOT / seams_of[m['id']]['path']), m['part'])], lb.SR), 3)))
    ok = np.array([x['level_gap_db'] <= .5 for x in checks])
    c2['C2b']['render_checks'] = {part: dict(pairs=int(sum(x['part'] == part for x in checks)), level_within_half_db=round(float(np.mean([x['level_gap_db'] <= .5 for x in checks if x['part'] == part])), 3),
                                             median_level_gap_db=round(float(np.median([x['level_gap_db'] for x in checks if x['part'] == part])), 3),
                                             median_crest_gap_db=round(float(np.median([x['crest_gap_db'] for x in checks if x['part'] == part])), 3),
                                             toward_closer_to_b=round(float(np.mean([x['ltas_toward'] < x['ltas_away'] for x in checks if x['part'] == part])), 3),
                                             order_toward_unprocessed_away=round(float(np.mean([x['ltas_toward'] < x['ltas_unprocessed'] < x['ltas_away'] for x in checks if x['part'] == part])), 3))
                                      for part in ('entry', 'exit')}
    c2['C2b']['level_ok_only'] = dict(takes=int(ok.sum()), mean_delta={n: round(float(d[ok].mean()), 4) for n, d in delta.items()},
                                      v2_minus_v1=round(float((delta['v2'] - delta['v1'])[ok].mean()), 4))
    claims['C2a reduced LTAS association: 95% CI of mean(rho_v2 - rho_v1-recal) below 0'] = c2['C2a']['v2_minus_v1']['p97.5'] < 0
    claims['C2a no meaningful positive association: one-sided 95% upper bound of mean rho_v2 < .10'] = c2['C2a']['v2']['p95'] < .10
    claims['C2a neutral: 90% CI of mean rho_v2 inside [-.10, .10]'] = bool(c2['C2a']['v2']['p5'] > -.10 and c2['C2a']['v2']['p95'] < .10)
    claims['C2b v1-recal is sensitive to the EQ toward B: one-sided 95% lower bound of its mean delta > 0'] = c2['C2b']['v1_delta']['p5'] > 0
    claims['C2b v2 less sensitive: one-sided 95% upper bound of mean(delta_v2 - delta_v1-recal) < 0'] = c2['C2b']['v2_minus_v1']['p95'] < 0

    # descriptive: picks under the deployed rule, non-collapse, own against modern, single production features
    pick, ranks, base_rank, kinds = {}, defaultdict(list), [], []
    for j, key in enumerate(order):
        ids = modern[key]
        rank = rankdata(ltas[ids])  # 8 = most like B; ties share
        ok_here = passed[ids]
        base_rank.append(rank[ok_here].mean() if ok_here.any() else rank.mean())
        kinds.append('none pass' if not ok_here.any() else 'one passes' if ok_here.sum() == 1 else 'two or more pass')
        for n, z in gated.items():
            choice = int(np.argmax(z[ids]))
            ranks[n].append(rank[choice])
            pick.setdefault(n, []).append(batch[ids[choice]]['k'])
        ranks['v1_frozen_pick'].append(rank[[batch[i]['k'] for i in ids].index(picks[f'{key[0]}_{key[1]}']['scorer'])])
    kinds, base_rank = np.array(kinds), np.array(base_rank)
    subsets = {'all 32': kinds != '', 'changeable 28': kinds != 'one passes', 'two or more pass 26': kinds == 'two or more pass'}
    c2['picks'] = {name: dict(seams=int(m.sum()), random_beat_eligible=round(float(base_rank[m].mean()), 3), **{n: round(float(np.array(v)[m].mean()), 3) for n, v in ranks.items()})
                   for name, m in subsets.items()}
    c2['picks']['frozen v1 recomputed: picks that differ from picks.json'] = int(sum(a != b for a, b in zip(pick['v1_frozen'], [picks[f'{s}_{p}']['scorer'] for s, p in order])))
    c2['picks']['v2 pick differs from frozen v1 pick'] = int(sum(a != b for a, b in zip(pick['v2'], [picks[f'{s}_{p}']['scorer'] for s, p in order])))
    c2['picks']['v2 picks'] = {f'{s}_{p}': k for (s, p), k in zip(order, pick['v2'])}
    agree = {}
    for m in ('v2', 'v1'):  # do the seeds of one head order a seam's eight takes alike?
        for system in SYSTEMS:
            keys = [k for k in zr[m] if k.startswith(system + '_s')]
            per_seam = [np.mean([spearman(zr[m][keys[a]][modern[k]], zr[m][keys[b]][modern[k]]) for a, b in ((0, 1), (0, 2), (1, 2))]) for k in order]
            agree[f'{m} {system}'] = round(float(np.nanmean(per_seam)), 3)
    c2['non_collapse'] = dict(inter_seed_spearman=agree, within_seam_sd={n: round(float(v.mean()), 4) for n, v in sd.items()})
    own = {}
    for n, z in real.items():
        d = [np.mean(z[[i for i in seams[k] if batch[i]['kind'] == 'own' and passed[i]]]) - np.mean(z[[i for i in seams[k] if batch[i]['kind'] == 'modern' and passed[i]]])
             for k in order if any(batch[i]['kind'] == 'own' and passed[i] for i in seams[k]) and any(batch[i]['kind'] == 'modern' and passed[i] for i in seams[k])]
        own[n] = dict(seams=len(d), mean=round(float(np.mean(d)), 3), own_higher=int(np.sum(np.array(d) > 0)))
    c2['own_minus_modern_beat_passing'] = own
    c2['single_production_features'] = {f: {n: round(float(np.nanmean([spearman(z[modern[k]], np.array([rri[batch[i]['id']][f] for i in modern[k]])) for k in order])), 4) for n, z in real.items()}
                                        for f in ('ltas', 'bright', 'width', 'crest')}
    out = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), freeze=frozen['at'], verdict=frozen['verdict'], code_changed_since_freeze=changed,
               code_sha256={f.relative_to(c.ROOT).as_posix(): sha256(f) for f in CODE}, claims=claims, C1=c1, C2=c2, seconds=round(time.monotonic() - began))
    c.write_json(OUT / 'evaluation.json', out)
    c.write_json(OUT / 'batch_scores.json', [dict(id=r['id'], song=r['song'], part=r['part'], kind=r['kind'], k=r['k'], same_tempo=r['same_tempo'],
                                                  **{n: round(float(z[i]), 4) for n, z in real.items()}) for i, r in enumerate(batch)])
    c.write_json(RENDERS / 'checks.json', [dict(x, **{f'{n} toward': round(float(v[j, 0]), 4) for n, v in eqs.items()}, **{f'{n} away': round(float(v[j, 1]), 4) for n, v in eqs.items()})
                                           for j, x in enumerate(checks)])
    print(json.dumps(dict(claims=claims, C2a=c2['C2a'], C2b={k: v for k, v in c2['C2b'].items() if k != 'render_checks'}, picks=c2['picks']['all 32']), indent=1))


# ---- post hoc, after the evaluation (models, decision and claims unchanged) ------------------------------------------------------------------

LEVEL = [0, 6, 7, 8, 9, 10, 11, 12]  # the low features that measure level: rms jump, the three window jumps, their sizes


def clamped_effect(v, units_of_pair, n=20000, seed=3):
    """v: {system: [pairs, 2] scores (toward, away)}; mean delta, toward win rate and cluster-bootstrap percentiles (units_of_pair: unit per pair)."""
    units = sorted(set(units_of_pair))
    where = np.array([units.index(u) for u in units_of_pair])
    idx = np.random.default_rng(seed).integers(0, len(units), size=(n, len(units)))
    count = np.bincount(where, minlength=len(units)).astype(float)
    reps = {s: np.bincount(where, weights=x[:, 0] - x[:, 1], minlength=len(units))[idx].sum(1) / count[idx].sum(1) for s, x in v.items()}
    return dict(pairs=len(where), units=len(units), mean_delta={s: round(float((x[:, 0] - x[:, 1]).mean()), 4) for s, x in v.items()},
                toward_wins={s: round(float(np.mean((x[:, 0] > x[:, 1]) + .5 * (x[:, 0] == x[:, 1]))), 4) for s, x in v.items()},
                v1_delta=q(reps['v1']), v2_delta=q(reps['v2']), v2_minus_v1=q(reps['v2'] - reps['v1']))


def joint_stats(groups, net, unit_of, n=10000, seed=0):
    """groups: {name: pairs}. One bootstrap resample of units shared by every group and system; unit_of(name, anchor) names a pair's unit.
    Returns {name: {system: (win rate, replicates)}} and the number of units."""
    units = sorted({unit_of(name, a) for name, p in groups.items() for *_, a in p})
    u = {x: j for j, x in enumerate(units)}
    idx = np.random.default_rng(seed).integers(0, len(units), size=(n, len(units)))
    out = {}
    for name, p in groups.items():
        where = np.array([u[unit_of(name, a)] for *_, a in p])
        count = np.bincount(where, minlength=len(units)).astype(float)
        out[name] = {}
        for system, z in net.items():
            s = np.bincount(where, weights=wins(z, p), minlength=len(units))
            out[name][system] = (float(s.sum() / count.sum()), s[idx].sum(1) / np.maximum(count[idx].sum(1), 1))
    return out, len(units)


def posthoc():
    """Two sensitivity analyses that evaluate could not give; the frozen models, the decision and evaluation.json are not changed."""
    if (OUT / 'posthoc.json').exists():
        raise SystemExit('posthoc.json exists; refusing to overwrite')
    frozen, done = c.read_json(OUT / 'freeze.json'), c.read_json(OUT / 'evaluation.json')
    changed = [f for f, h in frozen['sha256'].items() if sha256(c.ROOT / f) != h]
    assert not [f for f in changed if not f.startswith('tools/')], changed
    models = dict(v2=OUT / 'v2', v1=V1)
    cal = c.read_json(OUT / 'calibration.json')['heads']
    scale = dict(v2=('v2', cal['v2']), v1=('v1', cal['v1']), v1_frozen=('v1', frozen_scaling()))
    # 1. between-recording, EQ and harmony pairs, resampling partner recordings (each partner serves up to three anchors), and the
    #    between-recording macro with one resample shared by its three kinds (evaluate resampled each kind on its own)
    base, zb = score_cached(models, FOLDERS, lambda r: r['split'] == 'test' and r['production_view'] == 'clean' and r['kind'] in ('b_same_era', 'b_clash'))
    ctrl, zc = score_cached(models, (CONTROLS,), lambda r: r['split'] == 'test')
    rows = base + ctrl
    net = {n: np.concatenate([ensemble(zb[m], s), ensemble(zc[m], s)]) for n, (m, s) in scale.items()}
    p = pairs(rows)
    partner_of = {(r['anchor_id'], r['kind']): r['partner'] for r in rows}
    for key in BETWEEN + ('eq', 'harmony'):  # the same pairs and scores as the evaluation (which stored 4 decimals)
        assert abs(float(wins(net['v2'], p[key]).mean()) - done['C1'][key]['anchor']['win']['v2']) < 6e-5, key
    out = dict(at=time.strftime('%Y-%m-%d %H:%M:%S'), note='post hoc, after evaluation.json; sensitivity only; models, decision and claims unchanged')

    def summary(per, n_units):
        return dict(units=n_units, win={k: round(v[0], 4) for k, v in per.items()}, v2_minus_v1=dict(point=round(per['v2'][0] - per['v1'][0], 4), **q(per['v2'][1] - per['v1'][1])))
    groups = {k: p[k] for k in BETWEEN}
    for unit, f in (('anchor', lambda name, a: a), ('partner', lambda name, a: partner_of[a, name])):
        stats, n_units = joint_stats(groups, net, f, seed=9)
        out[f'between by {unit}'] = {k: summary(v, n_units) for k, v in stats.items()}
        out[f'between by {unit}']['macro'] = dict(win={s: round(float(np.mean([stats[k][s][0] for k in BETWEEN])), 4) for s in net},
                                                  v2_minus_v1=q(np.mean([stats[k]['v2'][1] - stats[k]['v1'][1] for k in BETWEEN], 0)))
    stats, n_units = joint_stats({'eq': p['eq']}, net, lambda name, a: partner_of[a, 'partner_away'], seed=10)
    out['eq by partner'] = dict(summary(stats['eq'], n_units), abs_win_minus_half_v2_minus_v1=q(np.abs(stats['eq']['v2'][1] - .5) - np.abs(stats['eq']['v1'][1] - .5)))
    for role in ('b_same_era', 'b_clash'):
        stats, n_units = joint_stats({'harmony': p['harmony']}, net, lambda name, a, role=role: partner_of[a, role], seed=11)
        out[f'harmony by {role} partner'] = summary(stats['harmony'], n_units)
    # 2. the EQ effect with the scorer's level features held fixed: they are inputs of the heads, so the toward / away seams get the level
    #    features of their control (synthetic: the anchor's partner_moved row; listening batch: the unprocessed take). MERT and the
    #    spectral low features still hear the EQ; what remains is the tone balance, not the level the levelling left behind.
    control = {r['anchor_id']: r['low'] for r in ctrl if r['kind'] == 'partner_moved'}

    def clamp(r):
        low = list(r['low'])
        for i in LEVEL:
            low[i] = control[r['anchor_id']][i]
        return low
    eq_rows, ze = score_cached(models, (CONTROLS,), lambda r: r['split'] == 'test' and r['kind'] in ('partner_toward', 'partner_away'), low_of=clamp)
    at = {(r['anchor_id'], r['kind']): i for i, r in enumerate(eq_rows)}
    anchors = sorted({r['anchor_id'] for r in eq_rows})
    v = {n: (lambda z: np.array([[z[at[a, 'partner_toward']], z[at[a, 'partner_away']]] for a in anchors]))(ensemble(ze[m], s)) for n, (m, s) in scale.items()}
    out['synthetic eq, level features of the control'] = dict(by_partner=clamped_effect(v, [partner_of[a, 'partner_away'] for a in anchors], n=10000), by_anchor=clamped_effect(v, anchors, n=10000))
    import listening_batch as lb
    from compare_measures import rendered
    import librosa
    made = c.read_json(RENDERS / 'renders.json')
    seams_of = {r['id']: r for r in c.read_json(lb.OUT / 'seams.json')}
    plain = np.array([rendered(librosa.resample(lb.read(c.ROOT / seams_of[m['id']]['path']).mean(1), orig_sr=lb.SR, target_sr=c.SR))[2] for m in made])
    frames, low, _, _ = batch_frames([RENDERS / f"{m['id']}_{side}.wav" for m in made for side in ('toward', 'away')])
    low = np.array(low, dtype=np.float64)
    out['batch eq renders: level jumps of the EQ renders minus the unprocessed take, median |dB| over .4 / 1.5 / 3.9 s'] = {
        side: [round(float(np.median(np.abs(low[j::2][:, i] - plain[:, i]))), 3) for i in LEVEL[1:4]] for j, side in enumerate(('toward', 'away'))}
    out['synthetic eq: level jumps of toward / away minus their control, median |dB| over .4 / 1.5 / 3.9 s'] = {
        kind: [round(float(np.median([abs(r['low'][i] - control[r['anchor_id']][i]) for r in eq_rows if r['kind'] == kind])), 3) for i in LEVEL[1:4]]
        for kind in ('partner_toward', 'partner_away')}
    for j in range(len(made)):
        low[2 * j, LEVEL] = low[2 * j + 1, LEVEL] = plain[j, LEVEL]
    zr = batch_logits(models, frames, low)
    v = {n: ensemble(zr[m], s).reshape(-1, 2) for n, (m, s) in scale.items()}
    batch = c.read_json(OUT / 'batch_scores.json')
    order = sorted({(r['song'], r['part']) for r in batch})
    sd = {n: float(np.mean([np.std([r[n] for r in batch if (r['song'], r['part']) == key and r['kind'] == 'modern']) for key in order])) for n in scale}
    eff = clamped_effect(v, [m['song'] for m in made])
    eff['delta_in_within_seam_sd'] = {n: round(eff['mean_delta'][n] / sd[n], 3) for n in v}
    out['batch eq renders, level features of the unprocessed take'] = eff

    c.write_json(OUT / 'posthoc.json', out)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    dict(check=check, train=train, controls=controls, counterfactual=counterfactual, decide=decide, freeze=freeze, evaluate=evaluate, posthoc=posthoc)[sys.argv[1]]()
