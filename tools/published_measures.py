r"""Measures of other papers for a seam, as baselines for the scorer. Nothing is trained or tuned here.

Every clip is mono at 32 kHz with the seam in the middle; higher always means better.
  surprise        LoopGen's seam perplexity (arXiv 2504.04466): MusicGen medium without text reads the clip up to the join; minus its mean
                  cross-entropy for the first codebook in the 5 token frames (0.1 s) from there, like their evaluations.py
  surprise_half   the same over 0.5 s and all four codebooks, the window fixed on 2026-12-04 (BASELINE_NOTES.md)
  audiobox_enjoy, audiobox_production   Audiobox Aesthetics (arXiv 2502.05139), content enjoyment and production quality, of the 10 s around the seam
  muq_eval        MuQ-Eval A1 (arXiv 2603.22677), musical impression, of the same 10 s
  clap            cosine of the LAION-CLAP embeddings (laion/clap-htsat-unfused, Apache-2.0; larger_clap_music's published weights give every text the same embedding) of the two sides
  beat, bar, tempo  not a published seam measure: Beat This! (ISMIR 2024) finds beats and downbeats on each side by itself; minus the distance of the two
                  beat grids at the seam (0-0.5 beat), of the two bar grids (0-0.5 bar), and minus the log tempo ratio (half and double time count as equal)
  one_grid        ours, 2026-12-08: minus how much better (log odds) each side's beat probabilities fit a grid of their own than one grid through the
                  seam, which may go to half or double time. Unlike "beat" it hears a new tempo and says nothing where the tracker is unsure, as in much
                  generated R&B. The scorer's beat rule until 2026-12-10
  same_tempo      the same with one grid that keeps the tempo, so that a seam into half or double time breaks it too: the scorer's beat rule since
                  2026-12-10, after a pilot listener had scored such seams lowest. On the known faults it does about as well as one_grid; over 2 are 2 % of
                  good generated seams (one_grid 1 %) and, with 4 s a side, 18 % of natural seams in real music (8 %)
  tempo_level     minus |log2| of the ratio of the two sides' best grid periods: 0 the same tempo, -1 half or double time
The first two ask how unexpected the join is, clap how alike the sides are, Audiobox and MuQ-Eval how good the music sounds, whatever the join does.
MusicGen and MuQ weights are CC-BY-NC, Audiobox CC-BY, MuQ-Eval's head MIT. MuQ's and Audiobox's model code is read from their PyPI packages,
unpacked in .cache/packages/sources (muq 0.1.0, audiobox-aesthetics 0.0.4); MuQ-Eval's pooling and head are written out below.
"""
import sys
import types
from functools import lru_cache

import numpy as np

import cross_era_training as c

RATE, HUB, SOURCES = 32000, c.ROOT.parent / 'final/checkpoints/hf-hub', c.ROOT / '.cache/packages/sources'
home = lambda name: next((HUB / f"models--{name.replace('/', '--')}" / 'snapshots').iterdir())  # noqa: E731


def batches(clips, n):
    import torch
    for lo in range(0, len(clips), n):
        yield torch.from_numpy(np.stack(clips[lo:lo + n]).astype(np.float32)).cuda()


def losses(clips, joins, frames=25):
    """Per clip MusicGen's cross-entropy [4 codebooks, frames of 20 ms] from the join on.
    joins: where each join starts, in seconds from the clip's middle (0 for a cut or the fade into B, -0.25 for the fade out of it)."""
    import torch
    from transformers import MusicgenForConditionalGeneration
    model = MusicgenForConditionalGeneration.from_pretrained(str(home('facebook/musicgen-medium')), local_files_only=True).eval()
    model.decoder.half()
    model.text_encoder = None
    model.cuda()
    special, width, found, at = model.config.decoder.pad_token_id, model.config.decoder.hidden_size, [], 0
    with torch.inference_mode():
        for x in batches(clips, 8):
            codes = model.audio_encoder.encode(x[:, None]).audio_codes[0]  # [clips, 4, frames], 50 a second
            b, k, _ = codes.shape
            start = [round((x.shape[1] / 2 / RATE + j) * 50) for j in joins[at:at + b]]
            at += b
            codes = codes[..., :max(start) + frames]
            t = codes.shape[-1]
            ids = torch.full((b, k, t + k), special, device='cuda')
            for q in range(k):  # codebook q is q steps late
                ids[:, q, q + 1:q + 1 + t] = codes[:, q, :t + k - q - 1]
            # no text: the decoder attends to one zero vector, as get_unconditional_inputs gives it
            out = model.decoder(input_ids=ids.reshape(b * k, -1), encoder_hidden_states=torch.zeros(b, 1, width, device='cuda', dtype=torch.half)).logits
            out = out.reshape(b, k, t + k, -1).float()
            loss = torch.stack([torch.nn.functional.cross_entropy(out[:, q, q:q + t].transpose(1, 2), codes[:, q], reduction='none') for q in range(k)], 1)
            found += [v[:, s:s + frames].cpu().numpy() for v, s in zip(loss, start)]
    del model
    torch.cuda.empty_cache()
    return np.stack(found)


def surprise(clips, joins):
    v = losses(clips, joins)
    return dict(surprise=-v[:, 0, :5].mean(1), surprise_half=-v.mean((1, 2)))


def middle(clips, rate):
    """The 10 s around the seam (or the whole clip if shorter) at another rate."""
    import torch
    import torchaudio
    n = min(len(clips[0]) // 2, 5 * RATE)
    return [torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y[len(y) // 2 - n:len(y) // 2 + n], dtype=np.float32)), RATE, rate).numpy() for y in clips]


def audiobox(clips):
    import torch
    sys.path.append(str(SOURCES / 'audiobox'))
    from audiobox_aesthetics.model.aes import AesMultiOutput
    model, out = AesMultiOutput.from_pretrained(str(home('facebook/audiobox-aesthetics'))).eval().cuda(), dict(CE=[], PQ=[])
    with torch.inference_mode():
        for x in batches(middle(clips, 16000), 16):
            for k, v in model(dict(wav=x[:, None])).items():
                if k in out:
                    out[k] += (v.float() * model.target_transform[k]['std'] + model.target_transform[k]['mean']).tolist()
    return dict(audiobox_enjoy=out['CE'], audiobox_production=out['PQ'])


def muq_eval(clips):
    import torch
    from torch import nn

    class Dot(dict):  # what MuQ needs of easydict
        def __getattr__(self, k):
            try:
                return self[k]
            except KeyError:
                raise AttributeError(k) from None
    sys.modules.setdefault('easydict', types.SimpleNamespace(EasyDict=Dot))
    sys.modules.setdefault('muq', types.ModuleType('muq')).__path__ = [str(SOURCES / 'muq/muq-0.1.0/src/muq')]  # leaves out MuLan and what it needs
    from muq.muq.muq import MuQ, MuQConfig
    state = torch.load(home('zhudi2825/MuQ-Eval-A1') / 'model_state_dict.pt', map_location='cpu', weights_only=True)
    state = state.get('model_state', state)
    encoder = MuQ(MuQConfig(**c.read_json(home('OpenMuQ/MuQ-large-msd-iter') / 'config.json')))
    part = lambda prefix: {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}  # noqa: E731
    encoder.load_state_dict(part('encoder.encoder.'))
    pool = nn.Sequential(nn.Linear(1024, 128), nn.Tanh(), nn.Linear(128, 1))
    pool.load_state_dict(part('encoder.pooling.attention.'))
    head = nn.Sequential(nn.Linear(1024, 256), nn.GELU(), nn.Dropout(0), nn.Linear(256, 1))
    head.load_state_dict(part('heads.MI.mlp.'))
    net, out = nn.ModuleList([encoder, pool, head]).eval().cuda(), []
    with torch.inference_mode():
        for x in batches(middle(clips, 24000), 8):
            h = net[0](x).last_hidden_state
            out += net[2]((pool(h).softmax(1) * h).sum(1))[:, 0].tolist()
    return dict(muq_eval=out)


def clap_embed(sides=None, texts=None):
    """Unit CLAP embeddings of mono audio at 32 kHz or of texts."""
    import torch
    import torchaudio
    from transformers import ClapModel, ClapProcessor
    model, processor, out = ClapModel.from_pretrained(str(home('laion/clap-htsat-unfused'))).eval().cuda(), ClapProcessor.from_pretrained(str(home('laion/clap-htsat-unfused'))), []
    with torch.inference_mode():
        if texts:
            out = [model.get_text_features(**{k: v.cuda() for k, v in processor(text=texts, return_tensors='pt', padding=True).items()})]
        for lo in range(0, len(sides or []), 16):
            x = [torchaudio.functional.resample(torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), RATE, 48000).numpy() for y in sides[lo:lo + 16]]
            out.append(model.get_audio_features(**{k: v.cuda() for k, v in processor(audios=x, sampling_rate=48000, return_tensors='pt').items()}))
    return torch.nn.functional.normalize(torch.cat(out).float(), dim=-1).cpu().numpy()


def clap(clips):
    v = clap_embed([x for y in clips for x in (y[:len(y) // 2], y[len(y) // 2:])])
    return dict(clap=(v[::2] * v[1::2]).sum(1))


PERIODS = 50 * np.exp(np.arange(np.log(.3), np.log(1.5), .01))  # frames a beat, 1 % apart
START = np.cumsum([0, *np.ceil(PERIODS).astype(int)])  # where each period's grids begin in fits()
SAME, OCTAVES = (0,), (-69, 0, 69)  # steps of PERIODS between the two sides' tempos for one grid: the same, or also half and double (log 2 / .01)


@lru_cache(None)
def beat_grids(n):
    """Per period its grids, one for every frame of phase: their points' frames, counted from the seam, and weights that fall off with 4 s."""
    out = []
    for p in PERIODS:
        t = np.arange(int(np.ceil(p)))[:, None] + p * np.arange(int(n / p) + 1)
        i = np.round(t).astype(int)
        out.append((np.where(i < n, i, 0), np.where(i < n, np.exp(-t / 200), 0)))
    return out


@lru_cache(None)
def through_seam(octaves=SAME):
    """The (left, right) grids that make one: tempos within 3 % (with OCTAVES also half or double), points within .06 beat."""
    xs, ys = [], []
    for j, q in enumerate(PERIODS):
        for octave in octaves:
            for i in range(max(j + octave - 3, 0), min(j + octave + 4, len(PERIODS))):
                p = PERIODS[i]
                step = min(p, q) if octave else (p + q) / 2
                m = np.add.outer(np.arange(np.ceil(p)), np.arange(np.ceil(q))) % step
                x, y = np.nonzero(np.minimum(m, step - m) <= max(1, round(.06 * step)))
                xs.append(START[i] + x)
                ys.append(START[j] + y)
    return np.concatenate(xs), np.concatenate(ys)


def fits(a):
    """How well every grid (by period, then phase) fits one side's beat probability, its first frame at the seam: the weighted sum of its points' log odds."""
    from scipy.ndimage import maximum_filter1d
    z = maximum_filter1d(np.log((a + .02) / (1.02 - a)), 3, mode='nearest')  # a frame early or late is fine
    return np.concatenate([(z[i] * w).sum(1) for i, w in beat_grids(len(z))])


def beat_rules(left, right):
    """left, right: beat probability, 50 frames a second, the seam at left's end and right's start -> same_tempo, one_grid and tempo_level (see the top).
    The two rules are 0 where one grid through the seam fits as well as a grid for each side."""
    a, b = fits(left[::-1]), fits(right)
    out = {name: -float(a.max() + b.max() - (a[x] + b[y]).max()) for name, (x, y) in (('same_tempo', through_seam(SAME)), ('one_grid', through_seam(OCTAVES)))}
    left_period, right_period = (PERIODS[np.searchsorted(START, np.argmax(f), side='right') - 1] for f in (a, b))
    return dict(out, tempo_level=-abs(float(np.log2(left_period / right_period))))


def rhythm_break(left, right):
    """The scorer's beat rule: how much better each side fits a grid of its own than one grid at the same tempo through the seam."""
    return -beat_rules(left, right)['same_tempo']


def grids(clips):
    import os
    import torch
    os.environ.setdefault('TORCH_HOME', str(c.ROOT.parent / 'final/third_party/torch'))
    sys.path.append(str(c.ROOT.parent / 'final/.venv-prep/Lib/site-packages'))  # where Beat This! is
    from beat_this.inference import Audio2Beats
    track, out = Audio2Beats(checkpoint_path='final0', device='cuda', dbn=False), dict(beat=[], bar=[], tempo=[], one_grid=[], same_tempo=[], tempo_level=[])

    def phase(t, guess=None):
        """(period, time of one grid point next to 0) of the times t around a seam at 0; None if there is no grid."""
        if len(t) < 2:
            return None
        period = guess or float(np.median(np.diff(t)))
        i = np.round((t - t[0]) / period)
        if len(set(i)) > 2:
            period = float(np.polyfit(i, t, 1)[0])
        return period, float(np.median(t - period * np.round((t - t[0]) / period)))

    def gap(a, b):  # in grid steps; a grid at about half or double the other's tempo is first brought to the finer one, so half-time music on the beat is on the beat
        times = round(np.log2(a[0] / b[0]))
        (p, t), (q, u) = (a[0] / 2 ** max(times, 0), a[1]), (b[0] / 2 ** max(-times, 0), b[1])
        d = ((t + p / 2) % p - p / 2 - (u + q / 2) % q + q / 2) / ((p + q) / 2)
        return abs(d - round(d))
    with torch.inference_mode():
        for y in clips:
            k, found, odds = len(y) // 2, [], []
            for x, zero in ((y[:k], k / RATE), (y[k:], 0)):
                logits = track.spect2frames(track.signal2spect(np.ascontiguousarray(x, dtype=np.float32), RATE))
                odds.append(torch.sigmoid(logits[0]).double().cpu().numpy())
                beats, downs = (np.asarray(t) - zero for t in track.frames2beats(*logits))
                beat = phase(beats)
                found.append((beat, phase(downs, 4 * beat[0]) if beat else None))
            for name, v in beat_rules(*odds).items():
                out[name].append(v)
            (a, abar), (b, bbar) = found
            ratio = abs(np.log2(a[0] / b[0])) if a and b else .5
            out['tempo'].append(-abs(ratio - round(ratio)))
            out['beat'].append(-gap(a, b) if a and b else -.25)  # no grid: chance
            out['bar'].append(-gap(abar, bbar) if abar and bbar else -.25)
    return out


def published(clips, joins):
    return {k: np.array(v) for k, v in dict(**grids(clips), **surprise(clips, joins), **clap(clips), **audiobox(clips), **muq_eval(clips)).items()}
