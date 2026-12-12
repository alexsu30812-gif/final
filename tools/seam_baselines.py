r"""Do simple published or planned measures follow the listener better than the trained scorers? All rated seams, 4 s a side.

  ..\final\.venv\Scripts\python.exe tools\seam_baselines.py

Every measure is turned so that higher means smoother; nothing is fitted to the ratings:
  loudness    level difference of the 1.5 s before and after the seam
  mfcc        distance of the sides' mean MFCCs (20)
  mert        cosine distance of the sides' mean MERT features (layer 4, sides apart)
  chroma      chroma distance of the beat before and after
  flux        spectral change across the seam
  smoothness  MuseControlLite's Smoothness Value (arXiv 2506.18729, 4.4): second difference of the novelty curve (self-similarity
              of a linear spectrogram, checkerboard kernel of 3) at the seam. Window and hop are not in the paper: 2048 and 512 at 24 kHz here
Writes outputs/english_match_20261207/seam_baselines.json.
"""
import json

import numpy as np

import cross_era_training as c
from listener_agreement import MATCH, agreement, questions, sides


def smoothness(y, seam, n=2048, hop=512):
    import librosa
    x = np.abs(librosa.stft(y, n_fft=n, hop_length=hop))
    x /= np.linalg.norm(x, axis=0) + 1e-9
    v = 2 - 2 * (x[:, :-2] * x[:, 2:]).sum(0)  # the 3 x 3 kernel leaves S[i-1,i-1] + S[i+1,i+1] - 2 S[i-1,i+1]; v[i] belongs to frame i + 1
    i = round(seam / hop) - 1
    return v[i - 1] - 2 * v[i] + v[i + 1]


def measures(lefts, rights, low):
    """{measure: one number per seam} for rendered 4 s sides and their 15 low features."""
    import librosa
    encoder, level = c.Encoder(), lambda y: 10 * np.log10(np.mean(y ** 2) + 1e-10)
    pooled = [np.concatenate([encoder.apart(x[i:i + 16]).astype(np.float32).mean(1) for i in range(0, len(x), 16)]) for x in (lefts, rights)]
    mfcc = [np.stack([librosa.feature.mfcc(y=y, sr=c.SR, n_mfcc=20).mean(1) for y in x]) for x in (lefts, rights)]
    n = round(1.5 * c.SR)
    values = dict(loudness=[-abs(level(a[-n:]) - level(b[:n])) for a, b in zip(lefts, rights)], mfcc=-np.linalg.norm(mfcc[0] - mfcc[1], axis=1),
                  mert=(pooled[0] * pooled[1]).sum(1) / np.linalg.norm(pooled[0], axis=1) / np.linalg.norm(pooled[1], axis=1), chroma=-low[:, 5], flux=-low[:, 2],
                  smoothness=[smoothness(np.concatenate([a, b]), len(a)) for a, b in zip(lefts, rights)])
    return {k: np.array(v, dtype=float) for k, v in values.items()}


def main():
    asked = list(questions())
    seams, *audio = sides(asked)
    out = {k: agreement(asked, dict(zip(seams, map(float, v)))) for k, v in measures(*audio).items()}
    for k, v in out.items():
        print(f'{k:11}', json.dumps(v))
    (MATCH / 'seam_baselines.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
