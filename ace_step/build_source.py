"""Gate 1 source timeline for ACE-Step Repaint: 4 new bars, the 約定 chorus, 4 new bars.

The chorus is the CCMusic recording prepared in outputs/yueding_rnb: the singer and the
original backing aligned to the score, 26.20 s from the downbeat of measure 27 (80 BPM,
E major), mixed with the same gains as A_original but without its edge fades. The new
regions are left silent; repaint.py fills them one at a time, and ACE-Step splices the
source back outside the repainted range, so the chorus stays the original recording.

Run with the project environment from final/:  .venv\\Scripts\\python.exe ace_step\\build_source.py
"""
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as af

ROOT = Path(__file__).resolve().parents[1]
CHORUS_DIR = ROOT / "outputs/yueding_rnb"
RUN = ROOT / "outputs/yueding_acestep_gate1"
SR = 48000          # ACE-Step's sample rate
BPM = 80
BAR = 240 / BPM     # 3.0 s
LEAD_BARS, CHORUS_BARS, TAIL_BARS = 4, 9, 4  # the 26.2 s chorus ends inside its 9th bar

# New lines are original; the chorus lines are the ones sung in the excerpt (score 80.25-103.5 s).
LYRICS = """[Verse]
走过了漫长的雨季
我们终于学会珍惜

[Chorus]
你我约定 难过的往事不许提
也答应永远都不让对方担心
要做快乐的自己 照顾自己
就算某天一个人孤寂

[Outro]
把这句话留在心底
无论明天走去哪里
"""
CAPTION = "A slow Mandarin pop ballad with an emotional female lead vocal and a warm full-band accompaniment."


def loudness(x, rate):
    return float(af.loudness(torch.from_numpy(np.ascontiguousarray(x.T, dtype=np.float32)), rate))


def main():
    vocal, rate = sf.read(CHORUS_DIR / "vocal.wav", dtype="float32", always_2d=True)
    backing, rate_b = sf.read(CHORUS_DIR / "reference_backing.wav", dtype="float32", always_2d=True)
    if rate != rate_b or len(vocal) != len(backing):
        raise ValueError("Run midi_sag/yueding_ab.py prepare first; the stems must be aligned.")
    vocal = np.repeat(vocal[:, :1], 2, axis=1)
    vocal *= 10 ** ((-18 - loudness(vocal, rate)) / 20)
    backing *= 10 ** ((-21 - loudness(backing, rate)) / 20)
    chorus = vocal + backing
    chorus *= min(1.0, 10 ** (-2 / 20) / np.abs(chorus).max())
    chorus = librosa.resample(chorus.T, orig_sr=rate, target_sr=SR).T.astype(np.float32)

    lead = round(LEAD_BARS * BAR * SR)
    total = round((LEAD_BARS + CHORUS_BARS + TAIL_BARS) * BAR * SR)
    timeline = np.zeros((total, 2), dtype=np.float32)
    timeline[lead:lead + len(chorus)] = chorus
    chorus_end = (lead + len(chorus)) / SR

    RUN.mkdir(parents=True, exist_ok=True)
    sf.write(RUN / "source.wav", timeline, SR, subtype="FLOAT")
    plan = dict(song="約定 (CCMusic chorus excerpt, score 78.0-104.2 s)", bpm=BPM, keyscale="E major", timesignature="4",
                caption=CAPTION, lyrics=LYRICS, vocal_language="zh", sample_rate=SR,
                duration_s=total / SR, chorus_s=[LEAD_BARS * BAR, round(chorus_end, 4)],
                repaint_s=[[0.0, LEAD_BARS * BAR], [round(chorus_end, 4), total / SR]],
                layout=f"{LEAD_BARS} new bars | chorus {chorus_end - LEAD_BARS * BAR:.2f} s | new until bar {LEAD_BARS + CHORUS_BARS + TAIL_BARS}",
                chorus_mix="vocal -18 LUFS + original backing -21 LUFS, -2 dBFS peak, no fades")
    (RUN / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: plan[k] for k in ("duration_s", "chorus_s", "repaint_s", "layout")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
