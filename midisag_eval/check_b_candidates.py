"""What each candidate B preview holds: is the chorus in it, at what tempo, in what key, in what range.

For every preview in third_party/b_candidates (fetch_b_candidates.py), one model at a time (the first
version loaded the separator, Whisper, RMVPE and Beat This! together, filled the 16 GB card and slowed
to a crawl):
1. separate  Mel-Band RoFormer karaoke + dereverb (SoulX-Singer preprocessing): lead vocal and
             accompaniment into third_party/b_candidates/stems; stems already there are kept
2. words     Whisper large-v2 (English, word timestamps) on the vocal: where the chorus's hook phrase
             occurs (spaces ignored, so "wonder wall" counts; -ing read as -in)
3. measure   Beat This! on the mix: tempo from the median beat interval; key: Krumhansl-Schmuckler on
             the accompaniment's CQT chroma (as ace_step/check.py); RMVPE on the vocal: 5th, 50th and
             95th percentile of the sung pitch, and the shift that puts the median on singer A's (B3)
4. chorus    the chorus's place in the preview (CHORUS, set by hand from step 2's word times: the hook
             alone found 5 of the 9 previews with chorus lines) and the sung range inside it, with the
             shift that centres it on singer A's F3 to F4
third_party/b_candidates/analysis.json is written after every song; a step already done for a song is
skipped when the script runs again.
Run from final/ with the analysis environment:
  .venv-prep\\Scripts\\python.exe midisag_eval\\check_b_candidates.py
"""
import gc
import json
import os
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
DIR = ROOT / "third_party/b_candidates"
STEMS = DIR / "stems"
REPORT = DIR / "analysis.json"
PRE = ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
A_MEDIAN = 59  # singer A's median sung pitch, B3 (a_profile.json; range F3 to F4)
A_CENTER = 59  # the middle of singer A's 5th to 95th percentile, F3 (53) to F4 (65)
# where the chorus lies in each preview, placed by hand from Whisper's word times (analysis.json "words")
# against the song's form; None: no chorus in the preview
CHORUS = {
    "journey_dont_stop_believin": (None, None, "verse 1 only"),
    "bon_jovi_livin_on_a_prayer": (None, None, "verse 1 only"),
    "the_killers_mr_brightside": (None, None, "the lines before the chorus"),
    "oasis_wonderwall": (None, None, "verse 1 only"),
    "coldplay_viva_la_vida": (25.5, 30.0, "verse, then the chorus's first line at the very end"),
    "linkin_park_numb": (6.3, 24.8, "whole chorus"),
    "john_denver_country_roads": (0.0, 21.3, "whole chorus but its first two words, then verse 2"),
    "taylor_swift_love_story": (18.3, 30.0, "pre-chorus, then three of the chorus's four lines"),
    "shania_twain_youre_still_the_one": (None, None, "the pre-chorus; the title hook starts after the preview"),
    "the_lumineers_ho_hey": (None, None, "verse 1 only"),
    "avicii_wake_me_up": (None, None, "an instrumental drop, no voice"),
    "abba_dancing_queen": (9.0, 26.5, "the chorus's second half, as the song's intro"),
    "david_guetta_titanium": (3.3, 30.0, "whole chorus but its last line"),
    "avril_lavigne_complicated": (13.3, 30.0, "the chorus's first two thirds"),
    "paramore_the_only_exception": (7.8, 28.8, "whole chorus"),
    "the_beatles_let_it_be": (0.0, 4.0, "the chorus's last line, then verse 2"),
}
# lead voice on the record
LEAD = {
    "journey_dont_stop_believin": ("Steve Perry", "male"),
    "bon_jovi_livin_on_a_prayer": ("Jon Bon Jovi", "male"),
    "the_killers_mr_brightside": ("Brandon Flowers", "male"),
    "oasis_wonderwall": ("Liam Gallagher", "male"),
    "coldplay_viva_la_vida": ("Chris Martin", "male"),
    "linkin_park_numb": ("Chester Bennington", "male"),
    "john_denver_country_roads": ("John Denver", "male"),
    "taylor_swift_love_story": ("Taylor Swift", "female"),
    "shania_twain_youre_still_the_one": ("Shania Twain", "female"),
    "the_lumineers_ho_hey": ("Wesley Schultz", "male"),
    "avicii_wake_me_up": ("Aloe Blacc", "male"),
    "abba_dancing_queen": ("Agnetha Fältskog, Anni-Frid Lyngstad", "female"),
    "david_guetta_titanium": ("Sia", "female"),
    "avril_lavigne_complicated": ("Avril Lavigne", "female"),
    "paramore_the_only_exception": ("Hayley Williams", "female"),
    "the_beatles_let_it_be": ("Paul McCartney", "male"),
}


def norm(text):
    """Lower-case words of letters only, -ing written -in (Whisper hears believin' as believing)."""
    words = re.sub(r"[^a-z ]", " ", text.lower().replace("'", "").replace("’", "")).split()
    return [w[:-1] if w.endswith("ing") else w for w in words]


def hook_times(stream, hook):
    """Start times of the hook phrase in Whisper's (start, word) stream, spaces ignored; hits less than
    2 s apart count once."""
    target = "".join(norm(hook))
    text, starts = "", []
    for t, word in stream:
        for piece in norm(word):
            text += piece
            starts += [t] * len(piece)
    hits, i = [], text.find(target)
    while i >= 0:
        if not hits or starts[i] - hits[-1] > 2.0:
            hits.append(starts[i])
        i = text.find(target, i + 1)
    return hits


def key_of(y, sr):
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y, margin=2), sr=sr).mean(axis=1)
    scores = {f"{NAMES[k]} {mode}": float(np.corrcoef(chroma, np.roll(profile, k))[0, 1])
              for k in range(12) for mode, profile in (("major", MAJOR), ("minor", MINOR))}
    best = max(scores, key=scores.get)
    return best, round(scores[best], 2)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def save(report):
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def separate(sources):
    todo = [k for k in sources if not (STEMS / f"{k}_acc.wav").exists()]
    if not todo:
        return
    from preprocess.tools import VocalSeparator
    separator = VocalSeparator(
        sep_model_path=str(PRE / "mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt"),
        sep_config_path=str(PRE / "mel-band-roformer-karaoke/config_karaoke_becruily.yaml"),
        der_model_path=str(PRE / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"),
        der_config_path=str(PRE / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml"),
        device="cuda", verbose=False)
    for k in todo:
        separated = separator.process(str(DIR / sources[k]["wav"]), verbose=False)
        # the accompaniment is written last and marks the song done
        for name, data in (("vocal", separated.vocals_dereverbed), ("acc", separated.accompaniment)):
            part = STEMS / f"{k}_{name}.part.wav"
            sf.write(part, data.T, separated.sample_rate)
            os.replace(part, STEMS / f"{k}_{name}.wav")
        print("separated", k, flush=True)
    del separator
    free()


def words(sources, report):
    todo = [k for k in sources if "words" not in report.get(k, {})]
    if not todo:
        return
    import whisper
    asr = whisper.load_model("large-v2", device="cuda")
    for k in todo:
        y16, _ = librosa.load(str(STEMS / f"{k}_vocal.wav"), sr=16000, mono=True)
        heard = asr.transcribe(y16, language="en", fp16=True, word_timestamps=True, condition_on_previous_text=False)
        stream = [(float(w["start"]), w["word"]) for seg in heard["segments"] for w in seg.get("words", [])]
        hits = hook_times(stream, sources[k]["hook"])
        # the hook alone misses choruses Whisper mishears (titanium as "tight and I'll hang on") or that
        # the preview cuts before the hook: the words with their times are kept to place the chorus by hand
        report.setdefault(k, {}).update(hook=sources[k]["hook"], hook_at_s=[round(t, 1) for t in hits],
                                        hook_heard=bool(hits), transcript=heard["text"].strip(),
                                        words=[[round(t, 2), w.strip()] for t, w in stream])
        report[k].pop("chorus_in_preview", None)  # the first version's name for hook_heard
        save(report)
        print("words", k, report[k]["hook_at_s"], flush=True)
    del asr
    free()


def measure(sources, report):
    todo = [k for k in sources if "bpm" not in report.get(k, {})]
    if not todo:
        return
    from beat_this.inference import File2Beats
    from preprocess.tools import F0Extractor
    beats = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)
    f0_extractor = F0Extractor(model_path=str(PRE / "rmvpe/rmvpe.pt"), device="cuda", verbose=False)
    for k in todo:
        beat_times, _ = beats(str(DIR / sources[k]["wav"]))
        bpm = 60 / float(np.median(np.diff(beat_times))) if len(beat_times) > 2 else None
        y_acc, sr_acc = librosa.load(str(STEMS / f"{k}_acc.wav"), sr=22050, mono=True)
        f0 = f0_extractor.process(str(STEMS / f"{k}_vocal.wav"), verbose=False)
        midi = librosa.hz_to_midi(f0[f0 > 0])  # 20 ms frames
        p5, p50, p95 = np.percentile(midi, [5, 50, 95]) if len(midi) > 50 else (np.nan,) * 3
        shift = int(round(A_MEDIAN - p50)) if np.isfinite(p50) else None
        note = lambda v: librosa.midi_to_note(v, unicode=False) if np.isfinite(v) else None  # noqa: E731
        report.setdefault(k, {}).update(
            bpm=round(bpm, 1) if bpm else None, key=key_of(y_acc, sr_acc), range=[note(v) for v in (p5, p50, p95)],
            range_midi=[round(float(v), 1) for v in (p5, p50, p95)], sung_s=round(len(midi) * 0.02, 1),
            shift_to_a=shift, range_after_shift=[note(v + shift) for v in (p5, p50, p95)] if shift is not None else None)
        save(report)
        print("measured", k, flush=True)
    del beats, f0_extractor
    free()


def chorus(sources, report):
    """The sung range inside the chorus (CHORUS) and the shift that centres it on singer A's range."""
    for k in sources:
        lo, hi, what = CHORUS[k]
        report[k].update(chorus_s=[lo, hi] if lo is not None else None, chorus_seconds=round(hi - lo, 1) if lo is not None else 0,
                         chorus_note=what)
    todo = [k for k in sources if CHORUS[k][0] is not None and "chorus_range" not in report[k]]
    if not todo:
        save(report)
        return
    from preprocess.tools import F0Extractor
    f0_extractor = F0Extractor(model_path=str(PRE / "rmvpe/rmvpe.pt"), device="cuda", verbose=False)
    for k in todo:
        lo, hi, _ = CHORUS[k]
        f0 = f0_extractor.process(str(STEMS / f"{k}_vocal.wav"), verbose=False)[int(lo / 0.02):int(hi / 0.02)]  # 20 ms frames
        midi = librosa.hz_to_midi(f0[f0 > 0])
        if len(midi) < 50:
            continue
        p5, p50, p95 = np.percentile(midi, [5, 50, 95])
        fit = int(round(A_CENTER - (p5 + p95) / 2))
        note = lambda v: librosa.midi_to_note(v, unicode=False)  # noqa: E731
        report[k].update(chorus_range=[note(v) for v in (p5, p50, p95)], chorus_range_midi=[round(float(v), 1) for v in (p5, p50, p95)],
                         chorus_sung_s=round(len(midi) * 0.02, 1), shift_to_fit_a=fit,
                         chorus_range_after_fit=[note(v + fit) for v in (p5, p50, p95)])
        save(report)
        print("chorus", k, report[k]["chorus_range"], flush=True)
    del f0_extractor
    free()


def main():
    sources = json.loads((DIR / "sources.json").read_text(encoding="utf-8"))["songs"]
    STEMS.mkdir(exist_ok=True)
    report = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {}
    for k, song in sources.items():
        lead, gender = LEAD.get(k, (None, None))
        report.setdefault(k, {}).update(artist=song["artist"], title=song["title"], year=song["release_date"][:4],
                                        genre=song["genre"], lead=lead, gender=gender)
    save(report)
    separate(sources)
    words(sources, report)
    measure(sources, report)
    chorus(sources, report)
    for k in sources:
        r = report[k]
        fit = f"{r['shift_to_fit_a']:+d} -> {r['chorus_range_after_fit']}" if "shift_to_fit_a" in r else "-"
        print(f"{k:36s} {r['gender']:6s} chorus {r['chorus_seconds']:4.1f} s  {r['bpm']} BPM  {r['key'][0]:8s} ({r['key'][1]})  "
              f"chorus range {r.get('chorus_range')}  fit {fit}", flush=True)


if __name__ == "__main__":
    main()
