"""Stage 3 checks: seams, the chorus, the new parts, verse-chorus consistency, how much MIDI-SAG is left.

For every song stage3.py made (outputs/midisag_eval/stage3/<condition>_seed<s>.wav; verse, chorus and
outro as in run_manifest.json):

  measure (analysis environment)
  - stems: Mel-Band RoFormer karaoke + dereverb, as measure.py
  - seams: the change in the log-mel spectrum (64 bands) between the second before and the second
    after the verse-chorus and chorus-outro boundaries and the two splices (the middle of each
    crossfade; at the boundaries in runs before the "seam" setting), and its rank among the same
    change at the chorus's own bar lines (as ace_step/check.py); above most bar lines = a seam you
    can hear. At each splice also the accompaniment's level step (0.25-0.75 s after against before)
    and the mix level in 100 ms frames from 1 s before to 1 s after
  - chorus kept: signal-to-difference of the song's chorus, where it is not repainted, against the
    chorus that went into the timeline (steps/<song>/source.wav); bit-identical is very high
  Stems already made from the same song file are reused.
  - new parts: the vocal stem's level against the chorus's, the key of each part (Krumhansl-Schmuckler
    on CQT chroma of the accompaniment) and the beat phase against the chorus's 80 BPM grid (Beat This!)
  - lyrics of the verse and the outro: Paraformer on the vocal stem in pieces of at most 12 s,
    character error rate against stage3_verse.json (the outro was what sounded wrong in the first run)
  embed (project environment)
  - same singer: WavLM-SV of the verse vocal against the chorus vocal, and against singer A
  - same style: MERT of the verse accompaniment against the chorus accompaniment
  - MIDI-SAG left: MERT of the chorus accompaniment against the MIDI-SAG backing and the original backing
Writes outputs/midisag_eval/stage3/check.json.
Run from final/:
  .venv-prep\\Scripts\\python.exe midisag_eval\\stage3_check.py measure midisag_eval\\stage3.json
  .venv\\Scripts\\python.exe midisag_eval\\stage3_check.py embed midisag_eval\\stage3.json
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / "third_party/MIDI-SAG/MIDI-SAG_checkpoints/SoulX-Singer-Preprocess"
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
RATE = 22050


def key_of(y):
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y, margin=2), sr=RATE).mean(axis=1)
    scores = {f"{NAMES[k]} {mode}": float(np.corrcoef(chroma, np.roll(p, k))[0, 1])
              for k in range(12) for mode, p in (("major", MAJOR), ("minor", MINOR))}
    best = max(scores, key=scores.get)
    return best, round(scores[best], 2)


def db(x):
    return float(10 * np.log10(np.mean(np.square(x)) + 1e-12))


def songs(config):
    out = ROOT / config["out"]
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    timeline = manifest["timeline_s"]
    # runs before the "seam" setting repainted the 8 verse bars and the 4 outro bars exactly, with
    # ACE's 25 ms splice just outside them
    timeline.setdefault("repaint", [[0, timeline["verse"][1]], timeline["outro"]])
    crossfade = (manifest.get("seam") or {}).get("crossfade_s", 0.0)
    # the middle of each song's two crossfades (the outro's fades in longer after a faded chorus)
    splices = {tag: [timeline["repaint"][0][1] - s["passes"][0].get("fade_out_s", crossfade) / 2,
                     timeline["repaint"][1][0] + s["passes"][1].get("fade_in_s", crossfade) / 2]
               for tag, s in manifest["songs"].items()}
    return out, timeline, {tag: out / s["output"] for tag, s in sorted(manifest["songs"].items())}, splices


def measure(config):
    sys.path.insert(0, str(ROOT / "third_party/MIDI-SAG/SoulX-Singer"))
    sys.path.insert(0, str(ROOT / "analysis"))
    import editdistance
    from beat_this.inference import File2Beats
    from check_tools import hanzi
    from funasr import AutoModel
    from preprocess.tools import VocalSeparator
    out, timeline, paths, splices = songs(config)
    stems = out / "stems"
    stems.mkdir(exist_ok=True)
    separator = VocalSeparator(
        sep_model_path=str(PRE / "mel-band-roformer-karaoke/mel_band_roformer_karaoke_becruily.ckpt"),
        sep_config_path=str(PRE / "mel-band-roformer-karaoke/config_karaoke_becruily.yaml"),
        der_model_path=str(PRE / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"),
        der_config_path=str(PRE / "dereverb_mel_band_roformer/dereverb_mel_band_roformer_anvuew.yaml"),
        device="cuda", verbose=False)
    beats = File2Beats(checkpoint_path="final0", device="cuda", dbn=False)
    asr = AutoModel(model=str(PRE / "speech_seaco_paraformer_large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"),
                    disable_update=True, device="cuda")
    words = json.loads((ROOT / config["verse_lyrics"]).read_text(encoding="utf-8"))
    (v0, v1), (c0, c1), (o0, o1) = timeline["verse"], timeline["chorus"], timeline["outro"]
    (r0, r1), (r2, r3) = timeline["repaint"]
    expected = {"verse": ((r0, r1), hanzi("".join(words["verse"]))), "outro": ((r2, r3), hanzi("".join(words["outro"])))}
    beat = 60 / config["bpm"]
    report = {}
    for tag, path in paths.items():
        vocal_path, acc_path = stems / f"{tag}_vocal.wav", stems / f"{tag}_acc.wav"
        if not (acc_path.exists() and acc_path.stat().st_mtime > path.stat().st_mtime):  # stems of this file are kept
            separated = separator.process(str(path), verbose=False)
            sf.write(vocal_path, separated.vocals_dereverbed.T, separated.sample_rate)
            sf.write(acc_path, separated.accompaniment.T, separated.sample_rate)
        mix, _ = librosa.load(str(path), sr=RATE, mono=True)
        vocal, _ = librosa.load(str(vocal_path), sr=RATE, mono=True)
        acc, _ = librosa.load(str(acc_path), sr=RATE, mono=True)
        cut = lambda y, a, b: y[int(a * RATE):int(b * RATE)]  # noqa: E731
        # seams against the chorus's own bar lines: at the section boundaries and at the splices
        mel = librosa.power_to_db(librosa.feature.melspectrogram(y=mix, sr=RATE, hop_length=512, n_mels=64))
        w = int(RATE / 512)
        jump = lambda t: float(np.linalg.norm(mel[:, int(t * RATE / 512) - w:int(t * RATE / 512)].mean(1)  # noqa: E731
                                              - mel[:, int(t * RATE / 512):int(t * RATE / 512) + w].mean(1)))
        bars = np.array([jump(t) for t in np.arange(c0 + 3, c1 - 1, 4 * beat)])
        seams = {name: dict(at_s=round(t, 2), jump=round(jump(t), 1), above_bar_lines_pct=round(100 * float(np.mean(bars < jump(t)))))
                 for name, t in (("verse_to_chorus", c0), ("chorus_to_outro", c1),
                                 ("verse_splice", splices[tag][0]), ("outro_splice", splices[tag][1]))}
        for name in ("verse_splice", "outro_splice"):
            t = seams[name]["at_s"]
            # the accompaniment's level just after the splice against just before (the crossfade left out)
            seams[name]["acc_step_db"] = round(db(cut(acc, t + .25, t + .75)) - db(cut(acc, t - .75, t - .25)), 1)
            seams[name]["mix_db_100ms"] = [round(db(cut(mix, s, s + .1))) for s in np.arange(t - 1, t + 1 - 1e-6, .1)]
        # the chorus against what went in, where the source is kept
        song, sr = sf.read(path, dtype="float32", always_2d=True)
        source, sr_src = sf.read(path.parent / "steps" / tag / "source.wav", dtype="float32", always_2d=True)
        a, b = int((max(c0, r1) + .05) * sr), int((min(c1, r2) - .05) * sr)
        diff = song[a:b] - source[a:b]
        kept_db = round(float(10 * np.log10(np.sum(source[a:b] ** 2) / max(np.sum(diff ** 2), 1e-20))), 1)
        # beat phase of each part against the chorus's grid
        beat_times, _ = beats(str(path))
        def phase(lo, hi):
            bt = beat_times[(beat_times >= lo) & (beat_times < hi)]
            if len(bt) < 4:
                return None
            off = ((bt - c0) / beat - np.round((bt - c0) / beat)) * beat * 1000
            return round(float(np.median(off)), 0)
        # words of the new parts, in pieces of at most 12 s
        piece = stems / "asr_piece.wav"
        lyrics = {}
        for name, ((lo, hi), reference) in expected.items():
            part, text = cut(vocal, lo, hi), ""
            for k in range(0, len(part), int(12 * RATE)):
                sf.write(piece, part[k:k + int(12 * RATE)], RATE)
                text += hanzi(asr.generate(str(piece))[0]["text"])
            lyrics[name] = dict(heard=text, cer=round(editdistance.eval(reference, text) / len(reference), 3))
        piece.unlink(missing_ok=True)
        chorus_vocal = db(cut(vocal, c0, c1))
        report[tag] = dict(
            seams=seams, chorus_kept_db=kept_db,
            parts={name: dict(vocal_vs_chorus_db=round(db(cut(vocal, lo, hi)) - chorus_vocal, 1), key=key_of(cut(acc, lo, hi)),
                              beat_phase_ms=phase(lo, hi))
                   for name, (lo, hi) in (("verse", (v0, v1)), ("chorus", (c0, c1)), ("outro", (o0, o1)))},
            lyrics=lyrics)
        print(tag, json.dumps(report[tag], ensure_ascii=False), flush=True)
    (out / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def embed(config):
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, Wav2Vec2FeatureExtractor, WavLMForXVector
    out, timeline, paths, _ = songs(config)
    report = json.loads((out / "check.json").read_text(encoding="utf-8"))
    (v0, v1), (c0, c1) = timeline["verse"], timeline["chorus"]
    stems = out / "stems"
    extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    wavlm = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").cuda().eval()

    def voice(y):
        inputs = extractor(y, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            return torch.nn.functional.normalize(wavlm(**inputs).embeddings, dim=-1)[0]

    a_voices = torch.stack([voice(librosa.load(str(p), sr=16000, mono=True)[0]) for p in sorted(ROOT.glob(config["a_vocals"]))])
    a_anchor = torch.nn.functional.normalize(a_voices.mean(0), dim=-1)
    for tag in paths:
        y, _ = librosa.load(str(stems / f"{tag}_vocal.wav"), sr=16000, mono=True)
        verse, chorus = voice(y[int(v0 * 16000):int(v1 * 16000)]), voice(y[int(c0 * 16000):int(c1 * 16000)])
        report[tag]["wavlm"] = dict(verse_vs_chorus=round(float(verse @ chorus), 3), verse_vs_a=round(float(verse @ a_anchor), 3),
                                    chorus_vs_a=round(float(chorus @ a_anchor), 3))
    del wavlm
    torch.cuda.empty_cache()
    processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
    mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).cuda().eval()

    def music(y):
        inputs = processor(y, sampling_rate=processor.sampling_rate, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            return torch.stack(mert(**inputs, output_hidden_states=True).hidden_states).mean(dim=(0, 2))[0]

    sr = processor.sampling_rate
    src = ROOT / config["out"] / "sources"
    backings = {name: music(librosa.load(str(src / f"backing_{name}.wav"), sr=sr, mono=True)[0]) for name in ("R", "M43")}
    cos = lambda a, b: round(float(torch.nn.functional.cosine_similarity(a, b, dim=-1)), 3)  # noqa: E731
    for tag in paths:
        y, _ = librosa.load(str(stems / f"{tag}_acc.wav"), sr=sr, mono=True)
        verse, chorus = music(y[int(v0 * sr):int(v1 * sr)]), music(y[int(c0 * sr):int(c1 * sr)])
        report[tag]["mert"] = dict(verse_vs_chorus_acc=cos(verse, chorus), chorus_acc_vs_midisag=cos(chorus, backings["M43"]),
                                   chorus_acc_vs_original=cos(chorus, backings["R"]))
        print(tag, report[tag]["wavlm"], report[tag]["mert"], flush=True)
    (out / "check.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["measure", "embed"])
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    measure(config) if args.step == "measure" else embed(config)


if __name__ == "__main__":
    main()
