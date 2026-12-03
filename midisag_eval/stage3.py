"""Stage 3: the whole song around each kind of chorus, the new parts filled by ACE-Step 1.5 Repaint.

Timeline (80 BPM, 4/4, A major): verse_bars new bars, the 17-bar chorus (51 s), outro_bars new bars;
87 s with 8 and 4 bars. The chorus is, per the config's "conditions":
  R+C      the V8b vocal over the transposed original backing, covered first (as in stage 2c)
  M+C      the same over MIDI-SAG (seed 43, conditioned on V8b), covered first
  M        the MIDI-SAG chorus as mixed, not covered
  M_songC  the MIDI-SAG chorus, not covered; the whole song is covered once at the end
Covers use stage 2c's settings (strength 1.0, cover_noise_strength 0.45 with shift 2, singer A's
caption and reference audio), with the chorus lyrics or, at the end, the song's. The verse and the
outro are silent in the source and repainted one after the other with ace_step/repaint.py's settings
(turbo, 8 steps, shift 3, explicit mask, balanced mode, normalisation off, the repaint instruction),
the song's lyrics, the caption and the reference audio. Each pass renders "candidates" versions; among
those whose Hybrid Demucs vocal stem in the region is within 10 dB of the chorus vocal, the one whose
words there come closest to the part's lyrics wins (Paraformer, score_lyrics.py), then the one
closest in level; when none reads within "max_cer" of the lyrics, another batch is rendered, up to
"max_batches". (The first run, kept in run1/, chose by level alone: its outros mostly sang the
chorus's last line again and its verses mostly skipped their first line.) Balanced mode splices the
source back outside the repainted range, so the chorus stays as it went in, except in M_songC, whose
last cover renders everything again.
Seams (config "seam"): the second run (run2/) repainted exactly the 8 verse bars and the 4 outro
bars, and both joins sounded rough. The verse sang up to the chorus's first bar line and lost its
last word there, then the chorus's 2 s of quiet lead-in (the vocal enters 2.12 s in) followed; the
MIDI-SAG chorus faded out over its last 2 s and the outro came in loud; ACE's splice is a 25 ms
linear crossfade. Now the verse is repainted up to gap_s before the chorus vocal's first sound and
the outro from gap_s after its last sound (the vocal file, frames within 40 dB of its loudest), so
ACE writes the lead-in and the tail itself, and the splice fades equal-power over crossfade_s inside
the repainted range, in the vocal's gaps; the source outside is untouched.
Song seed s: cover seed s; repaint seeds s*100 + pass*10 + k (+ 10000 for each further batch).
Writes outputs/midisag_eval/stage3/<condition>_seed<s>.wav, the steps in steps/, and run_manifest.json.
Run with ACE-Step's environment from final/:
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe midisag_eval\\stage3.py midisag_eval\\stage3.json
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ace_step"))
os.environ.setdefault("TORCH_HOME", str(ROOT / "third_party/torch"))
import acestep.core.generation.handler.generate_music as ace_generate_music  # noqa: E402
from acestep.constants import TASK_INSTRUCTIONS  # noqa: E402
from acestep.handler import AceStepHandler  # noqa: E402
from acestep.inference import GenerationConfig, GenerationParams, generate_music  # noqa: E402
from acestep.llm_inference import LLMHandler  # noqa: E402
from repaint import SINGING_DB, level_db, vocal_stem  # noqa: E402

ACE_ROOT = Path(r"C:\Users\alexs\ACE-Step-1.5")
MODEL = "acestep-v15-turbo"
PREP_PYTHON = ROOT / ".venv-prep/Scripts/python.exe"


def common(config, lyrics):
    return dict(caption=config["caption"], lyrics=lyrics, vocal_language=config["vocal_language"], bpm=config["bpm"],
                keyscale=config["keyscale"], timesignature=config["timesignature"],
                reference_audio=str(ROOT / config["reference_audio"]), inference_steps=8, thinking=False)


def cover(dit, llm, config, src, lyrics, seed, folder):
    params = GenerationParams(task_type="cover", instruction=TASK_INSTRUCTIONS["cover"], src_audio=str(src),
                              audio_cover_strength=config["strengths"][0], cover_noise_strength=config["cover_noise_strengths"][0],
                              shift=float(config["shift"]), **common(config, lyrics))
    result = generate_music(dit, llm, params, GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format="wav"),
                            save_dir=str(folder / "raw"))
    if not result.success:
        raise SystemExit(f"Cover failed: {result.error or result.status_message}")
    return result.audios[0]["tensor"], result.audios[0]["sample_rate"]


def vocal_span(path):
    """First and last moment the vocal sounds: 10 ms frames within 40 dB of its loudest."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    hop = sr // 100
    rms = np.sqrt(np.mean(y[:len(y) // hop * hop].reshape(-1, hop) ** 2, axis=1))
    loud = np.flatnonzero(rms > rms.max() * 10 ** (-40 / 20))
    return round(loud[0] * hop / sr, 3), round((loud[-1] + 1) * hop / sr, 3)


STASH = {}  # the last batch as generated, before the splice


def seam_splice(fade_in_s, fade_out_s, slow=False):
    """Stand-in for ACE-Step's waveform splice after a balanced repaint (repaint_waveform_splice.py,
    a linear crossfade just outside the repainted range, 25 ms at strength 0.5): the source stays
    untouched outside the range, and the generated audio fades in over fade_in_s at the range's
    start and out over fade_out_s at its end, inside the range. Equal-power, or with slow a
    sin^2/cos^2 fade, for the long fade-in of an outro after a chorus that fades out (MIDI-SAG's).
    The batch as generated is kept in STASH["pred"] (CPU), to splice again later."""
    def splice(pred_wavs, src_wavs, repainting_starts, repainting_ends, sample_rate=48000, crossfade_duration=0.0):
        STASH["pred"] = pred_wavs.detach().float().cpu()
        n = min(pred_wavs.shape[-1], src_wavs.shape[-1])
        out = pred_wavs[..., :n].clone()
        src = src_wavs[..., :n].to(device=out.device, dtype=out.dtype)
        k_in, k_out = round(fade_in_s * sample_rate), round(fade_out_s * sample_rate)
        for b in range(out.shape[0]):
            start = max(0, min(round(repainting_starts[b] * sample_rate), n))
            end = max(start, min(round(repainting_ends[b] * sample_rate), n))
            if start == 0 and end == n:
                continue
            if end - start < k_in + k_out:
                raise ValueError(f"Repaint range {start}-{end} is shorter than its crossfades")
            share = torch.zeros(n, device=out.device, dtype=out.dtype)  # 0 source, 1 generated
            share[start:end] = 1.0
            if start > 0:
                share[start:start + k_in] = torch.linspace(0.0, 1.0, k_in, device=out.device, dtype=out.dtype)
            if end < n:
                share[end - k_out:end] = torch.linspace(1.0, 0.0, k_out, device=out.device, dtype=out.dtype)
            generated = torch.sin(share * math.pi / 2) ** (2 if slow else 1)
            source = torch.where(share >= 1, torch.zeros_like(share),
                                 1 - generated if slow else torch.cos(share * math.pi / 2))
            out[b] = generated * out[b] + source * src[b]
        if pred_wavs.shape[-1] > n:
            out = torch.cat([out, pred_wavs[..., n:]], dim=-1)
        return out
    return splice


def faded_tail_db(src, region_start, chorus_vocal_start):
    """Level of the source's last 0.5 s before the outro is repainted, against the median of its
    1 s windows since the chorus vocal began (dB)."""
    y, sr = sf.read(src, dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    level = lambda a, b: 10 * np.log10(np.mean(y[round(a * sr):round(b * sr)] ** 2) + 1e-12)  # noqa: E731
    median = np.median([level(t, t + 1) for t in np.arange(chorus_vocal_start, region_start - 1, 1.0)])
    return round(float(level(region_start - .5, region_start) - median), 1)


def sung_words(region, text, wavs):
    """Paraformer's reading of the region in each file and its error rate against text, run in the
    analysis environment (score_lyrics.py)."""
    result = subprocess.run([str(PREP_PYTHON), "-X", "utf8", str(ROOT / "midisag_eval/score_lyrics.py"),
                             "--start", str(region[0]), "--end", str(region[1]), "--text", text] + [str(w) for w in wavs],
                            capture_output=True, text=True, encoding="utf-8", errors="replace",
                            env={**os.environ, "PYTHONUTF8": "1"}, check=True)
    line = next(line for line in result.stdout.splitlines() if line.startswith("SCORES "))
    return json.loads(line[len("SCORES "):])


def render(dit, llm, params, separator, region, chorus, seeds, folder, text):
    """One batch of repaint candidates, each with its vocal level in the region against the chorus
    vocal and Paraformer's reading of the region."""
    result = generate_music(dit, llm, params, GenerationConfig(batch_size=len(seeds), use_random_seed=False, seeds=seeds,
                                                               audio_format="wav"), save_dir=str(folder / "raw"))
    if not result.success:
        raise SystemExit(f"Repaint failed: {result.error or result.status_message}")
    pred = STASH.pop("pred", None)  # as generated, before the splice (only with the "seam" setting)
    found, wavs = [], []
    for k, audio in enumerate(result.audios):
        vocals = vocal_stem(separator, audio["tensor"], audio["sample_rate"])
        wav = folder / f"candidate_{region[0]:.0f}s_{k}.wav"
        sf.write(wav, audio["tensor"].numpy().T, audio["sample_rate"], subtype="FLOAT")
        wavs.append(wav)
        found.append(dict(seed=audio["params"].get("seed"), audio=audio, raw=pred[k] if pred is not None else None,
                          vocal_vs_chorus_db=round(level_db(vocals, *region) - level_db(vocals, *chorus), 1)))
    for c, score in zip(found, sung_words(region, text, wavs)):
        c.update(heard=score["text"], cer=score["cer"])
    for wav in wavs:
        wav.unlink()
    return found


def repaint(dit, llm, config, separator, src, region, chorus, seeds, folder, text):
    """One repaint pass. Among the candidates that sing (vocal stem within SINGING_DB of the chorus
    vocal), the one whose words in the region come closest to text wins (Paraformer error rate);
    then the one closest in level. The first run chose by level alone and kept outros that sang the
    chorus's last line again and verses that skipped their first line. When no candidate that sings
    reads within max_cer of the text, another batch follows (the seeds + 10000 per batch), up to
    max_batches: in the second run all six outro candidates of song seed 42 were near-silent or
    ad-libs ("嘿", "嗯我爱你")."""
    params = GenerationParams(task_type="repaint", instruction=TASK_INSTRUCTIONS["repaint"], src_audio=str(src),
                              repainting_start=region[0], repainting_end=region[1], chunk_mask_mode="explicit",
                              repaint_mode="balanced", enable_normalization=False, shift=3.0,
                              **common(config, config["song_lyrics"]))
    t = time.monotonic()
    candidates = []
    for batch in range(config.get("max_batches", 1)):
        candidates += render(dit, llm, params, separator, region, chorus, [s + 10000 * batch for s in seeds], folder, text)
        sung = [c for c in candidates if c["vocal_vs_chorus_db"] >= SINGING_DB]
        if sung and min(c["cer"] for c in sung) <= config.get("max_cer", 1.0):
            break
    render_s = time.monotonic() - t
    best = (min(sung, key=lambda c: (c["cer"], abs(c["vocal_vs_chorus_db"]))) if sung
            else max(candidates, key=lambda c: c["vocal_vs_chorus_db"]))
    log = dict(region_s=list(region), render_s=round(render_s, 1), batches=batch + 1, chosen_seed=best["seed"], sung=bool(sung),
               chosen_cer=best["cer"], candidates=[{k: c[k] for k in ("seed", "vocal_vs_chorus_db", "cer", "heard")} for c in candidates])
    return best["audio"]["tensor"], best["audio"]["sample_rate"], best["raw"], log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--only", nargs="+", help="conditions to run (default all)")
    parser.add_argument("--seeds", nargs="+", type=int, help="song seeds to run (default the config's)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / config["out"]
    steps = out / "steps"
    steps.mkdir(parents=True, exist_ok=True)
    bar = 4 * 60 / config["bpm"]
    verse_s, outro_s = config["verse_bars"] * bar, config["outro_bars"] * bar
    chorus_s = config["score_window"][1] - config["score_window"][0]
    total_s = verse_s + chorus_s + outro_s
    chorus = (verse_s, verse_s + chorus_s)
    seam = config.get("seam")
    # the chorus vocal in both sources: given (where its pitch track is voiced, stage3_svc.py: the
    # converted vocals breathe audibly before the first word), or where the vocal file sounds
    span = (tuple(seam["vocal_span_s"]) if seam.get("vocal_span_s") else vocal_span(ROOT / config["vocal"])) if seam else None
    if seam:
        regions = ((0.0, round(verse_s + span[0] - seam["gap_s"], 3)), (round(verse_s + span[1] + seam["gap_s"], 3), total_s))
    else:
        regions = ((0.0, verse_s), (chorus[1], total_s))
    print("repaint regions", regions, "chorus vocal", span, flush=True)

    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=str(ACE_ROOT), config_path=MODEL, device="cuda", offload_to_cpu=False)
    if not ok:
        raise SystemExit(f"ACE-Step failed to load: {status}")
    llm = LLMHandler()  # left uninitialized: cover and repaint skip the language model
    separator = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model().cuda().eval()

    manifest_path = out / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest.update(model=MODEL, device=torch.cuda.get_device_name(), timeline_s=dict(
                        verse=[0, verse_s], chorus=list(chorus), outro=[chorus[1], total_s], repaint=[list(r) for r in regions],
                        chorus_vocal=[verse_s + t for t in span] if span else None),
                    seam=seam, candidates=config["candidates"], songs=manifest.get("songs", {}))
    for name, condition in config["conditions"].items():
        if args.only and name not in args.only:
            continue
        for seed in args.seeds or config["seeds"]:
            started = time.monotonic()
            tag = f"{name}_seed{seed}"
            folder = steps / tag
            folder.mkdir(exist_ok=True)
            source = ROOT / config["sources"][condition["chorus"]]
            if condition["cover"] == "first":
                chorus_audio, rate = cover(dit, llm, config, source, config["chorus_lyrics"], seed, folder)
            else:
                data, rate = sf.read(source, dtype="float32", always_2d=True)
                chorus_audio = torch.from_numpy(data.T.copy())
            rate_out = 48000
            if rate != rate_out:
                chorus_audio = torchaudio.functional.resample(chorus_audio, rate, rate_out)
            n_total, start = round(total_s * rate_out), round(verse_s * rate_out)
            timeline = torch.zeros(2, n_total)
            piece = chorus_audio[:, :min(chorus_audio.shape[1], round(chorus_s * rate_out))]
            timeline[:, start:start + piece.shape[1]] = piece[:2] if piece.shape[0] >= 2 else piece.repeat(2, 1)
            src = folder / "source.wav"
            sf.write(src, timeline.numpy().T, rate_out, subtype="FLOAT")
            passes = []
            words = json.loads((ROOT / config["verse_lyrics"]).read_text(encoding="utf-8"))
            for p, (region, text) in enumerate(((regions[0], "".join(words["verse"])),
                                                (regions[1], "".join(words["outro"]))), 1):
                fade = {}
                if seam and p == 1:
                    fade = dict(fade_out_s=seam["crossfade_s"])
                    ace_generate_music.apply_repaint_waveform_splice = seam_splice(0.0, seam["crossfade_s"])
                elif seam:
                    # a chorus that fades out under its last word (MIDI-SAG's) gets an outro that
                    # fades in slowly up to the outro's first downbeat
                    tail = faded_tail_db(folder / "source.wav", region[0], verse_s + span[0])
                    slow = tail <= seam["faded_tail_db"]
                    fade = dict(fade_in_s=round(chorus[1] - region[0], 3) if slow else seam["crossfade_s"], slow=slow,
                                chorus_tail_db=tail)
                    ace_generate_music.apply_repaint_waveform_splice = seam_splice(fade["fade_in_s"], 0.0, slow)
                audio, sr, raw, log = repaint(dit, llm, config, separator, src, region, chorus,
                                              [seed * 100 + p * 10 + k for k in range(config["candidates"])], folder, text)
                log.update(fade)
                src = folder / f"pass{p}.wav"
                sf.write(src, audio.numpy().T, sr, subtype="FLOAT")
                if raw is not None:
                    sf.write(folder / f"pass{p}_raw.wav", raw.numpy().T, sr, subtype="FLOAT")
                passes.append(log)
            final_cover = None
            if condition["cover"] == "last":
                audio, sr = cover(dit, llm, config, src, config["song_lyrics"], seed, folder)
                src = folder / "song_cover.wav"
                sf.write(src, audio.numpy().T, sr, subtype="FLOAT")
                final_cover = dict(seed=seed, lyrics="song")
            final = out / f"{tag}.wav"
            final.write_bytes(src.read_bytes())
            manifest["songs"][tag] = dict(condition=name, chorus_source=config["sources"][condition["chorus"]],
                                          chorus_cover="first" if condition["cover"] == "first" else None,
                                          passes=passes, song_cover=final_cover, output=final.name,
                                          seconds=round(time.monotonic() - started, 1),
                                          peak_cuda_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2))
            print(tag, json.dumps({k: manifest["songs"][tag][k] for k in ("seconds",)}),
                  [(q["chosen_seed"], q["sung"], q["chosen_cer"]) for q in passes], flush=True)
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
