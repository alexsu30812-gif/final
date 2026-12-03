"""Gate 1: fill the new regions around a fixed chorus with ACE-Step 1.5 Repaint.

Reads plan.json and source.wav from build_source.py. Each region in plan["repaint_s"] is
repainted in turn (the second pass starts from the first pass's output). ACE-Step's
balanced repaint mode splices the source waveform back outside the repainted range, so
the chorus stays the original recording apart from 25 ms crossfades at its edges; output
peak normalization is turned off so the chorus keeps its level too. The 5 Hz language
model is not used for repaint, so only the DiT model is loaded.

With one candidate per region, a region was often left instrumental although the lyrics
give it lines. Each pass therefore renders --candidates versions and keeps the one whose
Hybrid Demucs vocal stem in the region is closest in level to the chorus vocal, among
those within 10 dB of it. Every candidate's measurement is kept in run_manifest.json.

Run with ACE-Step's environment from final/:
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe ace_step\\repaint.py --seeds 42 43
"""
import argparse
import json
import os
import time
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from acestep.constants import TASK_INSTRUCTIONS
from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler

ACE_ROOT = Path(r"C:\Users\alexs\ACE-Step-1.5")
ROOT = Path(__file__).resolve().parents[1]
MODEL = "acestep-v15-turbo"
SINGING_DB = -10.0  # a region counts as sung if its vocal stem is within this of the chorus vocal


def vocal_stem(separator, audio, rate):
    """Mono Hybrid Demucs vocal stem at 44.1 kHz, separated in 6 s chunks with 1 s context."""
    x = torchaudio.functional.resample(audio.float(), rate, 44100).cuda()
    mean, std = x.mean(), x.std().clamp_min(1e-6)
    x = (x - mean) / std
    step, context = 6 * 44100, 44100
    pieces = []
    with torch.inference_mode():
        for i in range(0, x.shape[-1], step):
            left, right = max(0, i - context), min(x.shape[-1], i + step + context)
            stems = separator(x[:, left:right].unsqueeze(0))[0, separator.sources.index("vocals")]
            pieces.append(stems[:, i - left:i - left + min(step, x.shape[-1] - i)])
    return (torch.cat(pieces, -1) * std + mean).mean(0).cpu()


def level_db(x, lo, hi):
    seg = x[int(lo * 44100):int(hi * 44100)]
    return float(10 * torch.log10(seg.pow(2).mean() + 1e-12))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/yueding_acestep_gate1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--candidates", type=int, default=4, help="versions rendered per region")
    args = parser.parse_args()
    run = args.run.resolve()
    plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    chorus = plan["chorus_s"]

    started = time.monotonic()
    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=str(ACE_ROOT), config_path=MODEL, device="cuda", offload_to_cpu=False)
    if not ok:
        raise SystemExit(f"ACE-Step failed to load: {status}")
    llm = LLMHandler()  # left uninitialized: repaint skips the language model
    os.environ.setdefault("TORCH_HOME", str(ROOT / "third_party/torch"))
    separator = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS.get_model().cuda().eval()
    load_s = time.monotonic() - started

    runs = []
    for seed in args.seeds:
        out_dir = run / f"seed{seed}"
        out_dir.mkdir(exist_ok=True)
        src = run / "source.wav"
        passes = []
        seed_started = time.monotonic()
        for i, (start, end) in enumerate(plan["repaint_s"], 1):
            seeds = [seed * 100 + i * 10 + k for k in range(args.candidates)]
            # GenerationParams defaults to the text2music instruction; the API server and the UI swap in the
            # repaint instruction, so a direct call has to pass it (the 11/29 Gate 1 run did not).
            params = GenerationParams(
                task_type="repaint", instruction=TASK_INSTRUCTIONS["repaint"],
                src_audio=str(src), repainting_start=start, repainting_end=end,
                chunk_mask_mode="explicit", repaint_mode="balanced", enable_normalization=False,
                caption=plan["caption"], lyrics=plan["lyrics"], vocal_language=plan["vocal_language"],
                bpm=plan["bpm"], keyscale=plan["keyscale"], timesignature=plan["timesignature"],
                inference_steps=8, shift=3.0, thinking=False)
            config = GenerationConfig(batch_size=len(seeds), use_random_seed=False, seeds=seeds, audio_format="wav")
            torch.cuda.reset_peak_memory_stats()
            t = time.monotonic()
            result = generate_music(dit, llm, params, config, save_dir=str(out_dir / "raw"))
            if not result.success:
                raise SystemExit(f"Repaint failed (seed {seed}, pass {i}): {result.error or result.status_message}")
            render_s = time.monotonic() - t
            vram = torch.cuda.max_memory_allocated() / 2**30
            candidates = []
            for audio in result.audios:
                vocals = vocal_stem(separator, audio["tensor"], audio["sample_rate"])
                rel = level_db(vocals, start, end) - level_db(vocals, *chorus)
                candidates.append(dict(seed=audio["params"].get("seed"), vocal_vs_chorus_db=round(rel, 1), audio=audio))
            sung = [c for c in candidates if c["vocal_vs_chorus_db"] >= SINGING_DB]
            best = (min(sung, key=lambda c: abs(c["vocal_vs_chorus_db"])) if sung
                    else max(candidates, key=lambda c: c["vocal_vs_chorus_db"]))
            audio = best["audio"]
            wav = out_dir / f"pass{i}.wav"
            sf.write(wav, audio["tensor"].numpy().T, audio["sample_rate"], subtype="FLOAT")
            passes.append(dict(region_s=[start, end], render_s=round(render_s, 2),
                               select_s=round(time.monotonic() - t - render_s, 2),
                               peak_cuda_allocated_gib=round(vram, 2), chosen_seed=best["seed"],
                               sung=bool(sung), candidates=[{k: c[k] for k in ("seed", "vocal_vs_chorus_db")} for c in candidates],
                               output=wav.name, sample_rate=audio["sample_rate"],
                               length_s=round(audio["tensor"].shape[-1] / audio["sample_rate"], 3)))
            src = wav
        (out_dir / "final.wav").write_bytes(src.read_bytes())
        runs.append(dict(seed=seed, passes=passes, source_to_output_s=round(time.monotonic() - seed_started, 2)))
        print(json.dumps(runs[-1]), flush=True)

    manifest = dict(model=MODEL, device=torch.cuda.get_device_name(), task="repaint", repaint_mode="balanced",
                    normalization=False, inference_steps=8, shift=3.0, candidates_per_region=args.candidates,
                    selection=f"vocal stem within {SINGING_DB:.0f} dB of the chorus vocal, closest level wins",
                    model_load_s=round(load_s, 1), runs=runs,
                    caption=plan["caption"], lyrics=plan["lyrics"], layout=plan["layout"])
    (run / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
