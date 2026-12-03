"""MIDI-SAG evaluation: ACE-Step 1.5 cover of the same chorus over different backings.

Each source in the stage config is the same chorus vocal over a different backing (the
original, MIDI-SAG, or a simple synthesized one). Every source is covered with the same
caption, lyrics, strengths and seeds, so the outputs differ only in the backing they came from.
audio_cover_strength is the share of the 8 turbo steps that see the source's semantic codes;
the remaining steps follow the caption and lyrics alone. cover_noise_strength n starts each
render from the source's latents noised to level 1-n instead of from pure noise. At n = 0 the
turbo cover of the 約定 chorus came out without the vocal (stage1.json's noise_note), so the
configs set n. The 5 Hz language model is not used for cover, so only the DiT model is loaded.
Output length follows the source.

The turbo model snaps 1-n to the nearest of its 8 timesteps, so nearby n can give identical
renders: with shift 3, n = 0.45 starts at t = 0.5 exactly like n = 0.5, and only t = 0.643 (n
about 0.36-0.43) lies above it. The config's "shift" (1, 2 or 3, the schedules turbo was trained
on) changes the grid; shift 2 has t = 0.545, between the shift-3 levels of n = 0.4 and 0.5. The
manifest records the start timestep and the number of steps left. An optional
"reference_audio" in the config is passed to ACE-Step as the timbre and style reference.

Run with ACE-Step's environment from final/:
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe midisag_eval\\cover.py midisag_eval\\stage1.json
"""
import argparse
import json
import time
from pathlib import Path

import soundfile as sf
import torch
from acestep.constants import TASK_INSTRUCTIONS
from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler

ACE_ROOT = Path(r"C:\Users\alexs\ACE-Step-1.5")
ROOT = Path(__file__).resolve().parents[1]
MODEL = "acestep-v15-turbo"
STEPS = 8


def start_point(noise, shift):
    """Timestep the turbo cover starts from and the steps left, as modeling_acestep_v15_turbo computes them."""
    schedule = [shift * s / (1 + (shift - 1) * s) for s in (1 - i / STEPS for i in range(STEPS))]
    if noise <= 0:
        return 1.0, STEPS
    t = min(schedule, key=lambda x: abs(x - (1 - noise)))
    return round(t, 4), STEPS - schedule.index(t)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / config["out"]
    out.mkdir(parents=True, exist_ok=True)

    started = time.monotonic()
    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=str(ACE_ROOT), config_path=MODEL, device="cuda", offload_to_cpu=False)
    if not ok:
        raise SystemExit(f"ACE-Step failed to load: {status}")
    llm = LLMHandler()  # left uninitialized: cover skips the language model
    load_s = time.monotonic() - started

    runs = []
    shift = float(config.get("shift", 3.0))
    grid = [(name, source, strength, noise) for name, source in config["sources"].items()
            for strength in config["strengths"] for noise in config.get("cover_noise_strengths", [0.0])]
    for name, source, strength, noise in grid:
        # GenerationParams defaults to the text2music instruction; the API server and the UI swap in the
        # task's own instruction, so a direct call has to pass it.
        params = GenerationParams(
            task_type="cover", instruction=TASK_INSTRUCTIONS["cover"],
            src_audio=str(ROOT / source), caption=config["caption"], lyrics=config["lyrics"],
            vocal_language=config["vocal_language"], bpm=config["bpm"], keyscale=config["keyscale"],
            timesignature=config["timesignature"], audio_cover_strength=strength, cover_noise_strength=noise,
            reference_audio=str(ROOT / config["reference_audio"]) if config.get("reference_audio") else None,
            inference_steps=STEPS, shift=shift, thinking=False)
        start_t, steps_left = start_point(noise, shift)
        seeds = config["seeds"]
        generation = GenerationConfig(batch_size=len(seeds), use_random_seed=False, seeds=seeds, audio_format="wav")
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        result = generate_music(dit, llm, params, generation, save_dir=str(out / "raw"))
        if not result.success:
            raise SystemExit(f"Cover failed ({name}, strength {strength}, noise {noise}): {result.error or result.status_message}")
        render_s = time.monotonic() - t
        shift_tag = "" if shift == 3.0 else f"_shift{shift:g}"
        for audio, seed in zip(result.audios, seeds):
            wav = out / f"{name}_cs{round(strength * 100):03d}_noise{round(noise * 100):03d}{shift_tag}_seed{seed}.wav"
            sf.write(wav, audio["tensor"].numpy().T, audio["sample_rate"], subtype="FLOAT")
            runs.append(dict(output=wav.name, source=name, source_file=source, strength=strength, cover_noise_strength=noise,
                             shift=shift, start_t=start_t, steps_left=steps_left,
                             seed=audio["params"].get("seed", seed), render_s_batch=round(render_s, 2),
                             peak_cuda_allocated_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                             sample_rate=audio["sample_rate"], length_s=round(audio["tensor"].shape[-1] / audio["sample_rate"], 3)))
        print(name, strength, noise, f"start t {start_t}, {steps_left} steps", f"{render_s:.1f} s", flush=True)

    manifest = dict(model=MODEL, device=torch.cuda.get_device_name(), task="cover", instruction=TASK_INSTRUCTIONS["cover"],
                    inference_steps=STEPS, shift=shift, normalization="ACE-Step default (peak -1 dBFS)",
                    model_load_s=round(load_s, 1), config=config, runs=runs)
    (out / "cover_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
