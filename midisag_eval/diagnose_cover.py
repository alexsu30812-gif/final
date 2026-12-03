"""Find which setting makes ACE-Step cover drop the vocal: one render per variant on one source.

Stage 1 covers of 約定 came out instrumental (original backing) or mostly instrumental
(MIDI-SAG backing). Each variant here changes one thing from the stage-1 setting
(cover, strength 1.0, no source noise, R&B caption, lyrics with a [Chorus] tag).
measure.py then checks which outputs are sung.

Run with ACE-Step's environment from final/:
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe midisag_eval\\diagnose_cover.py midisag_eval\\stage1.json R
"""
import argparse
import json
from pathlib import Path

import soundfile as sf
from acestep.constants import TASK_INSTRUCTIONS
from acestep.handler import AceStepHandler
from acestep.inference import GenerationConfig, GenerationParams, generate_music
from acestep.llm_inference import LLMHandler

ACE_ROOT = Path(r"C:\Users\alexs\ACE-Step-1.5")
ROOT = Path(__file__).resolve().parents[1]
SOURCE_CAPTION = "A slow Mandarin pop ballad with an emotional female lead vocal and a warm full-band accompaniment."


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("source", help="key in the config's sources")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / (config["out"] + "_diagnose")
    out.mkdir(parents=True, exist_ok=True)
    source = str(ROOT / config["sources"][args.source])
    untagged = "\n".join(line for line in config["lyrics"].splitlines() if not line.startswith("["))
    base = dict(task_type="cover", src_audio=source, caption=config["caption"], lyrics=config["lyrics"],
                vocal_language=config["vocal_language"], bpm=config["bpm"], keyscale=config["keyscale"],
                timesignature=config["timesignature"], audio_cover_strength=1.0, cover_noise_strength=0.0,
                inference_steps=8, shift=3.0, thinking=False)
    variants = {
        "base": {},
        "source_caption": dict(caption=SOURCE_CAPTION),
        "untagged_lyrics": dict(lyrics=untagged),
        "noise020": dict(cover_noise_strength=0.2),
        "noise040": dict(cover_noise_strength=0.4),
        "nofsq": dict(task_type="cover-nofsq"),
        "nofsq_cs050": dict(task_type="cover-nofsq", audio_cover_strength=0.5),
        "text2music": dict(task_type="text2music", src_audio=None, duration=26.2),
    }
    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=str(ACE_ROOT), config_path="acestep-v15-turbo", device="cuda", offload_to_cpu=False)
    if not ok:
        raise SystemExit(f"ACE-Step failed to load: {status}")
    llm = LLMHandler()
    record = {}
    for name, change in variants.items():
        settings = {**base, **change}
        settings["instruction"] = TASK_INSTRUCTIONS[settings["task_type"]]
        result = generate_music(dit, llm, GenerationParams(**settings),
                                GenerationConfig(batch_size=1, use_random_seed=False, seeds=[args.seed], audio_format="wav"),
                                save_dir=str(out / "raw"))
        if not result.success:
            raise SystemExit(f"{name} failed: {result.error or result.status_message}")
        audio = result.audios[0]
        sf.write(out / f"{args.source}_{name}.wav", audio["tensor"].numpy().T, audio["sample_rate"], subtype="FLOAT")
        record[name] = {k: v for k, v in settings.items() if k not in ("lyrics",)} | {"lyrics_tagged": settings["lyrics"].startswith("[")}
        print(name, "ok", flush=True)
    (out / f"diagnose_{args.source}.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
