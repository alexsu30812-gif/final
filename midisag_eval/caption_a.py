"""Singer A: let ACE-Step's 5 Hz language model describe each preview in its own caption vocabulary.

Each preview in third_party/singer_a is encoded to ACE-Step's 5 Hz audio codes and passed to
understand_music (the UI's "audio to caption"), which returns a caption, BPM, key and time
signature. The captions feed the stage-2 caption written into a_profile.json; the lyrics the
model also returns are not kept. Writes outputs/midisag_eval/singer_a/ace_captions.json.
Run with ACE-Step's environment from final/:
  C:\\Users\\alexs\\ACE-Step-1.5\\.venv\\Scripts\\python.exe midisag_eval\\caption_a.py
"""
import json
from pathlib import Path

import torch
from acestep.handler import AceStepHandler
from acestep.inference import understand_music
from acestep.llm_inference import LLMHandler

ACE_ROOT = Path(r"C:\Users\alexs\ACE-Step-1.5")
ROOT = Path(__file__).resolve().parents[1]
A_DIR = ROOT / "third_party/singer_a"
OUT = ROOT / "outputs/midisag_eval/singer_a"


def main():
    dit = AceStepHandler()
    status, ok = dit.initialize_service(project_root=str(ACE_ROOT), config_path="acestep-v15-turbo", device="cuda", offload_to_cpu=False)
    if not ok:
        raise SystemExit(f"ACE-Step failed to load: {status}")
    llm = LLMHandler()
    status, ok = llm.initialize(checkpoint_dir=str(ACE_ROOT / "checkpoints"), lm_model_path="acestep-5Hz-lm-1.7B",
                                backend="pt", device="cuda")
    if not ok:
        raise SystemExit(f"5 Hz LM failed to load: {status}")
    songs = json.loads((A_DIR / "sources.json").read_text(encoding="utf-8"))["songs"]
    report = {}
    for key, song in songs.items():
        codes = dit.convert_src_audio_to_codes(str(A_DIR / song["wav"]))
        if not codes.startswith("<|audio_code_"):
            raise SystemExit(f"{key}: {codes}")
        torch.manual_seed(0)
        result = understand_music(llm, audio_codes=codes, use_constrained_decoding=True)
        if not result.success:
            raise SystemExit(f"{key}: {result.error or result.status_message}")
        report[key] = dict(title=song["title"], caption=result.caption, bpm=result.bpm, keyscale=result.keyscale,
                           timesignature=result.timesignature, language=result.language)
        print(key, json.dumps(report[key], ensure_ascii=False), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "ace_captions.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
