"""Render a prepared chorus_to_song directory with official MIDI-SAG continuation."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

import numpy as np
import soundfile as sf

from chorus_to_song import REPO, ROOT, SR, protect_mix, save_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    plan = json.loads((run/"plan.json").read_text(encoding="utf-8"))
    os.environ.setdefault("HF_HUB_CACHE", str(ROOT/"checkpoints/hf-hub"))
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError
    try:
        hf_hub_download("stabilityai/stable-audio-open-1.0", "model_index.json")
    except GatedRepoError as exc:
        raise SystemExit("Stable Audio Open requires access. Accept the terms on the model page, "
                         "then use hf auth login on this computer. The prepared song can be reused.") from exc
    import torch
    sys.path.insert(0, str(REPO/"MuseControlLite"))
    import MuseControlLite_inference_continuation as sag

    checkpoints = REPO/"MIDI-SAG_checkpoints"
    sag.RMVPE_CKPT = str(checkpoints/"rmvpe_model.pt")
    sag.F0_MELODY_CKPT = str(checkpoints/"melody_encoder.pt")
    starts, tags, prompts = [], [], []
    descriptions = {"intro": "sparse introduction", "verse": "light rhythm under the singer",
                    "chorus": "full band, energetic refrain", "bridge": "contrasting, building tension",
                    "outro": "quiet resolution"}
    for s in plan["sections"]:
        duration = s["bars"] * 240/plan["bpm"]
        count = math.ceil(duration/45)
        for i in range(count):
            starts.append(s["start"] + i*duration/count)
            tags.append(s["tag"])
            prompts.append(s["prompt"] if "prompt" in s else f'{plan["style"]}, {descriptions[s["tag"]]}')
    started = time.monotonic()
    stems = {}
    upstream_mix = sag.mix_audio

    def keep_backing(vocal, backing, **kwargs):
        # Keep the instrumental stem so the song can be remixed without re-rendering.
        stems["backing"] = backing.detach().T.float().cpu().numpy()
        return upstream_mix(vocal, backing, **kwargs)

    with tempfile.TemporaryDirectory(dir=run) as tmp, patch.object(sag, "mix_audio", keep_backing):
        config = sag.get_config()
        config.update(vocal_audio_file=str(run/"vocal.wav"), vocal_midi_file=str(run/"vocal.mid"),
                      chord_info=str(run/"chords.lab"), checkpoint_path=str(checkpoints/"MuseControlLite_checkpoint"),
                      output_dir=tmp+os.sep, structure_starts=starts, structure_tags=tags, structure_prompts=prompts)
        sag.main(config)
        rendered = next(Path(tmp).rglob("mixed_vocal_full.wav"))
        mix, sr = sf.read(rendered, dtype="float32", always_2d=True)
        expected = sf.info(run/"vocal.wav").frames
        if sr != SR or abs(len(mix)-expected) > len(tags)+1 or not np.isfinite(mix).all() or not np.any(mix):
            raise RuntimeError(f"Invalid MIDI-SAG output: {mix.shape} at {sr} Hz, expected {expected} frames.")
        # Upstream rounds each segment down to an integer number of samples.
        mix = np.pad(mix[:expected], ((0, max(0, expected-len(mix))), (0, 0)))
        backing = stems["backing"]
        backing = np.pad(backing[:expected], ((0, max(0, expected-len(backing))), (0, 0)))
        sf.write(run/"backing.wav", backing, SR, subtype="FLOAT")
        if not plan["dry"]:
            source, _ = sf.read(run/"chorus.wav", dtype="float32", always_2d=True)
            protect_mix(mix, source, plan["sections"], plan["bpm"])
        result = Path(tmp)/"song.wav"
        sf.write(result, mix, SR, subtype="PCM_24")
        result.replace(run/"song_midi_sag.wav")
    save_json(run/"run_manifest.json", dict(renderer="MIDI-SAG full_song", upstream_revision=
              "b79839ed0cdd0b5e5f39d4cc4a80fcc90002d32f", device=torch.cuda.get_device_name(),
              seed=42, steps=config["denoise_step"], render_seconds=round(time.monotonic()-started, 2),
              peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(), output="song_midi_sag.wav",
              backing_stem="backing.wav", starts=starts, prompts=prompts))
    print(run/"song_midi_sag.wav")


if __name__ == "__main__":
    main()
