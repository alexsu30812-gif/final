"""MIDI-SAG evaluation: voice and arrangement similarities for the outputs measure.py processed.

- WavLM-SV (speaker x-vectors, a stand-in for singer timbre) of each vocal stem against the B
  singer (the config's singer_reference) and against SoulX-Singer's female and male reference
  voices. A cover that keeps the B singer's voice stays near the B singer's own score.
- MERT-v1-95M of each full mix against every source in the config: which backing the output
  resembles.
- With "a_vocals" and "a_mixes" globs in the config (singer A's separated vocals and recordings):
  WavLM-SV against the mean of A's vocal embeddings, and the mean MERT similarity to A's recordings.

Adds an "embed" entry to every item of measure.json. Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\embed.py midisag_eval\\stage1.json [--out folder]
"""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import librosa  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, Wav2Vec2FeatureExtractor, WavLMForXVector  # noqa: E402

PROMPTS = ROOT / "third_party/MIDI-SAG/example_input"


def cosine(a, b):
    return round(float(torch.nn.functional.cosine_similarity(a, b, dim=-1)), 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", help="folder to use instead of the config's (relative to final/)")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    out = ROOT / (args.out or config["out"])
    report = json.loads((out / "measure.json").read_text(encoding="utf-8"))

    extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    wavlm = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").cuda().eval()

    def voice(path):
        y, _ = librosa.load(path, sr=16000, mono=True)
        inputs = extractor(y, sampling_rate=16000, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            return torch.nn.functional.normalize(wavlm(**inputs).embeddings, dim=-1)[0]

    anchors = {"b_singer": voice(ROOT / config["singer_reference"]),
               "soulx_female": voice(PROMPTS / "zh_prompt.mp3"), "soulx_male": voice(PROMPTS / "zh_target.mp3")}
    if config.get("a_vocals"):
        a_voices = torch.stack([voice(path) for path in sorted(ROOT.glob(config["a_vocals"]))])
        anchors["a_singer"] = torch.nn.functional.normalize(a_voices.mean(0), dim=-1)
    for name, item in report["items"].items():
        stem = voice(out / "stems" / f"{name}_vocal.wav")
        item["embed"] = {"wavlm_vs_" + key: cosine(stem, anchor) for key, anchor in anchors.items()}
    del wavlm
    torch.cuda.empty_cache()

    processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
    mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).cuda().eval()

    def music(path):
        y, _ = librosa.load(path, sr=processor.sampling_rate, mono=True)
        inputs = processor(y, sampling_rate=processor.sampling_rate, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            layers = mert(**inputs, output_hidden_states=True).hidden_states
        return torch.stack(layers).mean(dim=(0, 2))[0]

    sources = {name: music(ROOT / path) for name, path in config["sources"].items()}
    a_mixes = [music(path) for path in sorted(ROOT.glob(config["a_mixes"]))] if config.get("a_mixes") else []
    for name, item in report["items"].items():
        mix = music(ROOT / item["file"])
        item["embed"].update({f"mert_vs_source_{key}": cosine(mix, emb) for key, emb in sources.items()})
        if a_mixes:
            item["embed"]["mert_vs_a_mean"] = round(sum(cosine(mix, emb) for emb in a_mixes) / len(a_mixes), 3)
        print(name, json.dumps(item["embed"]), flush=True)
    (out / "measure.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
