"""Load the step-12 evaluation models offline and check that they separate what they should.

- WavLM-SV (microsoft/wavlm-base-plus-sv), speaker x-vectors as a stand-in for singer timbre:
  the 約定 singer's first and second 30 s of the analysis excerpt should be closer to each
  other than to SoulX-Singer's two reference voices.
- MERT (m-a-p/MERT-v1-95M), music embeddings: the two halves of the 約定 mix should be closer
  to each other than to the 小手拉大手 v3 mix.

Uses outputs/analysis_check/{true_vocal,mix}.wav, so run analysis/check_tools.py first.
Run from final/ with the project environment:  .venv\\Scripts\\python.exe analysis\\check_eval_models.py
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "checkpoints/hf-hub"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import librosa  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModel, Wav2Vec2FeatureExtractor, WavLMForXVector  # noqa: E402

CHECK = ROOT / "outputs/analysis_check"
PROMPTS = ROOT / "third_party/MIDI-SAG/example_input"
GUIDE_MIX = ROOT / "outputs/xiaoshou_mandarin_rnb_v3/song_mix.wav"


def load(path, rate, start=0.0, seconds=None):
    y, _ = librosa.load(path, sr=rate, mono=True, offset=start, duration=seconds)
    return y


def cosine(a, b):
    return round(float(torch.nn.functional.cosine_similarity(a, b, dim=-1)), 3)


def main():
    report = {}
    extractor = Wav2Vec2FeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
    wavlm = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").cuda().eval()

    def voice(y):
        inputs = extractor(y, sampling_rate=16000, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            return torch.nn.functional.normalize(wavlm(**inputs).embeddings, dim=-1)[0]

    singer_a = voice(load(CHECK / "true_vocal.wav", 16000, 0, 30))
    singer_b = voice(load(CHECK / "true_vocal.wav", 16000, 30, 30))
    female = voice(load(PROMPTS / "zh_prompt.mp3", 16000))
    male = voice(load(PROMPTS / "zh_target.mp3", 16000))
    report["wavlm_sv_cosine"] = {"約定 singer, first vs second half": cosine(singer_a, singer_b),
                                 "約定 singer vs SoulX zh_prompt (female)": cosine(singer_a, female),
                                 "約定 singer vs SoulX zh_target (male)": cosine(singer_a, male),
                                 "zh_prompt vs zh_target": cosine(female, male)}
    del wavlm
    torch.cuda.empty_cache()

    processor = Wav2Vec2FeatureExtractor.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True)
    mert = AutoModel.from_pretrained("m-a-p/MERT-v1-95M", trust_remote_code=True).cuda().eval()
    rate = processor.sampling_rate

    def music(y):
        inputs = processor(y, sampling_rate=rate, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            layers = mert(**inputs, output_hidden_states=True).hidden_states
        return torch.stack(layers).mean(dim=(0, 2))[0]  # average over layers and time

    first = music(load(CHECK / "mix.wav", rate, 0, 30))
    second = music(load(CHECK / "mix.wav", rate, 30, 30))
    other = music(load(GUIDE_MIX, rate, 22, 30))
    report["mert_cosine"] = {"約定 mix, first vs second half": cosine(first, second),
                             "約定 mix vs 小手拉大手 v3 chorus": cosine(first, other)}
    report["mert_embedding_dim"] = int(first.shape[-1])
    (CHECK / "eval_models.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
