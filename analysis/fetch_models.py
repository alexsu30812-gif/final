"""Download the weights that the analysis tools would otherwise fetch on first use.

- Beat This! checkpoint "final0" -> third_party/torch/hub/checkpoints (TORCH_HOME, as elsewhere in the project)
- Whisper large-v2 -> ~/.cache/whisper, where SoulX-Singer's lyric_transcription.py loads it for English
- NLTK data used by g2p_en, which SoulX-Singer's preprocessing imports -> .venv-prep/nltk_data

The other weights come from Hugging Face and GitHub releases (see analysis/README.md).
Run with the analysis environment from final/:  .venv-prep\\Scripts\\python.exe analysis\\fetch_models.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("TORCH_HOME", str(ROOT / "third_party/torch"))


def main():
    from beat_this.inference import load_checkpoint
    load_checkpoint("final0")
    print("Beat This! final0: ok", flush=True)

    import whisper
    root = os.path.join(os.getenv("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")), "whisper")
    whisper._download(whisper._MODELS["large-v2"], root, False)
    print("Whisper large-v2: ok", flush=True)

    import nltk
    target = Path(sys.prefix) / "nltk_data"
    for package in ("averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "cmudict"):
        if not nltk.download(package, download_dir=str(target), quiet=True):
            raise SystemExit(f"NLTK download failed: {package}")
    print(f"NLTK data in {target}: ok", flush=True)


if __name__ == "__main__":
    main()
