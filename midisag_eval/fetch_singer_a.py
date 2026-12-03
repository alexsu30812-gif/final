"""Singer A (Jay Chou, ballad R&B): fetch the official 30 s store previews of a few songs.

Only the previews the iTunes Search API links to are downloaded, not full songs. They stay
local (third_party/singer_a, not shared) and are used to measure A's range and tempo, to
derive a style caption, as ACE-Step's reference audio, as the SoulX-Singer voice prompt, and
for the "sounds like A" measures. sources.json records each track's album, release date and
store page. Each preview is also converted to 44.1 kHz stereo WAV with the project's ffmpeg.

Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\fetch_singer_a.py
"""
import json
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "third_party/singer_a"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
ARTIST = "周杰倫"
# Ballad R&B songs from 2001-2005; ids are file-name stems.
SONGS = {"qilixiang": "七里香", "geqian": "擱淺", "kaibuliaokou": "開不了口",
         "heisemaoyi": "黑色毛衣", "qingtian": "晴天", "yiluxiangbei": "一路向北"}


def search(title):
    query = urllib.parse.urlencode(dict(term=f"{ARTIST} {title}", country="tw", media="music", entity="song", limit=25))
    with urllib.request.urlopen("https://itunes.apple.com/search?" + query, timeout=30) as response:
        results = json.load(response)["results"]
    # The studio recording: the title (store titles may add a film credit in brackets), the artist
    # alone, no live version, earliest release.
    studio = [r for r in results if r.get("artistName") == ARTIST and r.get("previewUrl")
              and r.get("trackName", "").split(" (")[0] == title and "Live" not in r["trackName"]]
    return min(studio, key=lambda r: r["releaseDate"]) if studio else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {}
    for key, title in SONGS.items():
        track = search(title)
        if track is None:
            print(key, title, "no studio preview in the store, skipped", flush=True)
            continue
        m4a, wav = OUT / f"{key}.m4a", OUT / f"{key}.wav"
        with urllib.request.urlopen(track["previewUrl"], timeout=60) as response:
            m4a.write_bytes(response.read())
        subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(m4a), "-ar", "44100", "-ac", "2", str(wav)], check=True)
        sources[key] = dict(title=title, store_title=track["trackName"], artist=track["artistName"], album=track["collectionName"],
                            release_date=track["releaseDate"][:10], track_ms=track["trackTimeMillis"],
                            store_page=track["trackViewUrl"].split("?")[0], preview_url=track["previewUrl"],
                            preview_file=m4a.name, wav=wav.name)
        print(key, title, track["collectionName"], track["releaseDate"][:10], flush=True)
    (OUT / "sources.json").write_text(json.dumps(dict(
        note="Official 30 s iTunes previews (country tw), downloaded for local analysis only. Do not share.",
        songs=sources), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
