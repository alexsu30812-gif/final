"""Candidate English songs for B: well-known choruses from genres away from R&B, to be re-arranged as R&B.

For the MIDI-SAG evaluation B should not already be R&B: then an R&B arrangement by MIDI-SAG can be told
apart from B's own. So the list covers rock, folk and country, EDM and dance pop, pop-punk and classic
pop, the 1970s to the 2010s, male and female leads, and leaves out soul, funk, disco and R&B-pop.
Each song has a short hook phrase from its chorus, used by check_b_candidates.py to see whether the
store preview reaches the chorus.

Downloads the official 30 s iTunes previews (country us) of the studio recordings, not full songs,
into third_party/b_candidates (local only, not shared), converts them to 44.1 kHz stereo WAV and writes
sources.json with album, date and store page.
Run from final/ with the project environment:
  .venv\\Scripts\\python.exe midisag_eval\\fetch_b_candidates.py
"""
import json
import re
import subprocess
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "third_party/b_candidates"
FFMPEG = ROOT / "third_party/ffmpeg/bin/ffmpeg.exe"
# id: (artist, title, genre, hook phrase heard in the chorus[, search term when the title search fails])
SONGS = {
    "journey_dont_stop_believin": ("Journey", "Don't Stop Believin'", "rock", "believin"),
    "bon_jovi_livin_on_a_prayer": ("Bon Jovi", "Livin' On a Prayer", "rock", "prayer"),
    "the_killers_mr_brightside": ("The Killers", "Mr. Brightside", "indie rock", "jealousy"),
    "oasis_wonderwall": ("Oasis", "Wonderwall", "britpop", "wonderwall"),
    "coldplay_viva_la_vida": ("Coldplay", "Viva la Vida", "alternative rock", "jerusalem"),
    "green_day_boulevard_of_broken_dreams": ("Green Day", "Boulevard of Broken Dreams", "punk rock", "walk alone",
                                             "Green Day American Idiot"),  # covers crowd the original out of a title search
    "linkin_park_numb": ("Linkin Park", "Numb", "nu metal", "numb"),
    "john_denver_country_roads": ("John Denver", "Take Me Home, Country Roads", "folk country", "country roads"),
    "taylor_swift_love_story": ("Taylor Swift", "Love Story", "country pop", "love story"),
    "shania_twain_youre_still_the_one": ("Shania Twain", "You're Still the One", "country", "still the one"),
    "the_lumineers_ho_hey": ("The Lumineers", "Ho Hey", "folk", "belong with"),
    "avicii_wake_me_up": ("Avicii", "Wake Me Up", "EDM", "wake me up"),
    "abba_dancing_queen": ("ABBA", "Dancing Queen", "europop", "dancing queen"),
    "david_guetta_titanium": ("David Guetta", "Titanium", "EDM", "titanium"),
    "avril_lavigne_complicated": ("Avril Lavigne", "Complicated", "pop rock", "complicated"),
    "paramore_the_only_exception": ("Paramore", "The Only Exception", "alternative rock", "exception"),
    "the_beatles_let_it_be": ("The Beatles", "Let It Be", "classic rock", "let it be"),
}
SKIP = re.compile(r"live|acoustic|remix|karaoke|instrumental|cover|tribute|demo|workout|re-recorded|lullaby|"
                  r"edit\)|version\)|mix\)", re.I)


def simple(text):
    return re.sub(r"[^a-z0-9]", "", text.lower().split(" (")[0].split(" - ")[0].replace("’", "'"))


def search(artist, title, term=None):
    """The earliest studio release by the artist alone (a first pass matched Journey & Arnold
    Schwarzenegger's workout version)."""
    query = urllib.parse.urlencode(dict(term=term or f"{artist} {title}", country="us", media="music", entity="song", limit=50))
    with urllib.request.urlopen("https://itunes.apple.com/search?" + query, timeout=30) as response:
        results = json.load(response)["results"]
    hits = [r for r in results if r.get("previewUrl") and simple(r.get("trackName", "")) == simple(title)
            and simple(r.get("artistName", "")) == simple(artist) and not SKIP.search(r.get("trackName", "") + " " + r.get("collectionName", ""))]
    return min(hits, key=lambda r: r["releaseDate"]) if hits else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = {}
    for key, (artist, title, genre, hook, *term) in SONGS.items():
        track = search(artist, title, *term)
        if track is None:
            print(key, "no studio preview found", flush=True)
            continue
        m4a, wav = OUT / f"{key}.m4a", OUT / f"{key}.wav"
        with urllib.request.urlopen(track["previewUrl"], timeout=60) as response:
            m4a.write_bytes(response.read())
        subprocess.run([str(FFMPEG), "-v", "error", "-y", "-i", str(m4a), "-ar", "44100", "-ac", "2", str(wav)], check=True)
        sources[key] = dict(artist=track["artistName"], title=track["trackName"], album=track["collectionName"],
                            release_date=track["releaseDate"][:10], genre=genre, hook=hook, track_ms=track["trackTimeMillis"],
                            store_page=track["trackViewUrl"].split("?")[0], preview_url=track["previewUrl"], wav=wav.name)
        print(key, "|", track["artistName"], "-", track["trackName"], "|", track["collectionName"], track["releaseDate"][:4], flush=True)
    (OUT / "sources.json").write_text(json.dumps(dict(
        note="Official 30 s iTunes previews (country us), downloaded for local analysis only. Do not share.",
        songs=sources), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
