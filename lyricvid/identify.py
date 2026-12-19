#!/usr/bin/env python3
"""Identify a song by audio fingerprint (Shazam) and fetch its official lyrics (LRCLIB) into files.
Prints only title / artist / whether lyrics were found - the lyrics stay in the output file.
usage: identify.py audio.wav outdir [words.json]"""
import asyncio, json, os, sys, urllib.parse, urllib.request, subprocess

import re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def clean_title(t):
    t = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", t or "")          # (Slowed), [Remix], (feat. X) ...
    t = re.sub(r"\b(slowed|reverb|sped ?up|remix|hardtekk|tiktok|version|edit|nightcore)\b.*$", "", t, flags=re.I)
    return re.sub(r"\s+", " ", t).strip(" -")

def lrc_get(params):
    req = urllib.request.Request("https://lrclib.net/api/search?" + urllib.parse.urlencode(params),
                                 headers={"User-Agent": "lyricvid/1.0"})
    return [r for r in json.load(urllib.request.urlopen(req, timeout=20)) if r.get("plainLyrics") or r.get("syncedLyrics")]

def candidates(title, artist):
    seen, out = set(), []
    ct = clean_title(title)
    for p in [{"track_name": title, "artist_name": artist}, {"track_name": ct, "artist_name": artist},
              {"track_name": ct}, {"q": f"{ct} {artist}"}, {"q": ct}]:
        try:
            for r in lrc_get(p):
                if r["id"] not in seen:
                    seen.add(r["id"]); out.append(r)
        except Exception:
            pass
    return out[:25]

def lrclib(title, artist, duration=None):
    q = urllib.parse.urlencode({"track_name": title, "artist_name": artist})
    req = urllib.request.Request(f"https://lrclib.net/api/search?{q}", headers={"User-Agent": "lyricvid/1.0"})
    res = json.load(urllib.request.urlopen(req, timeout=20))
    res = [r for r in res if r.get("plainLyrics") or r.get("syncedLyrics")]
    if not res:
        q = urllib.parse.urlencode({"q": f"{title} {artist}"})
        req = urllib.request.Request(f"https://lrclib.net/api/search?{q}", headers={"User-Agent": "lyricvid/1.0"})
        res = [r for r in json.load(urllib.request.urlopen(req, timeout=20)) if r.get("plainLyrics") or r.get("syncedLyrics")]
    return res

async def shazam(path):
    import aiohttp
    _init = aiohttp.ClientSession.__init__
    def _init_env(self, *a, **k):            # honour HTTPS_PROXY / CA bundle of this environment
        k.setdefault("trust_env", True)
        _init(self, *a, **k)
    aiohttp.ClientSession.__init__ = _init_env
    from shazamio import Shazam
    sz = Shazam()
    best = None
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True).stdout)
    # try a few 12 s windows; slowed/edited versions sometimes only match in part of the clip
    for st in [max(0, dur / 2 - 6), 0, max(0, dur - 13)]:
        seg = path + f".seg{int(st)}.wav"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(st), "-t", "12", "-i", path, seg])
        try:
            r = await sz.recognize(seg)
        finally:
            os.remove(seg)
        t = r.get("track")
        if t:
            return {"title": t.get("title"), "artist": t.get("subtitle"), "shazam_key": t.get("key"), "window_start": st}
    return best

def main():
    audio, outdir = sys.argv[1], sys.argv[2]
    info = asyncio.run(shazam(audio)) or {}
    out = {"title": info.get("title"), "artist": info.get("artist"), "shazam_key": info.get("shazam_key")}
    words = json.load(open(sys.argv[3]))["words"] if len(sys.argv) > 3 else None
    if info.get("title"):
        res = candidates(info["title"], info["artist"])
        best, best_ratio = None, 0.0
        if words:
            import lyricvid
            for r in res:                       # pick the lyrics version that matches what is sung in the clip
                _, ratio = lyricvid.lyrics_window(words, r.get("syncedLyrics") or r.get("plainLyrics"))
                if ratio > best_ratio:
                    best, best_ratio = r, ratio
        elif res:
            best = res[0]
        out["lyrics_match"] = round(best_ratio, 3)
        if best:
            r = best
            open(os.path.join(outdir, "lyrics_official.lrc"), "w", encoding="utf-8").write(
                r.get("syncedLyrics") or r.get("plainLyrics"))
            out.update(lrclib_id=r.get("id"), lrclib_track=r.get("trackName"), lrclib_artist=r.get("artistName"),
                       synced=bool(r.get("syncedLyrics")))
    json.dump(out, open(os.path.join(outdir, "song.json"), "w"), indent=1, ensure_ascii=False)
    print(f"{os.path.basename(outdir)}: {out.get('title') or 'NOT IDENTIFIED'} - {out.get('artist') or ''} | "
          f"lyrics: {'yes' if out.get('lrclib_id') else 'no'}"
          + (f" ({out.get('lrclib_track')} - {out.get('lrclib_artist')}, match {out.get('lyrics_match', 0):.0%})"
             if out.get('lrclib_id') else ""))


def by_query(outdir, words_path, queries, min_match=0.45):
    """Manual fallback: LRCLIB free-text queries; keep the best version if it matches the clip."""
    import lyricvid
    words = json.load(open(words_path))["words"]
    best, br = None, 0.0
    for q in queries:
        try:
            res = lrc_get({"q": q})
        except Exception:
            continue
        for r in res[:20]:
            _, ratio = lyricvid.lyrics_window(words, r.get("syncedLyrics") or r.get("plainLyrics"))
            if ratio > br:
                best, br = r, ratio
    name = os.path.basename(outdir)
    if best and br >= min_match:
        open(os.path.join(outdir, "lyrics_official.lrc"), "w", encoding="utf-8").write(
            best.get("syncedLyrics") or best.get("plainLyrics"))
        info = json.load(open(os.path.join(outdir, "song.json"))) if os.path.exists(os.path.join(outdir, "song.json")) else {}
        info.update(lrclib_id=best["id"], lrclib_track=best["trackName"], lrclib_artist=best["artistName"],
                    lyrics_match=round(br, 3), found_by="query")
        json.dump(info, open(os.path.join(outdir, "song.json"), "w"), indent=1, ensure_ascii=False)
        print(f"{name}: {best['trackName']} - {best['artistName']} | match {br:.0%}")
    else:
        if os.path.exists(os.path.join(outdir, "lyrics_official.lrc")) and br < min_match:
            pass
        print(f"{name}: no matching lyrics (best {br:.0%}{' ' + best['trackName'] + ' - ' + best['artistName'] if best else ''})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--query":
        by_query(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        main()
