#!/usr/bin/env python3
"""One command for the whole lyric-video pipeline, per song:

    python lyricvid/make.py melodie.mp4 [--styles rowxzy,ilyveex,syilvne] [--first 30] [--lyrics versuri.txt]

Steps (each is skipped if its output already exists, so a run can be resumed or partly redone by deleting
one file in the song folder):
  1. audio.wav       audio from the video/audio file, TikTok end card removed, optional --start/--first window
  2. words.json      Whisper transcription (word level)            [--prompt file: vocabulary hint, e.g. OCR]
  3. song.json       Shazam identification + LRCLIB lyrics (lyrics_official.lrc), unless --lyrics is given
  4. words.json      official lyrics applied onto the recognised words (only if they match >= 45 %)
  5. <name>.plan.json forced alignment on the voice, big words on drops / strong beats, flips
  6. <name>_<style>.mp4  1920x1080 30 fps, one per style (rendered in parallel)

Output: <outdir>/<name>/ (default outdir: out/). Lyrics never get printed - they stay in the song folder.
"""
import argparse, json, os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lyricvid  # noqa: E402


def end_card_start(video):
    """Start (s) of the TikTok end card (near-uniform dark navy screen lasting to the end), or None."""
    import numpy as np
    w, h = 72, 128
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", video, "-vf", f"fps=10,scale={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    if not raw:
        return None                                    # audio-only input
    fr = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3).astype(int)
    def card(im):
        med = np.median(im.reshape(-1, 3), 0)
        frac = (np.abs(im - med).sum(2) < 30).mean()
        return frac > 0.8 and med.sum() < 80 and med[2] - med[0] >= 8 and im.mean() < 50
    k = len(fr)
    while k > 0 and card(fr[k - 1]):
        k -= 1
    return k / 10 if k < len(fr) - 5 else None


def step(msg):
    print(f"• {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video (TikTok mp4 ...) or audio file")
    ap.add_argument("-o", "--outdir", default="out")
    ap.add_argument("--name", help="song folder / file prefix (default: input file name)")
    ap.add_argument("--styles", default="rowxzy,ilyveex,syilvne")
    ap.add_argument("--start", type=float, default=0.0, help="start of the fragment (s)")
    ap.add_argument("--first", type=float, help="length of the fragment (s), e.g. 30")
    ap.add_argument("--lyrics", help="lyrics text file to use instead of the online lookup")
    ap.add_argument("--prompt", help="text file used only as a vocabulary hint for Whisper (e.g. OCR)")
    ap.add_argument("--language", help="force the Whisper language, e.g. en / es")
    ap.add_argument("--no-identify", action="store_true", help="skip Shazam / LRCLIB")
    ap.add_argument("--handle", help='signature override ("" = none); default per style')
    ap.add_argument("--fx", default="", help="rowxzy extras: beatflip,flash,mblur")
    a = ap.parse_args()

    name = a.name or os.path.splitext(os.path.basename(a.input))[0]
    d = os.path.join(a.outdir, name)
    os.makedirs(d, exist_ok=True)
    audio = os.path.join(d, "audio.wav")
    words = os.path.join(d, "words.json")
    words_whisper = os.path.join(d, "words_whisper.json")
    plan_json = os.path.join(d, f"{name}.plan.json")

    # 1. audio
    if not os.path.exists(audio):
        total = lyricvid.audio_duration(a.input)
        card = end_card_start(a.input)
        end = (card - 0.2) if card else total
        if a.first:
            end = min(end, a.start + a.first)
        fade = 0.25 if end < (card - 0.2 if card else total) - 0.01 else 0.08   # mid-song cut: softer
        step(f"audio {a.start:.1f}-{end:.1f} s" + (f" (TikTok end card from {card:.1f} s removed)" if card else ""))
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-ss", str(a.start), "-i", a.input, "-vn",
                        "-ac", "2", "-ar", "48000", "-t", f"{end - a.start:.3f}",
                        "-af", f"afade=t=out:st={max(0, end - a.start - fade):.3f}:d={fade}",
                        "-c:a", "pcm_s16le", audio], check=True)
    # 2. transcription
    if not os.path.exists(words_whisper):
        step("transcribing (Whisper large-v3)")
        lyricvid.transcribe(audio, words_whisper, language=a.language, prompt_file=a.prompt)
        shutil.copy(words_whisper, words)
    # 3. identification + lyrics
    lyr = a.lyrics
    song = os.path.join(d, "song.json")
    if not lyr and not a.no_identify and not os.path.exists(song):
        step("identifying the song (Shazam) and fetching lyrics (LRCLIB)")
        subprocess.run([sys.executable, os.path.join(HERE, "identify.py"), audio, d, words_whisper])
    if not lyr and os.path.exists(os.path.join(d, "lyrics_official.lrc")):
        lyr = os.path.join(d, "lyrics_official.lrc")
    # 4. lyrics onto the recognised words
    if lyr and not os.path.exists(plan_json):
        w = json.load(open(words_whisper))
        win, ratio = lyricvid.lyrics_window(w["words"], open(lyr, encoding="utf-8").read())
        if ratio >= 0.45:
            w["words"] = sorted(lyricvid.apply_lyrics(w["words"], win), key=lambda x: x["s"])
            w["lyrics_match"] = round(ratio, 3)
            json.dump(w, open(words, "w"), indent=1, ensure_ascii=False)
            step(f"lyrics applied ({ratio:.0%} of the recognised words matched)")
        else:
            step(f"lyrics NOT applied: only {ratio:.0%} match (other version?) - keeping the transcription")
    # 5. plan
    if not os.path.exists(plan_json):
        step("planning: forced alignment, big words on drops / strong beats")
        lyricvid.plan(words, audio, plan_json)
    # 6. render
    styles = [s.strip() for s in a.styles.split(",") if s.strip()]
    todo = [s for s in styles if not os.path.exists(os.path.join(d, f"{name}_{s}.mp4"))]
    if todo:
        step(f"rendering: {', '.join(todo)}")
        lyricvid.run_styles(todo, plan_json, audio, d, name, a.handle, None, None, 14,
                            [x for x in a.fx.split(",") if x])
    for s in styles:
        print(os.path.join(d, f"{name}_{s}.mp4"))


if __name__ == "__main__":
    main()
