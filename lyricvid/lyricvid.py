#!/usr/bin/env python3
"""lyricvid - kinetic-typography lyric videos in three house styles.

Styles (recreated from the reference edits):
  rowxzy   minimal black / off-white, condensed grotesk + huge bold lowercase
  ilyveex  navy / gold gradients, rounded sans + rough condensed caps, star, blur, zoom-through
  syilvne  burgundy / greige editorial, display serif + ultra-condensed caps, zoom-through

Workflow:
  1. transcribe  audio -> <name>.words.json   (faster-whisper, word timestamps)
  2. plan        words -> <name>.plan.json    (phrases, emphasised words, syllable splits)
     (edit plan.json by hand if you want other emphasis words - all 3 styles follow it)
  3. render      plan + audio -> <name>_<style>.mp4   (1920x1080, 30 fps)
  `all` runs every step for the three styles.
"""
import argparse, json, math, os, re, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "fonts")
W, H, FPS = 1920, 1080, 30

# --------------------------------------------------------------------------- text utils
CENSOR = [
    (r"\bbitch", "b*tch"), (r"\bnigga", "n*gga"), (r"\bnigger", "n*gger"), (r"\bhoe", "h*e"),
    (r"\bwhore", "wh*re"), (r"\bfuck", "f*ck"), (r"\bshit", "sh*t"), (r"\bpussy", "p*ssy"),
    (r"\bdick", "d*ck"), (r"\bcunt", "c*nt"), (r"\bslut", "sl*t"), (r"\bmotherfuck", "motherf*ck"),
]
STRONG = {"b*tch", "h*e", "wh*re", "shame", "fool", "brain", "gold", "love", "money", "heart", "never",
          "baby", "girl", "not", "no", "go", "dead", "cold", "real", "fake", "lie", "lies", "f*ck", "sh*t"}
STOP = {"the", "a", "an", "and", "to", "of", "in", "on", "it", "it's", "is", "i", "i'm", "you", "your",
        "my", "me", "we", "he", "she", "they", "that", "this", "but", "so", "for", "with", "at", "be",
        "do", "just", "like", "'cause", "cause", "when", "what", "oh", "uh", "yeah", "ayy"}


# Cyrillic letters that look Latin (lyrics sites sometimes mix them in); the fonts have no Cyrillic glyphs
HOMOGLYPHS = str.maketrans("аеорсухіјѕАВЕКМНОРСТХІЈЅ", "aeopcyxijsABEKMHOPCTXIJS")


def censor(word):
    out = word
    for pat, rep in CENSOR:
        out = re.sub(pat, lambda m: rep if m.group(0).islower() else rep.upper()
                     if m.group(0).isupper() else rep, out, flags=re.I)
    return out


def bare(word):
    return re.sub(r"[^\w*']", "", word.lower())


# --------------------------------------------------------------------------- audio
def load_audio(path, sr=16000):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.float32), sr


def audio_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def vocal_flux(path):
    """Onset strength in the vocal band (300-3400 Hz), 100 frames / s."""
    y, sr = load_audio(path)
    hop, n = sr // 100, 1024
    if len(y) < n:
        return np.zeros(1), 100
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop] * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    f = np.fft.rfftfreq(n, 1 / sr)
    band = spec[:, (f > 300) & (f < 3400)]
    logs = np.log1p(band * 10)
    flux = np.maximum(np.diff(logs, axis=0, prepend=logs[:1]), 0).sum(1)
    flux = np.convolve(flux, np.ones(3) / 3, "same")
    return flux / (np.percentile(flux, 95) + 1e-9), 100


def rhythm(path):
    """Beat grid with per-beat strength, plus drops.
    Returns dict(beats=[(t, strength 0..1)], strong=set(times), drops=[t], tempo=bpm, confidence)."""
    y, sr = load_audio(path)
    hop, n = sr // 100, 1024
    if len(y) < n * 4:
        return dict(beats=[], strong=set(), drops=[], tempo=0, confidence=0)
    frames = np.lib.stride_tricks.sliding_window_view(y, n)[::hop] * np.hanning(n)
    spec = np.abs(np.fft.rfft(frames, axis=1))
    f = np.fft.rfftfreq(n, 1 / sr)
    def band_flux(lo, hi):
        b = np.log1p(spec[:, (f >= lo) & (f < hi)] * 20).sum(1)
        return np.maximum(np.diff(b, prepend=b[:1]), 0)
    env = band_flux(30, 150) / (np.percentile(band_flux(30, 150), 99) + 1e-9) \
        + 0.5 * band_flux(2000, 7900) / (np.percentile(band_flux(2000, 7900), 99) + 1e-9)
    env = np.convolve(env, [0.25, 0.5, 0.25], "same")
    fr = 100
    # tempo by autocorrelation, weighted towards 70-160 bpm
    e = env - env.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    lags = np.arange(30, 101)                                  # 200 .. 60 bpm
    w = np.exp(-0.5 * (np.log2(60 * fr / lags / 115)) ** 2 / 0.55 ** 2)
    sc = ac[lags] * w
    P = int(lags[np.argmax(sc)])
    conf = float(sc.max() / (ac[0] + 1e-9))
    phase = max(range(P), key=lambda p: env[p::P].sum())
    beats = []
    for c in range(phase, len(env), P):                      # refine each beat to the local peak
        a, b = max(0, c - 6), min(len(env), c + 7)
        k = a + int(np.argmax(env[a:b]))
        beats.append((k / fr, float(env[max(0, k - 3):k + 4].max())))
    if not beats:
        return dict(beats=[], strong=set(), drops=[], tempo=0, confidence=0)
    vals = np.array([s for _, s in beats])
    top = np.percentile(vals, 95) + 1e-9
    beats = [(round(t, 3), float(min(1.0, s / top))) for t, s in beats]
    thr = max(0.35, float(np.percentile([s for _, s in beats], 50)))   # upper half of the beats = accents
    strong = {t for t, s in beats if s >= thr}
    # drops: loudness jumps (next 0.8 s vs previous 1.5 s)
    rms = np.sqrt((frames ** 2).mean(1))
    rms = np.convolve(rms, np.ones(30) / 30, "same")
    drops = []
    for k in range(150, len(rms) - 80):
        prev, nxt = rms[k - 150:k].mean(), rms[k:k + 80].mean()
        if prev > 0 and nxt / prev > 1.7 and nxt > np.percentile(rms, 50):
            t = k / fr
            if not drops or t - drops[-1] > 3.0:
                drops.append(round(t, 3))
    # stops: the beat cuts out (next 0.4 s at less than half the previous 0.6 s) - the hit right before
    # the cut is an accent ("...it's KHIM" then silence, then the drop)
    stops = []
    rms_s = np.convolve(np.sqrt((frames ** 2).mean(1)), np.ones(5) / 5, "same")
    for k in range(60, len(rms_s) - 40):
        prev, nxt = rms_s[k - 60:k].mean(), rms_s[k:k + 40].mean()
        if prev > np.percentile(rms_s, 40) and nxt < 0.5 * prev:
            dk = np.diff(rms_s[k:k + 100])                     # the cut itself: steepest fall in the next 1 s
            t = (k + int(np.argmin(dk))) / fr if len(dk) else k / fr
            if not stops or t - stops[-1] > 1.5:
                stops.append(round(t, 3))
    return dict(beats=beats, strong=strong, drops=drops, stops=stops, tempo=round(60 * fr / P, 1),
                confidence=round(conf, 3))


ALIGN_MODEL = "MahmoudAshraf/mms-300m-1130-forced-aligner"


def align_words(audio, words):
    """CTC forced alignment (MMS wav2vec2, multilingual): find each known word in the signal.
    Returns a list of (start, end) seconds per word (None where a word has no alignable letters)."""
    import torch, unicodedata
    from torchaudio.functional import forced_align
    from transformers import AutoTokenizer, Wav2Vec2ForCTC
    tok = AutoTokenizer.from_pretrained(ALIGN_MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL).eval()
    vocab = tok.get_vocab()
    y, sr = load_audio(audio)
    y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.inference_mode():
        logits = model(torch.from_numpy(y).float()[None]).logits
    em = torch.log_softmax(logits, -1)
    fps = em.shape[1] / (len(y) / sr)
    def norm(w):
        w = unicodedata.normalize("NFKD", w.lower().replace("’", "'"))
        return [c for c in w if c in vocab and c not in ("<blank>",)]
    toks, owner = [], []
    for i, w in enumerate(words):
        for c in norm(w["w"]):
            toks.append(vocab[c]); owner.append(i)
    if not toks:
        return [None] * len(words)
    ali, _ = forced_align(em, torch.tensor([toks], dtype=torch.int32), blank=vocab["<blank>"])
    ali = ali[0].tolist()
    spans, k, prev = {}, -1, 0
    tok_start = []                              # first frame of every token, in order
    for f, t in enumerate(ali):                 # walk the CTC path: a new token starts at a label change
        if t != 0 and (t != prev or (f > 0 and ali[f - 1] == 0)):
            k += 1
            if k < len(owner):
                tok_start.append(f)
                i = owner[k]
                s, e = spans.get(i, (f, f))
                spans[i] = (min(s, f), f)
        elif t != 0 and k >= 0 and k < len(owner):
            i = owner[k]; spans[i] = (spans[i][0], f)
        prev = t
    first_tok = {}
    for j, i in enumerate(owner[:len(tok_start)]):
        first_tok.setdefault(i, j)
    out = []
    for i in range(len(words)):
        if i not in spans:
            out.append(None); continue
        s = spans[i][0]
        # Sanity check against Whisper: if the aligner put (part of) the word far from where Whisper heard it,
        # split the word's letters into clusters at pauses > 0.3 s and start at the cluster nearest Whisper.
        est = words[i].get("s", None)
        fr = [tok_start[j] for j, o in enumerate(owner[:len(tok_start)]) if o == i]
        if est is not None and fr and abs(s / fps - (est + 0.22)) > 0.4:
            clusters = [fr[0]]
            for a_, b_ in zip(fr, fr[1:]):
                if b_ - a_ > 15:
                    clusters.append(b_)
            best = min(clusters, key=lambda c: abs(c / fps - (est + 0.22)))
            if abs(best / fps - (est + 0.22)) < abs(s / fps - (est + 0.22)):
                s = best
        out.append((round(s / fps, 3), round((spans[i][1] + 1) / fps, 3)))
    return out


# --------------------------------------------------------------------------- 1. transcribe
def transcribe(audio, out, model="large-v3", language=None, lyrics=None, prompt_file=None):
    from faster_whisper import WhisperModel
    m = WhisperModel(model, device="cpu", compute_type="int8")
    prompt = None
    if lyrics or prompt_file:
        # a text hint (official lyrics or OCR of the source video) steers vocabulary; with --prompt the
        # recognised text itself is kept, with --lyrics it is replaced by the lyrics file
        prompt = " ".join(open(lyrics or prompt_file, encoding="utf-8").read().split())[:800]
    pcm, _ = load_audio(audio)   # decode with ffmpeg (avoids PyAV version issues)
    segs, info = m.transcribe(pcm, language=language, word_timestamps=True, vad_filter=False,
                              beam_size=5, condition_on_previous_text=False, initial_prompt=prompt)
    words = []
    for li, seg in enumerate(segs):
        for w in seg.words or []:
            t = w.word.strip()
            if t:
                words.append({"w": t, "s": round(w.start, 3), "e": round(w.end, 3), "line": li})
        print(f"  [{seg.start:6.2f}-{seg.end:6.2f}] {seg.text.strip()}", flush=True)
    if lyrics:
        words = apply_lyrics(words, open(lyrics, encoding="utf-8").read())
    else:
        words = resegment(words)
    json.dump({"language": info.language, "words": words}, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out} ({len(words)} words)")


def resegment(words):
    """Split recogniser segments into lyric-like lines: break at pauses and punctuation,
    and cut lines longer than 9 words at their largest internal gap."""
    if not words:
        return words
    lines, cur = [], [words[0]]
    for prev, w in zip(words, words[1:]):
        gap = w["s"] - prev["e"]
        punct = prev["w"][-1:] in ".?!,;"
        if w["line"] != prev["line"] or gap > 0.45 or (punct and len(cur) >= 3 and gap > 0.12):
            lines.append(cur); cur = []
        cur.append(w)
    lines.append(cur)
    out = []
    while lines:
        ln = lines.pop(0)
        if len(ln) > 9:
            k = max(range(3, len(ln) - 2), key=lambda j: ln[j]["s"] - ln[j - 1]["e"]
                    + (0.15 if ln[j - 1]["w"][-1:] in ",.?!" else 0))
            lines[0:0] = [ln[:k], ln[k:]]
            continue
        out.append(ln)
    res = []
    for li, ln in enumerate(out):
        for w in ln:
            res.append(dict(w, line=li))
    return res


def lyric_lines(text):
    """Plain lyric lines from a lyrics file: LRC timestamps and [Section] headers removed."""
    out = []
    for l in text.splitlines():
        l = re.sub(r"\[\d+:\d+(?:[.:]\d+)?\]", "", l).strip()
        if l and not re.fullmatch(r"\[.*\]|\(.*\)", l):
            out.append(l)
    return out


def lyrics_window(words, text):
    """The official lyrics usually cover the whole song while the clip is a fragment: keep only the lyric
    lines that the recognised words actually match (plus whole-line padding). Returns (text, match_ratio)."""
    import difflib
    lines = lyric_lines(text)
    lw = [(bare(t), li) for li, l in enumerate(lines) for t in l.split()]
    a = [bare(w["w"]) for w in words]
    best = (0, 0, 0)
    # slide over lyric lines: windows about as long as the clip, choose the best-matching one
    n_lines = len(lines)
    for start in range(n_lines):
        for end in range(start + 1, min(n_lines, start + 40) + 1):
            b = [t for t, li in lw if start <= li < end]
            if len(b) > 2.2 * len(a) + 6:
                break
            r = difflib.SequenceMatcher(None, a, b, autojunk=False)
            m = sum(x.size for x in r.get_matching_blocks())
            score = m - (0.6 if len(b) > len(a) else 0.15) * abs(len(b) - len(a))
            if score > best[0]:
                best = (score, start, end, m)
    if best[0] <= 0:
        return "", 0.0
    _, s, e, m = best
    # trim edge lines that no recognised word matches (intro/outro lines outside the clip)
    def line_hits(s, e):
        b = [(t, li) for t, li in lw if s <= li < e]
        r = difflib.SequenceMatcher(None, a, [t for t, _ in b], autojunk=False)
        hit = set()
        for blk in r.get_matching_blocks():
            for k in range(blk.size):
                hit.add(b[blk.b + k][1])
        return hit
    hit = line_hits(s, e)
    while s < e and s not in hit:
        s += 1
    while e > s and (e - 1) not in hit:
        e -= 1
    return "\n".join(lines[s:e]), m / max(1, len(a))


def apply_lyrics(words, text):
    """Replace recognised words by the official lyrics, keeping timings; lyric lines define `line`."""
    import difflib
    lw = []
    for li, line in enumerate(lyric_lines(text)):
        for tok in line.split():
            lw.append((tok, li))
    a = [bare(w["w"]) for w in words]
    b = [bare(t) for t, _ in lw]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    out = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                out.append(dict(words[i1 + k], w=lw[j1 + k][0], line=lw[j1 + k][1]))
        elif op == "replace":
            # spread lyric words over the time span of the recognised ones
            s, e = words[i1]["s"], words[i2 - 1]["e"]
            n = j2 - j1
            for k in range(n):
                out.append({"w": lw[j1 + k][0], "s": round(s + (e - s) * k / n, 3),
                            "e": round(s + (e - s) * (k + 1) / n, 3), "line": lw[j1 + k][1]})
        elif op == "delete":
            # recognised words with no counterpart in the lyrics window: drop short fillers, but keep
            # longer runs and anything at the clip's edges (lyrics outside the window, ad-libs, intros)
            if i1 == 0 or i2 == len(words) or i2 - i1 >= 4:
                for k in range(i1, i2):
                    out.append(dict(words[k], line=100000 + words[k]["line"]))
        elif op == "insert":
            s = out[-1]["e"] if out else (words[i1]["s"] if i1 < len(words) else 0)
            e = words[i1]["s"] if i1 < len(words) else s + 0.3 * (j2 - j1)
            e = max(e, s + 0.15 * (j2 - j1))
            n = j2 - j1
            for k in range(n):
                out.append({"w": lw[j1 + k][0], "s": round(s + (e - s) * k / n, 3),
                            "e": round(s + (e - s) * (k + 1) / n, 3), "line": lw[j1 + k][1]})
    return out


# --------------------------------------------------------------------------- 2. plan
def plan(words_json, audio, out, snap=False, offset=0.22, align=True, align_offset=0.04, big_cap=0.30, big_min=0.2,
         beat_subdiv=1):
    words = json.load(open(words_json))["words"]
    # Forced alignment (MMS wav2vec2) of the known text: median error 13 ms vs the reference cuts
    # (89 % within 1 frame) - far better than Whisper's own word times (+0.22 s, ~35 ms).
    aligned = None
    if align:
        try:
            aligned = align_words(audio, words)
        except Exception as ex:                     # no model / no network: fall back to Whisper times
            print(f"  forced alignment unavailable ({ex.__class__.__name__}); using Whisper timings")
    if aligned and sum(a is not None for a in aligned) >= 0.7 * len(words):
        prev = -1.0
        for w, a in zip(words, aligned):
            if w.get("timed"):
                prev = w["s"]; continue
            s, e = (a[0] + align_offset, a[1] + align_offset) if a else (w["s"] + offset, w["e"] + offset)
            w["s"] = round(max(s, prev + 2 / FPS), 3)
            w["e"] = round(max(e, w["s"] + 0.05), 3)
            w["aligned"] = a is not None
            prev = w["s"]
        offset = 0                                  # already applied
    flux, fr = vocal_flux(audio)

    def peak(t0, t1):
        a, b = int(t0 * fr), int(t1 * fr)
        if b <= a + 1 or a < 0 or b > len(flux):
            return None, 0
        k = a + int(np.argmax(flux[a:b]))
        return k / fr, flux[k]

    # Whisper places word starts early on sung/rapped vocals: measured against the frame-exact cuts
    # of the reference edits the best fit is a constant +0.22 s (median error 30 ms).
    if offset:
        prev = -1.0
        for w in words:
            if w.get("timed"):          # word timed by hand in the lyrics file: keep as is
                prev = w["s"]; continue
            s = w["s"] + offset
            w["s"] = round(max(s, prev + 2 / FPS), 3)
            w["e"] = round(max(w["e"], w["s"] + 0.05), 3)
            prev = w["s"]
    # optionally snap onsets to the nearest strong vocal onset (+-60 ms)
    if snap:
        for i, w in enumerate(words):
            t, v = peak(w["s"] - 0.06, w["s"] + 0.06)
            if t is not None and v > 0.5:
                lo = words[i - 1]["s"] + 0.05 if i else 0
                w["s"] = round(max(lo, t), 3)
    for i, w in enumerate(words):
        nxt = words[i + 1]["s"] if i + 1 < len(words) else w["e"] + 0.5
        w["hold"] = round(max(0.05, min(nxt, w["e"] + 0.6) - w["s"]), 3)
        w["w"] = w["w"].translate(HOMOGLYPHS) if re.search("[a-zA-Z]", w["w"]) else w["w"]   # Cyrillic look-alikes
        w["w"] = censor(re.sub(r"[()\[\]{}\"“”„«»]", "", w["w"])).strip() or w["w"]   # brackets / quotes not shown

    # Big lines: the reference edits alternate a built-up small line with a short punchy line shown
    # word-by-word in huge type. Rule (matches the reference on 16/16 lines):
    #   big  if  <=5 words and the previous line was small,
    #        or  <=6 words and the two previous lines were both small.
    lines = []
    for i, w in enumerate(words):
        if not lines or w["line"] != words[lines[-1][-1]]["line"]:
            lines.append([])
        lines[-1].append(i)
    kinds = []
    for li, idx in enumerate(lines):
        n = len(idx)
        p1 = kinds[-1] if kinds else None
        p2 = kinds[-2] if len(kinds) > 1 else None
        isbig = li > 0 and ((n <= 5 and p1 == "small") or (n <= 6 and p1 == "small" and p2 == "small"))
        kinds.append("big" if isbig else "small")
    for idx, k in zip(lines, kinds):
        for i in idx:
            words[i]["big"] = k == "big"
    # House rule (user): big words land on drops or strong beats, in every style.
    rh = rhythm(audio)
    if beat_subdiv == 2 and len(rh["beats"]) > 1:              # also the off-beats (8th notes) of slow songs
        half = [((a[0] + b[0]) / 2, 0.8 * min(a[1], b[1])) for a, b in zip(rh["beats"], rh["beats"][1:])]
        rh["beats"] = sorted(rh["beats"] + half)
    on_beat = 0
    if rh["beats"] and rh["confidence"] > 0.05:
        bt = np.array([t for t, _ in rh["beats"]]); bs = np.array([s for _, s in rh["beats"]])
        scores = []
        for i, w in enumerate(words):
            k = int(np.argmin(np.abs(bt - w["s"])))
            d = abs(bt[k] - w["s"])
            sc = 0.0
            if d <= 0.08:                                       # vocal really on the beat (+-2 frames)
                sc = bs[k] * (1 - 0.5 * d / 0.08) + (0.5 if bt[k] in rh["strong"] else 0)
            if len(re.sub(r"[^\w*]", "", w["w"])) <= 1:
                sc *= 0.5                                       # single letters rarely carry a beat
            scores.append([sc, i, float(bt[k]), d])
        for dt in rh["drops"]:                                  # the word sung on a drop is big
            j = int(np.argmin([abs(w["s"] - dt) for w in words]))
            dd = abs(words[j]["s"] - dt)
            if dd <= 0.25:                                      # never move a word away from its vocal:
                scores[j][0] = 3.0                              # snap onto the drop only within 2-3 frames
                scores[j][2], scores[j][3] = (dt, 0.0) if dd <= 0.08 else (words[j]["s"], 0.0)
        for dt in rh["drops"]:                                  # pre-drop tag: last word sung in the break
            stop = max([s for s in rh.get("stops", []) if s < dt] or [dt - 1.2])
            pre = [j for j, w in enumerate(words) if max(stop, dt - 1.2) <= w["s"] < dt - 0.08]
            if pre:
                j = pre[-1]
                scores[j][0] = max(scores[j][0], 3.0); scores[j][2] = words[j]["s"]; scores[j][3] = 0.0
        for j, w in enumerate(words):                           # manual override from the words file
            if w.get("force_big"):
                scores[j][0] = 9.0; scores[j][2] = w["s"]; scores[j][3] = 0.0
        cap = max(1, int(round(big_cap * len(words))))
        chosen = {i for sc, i, _, _ in sorted(scores, reverse=True)[:cap] if sc >= big_min}
        for sc, i, t_beat, d in scores:
            w = words[i]
            w["big"] = i in chosen
            if w["big"]:                                        # chosen because it is on the beat/drop,
                w["beat"] = True                                # but it stays exactly on its vocal
                on_beat += 1
        for i, w in enumerate(words):                           # holds after snapping
            nxt = words[i + 1]["s"] if i + 1 < len(words) else w["e"] + 0.5
            w["hold"] = round(max(0.05, min(nxt, w["e"] + 0.6) - w["s"]), 3)
    rhythm_info = dict(tempo=rh["tempo"], confidence=rh["confidence"], drops=rh["drops"],
                       strong_beats=len(rh["strong"]), big_on_beat=on_beat)
    # extra cuts on held words: strong vocal onsets inside a long hold (flip / syllable reveal)
    for w in words:
        w["flips"] = []
        if w["hold"] < 0.48:
            continue
        pt, v = peak(w["s"] + 0.25, w["s"] + w["hold"] - 0.12)
        if pt is not None and v > 0.8:
            w["flips"].append(round(pt, 3))
    json.dump({"words": words, "rhythm": rhythm_info}, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(words)} words in {len(lines)} lines, {sum(w['big'] for w in words)} big "
          f"({rhythm_info['big_on_beat']} on strong beats/drops, kept on the vocal), tempo {rhythm_info['tempo']} bpm, "
          f"{len(rhythm_info['drops'])} drops, {sum(len(w['flips']) for w in words)} extra cuts")


# --------------------------------------------------------------------------- fonts / text masks
_font_cache = {}


def font(name, size):
    k = (name, int(size))
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(os.path.join(FONTS, name), int(size))
    return _font_cache[k]


ACC = "\u0001"     # marks an accent word set inline in the big font (rowxzy "mix")
GLUE = "\u2009"   # joins stuttered syllables ("abou-" + "bou-"): separate words in time, no visible space


def text_width(txt, fnt, track):
    txt = txt.replace(GLUE, "")
    return fnt.getlength(txt) + track * fnt.size * max(0, len(txt) - 1)


def draw_line(draw, x, y, txt, fnt, track, fill=255):
    txt = txt.replace(GLUE, "")
    if not track:
        draw.text((x, y), txt, font=fnt, fill=fill, anchor="ls")
        return
    for i, ch in enumerate(txt):
        draw.text((x + fnt.getlength(txt[:i]) + track * fnt.size * i, y), ch, font=fnt, fill=fill, anchor="ls")


def fit_size(name, track, txt, width):
    lo, hi = 10, 1200
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if text_width(txt, font(name, mid), track) > width:
            hi = mid
        else:
            lo = mid
    return lo


def cap_height(name, size, xscale=1.0):
    f = font(name, size)
    b = f.getbbox("H", anchor="ls")
    return -b[1]


def fit_cap(name, cap):
    lo, hi = 10, 2000
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if cap_height(name, mid) > cap:
            hi = mid
        else:
            lo = mid
    return lo


# --------------------------------------------------------------------------- styles
def roughen(mask, amount, seed=0):
    """Hand-cut / letterpress edge: blur, add low-frequency noise, re-threshold."""
    rng = np.random.default_rng(seed)
    a = np.asarray(mask.filter(ImageFilter.GaussianBlur(amount)), np.float32)
    nz = rng.normal(0, 1, (H // 24, W // 24)).astype(np.float32)
    nz = np.asarray(Image.fromarray(nz).resize((W, H), Image.BICUBIC))
    a = np.clip((a - 128 + nz * 34) * 6 + 128, 0, 255).astype(np.uint8)
    return Image.fromarray(a).filter(ImageFilter.GaussianBlur(0.8))


def vgrad(stops, color):
    """vertical gradient: stops = [(y, factor)], color = base rgb (at factor 1)."""
    ys = np.arange(H)
    f = np.interp(ys, [s[0] for s in stops], [s[1] for s in stops])
    img = np.clip(np.outer(f, np.array(color, float))[:, None, :].repeat(W, 1), 0, 255)
    return img


class Style:
    name = ""
    max_lines = 2
    max_width = 1200
    small_upper = False
    big_upper = True
    big_max_w = 1720
    entry_zoom = False
    blur_small = False
    star = False

    default_handle = None

    def __init__(self, handle=None):
        self.handle = self.default_handle if handle is None else (handle or None)
        self.setup()

    def draw_handle(self, frame, step, col):
        pass

    def line_width(self, s, f):
        return text_width(s.replace(ACC, ""), f, self.small_track)

    def draw_text(self, d, x, y, s, f):
        draw_line(d, x, y, s.replace(ACC, ""), f, self.small_track)

    # mask for a screen
    def small_mask(self, text, full=None):
        """full: the whole chunk this text grows into, so line breaks stay put while words are added."""
        size = self.small_size
        if getattr(self, "fill_small", None):
            size = min(self.small_size_max, fit_size(self.small_font, self.small_track, full or text, self.fill_small))
            # never let a line (plus the +9 % push-in) run off the frame, even for long unbreakable words
            size = min(size, fit_size(self.small_font, self.small_track, full or text, int(1700 / 1.09)))
        f = font(self.small_font, size)
        lay = self.layout(full or text) or self.wrap(text, f)
        n = len(text.split())
        lines, used = [], 0
        for ln in lay:
            toks = re.findall("[^ " + GLUE + "]+[ " + GLUE + "]?", ln)   # keep each word's separator
            take = toks[:max(0, n - used)]
            used += len(take)
            if take:
                lines.append("".join(take).strip(" " + GLUE))
        img = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(img)
        pitch = self.small_pitch * size / self.small_size
        if any(ACC in ln for ln in lines):
            pitch *= 1.75                                   # room for the inline big-font accent
        y0 = H / 2 - (len(lines) - 1) * pitch / 2 + self.small_base * size / self.small_size
        for i, ln in enumerate(lines):
            tw = self.line_width(ln, f)
            self.draw_text(d, (W - tw) / 2, y0 + i * pitch, ln, f)
        return img

    def wrap(self, text, f):
        words, lines = text.split(" "), [""]
        for w in words:
            cand = (lines[-1] + " " + w).strip()
            if text_width(cand, f, self.small_track) <= self.max_width or not lines[-1]:
                lines[-1] = cand
            else:
                lines.append(w)
        return lines

    def layout(self, text):
        """One line if it fits; otherwise two lines split near the middle word (after punctuation
        when possible) - the way the reference edits break their lines. None if it can't fit."""
        f = font(self.small_font, int(self.small_size * getattr(self, "min_scale", 1.0)))
        ok = lambda s: self.line_width(s, f) <= self.max_width
        if "\n" in text:                                  # forced break from the plan
            parts = [p.strip() for p in text.split("\n")]
            return parts if len(parts) <= max(2, self.max_lines) and all(ok(p) for p in parts) else None
        toks = text.split(" ")
        if ok(text):
            return [text]
        if self.max_lines < 2 or len(toks) < 2:
            return None
        best = None
        for k in range(1, len(toks)):
            a, b = " ".join(toks[:k]), " ".join(toks[k:])
            if not (ok(a) and ok(b)):
                continue
            # balanced by characters, first line slightly longer, break after punctuation when possible
            score = abs(len(a) - len(b) - 2) - (6 if toks[k - 1][-1:] in ",.?!;" else 0)
            if best is None or score < best[0]:
                best = (score, [a, b])
        return best[1] if best else None

    def fits(self, text):
        return self.layout(text) is not None

    def small_lines(self, s):
        lay = self.layout(s["ref"])
        return len(lay) if lay else 1

    def big_mask(self, text, ref=None):
        """ref: full word, so a partial reveal keeps the full word's layout (type-on)."""
        ref = ref or text
        f = font(self.big_font, self.big_size)
        tw = text_width(ref, f, self.big_track) * self.big_xscale
        scale = min(1.0, self.big_max_w / tw)
        size = max(20, int(self.big_size * scale))
        if getattr(self, "fill_width", None):   # rowxzy: every word fills the width, up to a max size
            size = min(fit_size(self.big_font, self.big_track, ref, self.fill_width), self.big_size_max)
        f = font(self.big_font, size)
        tw_ref = text_width(ref, f, self.big_track)
        canvas_w = int(tw_ref + size)
        layer = Image.new("L", (canvas_w, H), 0)
        d = ImageDraw.Draw(layer)
        draw_line(d, size / 2, H / 2 + self.big_base * size / self.big_size, text, f, self.big_track)
        if self.big_xscale != 1.0:
            layer = layer.resize((max(1, int(canvas_w * self.big_xscale)), H), Image.LANCZOS)
        img = Image.new("L", (W, H), 0)
        img.paste(layer, (int((W - layer.width) / 2), 0))
        if getattr(self, "rough", 0):
            img = roughen(img, self.rough, seed=hash(ref) & 0xffff)
        return img

    def case_small(self, t):
        return t.upper() if self.small_upper else t.lower()

    def case_big(self, t):
        return t.upper() if self.big_upper else t.lower()


class Rowxzy(Style):
    name = "rowxzy"
    # house rule: rowxzy lyric text is Arial Narrow. Drop ArialNarrow.ttf into fonts/ to use the real one;
    # otherwise Liberation Sans Narrow (metric-compatible clone of Arial Narrow) is used.
    small_font = "ArialNarrow.ttf" if os.path.exists(os.path.join(FONTS, "ArialNarrow.ttf")) \
        else "LiberationSansNarrow-Regular.ttf"
    # house rule: rowxzy big words are Coolvetica Rg. Put the font file (any name containing "coolvetica",
    # .ttf/.otf) into fonts/; otherwise Inter Tight Bold is used as a stand-in.
    big_font = next((f for f in sorted(os.listdir(FONTS)) if "coolvetica" in f.lower()
                     and f.lower().endswith((".ttf", ".otf"))), "Inter_Tight_700.ttf")
    small_track = 0.0
    big_track = property(lambda self: 0.0 if ("coolvetica" in self.big_font.lower()
                                              or self.big_font == self.small_font) else -0.045)
    max_width, max_lines = 840, 2
    big_upper = False
    big_max_w = 1640

    def setup(self):
        self.small_size = fit_size(self.small_font, self.small_track, "and it's running through", 793)
        self.small_pitch = self.small_size * 1.13
        self.small_base = self.small_size * 0.30
        self.big_size = fit_size(self.big_font, self.big_track, "joeldo,", 1536)
        self.fill_width = 1530
        self.handle_size = fit_size(self.small_font, 0.0, "@rowxzy", 110)
        self.big_size_max = fit_size(self.big_font, self.big_track, "at", 960)
        lo, hi = 20, 3000                      # Coolvetica size cap: x-height 515 px
        while hi - lo > 1:
            mid = (lo + hi) // 2
            xh = -font(self.big_font, mid).getbbox("x", anchor="ls")[1]
            lo, hi = (mid, hi) if xh <= 515 else (lo, mid)
        self.cool_cap = lo
        self.big_xscale = 1.0
        self.big_base = self.big_size * 0.30
        rng = np.random.default_rng(7)
        base = vgrad([(0, 0.976), (H, 1.0)], (244, 244, 244))
        # soft cloudy unevenness like the reference paper-white
        blot = rng.normal(0, 1, (9, 16)).astype(np.float32)
        blot = np.asarray(Image.fromarray(blot).resize((W, H), Image.BICUBIC))
        base = base + blot[..., None] * 0.8
        g = rng.normal(0, 0.7, (H, W)).astype(np.float32)
        self.whites = [Image.fromarray(np.clip(base + g[..., None], 0, 255).astype(np.uint8))]
        self.black = Image.new("RGB", (W, H), (0, 0, 0))

    def big_mask(self, text, ref=None):
        if "coolvetica" not in self.big_font.lower():
            return Style.big_mask(self, text, ref)
        # Measured on the reference: the word's ink fills exactly 1535 px of width (up to a size cap set by
        # x-height 515 px); glyphs are stretched 2 % horizontally and 4 % vertically; the x-height centre
        # sits at y = 540.
        ref = ref or text
        XS, YS = 1.02, 1.04

        def raster(txt, sz):
            f = font(self.big_font, sz)
            b = f.getbbox(txt, anchor="ls")
            pad = sz // 2
            lw, lh = b[2] - b[0] + 2 * pad, b[3] - b[1] + 2 * pad
            layer = Image.new("L", (lw, lh), 0)
            base_y = pad - b[1]
            ImageDraw.Draw(layer).text((pad - b[0], base_y), txt, font=f, fill=255, anchor="ls")
            layer = layer.resize((int(round(lw * XS)), int(round(lh * YS))), Image.LANCZOS)
            return layer, base_y * YS, -f.getbbox("x", anchor="ls")[1] * YS

        def ink(layer):
            xs = np.where(np.asarray(layer).max(0) > 128)[0]
            return (xs.min(), xs.max()) if len(xs) else (0, 1)

        size = 600
        for _ in range(3):                      # fit the drawn ink (not font metrics) to 1535 px
            x0, x1 = ink(raster(ref, size)[0])
            size = max(20, int(size * 1535 / max(1, x1 - x0)))
        size = min(size, self.cool_cap)
        layer, base_y, xh = raster(text, size)
        x0, x1 = ink(layer)
        img = Image.new("L", (W, H), 0)
        img.paste(layer, (int(round(W / 2 - (x0 + x1) / 2)), int(round(540 + xh / 2 - base_y))))
        return img

    default_handle = "@rowxzy"
    mix = False
    ACC_SCALE = 2.0                      # inline Coolvetica accent vs Arial Narrow body

    def _tokens(self, s):
        return re.findall("[^ " + GLUE + "]+[ " + GLUE + "]?", s)

    def line_width(self, s, f):
        if ACC not in s:
            return text_width(s, f, self.small_track)
        fa = font(self.big_font, int(f.size * self.ACC_SCALE))
        w = 0.0
        for tok in self._tokens(s):
            word, sep = tok.rstrip(" " + GLUE), tok[len(tok.rstrip(" " + GLUE)):]
            w += text_width(word[1:], fa, 0) if word.startswith(ACC) else text_width(word, f, self.small_track)
            w += f.getlength(" ") if sep == " " else 0
        return w

    def draw_text(self, d, x, y, s, f):
        if ACC not in s:
            return draw_line(d, x, y, s, f, self.small_track)
        fa = font(self.big_font, int(f.size * self.ACC_SCALE))
        for tok in self._tokens(s):
            word, sep = tok.rstrip(" " + GLUE), tok[len(tok.rstrip(" " + GLUE)):]
            if word.startswith(ACC):
                d.text((x, y), word[1:], font=fa, fill=255, anchor="ls"); x += text_width(word[1:], fa, 0)
            else:
                draw_line(d, x, y, word, f, self.small_track); x += text_width(word, f, self.small_track)
            x += f.getlength(" ") if sep == " " else 0

    def draw_handle(self, frame, step, col):
        # reference: Arial Narrow, ~110 px wide, right edge on the text block's right edge,
        # baseline 62 px under the last line; shown once the line is complete
        if step is None or step["kind"] != "small" or step["text"] != step["ref"]:
            return
        f = font(self.small_font, self.small_size)
        lines = self.layout(step["ref"]) or [step["ref"]]
        right = (W + max(self.line_width(l, f) for l in lines)) / 2
        pitch = self.small_pitch * (1.75 if any(ACC in l for l in lines) else 1)   # same spacing as small_mask
        base = H / 2 - (len(lines) - 1) * pitch / 2 + self.small_base + (len(lines) - 1) * pitch
        hf = font(self.small_font, self.handle_size)
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).text((right, base + 62), self.handle, font=hf, fill=235, anchor="rs")
        frame.paste(Image.new("RGB", (W, H), col), (0, 0), m)

    def colors(self, bgi, frame):
        if bgi % 2 == 0:
            return self.whites[(frame // 2) % len(self.whites)], (18, 18, 18)
        return self.black, (237, 237, 237)


class Ilyveex(Style):
    name = "ilyveex"
    small_font, big_font = "Poppins_600.ttf", "Anton_400.ttf"
    small_track, big_track = -0.012, 0.0
    max_width, max_lines = 1560, 2
    big_max_w = 1760
    entry_zoom = True
    blur_small = True
    star = True
    rough = 3

    def setup(self):
        self.small_size = fit_size(self.small_font, self.small_track, "and it's running through", 1171)
        self.small_pitch = self.small_size * 1.10
        self.small_base = self.small_size * 0.32
        self.big_size = fit_cap("Anton_400.ttf", 531)
        nat = text_width("JOEL", font(self.big_font, self.big_size), self.big_track)
        self.big_xscale = min(1.0, 912 / nat)
        self.big_base = cap_height(self.big_font, self.big_size) / 2
        prof = [(0, 0.81), (90, 0.865), (180, 0.92), (270, 0.98), (340, 1.0), (800, 1.0), (850, 0.985),
                (900, 0.92), (990, 0.865), (H, 0.83)]
        gold = vgrad(prof, (225, 188, 124))
        # constant 2-on / 2-off brightness flicker measured on the reference (gold x0.865, navy x0.77)
        self.golds = [Image.fromarray(np.clip(gold, 0, 255).astype(np.uint8)),
                      Image.fromarray(np.clip(gold * 0.865, 0, 255).astype(np.uint8))]
        nprof = [(0, 0.83), (180, 0.85), (300, 0.96), (360, 1.0), (800, 1.0), (900, 0.96), (H, 0.85)]
        navy = vgrad(nprof, (3, 8, 53))
        # gentle horizontal vignette
        xs = np.linspace(-1, 1, W)
        navy = navy * (1 - 0.10 * xs ** 4)[None, :, None]
        self.navys = [Image.fromarray(np.clip(navy * 1.04, 0, 255).astype(np.uint8)),
                      Image.fromarray(np.clip(navy * 0.79, 0, 255).astype(np.uint8))]
        self.star_on_navy, self.star_on_gold = self.make_star(False), self.make_star(True)

    def make_star(self, filled):
        r, cx, cy = 15, W // 2, 1033
        pts = []
        for k in range(10):
            a = -math.pi / 2 + k * math.pi / 5
            rr = r if k % 2 == 0 else r * 0.45
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
        m = Image.new("L", (W, H), 0)
        d = ImageDraw.Draw(m)
        if filled:
            d.polygon(pts, fill=255)
        else:
            d.polygon(pts, outline=150, width=2)
        return m

    def colors(self, bgi, frame):
        dim = (frame // 2) % 2
        if bgi % 2 == 0:
            return self.navys[dim], (218, 185, 141)
        return self.golds[dim], (4, 7, 43)


class Syilvne(Style):
    name = "syilvne"
    small_font, big_font = "Playfair_Display_600.ttf", "Anton_400.ttf"
    small_track, big_track = -0.03, 0.0
    max_width, max_lines = 1560, 1
    big_max_w = 1700
    entry_zoom = True

    def setup(self):
        self.small_size = fit_size(self.small_font, self.small_track, "and it's runnin'", 1077)
        self.fill_small = 1520
        self.min_scale = 0.85          # phrases are auto-sized anyway; allow slightly smaller to keep one row
        self.small_size_max = fit_size(self.small_font, self.small_track, "i'm in need", 1140)
        self.small_pitch = self.small_size * 1.1
        self.small_base = self.small_size * 0.22
        self.big_size = fit_cap(self.big_font, 623)
        nat = text_width("BRAIN", font(self.big_font, self.big_size), self.big_track)
        self.big_xscale = min(1.0, 1083 / nat)
        self.big_base = cap_height(self.big_font, self.big_size) / 2
        self._hmask = None
        self.burg = Image.new("RGB", (W, H), (78, 0, 18))
        self.greige = [Image.new("RGB", (W, H), (183, 179, 167)), Image.new("RGB", (W, H), (166, 160, 148))]

    default_handle = "@syilvne"

    def draw_handle(self, frame, step, col):
        if self._hmask is None:
            hf = font(self.small_font, fit_size(self.small_font, -0.01, "@syilvne", 129))
            self._hmask = Image.new("L", (W, H), 0)
            ImageDraw.Draw(self._hmask).text((W / 2, 1050), self.handle, font=hf, fill=255, anchor="ms")
        frame.paste(Image.new("RGB", (W, H), (83, 78, 75)), (0, 0), self._hmask)

    def colors(self, bgi, frame):
        major, shade = bgi
        if major == 0:
            return self.burg, (174, 170, 154)
        return self.greige[shade % 2], (78, 0, 18)


STYLES = {"rowxzy": Rowxzy, "ilyveex": Ilyveex, "syilvne": Syilvne}


# --------------------------------------------------------------------------- steps (what is on screen when)
def build_steps(words, st):
    """Return list of screens: dict(t, kind, text, ref, bg)."""
    steps, phrase, prev_big = [], "", True
    # split each small lyric line into balanced chunks that fit the style's text box
    chunk_start = set()
    i = 0
    while i < len(words):
        j = i
        while j < len(words) and words[j]["line"] == words[i]["line"]:
            j += 1
        mixm = getattr(st, "mix", False)
        seg = [k for k in range(i, j) if not words[k]["big"] or mixm]
        runs, cur = [], []
        for k in seg:
            if cur and (k != cur[-1] + 1 or words[k].get("br")):   # forced break starts a new piece
                runs.append(cur); cur = []
            cur.append(k)
        if cur:
            runs.append(cur)
        for run in runs:
            toks = [(ACC if (mixm and words[k]["big"]) else "") + st.case_small(words[k]["w"]) for k in run]
            n = 1
            while True:
                tot = sum(len(t) + 1 for t in toks)
                bounds, acc, c = [0], 0, 1
                for q, t in enumerate(toks):
                    if acc >= tot * c / n and q > bounds[-1]:
                        bounds.append(q); c += 1
                    acc += len(t) + 1
                parts = [toks[a:b] for a, b in zip(bounds, bounds[1:] + [len(toks)])]
                joined = lambda p: "".join(t + ("" if k == len(p) - 1 else (GLUE if t.endswith("-") else " "))
                                           for k, t in enumerate(p))
                if all(st.fits(joined(p)) for p in parts) or n >= len(toks):
                    break
                n += 1
            for b in bounds:
                chunk_start.add(run[b])
        i = j
    if st.max_lines >= 2:                    # multi-row styles put a forced break on the next row, same screen
        chunk_start -= {k for k, x in enumerate(words) if x.get("br")}
    for i, w in enumerate(words):
        t = w["s"]
        flips = [] if isinstance(st, Syilvne) else w.get("flips", [])
        if w["big"] and getattr(st, "mix", False):
            w = dict(w, w=ACC + st.case_small(w["w"]), big=False)
        if w["big"]:
            word = st.case_big(w["w"])
            reveal = isinstance(st, Ilyveex) and flips and len(re.sub(r"[^A-Za-z]", "", word)) >= 4
            if reveal:
                steps.append(dict(t=t, kind="big", text=word[:syllable_cut(word)], ref=word[:syllable_cut(word)]))
            else:
                steps.append(dict(t=t, kind="big", text=word, ref=word))
            for ft in flips:
                steps.append(dict(t=ft, kind="big", text=word, ref=word, cont=True))
            phrase, prev_big = "", True
            continue
        word = w["w"] if w["w"].startswith(ACC) else st.case_small(w["w"])
        gap = t - (words[i - 1]["e"] if i else 0)
        newline = i > 0 and w["line"] != words[i - 1]["line"]
        forced = w.get("br") and phrase
        sep = "\n" if forced else (GLUE if phrase.endswith("-") else " ")
        cand = (phrase + sep + word).strip()
        if forced and st.max_lines < 2:
            cand = None                                        # one-row style: new screen
        if prev_big or not phrase or gap > 0.9 or newline or i in chunk_start or cand is None \
                or not st.fits(cand):
            phrase, fresh = word, True
        else:
            phrase, fresh = cand, False
        steps.append(dict(t=t, kind="small", text=phrase, ref=phrase, fresh=fresh))
        for ft in flips:
            steps.append(dict(t=ft, kind="small", text=phrase, ref=phrase, cont=True))
        if fresh:
            chunk_steps = []
        chunk_steps.extend(steps[-1 - len(flips):])
        for cs in chunk_steps:          # every step of the chunk is laid out like the full chunk
            cs["ref"] = phrase
        prev_big = False
    # colour assignment
    if isinstance(st, Syilvne):
        major, shade = 0, 0
        for k, s in enumerate(steps):
            if k == 0:
                major = 0
            elif s["kind"] == "big" or s.get("fresh") or steps[k - 1]["kind"] == "big":
                if not s.get("cont"):
                    major ^= 1
                shade = 0
            else:
                shade += 1 if major == 1 else 0
            s["bg"] = (major, shade)
    else:
        for k, s in enumerate(steps):
            s["bg"] = k + 1  # first screen is the opposite of the blank intro
    return steps


def syllable_cut(word):
    """Index where to cut a word for the two-step reveal (JOEL|DO,): VC|CV and V|CV rules,
    choosing the syllable boundary closest to the middle."""
    idx = [j for j, ch in enumerate(word) if ch.isalpha() or ch == "*"]
    letters = "".join(word[j] for j in idx).upper()
    vow = [ch in "AEIOU*" or (ch == "Y" and k > 0 and not (k + 1 < len(letters) and letters[k + 1] in "AEIOU"))
           for k, ch in enumerate(letters)]
    cuts, i, n = [], 0, len(letters)
    while i < n:
        if vow[i]:
            j = i
            while j < n and vow[j]:
                j += 1
            k = j
            while k < n and not vow[k]:
                k += 1
            if k < n and j < n:                       # consonant cluster letters[j:k] between vowels
                cuts.append(j + 1 if k - j >= 2 else j)
            i = k
        else:
            i += 1
    if not cuts:
        return len(word)
    c = min(cuts, key=lambda c: abs(c - n * 0.6))
    return idx[c - 1] + 1


# --------------------------------------------------------------------------- 3. render
def zoom(mask, s, cx, cy):
    return mask.transform((W, H), Image.AFFINE, (1 / s, 0, cx - cx / s, 0, 1 / s, cy - cy / s),
                          resample=Image.BILINEAR)


def glyph_center(mask):
    """A point inside the text (centre of mass of a middle column band) for zoom-through."""
    a = np.asarray(mask)
    cols = np.where(a.max(0) > 128)[0]
    if len(cols) == 0:
        return W / 2, H / 2
    x0, x1 = cols.min(), cols.max()
    mid = int(x0 + (x1 - x0) * 0.42)
    band = a[:, max(0, mid - 40):mid + 40]
    rows = np.where(band.max(1) > 128)[0]
    cy = (rows.min() + rows.max()) / 2 if len(rows) else H / 2
    return float(mid), float(cy)


def motion_blur(mask, px):
    """Horizontal motion blur of a text mask over `px` pixels (average of shifted copies)."""
    a = np.asarray(mask, np.float32)
    n = 6
    acc = np.zeros_like(a)
    for i in range(n):
        acc += np.roll(a, int(round(-px / 2 + px * i / (n - 1))), axis=1)
    return Image.fromarray((acc / n).astype(np.uint8))


FLASH_LEVEL = 0.15     # black flash strength (user: 15 %)
FX = {"beatflip": "background also flips on strong beats between words",
      "flash": "black flash (15 %, 2 frames) on every beat and drop, across the whole video",
      "mblur": "short horizontal motion blur when a new screen lands",
      "mix": "accent words stay in the Arial Narrow line, set inline in Coolvetica at 2x",
      "narrow": "Arial Narrow only: big / accent words in Arial Narrow too (no Coolvetica)"}


class FootageClips:
    """Footage held in memory (960x540, cover-cropped) for random access: every new big word opens on the
    next scene start, so the words show different scenes."""
    def __init__(self, path, end=None, scenes=None):
        w, h = W // 2, H // 2
        vf = f"fps={FPS},scale='max({w},iw*{h}/ih)':'max({h},ih*{w}/iw)',crop={w}:{h},eq=contrast=1.08:saturation=1.1"
        raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path] + (["-t", str(end)] if end else []) +
                             ["-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        self.frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
        self.dur = len(self.frames) / FPS
        self.scenes = sorted(scenes) if scenes else [0.0]

    def at(self, t):
        k = int(t * FPS) % len(self.frames)
        return Image.fromarray(self.frames[k]).resize((W, H), Image.BILINEAR)


class FootageReader:
    """Video footage scaled to cover 1920x1080, looped, one RGB frame per output frame."""
    def __init__(self, path, end=None):
        import tempfile
        self.tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
        vf = f"fps={FPS},scale='max({W},iw*{H}/ih)':'max({H},ih*{W}/iw)',crop={W}:{H},eq=contrast=1.08:saturation=1.1"
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", path] + (["-t", str(end)] if end else []) + \
              ["-an", "-vf", vf, "-c:v", "libx264", "-crf", "12", "-preset", "fast", self.tmp]
        subprocess.run(cmd, check=True)
        self.p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-stream_loop", "-1", "-i", self.tmp,
                                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)

    def next(self):
        raw = self.p.stdout.read(W * H * 3)
        return Image.frombytes("RGB", (W, H), raw)

    def close(self):
        self.p.kill(); os.unlink(self.tmp)


def render(plan_json, audio, style, out, handle=None, start=None, end=None, crf=14, preset="slow", fx=None,
           footage=None, footage_end=None, footage_scenes=None):
    st = STYLES[style](handle)
    words = json.load(open(plan_json))["words"]
    dur = audio_duration(audio)
    t0 = start or 0.0
    t1 = min(end or dur, dur)
    fx = set(fx or []) if isinstance(st, Rowxzy) else set()      # extra effects: rowxzy only
    if "narrow" in fx:                                            # user's choice: Arial Narrow for every word
        st.big_font = st.small_font
        st.setup()
    if "mix" in fx:
        st.mix = True
        k = 1.35                                                  # mixed lines carry the screen: bigger body
        st.small_size = int(st.small_size * k); st.small_pitch *= k; st.small_base *= k
        st.max_width = 1500                                       # inline accents need a wider line
    steps = build_steps(words, st)
    flash_times = []
    if fx & {"beatflip", "flash"}:
        rh = rhythm(audio)
        if "beatflip" in fx:                                   # colour change on strong beats between words
            import bisect as _b
            for b in sorted(rh["strong"]):
                ts = [s["t"] for s in steps]
                if b < t0 or b > t1 or any(abs(b - x) < 0.12 for x in ts):
                    continue
                k = _b.bisect_right(ts, b) - 1
                if k < 0:
                    continue
                steps.insert(k + 1, dict(steps[k], t=round(b, 3), cont=True, fresh=False))
            for k, s in enumerate(steps):                       # rowxzy colour = parity of the cut
                s["bg"] = k + 1
        if "flash" in fx:                                      # black flash on every beat + drops, whole video
            cand = sorted(set(rh["drops"]) | {t for t, _ in rh["beats"]})
            for t in cand:
                if not flash_times or t - flash_times[-1] >= 0.25:
                    flash_times.append(t)
    times = [s["t"] for s in steps]
    nframes = int(round((t1 - t0) * FPS))

    mask_cache = {}

    def mask_for(s):
        key = (s["kind"], s["text"], s["ref"])
        if key not in mask_cache:
            if len(mask_cache) > 64:
                mask_cache.clear()
            m = st.big_mask(s["text"], s["ref"]) if s["kind"] == "big" else st.small_mask(s["text"], s["ref"])
            mask_cache[key] = m
        return mask_cache[key]

    if handle is not None:
        st.handle = handle or None             # --handle "" disables the signature

    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-ss", f"{t0:.3f}", "-t", f"{t1 - t0:.3f}", "-i", audio,
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
           "-profile:v", "high", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
           "-color_trc", "bt709", "-movflags", "+faststart", "-c:a", "aac", "-b:a", "320k", "-shortest", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    import bisect
    is_ily, is_syl, is_row = isinstance(st, Ilyveex), isinstance(st, Syilvne), isinstance(st, Rowxzy)
    blank_bg = (1, 0) if is_syl else 0
    first_t = steps[0]["t"] if steps else t1
    last_end = max((w["e"] for w in words), default=t1)
    for k, s in enumerate(steps):
        prev_t = steps[k - 1]["t"] if k else -9
        s["held_prev"] = (s["t"] - prev_t) * FPS          # frames the previous screen was up
        # entry zoom-through on every new line / big word (ilyveex, syilvne), as in the references
        s["zin"] = st.entry_zoom and not s.get("cont") and (s["kind"] == "big" or s.get("fresh") or k == 0) \
            and s["held_prev"] >= 5
        # rowxzy: ~1 in 10 cuts flips the background one frame before the new text lands
        s["lead"] = is_row and k > 0 and not s.get("cont") and (zlib_hash(s["text"] + str(k)) % 10 == 0) \
            and s["held_prev"] >= 3

    def compose(bg, col, m):
        frame = bg.copy()
        if m is not None:
            frame.paste(Image.new("RGB", (W, H), col), (0, 0), m)
        return frame

    def zoom_scales(s, m):
        a = np.asarray(m)
        rows = np.where(a.max(1) > 128)[0]
        lh = (rows.max() - rows.min()) if len(rows) else 200
        if s["kind"] == "small" and st.small_lines(s) > 1:
            lh /= 2.2
        s1 = float(np.clip(1080 * 1.5 / max(lh, 1), 4.5, 30))
        return [s1, max(2.0, s1 * 0.72)]

    clips = FootageClips(footage, footage_end, footage_scenes) if (footage and footage_scenes) else None
    feed = FootageReader(footage, footage_end) if (footage and not clips) else None   # scenes inside big words
    if clips:                                                    # each new big word opens on the next scene
        nb = -1
        for s in steps:
            if s["kind"] == "big" and not s.get("cont"):
                nb += 1; s["scene0"] = clips.scenes[nb % len(clips.scenes)]; s["word_t"] = s["t"]
            elif s["kind"] == "big":
                s["scene0"], s["word_t"] = (steps[steps.index(s) - 1].get("scene0", 0.0),
                                            steps[steps.index(s) - 1].get("word_t", s["t"]))
    for fi in range(nframes):
        foot = feed.next() if feed else None
        t = t0 + (fi + 0.5) / FPS
        k = bisect.bisect_right(times, t) - 1
        if clips and k >= 0 and steps[k]["kind"] == "big":
            sk = steps[k]
            foot = clips.at(sk.get("scene0", 0.0) + (t - sk.get("word_t", sk["t"])))
        nxt = steps[k + 1] if k + 1 < len(steps) else None
        d_next = (nxt["t"] - t) * FPS if nxt else 1e9     # frames until next screen
        col = None
        show_sig = True
        f_cur = (t - steps[k]["t"]) * FPS if k >= 0 else 0
        if k >= 0 and steps[k]["zin"] and f_cur < 2 and d_next >= 2:
            # new line / big word lands through a zoom: 2 frames from huge, starting on the syllable
            s = steps[k]
            m = mask_for(s)
            cx, cy = glyph_center(m)
            sc = zoom_scales(s, m)[0 if f_cur < 1 else 1]
            bg, col = st.colors(s["bg"], fi)
            frame = compose(bg, col, zoom(m, sc, cx, cy))
            cur = s
        elif k < 0:
            if is_row and fi < 4:
                bg, col = st.colors(1, fi)
            elif is_syl and t < min(0.43, first_t):
                bg, col = st.colors((1, 0), fi)
            elif is_syl and first_t > 0.9 and t > 0.43 and t < first_t - 0.27:
                bg, col = st.colors((0, 0), fi)
            else:
                bg, col = st.colors(blank_bg, fi)
            frame = bg.copy()
            cur = None
        else:
            s = steps[k]
            cur = s
            m = mask_for(s)
            f_in = (t - s["t"]) * FPS - (2 if s["zin"] else 0)   # frames since this screen landed
            bgkey = nxt["bg"] if (nxt is not None and nxt["lead"] and d_next < 1) else s["bg"]
            bg, col = st.colors(bgkey, fi)
            if (is_syl and t - last_end > 0.15 and t1 - t < 0.47) or (t - s["t"] > 2.5 and d_next > 9 and
                                                     t - max(w["e"] for w in words if w["s"] <= s["t"] + 1e-6) > 2.5):
                m = None                                    # blank after the last line / long instrumental
                show_sig = False                            # no signature on an empty screen
            elif is_ily and f_in < 1 and not s.get("cont") and not s["zin"]:
                # entry: 1 frame, slightly larger, motion-blurred and faded
                m = zoom(m, 1.015, W / 2, H / 2).resize((W // 4, H), Image.BILINEAR) \
                    .filter(ImageFilter.BoxBlur(5)).resize((W, H), Image.BILINEAR).point(lambda v: int(v * 0.8))
            elif "mblur" in fx and f_in < 2 and not s.get("cont"):
                m = motion_blur(m, [18, 8][int(max(0, f_in))])  # text lands with a short motion blur
            elif is_syl:
                # continuous ease-out push-in on every screen (+11 % small text, +5 % big words)
                amp = 0.04 if s["kind"] == "big" else 0.09
                sc = 1 + amp * (1 - math.exp(-max(0.0, f_in) / 12))
                m = zoom(m, sc, W / 2, H / 2)
            if foot is not None and s["kind"] == "big" and m is not None:
                win = foot
                if sum(col) > 382:                                  # dark background: lift the scene so the
                    from PIL import ImageEnhance                    # letters still read
                    win = Image.blend(ImageEnhance.Brightness(foot).enhance(1.7), Image.new("RGB", (W, H), col), 0.25)
                frame = bg.copy(); frame.paste(win, (0, 0), m)      # the word is a window onto the scene
            else:
                frame = compose(bg, col, m)
        if st.star:
            navy = (cur is None) or (cur["bg"] % 2 == 0)
            if navy:
                frame.paste(Image.new("RGB", (W, H), (150, 130, 100)), (0, 0), st.star_on_navy)
            else:
                frame.paste(Image.new("RGB", (W, H), (4, 7, 43)), (0, 0), st.star_on_gold)
        if flash_times:                                         # black flash, 15 % then 7.5 %, on the beat
            d_fl = min((t - ft for ft in flash_times if 0 <= t - ft < 2 / FPS), default=None)
            if d_fl is not None:
                frame = Image.blend(frame, Image.new("RGB", (W, H), (0, 0, 0)),
                                    FLASH_LEVEL if d_fl < 1 / FPS else FLASH_LEVEL / 2)
        if st.handle and show_sig:
            st.draw_handle(frame, cur, col)
        # fades: syilvne opens from black (13 frames); ilyveex closes to black (13 frames)
        if is_syl and fi < 13 and t0 == 0:
            frame = Image.blend(Image.new("RGB", (W, H), 0), frame, fi / 13)
        if is_ily and nframes - fi <= 13:
            frame = Image.blend(Image.new("RGB", (W, H), 0), frame, max(0, (nframes - fi - 1) / 13))
        proc.stdin.write(frame.tobytes())
        if fi % 300 == 0:
            print(f"  {style}: frame {fi}/{nframes}", flush=True)
    proc.stdin.close()
    if feed:
        feed.close()
    if proc.wait() != 0:
        raise SystemExit("ffmpeg failed")
    print(f"wrote {out}")


def zlib_hash(s):
    import zlib
    return zlib.crc32(s.encode())


def run_styles(styles, plan_json, audio, outdir, name, handle, start, end, crf, fx=None):
    from multiprocessing import Process
    procs = []
    for s in styles:
        p = Process(target=render, args=(plan_json, audio, s, os.path.join(outdir, f"{name}_{s}.mp4"),
                                         handle, start, end, crf, "slow", fx))
        p.start(); procs.append(p)
    for p in procs:
        p.join()
    if any(p.exitcode for p in procs):
        raise SystemExit("a render failed")


# --------------------------------------------------------------------------- cli
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("transcribe"); a.add_argument("audio"); a.add_argument("-o", "--out")
    a.add_argument("--model", default="large-v3"); a.add_argument("--language"); a.add_argument("--lyrics")
    a.add_argument("--prompt", help="text file used only as a vocabulary hint (e.g. OCR of the source video)")
    fx = sub.add_parser("fixlyrics", help="correct a words.json with official lyrics (whole song is fine)")
    fx.add_argument("words"); fx.add_argument("lyrics"); fx.add_argument("-o", "--out")
    fx.add_argument("--min-match", type=float, default=0.45)
    b = sub.add_parser("plan"); b.add_argument("words"); b.add_argument("audio"); b.add_argument("-o", "--out")
    b.add_argument("--snap", action="store_true", help="snap onsets to vocal-band onsets")
    b.add_argument("--offset", type=float, default=0.22, help="seconds added to Whisper word starts")
    b.add_argument("--big-cap", type=float, default=0.30, help="max share of big words")
    b.add_argument("--big-min", type=float, default=0.2, help="min beat score for a big word")
    b.add_argument("--beat-subdiv", type=int, default=1, help="2 = also off-beats (more big words)")
    c = sub.add_parser("render"); c.add_argument("plan"); c.add_argument("audio")
    c.add_argument("--fx", default="", help="rowxzy extras, comma separated: " + ", ".join(FX))
    c.add_argument("--style", choices=list(STYLES) + ["all"], default="all"); c.add_argument("-o", "--outdir", default=".")
    c.add_argument("--handle"); c.add_argument("--start", type=float); c.add_argument("--end", type=float)
    c.add_argument("--crf", type=int, default=14)
    d = sub.add_parser("all"); d.add_argument("audio"); d.add_argument("-o", "--outdir", default="out")
    d.add_argument("--model", default="large-v3"); d.add_argument("--language"); d.add_argument("--lyrics")
    d.add_argument("--handle"); d.add_argument("--start", type=float); d.add_argument("--end", type=float)
    d.add_argument("--crf", type=int, default=14)
    args = ap.parse_args()

    if args.cmd == "transcribe":
        transcribe(args.audio, args.out or os.path.splitext(args.audio)[0] + ".words.json",
                   args.model, args.language, args.lyrics, args.prompt)
    elif args.cmd == "fixlyrics":
        d = json.load(open(args.words))
        win, ratio = lyrics_window(d["words"], open(args.lyrics, encoding="utf-8").read())
        if ratio < args.min_match:
            print(f"lyrics match only {ratio:.0%} of the recognised words - not applied (wrong song or version?)")
            raise SystemExit(2)
        d["words"] = apply_lyrics(d["words"], win)
        d["lyrics_source"] = os.path.basename(args.lyrics); d["lyrics_match"] = round(ratio, 3)
        json.dump(d, open(args.out or args.words, "w"), indent=1, ensure_ascii=False)
        print(f"applied: {ratio:.0%} of recognised words matched, {len(win.splitlines())} lyric lines, "
              f"{len(d['words'])} words")
    elif args.cmd == "plan":
        plan(args.words, args.audio, args.out or args.words.replace(".words.json", "") + ".plan.json",
             snap=args.snap, offset=args.offset, big_cap=args.big_cap, big_min=args.big_min,
             beat_subdiv=args.beat_subdiv)
    elif args.cmd == "render":
        name = os.path.basename(args.plan).replace(".plan.json", "")
        os.makedirs(args.outdir, exist_ok=True)
        run_styles(list(STYLES) if args.style == "all" else [args.style], args.plan, args.audio,
                   args.outdir, name, args.handle, args.start, args.end, args.crf,
                   [x for x in args.fx.split(",") if x])
    elif args.cmd == "all":
        os.makedirs(args.outdir, exist_ok=True)
        name = os.path.splitext(os.path.basename(args.audio))[0]
        wj = os.path.join(args.outdir, name + ".words.json")
        pj = os.path.join(args.outdir, name + ".plan.json")
        if not os.path.exists(wj):
            transcribe(args.audio, wj, args.model, args.language, args.lyrics)
        if not os.path.exists(pj):
            plan(wj, args.audio, pj)
        run_styles(list(STYLES), pj, args.audio, args.outdir, name, args.handle, args.start, args.end, args.crf)


if __name__ == "__main__":
    main()
