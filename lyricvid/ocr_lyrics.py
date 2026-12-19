#!/usr/bin/env python3
"""Extract the on-screen lyric lines of a video into a text file (one screen per line) plus the time
each new word appears. Prints only counts - the lyrics stay in the files."""
import sys, json, subprocess, numpy as np, re
from rapidocr_onnxruntime import RapidOCR
video, t_end, out_txt, out_json = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
w, h = 576, 1024
probe = subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=p=0",video],capture_output=True,text=True).stdout.strip().split(",")
w, h = int(probe[0]), int(probe[1])
raw = subprocess.run(["ffmpeg","-nostdin","-v","error","-t",str(t_end),"-i",video,"-vf","fps=6","-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
ocr = RapidOCR()
raw_frames = []
from collections import Counter
cnt = Counter()
for i, fr in enumerate(frames):
    res, _ = ocr(fr)
    boxes = []
    for box, txt, conf in (res or []):
        conf = float(conf); ys = [p[1] for p in box]; xs = [p[0] for p in box]
        if conf < 0.6 or max(ys) - min(ys) < 0.012 * h or min(ys) < 0.07 * h or max(ys) > 0.88 * h:
            continue
        if re.search(r"tiktok|@\w", txt, re.I):
            continue
        boxes.append((round(min(ys) / (0.03 * h)), min(xs), txt.lower().strip()))
    boxes.sort()
    raw_frames.append((i / 6, boxes))
    for bx in set(b[2] for b in boxes): cnt[bx] += 1
static = {k for k, v in cnt.items() if v > 0.4 * len(frames)}       # captions that never change
import difflib
def toks(s): return re.findall(r"[\w'’*]+[,.!?]*", s)
def sim(a, b): return difflib.SequenceMatcher(None, a, b).ratio()
seq = []
for t, boxes in raw_frames:
    text = re.sub(r"\s+", " ", " ".join(b[2] for b in boxes if b[2] not in static)).strip()
    seq.append((t, text))
screens, times = [], []
cur, cur_t = "", 0
for t, text in seq:
    if not text:
        continue
    a, b = toks(cur), toks(text)
    same = cur and sim(" ".join(a[:2]), " ".join(b[:2])) > 0.6
    if same:
        if len(b) > len(a):
            for k in range(len(a), len(b)): times.append((t, b[k]))
            cur = text
    else:
        if cur: screens.append(cur)
        cur = text
        for tok in b: times.append((t, tok))
if cur: screens.append(cur)
merged = []
for sc in screens:                                   # drop near-duplicates and fragments of the next screen
    if merged and (sim(merged[-1], sc) > 0.75 or merged[-1].startswith(sc)):
        if len(sc) > len(merged[-1]): merged[-1] = sc
        continue
    merged.append(sc)
screens = [s for s in merged if len(toks(s)) >= 2 or len(merged) < 4]
open(out_txt, "w").write("\n".join(screens) + "\n")
json.dump(times, open(out_json, "w"))
print(f"{video.split('/')[-1][:8]}: {len(seq)} frames, {len(screens)} lyric screens, {len(static)} static captions removed")
