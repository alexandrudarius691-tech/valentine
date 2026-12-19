# lyricvid: lyric video-uri în 3 stiluri

Pentru fiecare melodie generează 3 clipuri 1920×1080, 30 fps, cu audio-ul original:

| stil | look |
|---|---|
| `rowxzy` | alb / negru, text mic condensat, cuvinte uriașe Bold cu literă mică |
| `ilyveex` | navy / auriu cu gradient, stea, blur la intrare, cuvinte mari pe silabe, zoom printr-o literă |
| `syilvne` | burgund / greige, serif elegant, majuscule ultra-condensate, zoom de intrare și ieșire |

## Workflow

```bash
pip install faster-whisper          # o singură dată
python3 lyricvid.py all melodie.mp3 -o out                   # transcrie + plan + 3 clipuri
python3 lyricvid.py all melodie.mp3 -o out --lyrics versuri.txt   # recomandat: versurile oficiale
```

Pașii separați:

1. `transcribe melodie.mp3`: Whisper (large-v3), timestamp pe fiecare cuvânt, produce `melodie.words.json`
2. `plan melodie.words.json melodie.mp3`: versuri, cuvinte mari, tăieturi pe silabe; produce `melodie.plan.json`
   (se poate edita manual: `"big": true/false`, `"s"` = momentul cuvântului, `"flips"`)
3. `render melodie.plan.json melodie.mp3 --style all -o out`: cele 3 clipuri, randate în paralel

Opțiuni: `--start/--end` (secunde) pentru un fragment, `--handle @numele_tau` pentru semnătura proprie, `--crf`.

Sincronizare: Whisper pune începutul cuvintelor puțin prea devreme pe rap/cânt. Calibrat pe tăieturile exacte
din clipurile de referință, `plan` adaugă +0,30 s (`--offset`). Rezultat: eroare mediană de 40 ms (sub 1,5 cadre),
72% din cuvinte la cel mult 2 cadre de original. Cu `--lyrics` textul e cel oficial, iar versurile dau ruperea pe rânduri.

Reguli preluate din editurile de referință:
- versurile alternează: un vers construit mic, cuvânt cu cuvânt, apoi un vers scurt afișat mare, cuvânt cu cuvânt
  (mare dacă are ≤5 cuvinte după un vers mic, sau ≤6 după două versuri mici);
- fiecare cuvânt nou schimbă fundalul; pe o silabă ținută lung se adaugă o tăietură pe debutul vocal;
- versul pe două rânduri se rupe la jumătate (după virgulă, dacă există);
- cenzură cu asterisc (b*tch, n*gga, h*e, ...).
