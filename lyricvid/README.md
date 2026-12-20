# lyricvid: lyric video-uri în 3 stiluri

Pentru fiecare melodie generează 3 clipuri 1920×1080, 30 fps, cu audio-ul original:

| stil | look |
|---|---|
| `rowxzy` | alb / negru, text mic în **Arial Narrow**, cuvinte uriașe în **Coolvetica Rg**, cu literă mică |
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

Sincronizare (din s17): aliniere forțată CTC (model MMS wav2vec2, multilingv) a textului cunoscut + 0,04 s.
Cuvintele mari nu mai sunt mutate pe beat (rămân exact pe voce).
Pe melodia de test: eroare mediană 11–14 ms, 84–89% din cuvinte la cel mult 1 cadru, 97–98% la cel mult 3 cadre
(înainte: ~35 ms). Necesită `pip install torch torchaudio transformers`; fără ele se folosește metoda veche.

Metoda veche (rezervă): Whisper pune începutul cuvintelor puțin prea devreme pe rap/cânt. Calibrat pe tăieturile exacte
din clipurile de referință, `plan` adaugă +0,22 s (`--offset`). Rezultat pe melodia de test: eroare mediană 30–40 ms (sub 1,5 cadre), 80–87% din cuvinte la cel mult
3 cadre de tăieturile originale. Cu `--lyrics` textul e cel oficial, iar versurile dau ruperea pe rânduri.

Reguli preluate din editurile de referință:
- versurile alternează: un vers construit mic, cuvânt cu cuvânt, apoi un vers scurt afișat mare, cuvânt cu cuvânt
  (mare dacă are ≤5 cuvinte după un vers mic, sau ≤6 după două versuri mici);
- fiecare cuvânt nou schimbă fundalul; pe o silabă ținută lung se adaugă o tăietură pe debutul vocal;
- versul pe două rânduri se rupe la jumătate (după virgulă, dacă există);
- cenzură cu asterisc (b*tch, n*gga, h*e, ...).

Efecte măsurate cadru cu cadru pe referințe și reproduse:
- `rowxzy`: tăieturi seci, fără mișcare; inversare alb/negru pe fiecare cuvânt; ~1 din 10 tăieturi schimbă
  fundalul cu un cadru înaintea textului; intro: 4 cadre negre, apoi alb gol.
- `ilyveex`: flicker continuu al fundalului, 2 cadre aprins / 2 stins (auriu ×0,865, navy ×0,77);
  zoom de intrare la fiecare vers nou și cuvânt mare: 2 cadre de la ~20× pe o literă, pornind pe silabă;
  primul cadru al celorlalte ecrane +1,5% scale, blur și 80% opacitate; cuvinte mari pe silabe; fade to black
  de 13 cadre la final.
- `syilvne`: același zoom de intrare; zoom lent continuu cu ease-out pe fiecare ecran (+9% text mic,
  +4% cuvinte mari, τ = 12 cadre); fraza mică dimensionată să umple lățimea; intro cu fade din negru de
  13 cadre, apoi burgund, apoi gri.
