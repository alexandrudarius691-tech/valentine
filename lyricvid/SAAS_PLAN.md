# SaaS local pentru lyric video-uri: componente, ordine, verificări automate

Scop: aceeași calitate ca în sesiunile cu Claude, rulată local. Pipeline-ul există deja ca cod (`lyricvid/`).
Ce face Claude în plus e **controlul de calitate** și **transformarea feedback-ului în modificări**; mai jos sunt
transformate în verificări automate, un editor și (opțional) un pas de recenzie prin Claude API.

---

## 1. Componente, în ordinea în care le-am construi

| # | Componentă | Ce conține | Pornește de la | Rezultat |
|---|---|---|---|---|
| 1 | **Pipeline împachetat** | `make.py` testat pe melodii reale; `requirements.txt`; **un fișier de configurare** cu toate pragurile de mai jos (acum sunt în cod) | `make.py` (ciornă), `lyricvid.py`, `identify.py` | o comandă: fișier → clipuri |
| 2 | **Stocare pe melodie** | un folder per melodie: `audio.wav`, `words_whisper.json`, `song.json`, `lyrics_official.lrc`, `words.json`, `*.plan.json`, `*_stil.mp4`, `qa.json`; fiecare pas sare peste ce există deja | structura din sesiune | reluare / refacere parțială |
| 3 | **Coadă de joburi + worker** | joburi „procesează melodia X, stilurile Y, fragmentul Z”; un worker (sau câte unul pe stil); progres pe pași | — | mai multe melodii fără blocaje |
| 4 | **API backend** | FastAPI: upload, start job, status, descărcare, citire/scriere `plan.json` | — | baza pentru interfață |
| 5 | **Verificări automate (QA)** | lista din secțiunea 3; rezultat în `qa.json` cu: OK / avertisment / blocat + motiv | pragurile din secțiunea 2 | melodiile cu probleme nu se livrează nevăzute |
| 6 | **Interfață web: bază** | upload, alegere stiluri și fragment (start, durată), progres, descărcare (individual + zip), lista pieselor identificate | — | uz zilnic fără terminal |
| 7 | **Previzualizare** | planșă de cadre per stil (cum le verifică Claude), player video, raportul QA lângă | randarea existentă | controlul vizual în câteva secunde |
| 8 | **Editor cronologie** | per cuvânt: timp, text, mare/mic (`force_big`), rupere de rând (`br`), despărțire în silabe (lipite vizual), versul ca linie; re-randare doar pentru stilul ales | câmpurile din `plan.json` (există deja) | corecturile tale („about me pe 2 rânduri”) fără cod |
| 9 | **Recenzent Claude (opțional)** | Claude API cu imagini: primește planșa + `qa.json` + planul și spune ce e greșit; traduce cereri în limbaj natural („fă khim mare”) în modificări ale planului, pe care le aprobi în editor | — | cel mai aproape de lucrul cu Claude în chat |
| 10 | **Sistem de stiluri** | parametrii fiecărui stil (culori, fonturi, mărimi, efecte, semnătură) scoși în configurare; ghid pentru măsurarea unui stil nou după referințe | clasele `Rowxzy`, `Ilyveex`, `Syilvne` | stiluri noi fără rescriere de cod |

**MVP (folosibil zilnic):** 1 + 2 + 5 + 6 + 7. Editorul (8) și recenzentul (9) aduc calitatea „ca în chat”.

---

## 2. Pragurile folosite acum (de mutat în configurare)

### Audio și transcriere
| Ce | Valoare | Notă |
|---|---|---|
| Ecran TikTok de final | ≥ 80 % pixeli uniformi, fundal închis albăstrui (suma RGB < 80, B − R ≥ 8, medie < 50), până la final | tăiere cu 0,2 s înainte |
| Fade la tăiere | 0,08 s la sfârșitul piesei; 0,25 s când tai în mijloc (ex. „primele 30 s”) | |
| Model transcriere | Whisper large-v3, int8, `beam 5`, fără VAD | |
| Rupere în versuri (fără versuri oficiale) | pauză > 0,45 s, sau punctuație + ≥ 3 cuvinte + pauză > 0,12 s; versuri > 9 cuvinte tăiate la cea mai mare pauză | |
| Halucinații eliminate | „suscríbete”, „adiós” singur, „subtítulos”, „thanks for watching”, „amara.org”; caractere din alte alfabete | listă extensibilă |

### Versuri oficiale
| Ce | Valoare | Notă |
|---|---|---|
| Aplicare versuri | potrivire ≥ 45 % din cuvintele recunoscute | 40 % doar când Shazam confirmă piesa (ex. „Danza Kuduro”) |
| Fereastra de versuri | penalizare 0,6/cuvânt în plus, 0,15/cuvânt în minus; versurile de la margini fără potrivire se taie | |
| Cuvinte fără corespondent | se păstrează la margini și în secvențe ≥ 4 cuvinte; umpluturile scurte se scot | |
| Remixuri | titlul curățat de „slowed / sped up / remix / hardtekk …”; se alege versiunea cu potrivirea cea mai mare | |

### Sincronizare
| Ce | Valoare | Notă |
|---|---|---|
| Aliniere forțată | MMS wav2vec2 (`MahmoudAshraf/mms-300m-1130-forced-aligner`) + 0,04 s | eroare mediană 13–14 ms |
| Rezervă (fără aliniere) | start Whisper + 0,22 s | ~30–40 ms |
| Aliniere acceptată | ≥ 70 % din cuvinte aliniate | altfel rezerva |
| Distanță minimă între cuvinte | 2 cadre | |

### Ritm și cuvinte mari
| Ce | Valoare | Notă |
|---|---|---|
| Tempo | autocorelație 60–200 BPM, preferință în jur de 115 BPM | |
| Beat sigur | încredere > 0,05 | altfel regula veche (versuri scurte mari) |
| Beat puternic | jumătatea superioară după putere (min. 0,35) | |
| Cuvânt „pe beat” | vocea la ≤ 80 ms de beat; mutat pe beat doar în limita asta | nu mutăm cuvântul departe de voce |
| Drop | volumul următoarelor 0,8 s > 1,7 × ultimele 1,5 s; min. 3 s între drop-uri | |
| Cuvântul de pe drop | mare dacă e la ≤ 0,25 s; mutat pe drop doar la ≤ 0,08 s | |
| Oprire de beat | următoarele 0,4 s < 0,5 × ultimele 0,6 s; momentul = căderea cea mai abruptă | |
| Cuvântul dinaintea drop-ului | ultimul cuvânt cântat în pauza de până la 1,2 s înainte de drop → mare, la momentul lui | ex. „khim” |
| Densitate | max. 30 % cuvinte mari, scor minim 0,2 | |
| Inversări pe silabe ținute | cuvânt ținut ≥ 0,48 s și debut vocal puternic (> 0,8) | max. 1 pe cuvânt |

### Layout și stiluri
| Ce | Valoare |
|---|---|
| rowxzy: cuvinte mari | conturul literelor = 1535 px lățime, x-height max. 515 px, întindere 2 % orizontal / 4 % vertical, x-height centrat pe y = 540 |
| rowxzy / ilyveex: rânduri | max. 2 rânduri; lățime max. 840 px (rowxzy) / 1560 px (ilyveex); rupere echilibrată pe caractere, primul rând puțin mai lung, după punctuație dacă se poate |
| syilvne: rânduri | 1 rând, umple 1520 px, max. mărimea lui „i'm in need” = 1140 px, poate coborî la 85 %; niciodată mai lat de 1700/1,09 px |
| Ecran gol | după 2,5 s fără voce; syilvne: doar în ultimele 0,47 s |
| Cenzură | b*tch, n*gga, h*e, wh*re, f*ck, sh*t, p*ssy, d*ck, c*nt, sl*t |

---

## 3. Verificări automate (QA) propuse

Fiecare melodie primește `qa.json`. **Blocat** = nu se livrează până nu e revizuit; **avertisment** = livrat, marcat.

| Verificare | Regulă | Nivel | Ce ar fi prins în sesiune |
|---|---|---|---|
| Potrivire versuri slabă | potrivire între 45 % și 60 % | avertisment | s05, s08 |
| Versiune greșită | cuvinte în altă limbă decât restul piesei, sau versurile aplicate diferă de transcriere în > 40 % din cuvinte | blocat | „Con Calma” cu Katy Perry |
| Voce fără text | > 3 s consecutive cu energie vocală mare (pondere 300–3400 Hz > 0,55) și fără niciun cuvânt | blocat | s16 (slowed), s07 (primele 9 s) |
| Prea puține cuvinte | < 0,8 cuvinte/s pe durata cu voce | avertisment | s16 |
| Halucinații | fraze din lista neagră, alfabete străine, repetiții ale aceleiași fraze | blocat | s08, s09 |
| Identificare | Shazam nu găsește piesa, sau titlul LRCLIB nu seamănă cu cel Shazam | avertisment | s06, s09, s10, s15 |
| Text ieșit din cadru | lățimea oricărui ecran (cu zoom-ul inclus) > 1880 px, în afara cadrelor de zoom-through | blocat | s16 @syilvne |
| Semnătură pe ecran gol | semnătura desenată fără text | blocat | s08 / s16 @rowxzy |
| Cuvânt mutat de voce | orice cuvânt mutat cu > 3 cadre față de alinierea pe voce | blocat | „khim” mutat pe drop |
| Beat nesigur | încredere < 0,1 | avertisment | s18 (piesă lentă) |
| Tehnic | 1920×1080, 30 fps, audio prezent, durata = audio ± 0,15 s | blocat | — |

---

## 4. Ce rămâne la om (sau la recenzentul Claude)

- **Gustul:** ce cuvânt e „beatul” (ex. „khim”), cum se rupe un vers, ce bâlbâială se desparte. Editorul (8) face asta
  rapid; recenzentul (9) poate propune.
- **Stiluri noi:** măsurarea unei referințe noi (culori, mărimi, efecte, timing), apoi calibrare pe ea.
- **Versuri lipsă:** piesele fără versuri publice (s06, s09, s10, s15) cer versurile de la tine sau transcrierea revizuită.

## 5. Dacă iese din uz personal

- Identificare: `shazamio` e neoficial → ACRCloud / AudD.
- Versuri: LRCLIB e ok personal → furnizor licențiat (ex. Musixmatch) pentru comercial.
- Fonturi: Arial Narrow și Coolvetica au licență desktop → de verificat pentru server / SaaS.
