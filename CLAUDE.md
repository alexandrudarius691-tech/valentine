# Repo notes

## lyricvid (lyric videos in 3 styles: rowxzy, ilyveex, syilvne)
- **rowxzy: lyric text font is Arial Narrow** (user's rule). The user supplied the real font; it lives at
  `lyricvid/fonts/ArialNarrow.ttf`, which is git-ignored on purpose (commercial Monotype font, public repo).
  In a fresh session ask the user to upload it again; until then the code falls back to the metric-compatible
  `LiberationSansNarrow-Regular.ttf`. Do not switch rowxzy to another font.
- **rowxzy: big (emphasised) words are Coolvetica Rg** (user's rule). Font file goes in `lyricvid/fonts/`
  (any name containing "coolvetica"); git-ignored, licensed font. Fallback until uploaded: Inter Tight Bold.
- **Big (bold) words land on drops or strong beats, in every style** (user's rule). `plan` detects the beat
  grid, accents and drops (`rhythm()`), makes the words on drops/strong beats big. Big words are NOT moved: they stay exactly on their vocal (user asked for exact sync).
  Also big: the last word sung in the break right before a drop (e.g. the artist tag), at its own time;
  a word can be forced big with "force_big": true in words.json. Never move a word away from its vocal.
  Applies to NEW songs only (s17 onwards): do not re-plan or re-render songs already delivered unless the user asks.
- Sync: `plan` force-aligns the known words (MMS wav2vec2 via torchaudio `forced_align`, +0.04 s); median 12.5 ms;
  if the aligner puts a word > 0.4 s away from Whisper, the word starts at the letter cluster nearest Whisper
  vs the reference cuts. Needs torch, torchaudio, transformers (setup script installs them); falls back to Whisper.
- Workflow and measured effects are documented in `lyricvid/README.md`.
