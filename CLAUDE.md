# Repo notes

## lyricvid (lyric videos in 3 styles: rowxzy, ilyveex, syilvne)
- **rowxzy: lyric text font is Arial Narrow** (user's rule). The user supplied the real font; it lives at
  `lyricvid/fonts/ArialNarrow.ttf`, which is git-ignored on purpose (commercial Monotype font, public repo).
  In a fresh session ask the user to upload it again; until then the code falls back to the metric-compatible
  `LiberationSansNarrow-Regular.ttf`. Do not switch rowxzy to another font.
- Workflow and measured effects are documented in `lyricvid/README.md`.
