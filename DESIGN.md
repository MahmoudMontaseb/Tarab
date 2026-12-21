# DESIGN.md: Tarb (طرب) Song DNA Dashboard

This document describes the actual implemented architecture, visual system, components, and API contract of the Tarb offline dashboard (`tarb/tarb/static/` and `tarb/tarb/dashboard.py`).

## 1. Ground Truth and Offline Constraints

| System Constraint | Implementation |
|---|---|
| Localhost-only stdlib `ThreadingHTTPServer` bound to `127.0.0.1` | 100% offline. Zero CDNs, zero external fonts, zero remote API calls. |
| Strict CSP (`default-src 'self'; script-src 'self'; style-src 'self'; font-src 'self'; media-src 'self' blob:; connect-src 'self'; img-src 'self' data:`) | All fonts, GSAP, SVG sprite icons, and `tarb_logo.ico` favicon are self-hosted under `tarb/tarb/static/`. Dynamic values use CSS custom properties (`style.setProperty`). |
| `media-src 'self' blob:` | Uploaded 30-second audio clips play locally via object URLs (`URL.createObjectURL`). |
| 4 retrieval modes (`audio`, `fused`, `cold_start`, `v3_mert`) | Catalog tracks support all 4 modes; uploaded clips disable `fused` (which requires metadata genre) and run audio-only (`v1`, `v2`, and `v3` when cached offline). |
| `v2` SVM genre classifier (`Electronic`, `Experimental`, `Folk`, `Hip-Hop`, `Instrumental`, `International`, `Pop`, `Rock`) | Drives the SongDNA genre blend ratios, dynamic genre theme, and windowed seekbar segments. `Tarab` is reserved in the color registry for future Arabic corpus integration. |
| Similarity scoring | Exact cosine KNN in the backend (`cosine_similarity` in `[-1, 1]`), displayed across all 4 modes as **Angular Similarity**: `(1 - arccos(cos) / pi) * 100` rounded to 1 decimal place, with tooltips showing `Angular %`, `Cosine`, and `Angle (deg)`. |
| Per-track FMA Creative Commons licenses | Preserved verbatim from `catalog_manifest.json` and accessible in the `Licenses` view and matched-row tooltips. |

## 2. Visual Direction and Spatial Glass System

- **Aesthetic:** Calm, low-glare **Spatial Frosted-Glass Studio**. Dark translucent rounded panels float over a subtle, slow-moving dynamic fluid wave background (`bg-wave.js`) that shifts hue smoothly to match the active track's dominant genre.
- **Eye-comfort tuning:** Background wave palettes use muted, low-saturation studio tones capped at `<= 0.48` channel intensity, overlaid with `opacity: 0.72` and `filter: saturate(0.72) brightness(0.84)`, while frosted panels use `backdrop-filter: blur(24px) saturate(112%)` with deep tinted surfaces (`rgba(..., 0.56)` to `0.62`).
- **No external artwork:** FMA tracks carry no offline album covers; the player and cards use procedural vector/canvas DNA accents instead of placeholder photos.
- **UI language:** English interface chrome, with Arabic used for the `طرب` brand wordmark and right-to-left (`dir="auto"`) Arabic lyrics and translations.

### 2.1 Dynamic Genre Themes (`style.css` + `bg-wave.js`)

The active track's dominant genre sets `document.documentElement.dataset.genreTheme` and morphs `bg-wave.js` smoothly over ~550 ms:

| Theme Key | Primary Accent (`--lime`) | Secondary Tint (`--crimson`) | Mood |
|---|---|---|---|
| `default` | `#F2E2B1` (Warm Chalk) | `#FF5542` (Vermilion) | Neutral dark studio ink |
| `rock` | `#FFA534` (Amber) | `#E63946` (Crimson) | Charcoal amp & ember |
| `hip-hop` | `#FFD230` (Gold) | `#FF5D3A` (Street Vermilion) | Midnight onyx & bronze gold |
| `electronic` | `#C4F82A` (Chartreuse) | `#22D3EE` (Cyan) | Deep marine cobalt & teal |
| `pop` | `#FF5CA8` (Rose) | `#FFB44D` (Apricot) | Deep plum studio |
| `folk` | `#4FD18B` (Sage) | `#E07A5F` (Sienna) | Deep cedar forest |
| `international` / `tarab` | `#F5B83D` (Desert Gold) | `#F27229` (Saffron Copper) | Warm oud night |
| `instrumental` | `#4CC2FF` (Cerulean) | `#E6C767` (Champagne Brass) | Architectural slate |
| `experimental` | `#F472B6` (Flamingo) | `#A6E22E` (Acid Chartreuse) | Deep aubergine ink |

### 2.2 Song DNA Genre Color Registry (`genres.js`)

Used on the Song DNA Wave ribbons, multi-genre seekbar segments, and genre ratio dots:

| Class Key | Hex | Name | Stroke Pattern |
|---|---|---|---|
| `Tarab` (reserved) / `International` | `#F59E0B` | Warm Gold | solid / `[6, 3]` |
| `Pop` | `#FF2E55` | Crimson | solid |
| `Electronic` | `#CCFF00` | Acid Lime | solid |
| `Hip-Hop` | `#3B82F6` | Electric Blue | solid |
| `Folk` | `#10B981` | Emerald | solid |
| `Rock` | `#FDE047` | Lemon | `[6, 3]` |
| `Instrumental` | `#38BDF8` | Azure | `[1.5, 3]` |
| `Experimental` | `#F472B6` | Flamingo | `[1.5, 3]` |
| `Other` | `#686876` | Graphite | `[1.5, 3]` |

## 3. Typography and Brand Logo

- **Strict 2-font self-hosted system** (`tarb/tarb/static/fonts/`):
  - `PlusJakartaSans-Variable.woff2` (weights `400..800`): Display headings, UI chrome, body text, and tabular numbers (`font-variant-numeric: tabular-nums` via `.num` / `.mono`).
  - `ReemKufi-700.woff2` (weight `700`, Arabic unicode range): Exclusively for the `طرب` brand wordmark (`38px`, `line-height: 0.95`).
- **Brand mark (`#brand-eq`):**
  - Displays `طرب` in white `Reem Kufi` with an angled crimson fatha above `ط` (`.tah-fatha`) and a 5-bar animated crimson/lime equalizer stack (`.tah-eq-stack`) positioned cleanly above the center of the letter `ب` (`top: 16px; left: 9px`).
  - Browser tab favicon (`/favicon.ico` and `/tarb_logo.ico`) serves `tarb/tarb/static/tarb_logo.ico` (`image/x-icon`).

## 4. Layout Architecture (`index.html` + `style.css`)

Full-viewport spatial studio shell (`.bento-shell`: `height: 100dvh; grid-template-rows: auto minmax(0, 1fr) auto; gap: 16px; padding: 16px 24px`):

```text
+------------------------------------------------------------------------+
| TOP MASTHEAD:  [طرب Logo]   Analyze | Catalog | History | Licenses     |
|                             [Search catalog /]   [Upload 30s clip]     |
+---------------------------------------------+--------------------------+
| LEFT STACK (.left-bento-stack)              | RIGHT RAIL               |
|  +---------------------------------------+  | (.matches-card)          |
|  | Song DNA Stage (.dna-stage)           |  |  Matched tracks (count)  |
|  |  Title / Artist  [DNA Wave | Radar]   |  |  [v1|Fused|v2|v3 MERT]   |
|  |  Liquid Multi-Ribbon DNA Canvas       |  |  [x] Exclude same artist |
|  |  Genre dots + %   |  BPM / Hz / RMS   |  |  Scrollable ranked list  |
|  +---------------------------------------+  |  (Rank, Title, Angular%) |
|  +---------------------------------------+  |  [Show 10 more]          |
|  | Frosted Lyrics Deck (.lyrics-card)    |  |                          |
|  |  Lyrics · Track   [EN / AR]  [Expand] |  |                          |
|  |  Live synced karaoke lines (click seek)| |                          |
|  |  Source caption       [Re-sync]       |  |                          |
|  +---------------------------------------+  |                          |
+---------------------------------------------+--------------------------+
| FLOATING GLASS PLAYER DOCK (.player-dock)                              |
|  ===== Full-Width Top-Seam Multi-Genre Seekbar =====                   |
|  [DNA Disc + Now Playing]   [Fav | 0:00 | Prev (Play) Next | 0:29]     |
|                                       [Volume] [Autoplay | Loop | ?]   |
+------------------------------------------------------------------------+
```

### 4.1 Responsive Behavior

- **Desktop (`> 1120px`):** Split-canvas 2-column grid (`.analyze-bento`), fixed `100dvh` shell where only the matched-tracks list and lyrics scroll internally.
- **Tablet / Mobile (`<= 1120px`):** Switches `.analyze-bento` and subviews to vertical stacked flex layout with smooth native vertical scroll so cards never overlap.
- **Reduced motion (`prefers-reduced-motion: reduce`):** Stops continuous canvas animation loops, disables ripple/spring transitions, and renders clean static frames.

## 5. Key Interactive Components

### 5.1 Song DNA Wave (`dna-canvas.js`) and 7-Axis Radar (`radar.js`)
- **DNA Wave (default tab):** Renders smooth translucent Gaussian-pinched liquid light ribbons (`drawLiquidLightWave`) driven by the track's top genre weights and live Web Audio frequency bands (`bass`, `lowMid`, `highMid`, `treble`), plus a center specular light thread.
- **Genre Blend Footer (`genres.js`):** Shows compact **color dot + rounded integer percentage** badges (largest-remainder rounding summing to 100%). Hovering or focusing any badge opens a floating tooltip displaying the full genre name and percentage.
- **7-Axis Radar tab:** Compares the active track against the hovered or top matched neighbor across 7 physical SongDNA axes (`Tempo`, `Energy`, `Brightness`, `Dynamics`, `Percussiveness`, `Harmony`, `Contrast`) normalized against 5th-95th development-split percentiles.

### 5.2 Frosted Synced Lyrics Deck (`lyrics.js`)
- Positioned permanently below the Song DNA stage with a Focus/Expand toggle (`F` shortcut) that expands lyrics over the left stack.
- Language toggle (`EN / AR`) with no redundant `Transcribed`/`LIVE` mode badge; a subtle footer caption identifies the source (`Whisper` transcription, `Qwen2.5-3B` synced translation, or `Qwen2.5-3B` acoustic synthesis).
- **3-layer permanent cache:** Browser RAM map + `localStorage` (`tarb_lyrics_cache_v2`, up to 400 entries) + server disk cache (`lyrics_cache/`).
- **Live karaoke sync:** Highlights active lines and words as audio plays; clicking any line seeks playback directly to `start_s`.

### 5.3 Matched Tracks Rail (`matches.js`)
- Single-row frosted pill mode switcher (`Audio v1`, `Audio + Genre`, `v2 Supervised`, `v3 MERT`) and `Exclude same artist` toggle.
- Every row displays rank, title, **Angular Similarity (`XX.X%`)**, and a themed match progress bar. Hovering previews the track on the 7-Axis Radar; clicking loads and plays the track.

### 5.4 Floating Player Console and Multi-Genre Seekbar (`player.js`, `seekbar.js`)
- Rounded frosted-glass bottom dock with a full-width multi-genre seekbar seamlessly embedded along its top edge, showing time-varying genre colors and hover preview timestamps.
- Tactile liquid-glass circular buttons for Favorite, Prev, Play/Pause, Next, Mute, Volume, Autoplay, Loop, and Keyboard Shortcuts (`?`).
- Keyboard shortcuts: `Space` (play/pause), `J`/`L` (-5s/+5s), `N`/`P` (next/previous match), `F` (focus lyrics), `/` (search catalog), `Esc` (close popovers/dialogs).

## 6. REST API Endpoints (`dashboard.py`)

| Method & Path | Purpose |
|---|---|
| `GET /`, `/style.css`, `/icons.svg`, `/favicon.ico`, `/tarb_logo.ico`, `/js/*.js`, `/vendor/*.js`, `/fonts/*.woff2` | Allowlisted offline static assets with strict CSP headers. |
| `GET /api/catalog?genre=&q=&limit=` | Filter and search catalog tracks, returning model availability flags. |
| `GET /api/query?track_id=&mode=&k=&exclude_same_artist=&include=dna` | Run exact cosine KNN retrieval in the selected mode plus SongDNA radar, genre blend, and windowed segments. |
| `POST /api/analyze?mode=&k=` | Upload a local audio file (`<= 15 MB`, `>= 5 s`, URL-encoded `X-Filename` supporting UTF-8/Arabic names) for live SongDNA extraction and matching. |
| `GET /api/analyze?sha256=&mode=&k=` | Re-query a cached uploaded clip across modes without re-uploading. |
| `GET /api/audio/<track_id>` | Byte-range (`Accept-Ranges: bytes`) chunked MP3 audio streaming. |
| `GET /api/lyrics?track_id=&lang=` / `?sha256=&lang=` | Instant cache lookup for Whisper transcription, synced translation, or synthesized lyrics (triggers silent background opposite-language pre-translation when vocals are present). |
| `POST /api/generate_lyrics` | Run 3-pass Whisper vocal detection, synced EN/AR translation via persistent GPU `llama-server`, or acoustic lyric synthesis on instrumental tracks. |
