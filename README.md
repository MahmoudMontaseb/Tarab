📄 **Research Abstract / Paper:** [TarbAbV2.pdf](docs/TarbAbV2.pdf)

# Tarb (طرب): Offline Content-Based Music Recommendation

> **Research Paper / Abstract:** [TarbAbV2.pdf](docs/TarbAbV2.pdf)

Tarb is a local, offline music recommendation and acoustic analysis system. Instead of relying on user listening history, playlists, or streaming metadata, it analyzes 30-second raw audio clips directly to recommend acoustically similar tracks, visualize their musical profile, and display live synced lyrics.

Everything runs on `127.0.0.1` with no external API keys, no cloud calls, and no CDN assets.

## Demo

<!-- Drag and drop tarb_demo_final.mp4 here in the GitHub README editor to embed the inline video player -->

## Project Features

- **Cold-start audio retrieval (4 modes):** Compare `Audio v1`, `Audio + Genre`, `v2 Supervised`, and `v3 MERT` side by side on the same track. Similarity percentages use Angular Similarity (`1 - arccos(cos) / pi`) for consistent resolution across all four modes.
- **SongDNA visual workbench:** Real-time multi-ribbon audio waveform (`Song DNA Wave`), genre probability blend, tempo/brightness/energy readouts, and a 7-axis acoustic radar chart comparing any query track against its matched neighbors.
- **Custom 30-second clip upload:** Drop any local MP3, WAV, FLAC, or OGG file (including tracks with Arabic filenames) to extract its SongDNA profile on the fly and find similar tracks in the catalog.
- **Dynamic genre themes:** Interface palette and ambient background shift subtly to reflect the dominant genre of the active track.
- **Hybrid offline lyrics and synced translation:**
  - **Vocal transcription (`faster-whisper-small`):** A 3-pass VAD-routed offline Whisper pipeline detects real sung vocals and extracts word-level timestamps for live karaoke highlighting.
  - **Local LLM (`Qwen2.5-3B-Instruct`, GGUF Q4_K_M):** Runs locally through a persistent `llama-server` process (GPU via Vulkan/CUDA with automatic CPU fallback). When a track has real transcribed vocals (for example English), clicking `AR` translates those exact sung lines into Arabic while keeping the original timestamps synced to the singer (using a GBNF grammar to keep Arabic output clean). When a track is purely instrumental, the model generates original lyrics conditioned on the measured acoustic features.
  - **Note on local LLM size:** `Qwen2.5-3B-Instruct` is a compact 3-billion-parameter model chosen so it fits in 4 GB of laptop VRAM and runs offline in a few seconds per track. Using a larger local model (such as 7B or 14B) improves lyric phrasing and translation quality further, at the cost of higher VRAM and compute requirements.
  - **Permanent caching:** Transcriptions, translations, and synthesized lyrics are cached locally on disk (`lyrics_cache/`) and in browser `localStorage`, so a track only needs to be processed once and loads immediately on repeat visits.

## Quick Start (Double-Click Demo, No 8 GB Download Needed)

You do not need the full 8 GB FMA dataset or the local LLM weights to run and inspect the dashboard. The repository includes a self-contained `demo_data/` folder with 16 Creative Commons tracks (2 per genre across all 8 FMA genres), pre-computed `v1`/`v2`/`v3` retrieval artifacts, and pre-cached English and Arabic lyrics.

### Prerequisites

- Python 3.11 or newer

### 1. Install dependencies

From the repository root (`tarb/`):

```powershell
pip install -e .
```

### 2. Launch the dashboard

- **Windows (one click):** Double-click `Start_Tarb.bat` in the repository root.
- **PowerShell:**
  ```powershell
  .\scripts\launch_tarb.ps1
  ```
- **Linux / macOS (or direct CLI):**
  ```bash
  python -m tarb serve \
    --catalog-manifest demo_data/catalog/catalog_manifest.json \
    --catalog-features-csv demo_data/catalog/catalog_features.csv \
    --dev-scaler-json demo_data/eval_m2/eval_scaler_dev.json \
    --eval-results-json demo_data/eval_m2/eval_results.json \
    --audio-dir demo_data/audio \
    --lyrics-cache-dir demo_data/lyrics_cache \
    --host 127.0.0.1 --port 8765
  ```

`Start_Tarb.bat` and `scripts/launch_tarb.ps1` automatically detect whether the full catalog exists in `../data/`. When `../data/` is not present (as on a fresh GitHub clone), they start directly on `demo_data/` and open `http://127.0.0.1:8765/` in your browser.

To force demo mode even when `../data/` is present:

```powershell
.\scripts\launch_tarb.ps1 -Demo
```

## Model Versions and Benchmark Results

All versions were evaluated under the exact same offline protocol on `FMA-small`:
- **Pool:** 7,992 unique 30-second tracks across 8 balanced genres (`Electronic`, `Experimental`, `Folk`, `Hip-Hop`, `Instrumental`, `International`, `Pop`, `Rock`).
- **Split:** Strict artist-disjoint split (`6,392` train / `800` val / `800` test across `1,886` / `219` / `202` disjoint artists). No artist appears in more than one split.
- **Primary metric:** `Precision@10` with same-artist tracks excluded from recommendations, preventing the model from taking an artist-identity shortcut.

| Version | Method | P@10 (Excl. Same Artist) | P@10 (Incl. Same Artist) | MAP@10 (Excl.) | MRR (Excl.) |
|---|---|---:|---:|---:|---:|
| **v1: Audio Baseline** (`Audio v1`) | 54 handcrafted Librosa features (MFCCs, chroma, spectral contrast, centroid, rolloff, ZCR, RMS, tempo) + `StandardScaler` + Cosine KNN | `28.99%` | - | - | - |
| **v2: Supervised Audio** (`v2 Supervised`) | Same 54 audio features + `PowerTransformer` + RBF-SVM (`C=3.0`) genre probability fusion (`alpha=1.5`) + Cosine KNN | `39.80%` | - | - | - |
| **v3: MERT-330M Zero-Shot** | `m-a-p/MERT-v1-330M` 25-layer 5s-chunked embeddings (`mean + std`, 2048-D) without task training | `32.43%` | `41.25%` | `22.45%` | `49.85%` |
| **v3: MERT-330M Supervised** (`v3 MERT`) | 25-layer MERT embeddings + learned layer weighting + `2048 -> 512 -> 256` projection head trained with `CosFace` loss (`lr=5e-4`, `dropout=0.35`, `epoch=44`) | **`48.93%`** | **`55.41%`** | **`39.99%`** | **`60.63%`** |

Full per-genre numbers, bootstrap 95% confidence intervals, and learned layer weights are recorded in [models_v3/eval_metrics.json](models_v3/eval_metrics.json).

### Why 48.93% is a strong result on this benchmark

1. **Nearly 4x random chance:** Across 8 balanced genres, random retrieval gives `12.50%`. On distinct genres like `Hip-Hop` (`79.8%` P@10, `85.2%` MRR), `International` (`68.9%`), and `Electronic` (`61.4%`), accuracy is high.
2. **Strict artist-disjoint evaluation:** Many published FMA numbers use random track splits where songs from the same artist appear in both train and test. Excluding same-artist matches forces genuine musical similarity; allowing same-artist matches raises v3 to `55.41%` P@10 and `71.27%` MRR.
3. **Pure cold-start audio:** Zero user history, tags, or metadata are passed to `v1`, `v2`, or `v3`.
4. **Statistically verified jump:** The `95%` query bootstrap intervals do not overlap (`v1: [27.1%, 30.9%]` vs `v3: [46.4%, 51.4%]`), and adding supervised CosFace metric learning adds `+16.5` percentage points over zero-shot MERT (`32.43%` to `48.93%`).

## Repository Structure

```text
tarb/
  Start_Tarb.bat              One-click Windows launcher (auto-detects full data or demo_data)
  scripts/
    launch_tarb.ps1           Portable PowerShell launcher (-Demo, -DataDir, -Port)
    train_mert_v3_cloud.py    Reproducible MERT-v1-330M extraction and CosFace training script
  tarb/
    cli.py                    CLI entry point (schema, setup-fma, catalog, evaluate, analyze, serve)
    dashboard.py              Localhost-only HTTP server and REST API (127.0.0.1)
    features.py               54-feature SongDNA extraction and quality gates
    retrieval.py              AudioPreprocessor, CosineKNNIndex, and v2 EnhancedAudioRetriever
    mert_v3.py                Offline v3 MERT index loader and local clip embedder
    whisper_lyrics.py         3-pass offline faster-whisper vocal detection and timestamp sync
    lyrics.py                 Persistent llama-server client, EN/AR translation, and disk cache
    evaluation.py             Artist-disjoint evaluation and bootstrap CI calculations
    analysis.py               Genre compactness and popularity correlation analysis
    static/                   Offline HTML, CSS, vanilla ES modules, self-hosted fonts, icons
  models_v3/                  Pre-trained v3 projection weights, embeddings, and eval_metrics.json
  demo_data/                  Self-contained 16-track Creative Commons demo pack (8 genres)
  schema/                     Frozen SongDNA v1 and evaluation protocol schemas
  tests/                      Unit and integration test suite (pytest)
```

## Optional: Full 7,992-Track Dataset and Live Offline AI Models

If you want to run the full FMA-small catalog and live Whisper/Qwen inference on new tracks:

1. **Install optional packages:**
   ```powershell
   pip install -e ".[whisper,lyrics,dev]"
   ```
2. **Download FMA-small and build the catalog** (placed in `../data/` or a custom `TARB_DATA_DIR`):
   ```powershell
   python -m tarb setup-fma --data-dir ..\data\fma
   python -m tarb catalog --tracks-csv ..\data\fma\fma_metadata\tracks.csv --audio-dir ..\data\fma\fma_small --cache-db ..\data\catalog\cache\songdna_cache.sqlite --output-dir ..\data\catalog --workers 6
   python -m tarb evaluate --catalog-features-csv ..\data\catalog\catalog_features.csv --output-dir ..\data\eval_m2
   ```
3. **Configure optional local LLM and Whisper paths via environment variables** (no code edits required):
   - `TARB_DATA_DIR`: Path to your data directory containing `catalog/`, `eval_m2/`, `eval_v2/`, `fma/fma_small/`, and `models/faster-whisper-small/`.
   - `TARB_LLM_MODEL_PATH`: Path to `qwen2.5-3b-instruct-q4_k_m.gguf` (from `Qwen/Qwen2.5-3B-Instruct-GGUF`).
   - `TARB_LLAMA_CLI_PATH`: Path to local `llama-cli` / `llama-cli.exe` from `llama.cpp` (if a sibling `llama-server` binary exists, Tarb keeps it warm in memory automatically for GPU inference).

## Running Tests

```powershell
pip install -e ".[dev]"
python -m pytest -q
```

## Citations and Licenses

- **FMA (`fma_small`, `fma_metadata`):** Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. (2017). *FMA: A Dataset for Music Analysis*, ISMIR 2017. Metadata is licensed under CC BY 4.0; audio excerpts remain under their respective artist-selected Creative Commons licenses preserved in `catalog_manifest.json`.
- **MERT (`m-a-p/MERT-v1-330M`):** Li et al., Music Understanding Model with Large-Scale Self-Supervised Training.
- **Whisper (`Systran/faster-whisper-small`):** Offline CTranslate2 conversion of OpenAI Whisper small.
- **Local LLM (`Qwen/Qwen2.5-3B-Instruct-GGUF`):** Pinned revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, executed offline via `llama.cpp`.
- **Tarab Reference Corpus (`drelhaj/Tarab`):** Pinned commit `7a7792a4489a5804da35febed6dcf0987ae652cc`, used only for post-hoc structural evaluation.
