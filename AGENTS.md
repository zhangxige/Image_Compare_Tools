# AGENTS.md

Region-aware image color/brightness comparison system using SAM segmentation with auto-detected color space (ICtCp for HDR, CIELAB for SDR).

## Stack

- **Python >=3.10** (use 3.12 for PyTorch wheel compatibility; 3.14+ unsupported by PyTorch)
- **uv** for package management (virtual env in `.venv/`)
- **PyTorch** CUDA 13.0 via `--index-url https://download.pytorch.org/whl/cu130`
- **ultralytics** for SAM segmentation (`sam_b.pt` / `sam_l.pt`, auto-downloaded on first use)
- **OpenCV** (SIFT feature matching, image I/O, warping)
- **LightGlue** + **SuperPoint** (deep feature matching, `--match lightglue`)
- **ICtCp** per ITU-R BT.2124 + **CIELAB** (auto-detection via `ictcp.py`)
- **Typer** CLI + **Streamlit** web UI

## Commands

```bash
# Install
uv sync

# CLI usage (auto-downscales to 1280px by default)
uv run image-compare compare ref.jpg comp.jpg --max-size 1280 --max-regions 50

# LightGlue feature matching (requires GPU)
uv run image-compare compare ref.jpg comp.jpg --match lightglue

# Streamlit web UI (includes quality/speed slider)
uv run streamlit run src/image_compare/app.py

# Or via CLI subcommand
uv run image-compare app-serve --port 8501
```

## Architecture

```
src/image_compare/
├── cli.py            # Typer CLI
├── app.py            # Streamlit web UI
├── registration.py   # SIFT + FLANN + RANSAC / LightGlue homography estimation
├── segmentation.py   # SAM model wrapper
├── ictcp.py          # sRGB → linear → LMS → L'M'S' → ICtCp (BT.2124) + rgb_to_lab + HDR detection
├── comparison.py     # Warp B→A via H_inv, per-region color stats + deltas (ICtCp or LAB)
├── visualize.py      # Matplotlib heatmaps + text report
└── types.py          # RegionResult dataclass

Pipeline: Load → HDR auto-detect (ictcp/lab) → (auto-downscale) → SIFT registration → SAM segment (reference) → H_inv warp B-to-A → pixel ROI extraction → [ICtCp|LAB] conversion → stats per region → heatmaps + report
```

## Key behaviors

- Color space auto-detected: HDR (EXR/HDR/PFM, float32, uint16) → ICtCp; SDR (8-bit) → CIELAB

- SAM models cached via `@st.cache_resource` in Streamlit; loaded once per session
- Images auto-downscaled before SIFT/SAM per quality preset (768/1280/1920/original px)
- SIFT tuned for speed: `nfeatures=3000`, `contrastThreshold=0.06`
- Matplotlib figures rendered at 80 DPI (web display)
- Regions with <50 corresponding pixels in B are marked `in_bounds=False`
- CLI saves `report.txt`, `results.json`, and PNG heatmaps to `--output` dir
- Streamlit app supports file upload or local file path input
- CUDA auto-detected; graceful CPU fallback (with warning)

## Known constraints

- Homography requires ≥4 good SIFT matches; insufficient overlap → CLI/UI will error
- SAM `sam_l.pt` needs ~2.5 GB VRAM; use `sam_b.pt` on CPU/low-memory systems
- Heavy dependencies (torch, ultralytics) — first install is large
