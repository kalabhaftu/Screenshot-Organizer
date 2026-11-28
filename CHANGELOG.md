# Changelog

All notable user-facing changes to **Screenshot Organizer** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-11-28

### Added
- **Local-First Hybrid Search Engine**:
  - Combines exact word/phrase/`@username` OCR matching, SQLite FTS5 BM25 full-text search, Damerau-Levenshtein typo tolerance, CLIP ViT-B/32 visual semantic similarity, and filename scoring.
  - Prioritizes exact OCR matches ahead of weak purely visual matches with customizable ranking weights in Settings.
  - Combined filters for date range, folder, image format, dimension presets (`HD+`, `FHD+`, `4K`), duplicate-only mode, indexing status, and sorting (`Relevance`, `Newest`, `Oldest`, `Filename`, `Largest`).
  - Live search-as-you-type (`160ms` debounce) plus instant Enter search and measured search latency readout.
- **Dual Real Local OCR Engines**:
  - RapidOCR ONNX (`ppocrv4-en-mobile`, `ppocrv6-small`) and zero-download Windows Built-in Media OCR (`Windows.Media.Ocr.OcrEngine`).
  - Preserves extracted text, confidence scores, engine provenance, and word/line bounding boxes for clickable preview highlights.
- **Local CLIP Visual Search & Model Manager**:
  - Local CLIP ViT-B/32 quantized ONNX vision & text encoders generating persistent 512-dimensional embeddings cached in SQLite and RAM.
  - Explicit user-consent model downloads with HTTP `Range` resume, IPv4-first DNS resolution, cancellation, SHA-256 verification, storage reporting, and offline readiness status.
- **Incremental Indexing, File Watching & Reliability**:
  - Recursive folder scanning (`PNG`, `JPG`, `JPEG`, `WEBP`, `BMP`, `TIFF`) preserving original filenames, paths, and unmodified files on disk.
  - Fast size + mtime + SHA-256 change detection, thumbnail JPEG caching, live OS filesystem watcher (`notify`), pause/resume/stop controls, crash recovery (`processing` -> `pending`), per-item error isolation with one-click retries, and one-click `Re-run OCR All`.
- **Duplicate Detection & Desktop Interface**:
  - Exact SHA-256 and 256-bit gradient perceptual hash clustering with explicit confirmation dialog before any permanent deletion.
  - Native Slint AMOLED dark interface (plus light theme toggle), responsive grid, full-resolution zoom/fit preview with OCR bounding-box highlights, clipboard path copy, open original file, reveal in file explorer, and keyboard shortcuts (`/`, `Ctrl+F`, `Left`/`Right`, `+`/`-`, `f`, `Esc`).

### Fixed
- Isolated Windows Media OCR onto a persistent dedicated MTA worker thread so Slint/winit preserves OLE STA on the GUI main thread without `RPC_E_CHANGED_MODE` panics or COM teardown faults.
- Unified ONNX Runtime `Environment` sharing between RapidOCR and CLIP sessions to prevent multi-environment initialization conflicts.
- **Reveal in Explorer** now correctly selects the file in its folder. Previously, paths containing spaces caused Explorer to open the default Documents folder instead of the screenshot's location.
- **Image preview mouse wheel zoom**: scrolling the mouse wheel while hovering over the full-resolution preview now zooms in/out (±0.15 per tick, clamped 0.25×–5.0×, automatically switching from fit-to-window to zoom mode).
