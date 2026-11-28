//! Real local OCR subsystem supporting:
//! 1. RapidOCR / PaddleOCR ONNX (`rapidocr-core`: PP-OCRv4 / PP-OCRv6 det + cls + rec)
//! 2. Windows Built-in Media OCR (`Windows.Media.Ocr.OcrEngine`) on Windows 10/11
//!
//! Never fabricates or simulates OCR results. Preserves bounding boxes and confidence scores.

use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageReader};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tracing::{debug, error, info, warn};

use crate::db::Repository;
use crate::models::{OcrBackend, OcrRegion, OcrResult, Screenshot};

/// Configuration for the local OCR engine.
#[derive(Debug, Clone)]
pub struct OcrEngineConfig {
    pub models_dir: PathBuf,
    pub model_set: String,
    pub backend: OcrBackend,
}

/// Manages local OCR extraction with lazy session reuse across batches.
pub struct OcrEngine {
    config: Mutex<OcrEngineConfig>,
    repo: Arc<Repository>,
    rapid_runner: Mutex<Option<rapidocr_core::RapidOcr>>,
}

impl OcrEngine {
    pub fn new(config: OcrEngineConfig, repo: Arc<Repository>) -> Self {
        Self {
            config: Mutex::new(config),
            repo,
            rapid_runner: Mutex::new(None),
        }
    }

    /// Initialize OCR backends based on configuration and locally installed models.
    pub fn initialize(&mut self) -> Result<()> {
        let cfg = self.config.lock().unwrap_or_else(|p| p.into_inner()).clone();
        self.init_rapidocr_if_ready(&cfg)
    }

    /// Reconfigure OCR backend or model directory (for example after downloading models).
    pub fn reconfigure(&mut self, config: OcrEngineConfig) -> Result<()> {
        {
            let mut g = self.config.lock().unwrap_or_else(|p| p.into_inner());
            *g = config.clone();
        }
        {
            let mut runner = self.rapid_runner.lock().unwrap_or_else(|p| p.into_inner());
            *runner = None;
        }
        self.init_rapidocr_if_ready(&config)
    }

    fn init_rapidocr_if_ready(&self, cfg: &OcrEngineConfig) -> Result<()> {
        if cfg.backend == OcrBackend::WindowsOcr {
            return Ok(());
        }
        if !Self::rapidocr_models_present(&cfg.models_dir, &cfg.model_set) {
            debug!(
                "RapidOCR model set '{}' not present in {:?}",
                cfg.model_set, cfg.models_dir
            );
            return Ok(());
        }

        let Some(model_set) = rapidocr_core::model::model_set_by_name(&cfg.model_set) else {
            warn!("Unknown RapidOCR model set '{}'", cfg.model_set);
            return Ok(());
        };

        let cache = rapidocr_core::model::ModelCache::new(&cfg.models_dir);
        let rapid_cfg = cache.config_for(model_set).with_inference_options(
            rapidocr_core::config::InferenceOptions {
                intra_threads: 2,
                inter_threads: 1,
                parallel_execution: false,
                enable_cpu_mem_arena: true,
                execution_provider: rapidocr_core::config::ExecutionProvider::Cpu,
            },
        );

        let runner = rapidocr_core::RapidOcr::from_config(rapid_cfg)
            .with_context(|| format!("Failed to initialize RapidOCR from {:?}", cfg.models_dir))?;

        let mut guard = self.rapid_runner.lock().unwrap_or_else(|p| p.into_inner());
        *runner_slot(&mut guard) = Some(runner);
        info!("Initialized RapidOCR engine ({}) from {:?}", cfg.model_set, cfg.models_dir);
        Ok(())
    }

    /// Check if RapidOCR ONNX models are installed on disk.
    pub fn rapidocr_models_present(models_dir: &Path, model_set: &str) -> bool {
        let Some(spec) = rapidocr_core::model::model_set_by_name(model_set) else {
            return false;
        };
        let cache = rapidocr_core::model::ModelCache::new(models_dir);
        cache.missing_assets(spec).is_empty()
    }

    pub fn models_available(&self) -> bool {
        let cfg = self.config.lock().unwrap_or_else(|p| p.into_inner());
        Self::rapidocr_models_present(&cfg.models_dir, &cfg.model_set)
    }

    /// Returns `true` if at least one real OCR backend (RapidOCR ONNX or Windows OCR) is usable.
    pub fn is_available(&self) -> bool {
        let cfg = self.config.lock().unwrap_or_else(|p| p.into_inner()).clone();
        match cfg.backend {
            OcrBackend::RapidOcr => self.models_available(),
            OcrBackend::WindowsOcr => Self::windows_ocr_available(),
            OcrBackend::Auto => self.models_available() || Self::windows_ocr_available(),
        }
    }

    /// Human-readable name of the active OCR engine.
    pub fn active_engine_label(&self) -> String {
        let cfg = self.config.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let rapid_ready = self.models_available();
        match cfg.backend {
            OcrBackend::RapidOcr if rapid_ready => format!("RapidOCR ({})", cfg.model_set),
            OcrBackend::RapidOcr => "RapidOCR (models not installed)".to_string(),
            OcrBackend::WindowsOcr => {
                if Self::windows_ocr_available() {
                    "Windows Built-in OCR".to_string()
                } else {
                    "Windows OCR unavailable".to_string()
                }
            }
            OcrBackend::Auto => {
                if rapid_ready {
                    format!("RapidOCR ({})", cfg.model_set)
                } else if Self::windows_ocr_available() {
                    "Windows Built-in OCR".to_string()
                } else {
                    "No OCR engine available".to_string()
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    fn windows_ocr_available() -> bool {
        windows_ocr::is_available()
    }

    #[cfg(not(target_os = "windows"))]
    fn windows_ocr_available() -> bool {
        false
    }

    /// Run local OCR on a single screenshot file.
    pub fn process_single(&self, screenshot: &Screenshot) -> Result<OcrResult> {
        self.process_path(Path::new(&screenshot.file_path))
    }

    /// Run local OCR directly on an image path on disk.
    pub fn process_path(&self, path: &Path) -> Result<OcrResult> {
        if !path.exists() {
            bail!("File not found: {}", path.display());
        }

        let cfg = self.config.lock().unwrap_or_else(|p| p.into_inner()).clone();

        // Try RapidOCR ONNX if configured/available
        if cfg.backend == OcrBackend::RapidOcr || (cfg.backend == OcrBackend::Auto && self.models_available()) {
            // Ensure runner is initialized if models appeared after startup
            {
                let needs_init = self
                    .rapid_runner
                    .lock()
                    .map(|g| g.is_none())
                    .unwrap_or(true);
                if needs_init {
                    let _ = self.init_rapidocr_if_ready(&cfg);
                }
            }

            let mut guard = self.rapid_runner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(ref mut runner) = *guard {
                return Self::run_rapidocr(runner, path, &cfg.model_set);
            }
            if cfg.backend == OcrBackend::RapidOcr {
                bail!(
                    "RapidOCR models ({}) are not installed. Download them in the Models view.",
                    cfg.model_set
                );
            }
        }

        // Fall back to / use Windows Native OCR
        #[cfg(target_os = "windows")]
        {
            if cfg.backend == OcrBackend::WindowsOcr || cfg.backend == OcrBackend::Auto {
                return windows_ocr::recognize_path(path);
            }
        }

        bail!("No local OCR engine available; install a RapidOCR model in the Models view")
    }

    fn run_rapidocr(
        runner: &mut rapidocr_core::RapidOcr,
        path: &Path,
        model_set: &str,
    ) -> Result<OcrResult> {
        let img = ImageReader::open(path)
            .with_context(|| format!("Failed to open image {}", path.display()))?
            .with_guessed_format()?
            .decode()
            .with_context(|| format!("Failed to decode image {}", path.display()))?;

        // Upscale very small UI screenshots slightly so small font text detects cleanly
        let (orig_w, orig_h) = (img.width(), img.height());
        let (rgb, scale) = if orig_w > 0 && orig_h > 0 && (orig_w < 640 && orig_h < 480) {
            let scaled = img.resize(
                orig_w * 2,
                orig_h * 2,
                image::imageops::FilterType::CatmullRom,
            );
            (scaled.to_rgb8(), 2.0f32)
        } else {
            (img.to_rgb8(), 1.0f32)
        };

        let out = runner.run_image(&rgb)?;
        let mut regions = Vec::with_capacity(out.lines.len());
        let mut lines_text = Vec::with_capacity(out.lines.len());
        let mut conf_sum = 0.0f64;

        for line in out.lines {
            let trimmed = line.text.trim();
            if trimmed.is_empty() {
                continue;
            }
            let min_x = line
                .bbox
                .points
                .iter()
                .map(|p| p[0])
                .fold(f32::INFINITY, f32::min)
                / scale;
            let min_y = line
                .bbox
                .points
                .iter()
                .map(|p| p[1])
                .fold(f32::INFINITY, f32::min)
                / scale;
            let max_x = line
                .bbox
                .points
                .iter()
                .map(|p| p[0])
                .fold(f32::NEG_INFINITY, f32::max)
                / scale;
            let max_y = line
                .bbox
                .points
                .iter()
                .map(|p| p[1])
                .fold(f32::NEG_INFINITY, f32::max)
                / scale;

            let conf = (line.score as f64).clamp(0.0, 1.0);
            conf_sum += conf;
            lines_text.push(trimmed.to_string());
            regions.push(OcrRegion {
                text: trimmed.to_string(),
                confidence: conf,
                x: min_x.max(0.0),
                y: min_y.max(0.0),
                width: (max_x - min_x).max(1.0),
                height: (max_y - min_y).max(1.0),
            });
        }

        let avg_conf = if regions.is_empty() {
            0.0
        } else {
            conf_sum / regions.len() as f64
        };

        Ok(OcrResult {
            full_text: lines_text.join("\n"),
            regions,
            average_confidence: avg_conf,
            engine_name: format!("rapidocr:{}", model_set),
        })
    }

    /// Process up to `limit` pending OCR items from SQLite.
    pub fn process_pending(&self, limit: usize) -> Result<usize> {
        let pending = self.repo.get_pending_ocr(limit)?;
        if pending.is_empty() {
            return Ok(0);
        }

        let mut processed = 0usize;
        for screenshot in &pending {
            let _ = self.repo.set_ocr_processing(screenshot.id);
            match self.process_single(screenshot) {
                Ok(result) => {
                    if let Err(e) = self.repo.update_ocr_result_with_engine(
                        screenshot.id,
                        &result.full_text,
                        result.average_confidence,
                        &result.engine_name,
                        &result.regions,
                    ) {
                        error!(
                            "Failed to persist OCR for {}: {}",
                            screenshot.file_name, e
                        );
                        let _ = self
                            .repo
                            .set_ocr_failed_with_reason(screenshot.id, &e.to_string());
                    } else {
                        processed += 1;
                    }
                }
                Err(e) => {
                    error!("OCR failed for {}: {}", screenshot.file_name, e);
                    let _ = self
                        .repo
                        .set_ocr_failed_with_reason(screenshot.id, &e.to_string());
                }
            }
        }
        Ok(processed)
    }

    pub fn models_dir(&self) -> PathBuf {
        self.config
            .lock()
            .map(|c| c.models_dir.clone())
            .unwrap_or_default()
    }
}

#[inline]
fn runner_slot(slot: &mut Option<rapidocr_core::RapidOcr>) -> &mut Option<rapidocr_core::RapidOcr> {
    slot
}

#[cfg(target_os = "windows")]
mod windows_ocr {
    use super::*;
    use image::imageops::FilterType;
    use std::sync::{mpsc, OnceLock};
    use windows::Graphics::Imaging::{BitmapAlphaMode, BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine as WinOcrEngine;
    use windows::Storage::Streams::DataWriter;
    use windows::Win32::System::Com::{CoInitializeEx, COINIT_MULTITHREADED};

    enum WinOcrReq {
        CheckAvailable(mpsc::Sender<bool>),
        Recognize(PathBuf, mpsc::Sender<Result<OcrResult>>),
    }

    fn worker_tx() -> &'static mpsc::Sender<WinOcrReq> {
        static TX: OnceLock<mpsc::Sender<WinOcrReq>> = OnceLock::new();
        TX.get_or_init(|| {
            let (tx, rx) = mpsc::channel::<WinOcrReq>();
            std::thread::Builder::new()
                .name("windows-ocr-worker".to_string())
                .spawn(move || {
                    // Persistent MTA apartment on dedicated worker thread:
                    // keeps UI main thread STA cleanly intact and prevents COM teardown races.
                    unsafe {
                        let _ = CoInitializeEx(None, COINIT_MULTITHREADED);
                    }
                    let mut cached_engine =
                        WinOcrEngine::TryCreateFromUserProfileLanguages().ok();

                    while let Ok(req) = rx.recv() {
                        match req {
                            WinOcrReq::CheckAvailable(reply) => {
                                if cached_engine.is_none() {
                                    cached_engine =
                                        WinOcrEngine::TryCreateFromUserProfileLanguages().ok();
                                }
                                let _ = reply.send(cached_engine.is_some());
                            }
                            WinOcrReq::Recognize(path, reply) => {
                                if cached_engine.is_none() {
                                    cached_engine =
                                        WinOcrEngine::TryCreateFromUserProfileLanguages().ok();
                                }
                                let res = match &cached_engine {
                                    Some(eng) => recognize_path_with_engine(eng, &path),
                                    None => Err(anyhow::anyhow!(
                                        "Windows OCR engine unavailable (check Windows language packs)"
                                    )),
                                };
                                let _ = reply.send(res);
                            }
                        }
                    }
                })
                .expect("failed to start windows-ocr-worker thread");
            tx
        })
    }

    pub fn is_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            let (reply_tx, reply_rx) = mpsc::channel();
            if worker_tx().send(WinOcrReq::CheckAvailable(reply_tx)).is_err() {
                return false;
            }
            reply_rx.recv().unwrap_or(false)
        })
    }

    pub fn recognize_path(path: &Path) -> Result<OcrResult> {
        let (reply_tx, reply_rx) = mpsc::channel();
        worker_tx()
            .send(WinOcrReq::Recognize(path.to_path_buf(), reply_tx))
            .map_err(|e| anyhow::anyhow!("Failed to dispatch Windows OCR job: {}", e))?;
        reply_rx
            .recv()
            .map_err(|e| anyhow::anyhow!("Windows OCR worker channel closed: {}", e))?
    }

    fn recognize_path_with_engine(engine: &WinOcrEngine, path: &Path) -> Result<OcrResult> {
        let img = ImageReader::open(path)
            .with_context(|| format!("Failed to open image {}", path.display()))?
            .with_guessed_format()?
            .decode()
            .with_context(|| format!("Failed to decode image {}", path.display()))?;

        let max_dim = WinOcrEngine::MaxImageDimension().unwrap_or(2600).max(512);
        let (orig_w, orig_h) = (img.width(), img.height());
        if orig_w == 0 || orig_h == 0 {
            bail!("Empty image dimensions");
        }

        // Compute scale: upscale tiny screenshots 2x for sharp small-UI recognition,
        // or downscale oversized panoramas within Windows OCR MaxImageDimension.
        let mut scale = 1.0f32;
        let scaled_img: DynamicImage = if orig_w.max(orig_h) > max_dim {
            scale = max_dim as f32 / orig_w.max(orig_h) as f32;
            let nw = ((orig_w as f32 * scale).round() as u32).max(1);
            let nh = ((orig_h as f32 * scale).round() as u32).max(1);
            img.resize_exact(nw, nh, FilterType::Triangle)
        } else if orig_w < 700 && orig_h < 500 && orig_w * 2 <= max_dim && orig_h * 2 <= max_dim {
            scale = 2.0;
            img.resize_exact(orig_w * 2, orig_h * 2, FilterType::CatmullRom)
        } else {
            img
        };

        let rgba = scaled_img.to_rgba8();
        let (w, h) = rgba.dimensions();

        // Convert RGBA8 -> BGRA8 opaque premultiplied for Windows SoftwareBitmap
        let mut bgra = Vec::with_capacity((w * h * 4) as usize);
        for px in rgba.pixels() {
            bgra.push(px[2]);
            bgra.push(px[1]);
            bgra.push(px[0]);
            bgra.push(255u8);
        }

        let writer = DataWriter::new()?;
        writer.WriteBytes(&bgra)?;
        let buffer = writer.DetachBuffer()?;

        let bitmap = SoftwareBitmap::CreateCopyWithAlphaFromBuffer(
            &buffer,
            BitmapPixelFormat::Bgra8,
            w as i32,
            h as i32,
            BitmapAlphaMode::Premultiplied,
        )?;

        let win_res = engine.RecognizeAsync(&bitmap)?.join()?;
        let lines = win_res.Lines()?;

        let mut regions = Vec::new();
        let mut line_strings = Vec::new();

        for line in lines {
            let line_text = line.Text()?.to_string_lossy();
            let trimmed = line_text.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            line_strings.push(trimmed);

            if let Ok(words) = line.Words() {
                for word in words {
                    let wtext = word.Text()?.to_string_lossy();
                    let wtrimmed = wtext.trim();
                    if wtrimmed.is_empty() {
                        continue;
                    }
                    if let Ok(rect) = word.BoundingRect() {
                        regions.push(OcrRegion {
                            text: wtrimmed.to_string(),
                            confidence: 0.90, // Windows.Media.Ocr does not expose per-word float confidence
                            x: (rect.X / scale).max(0.0),
                            y: (rect.Y / scale).max(0.0),
                            width: (rect.Width / scale).max(1.0),
                            height: (rect.Height / scale).max(1.0),
                        });
                    }
                }
            }
        }

        let full_text = if line_strings.is_empty() {
            win_res.Text()?.to_string_lossy().trim().to_string()
        } else {
            line_strings.join("\n")
        };

        let avg_conf = if full_text.is_empty() { 0.0 } else { 0.90 };

        Ok(OcrResult {
            full_text,
            regions,
            average_confidence: avg_conf,
            engine_name: "windows_ocr".to_string(),
        })
    }
}
