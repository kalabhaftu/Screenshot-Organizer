//! Recoverable incremental indexing pipeline with pause/resume/cancel,
//! parallel thumbnail/hash preparation, and background OCR + CLIP workers.

use anyhow::Result;
use chrono::Utc;
use rayon::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::{error, info, warn};

use crate::ai::embeddings::EmbeddingEngine;
use crate::ai::ocr::OcrEngine;
use crate::db::Repository;
use crate::models::{AppConfig, IndexingProgress, IndexingStatus, Screenshot};
use crate::processing::{FolderScanner, ImageHasher, ThumbnailGenerator};

/// Result of scanning and incrementally updating file records for one folder.
#[derive(Debug, Default, Clone)]
pub struct ScanSummary {
    pub discovered: usize,
    pub added_or_updated: usize,
    pub skipped_unchanged: usize,
    pub removed_missing: usize,
    pub failed: usize,
}

/// Orchestrates incremental scanning, thumbnail/hash extraction, OCR, and visual embeddings.
pub struct IndexingEngine {
    repo: Arc<Repository>,
    thumb_gen: Arc<ThumbnailGenerator>,
    config: Mutex<AppConfig>,
    is_running: Arc<AtomicBool>,
    is_paused: Arc<AtomicBool>,
    stop_requested: Arc<AtomicBool>,
    discovered_in_run: Arc<AtomicUsize>,
    processed_in_run: Arc<AtomicUsize>,
    current_file: Arc<Mutex<Option<String>>>,
    current_stage: Arc<Mutex<String>>,
    run_started_at: Arc<Mutex<Option<Instant>>>,
}

impl IndexingEngine {
    pub fn new(
        repo: Arc<Repository>,
        thumb_gen: Arc<ThumbnailGenerator>,
        config: AppConfig,
    ) -> Self {
        Self {
            repo,
            thumb_gen,
            config: Mutex::new(config),
            is_running: Arc::new(AtomicBool::new(false)),
            is_paused: Arc::new(AtomicBool::new(false)),
            stop_requested: Arc::new(AtomicBool::new(false)),
            discovered_in_run: Arc::new(AtomicUsize::new(0)),
            processed_in_run: Arc::new(AtomicUsize::new(0)),
            current_file: Arc::new(Mutex::new(None)),
            current_stage: Arc::new(Mutex::new("Idle".to_string())),
            run_started_at: Arc::new(Mutex::new(None)),
        }
    }

    pub fn update_config(&self, config: AppConfig) {
        if let Ok(mut g) = self.config.lock() {
            *g = config;
        }
    }

    fn set_stage(&self, stage: &str, file: Option<String>) {
        if let Ok(mut s) = self.current_stage.lock() {
            *s = stage.to_string();
        }
        if let Ok(mut f) = self.current_file.lock() {
            *f = file;
        }
    }

    fn wait_if_paused(&self) -> bool {
        while self.is_paused.load(Ordering::SeqCst) {
            if self.stop_requested.load(Ordering::SeqCst) {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(120));
        }
        !self.stop_requested.load(Ordering::SeqCst)
    }

    /// Incrementally scan `folder_path` and register/update screenshots in SQLite without
    /// modifying original files or reprocessing unchanged files.
    pub fn scan_and_index_folder(&self, folder_path: &Path, folder_id: i64) -> Result<ScanSummary> {
        info!("Starting incremental scan of {}", folder_path.display());
        self.is_running.store(true, Ordering::SeqCst);
        self.stop_requested.store(false, Ordering::SeqCst);
        self.processed_in_run.store(0, Ordering::SeqCst);
        if let Ok(mut t) = self.run_started_at.lock() {
            *t = Some(Instant::now());
        }
        self.set_stage("Discovering files", None);

        let result = self.scan_folder_inner(folder_path, folder_id);

        self.is_running.store(false, Ordering::SeqCst);
        self.set_stage("Idle", None);
        if let Ok(mut t) = self.run_started_at.lock() {
            *t = None;
        }
        result
    }

    fn scan_folder_inner(&self, folder_path: &Path, folder_id: i64) -> Result<ScanSummary> {
        let files = FolderScanner::scan_folder(folder_path)?;
        let total = files.len();
        self.discovered_in_run.store(total, Ordering::SeqCst);

        let snapshot = self.repo.get_folder_index_snapshot(folder_id)?;
        let mut present_paths = HashSet::with_capacity(total);
        let mut to_process: Vec<PathBuf> = Vec::new();
        let mut summary = ScanSummary {
            discovered: total,
            ..Default::default()
        };

        for path in &files {
            if !self.wait_if_paused() {
                break;
            }
            let path_str = path.to_string_lossy().to_string();
            present_paths.insert(path_str.clone());

            if let Some((id, old_size, old_mtime, old_hash, old_thumb)) = snapshot.get(&path_str) {
                if let Ok(meta) = FolderScanner::get_file_metadata(path) {
                    // Fast path: unchanged size + mtime -> skip SHA-256 & image decoding completely!
                    let mtime_matches = old_mtime.is_some() && *old_mtime == meta.modified_epoch;
                    let thumb_ok = old_thumb
                        .as_deref()
                        .map(|tp| Path::new(tp).exists())
                        .unwrap_or(false);

                    if meta.size == *old_size && mtime_matches && thumb_ok {
                        summary.skipped_unchanged += 1;
                        self.processed_in_run.fetch_add(1, Ordering::SeqCst);
                        continue;
                    }

                    // If mtime changed or wasn't recorded, verify content hash before reprocessing
                    if let Ok(cur_hash) = ImageHasher::sha256_file(path) {
                        if &cur_hash == old_hash {
                            // Content identical; ensure thumbnail exists
                            if !thumb_ok {
                                if let Ok(tp) = self.thumb_gen.generate(path, &cur_hash) {
                                    let _ = self
                                        .repo
                                        .update_thumbnail(*id, &tp.to_string_lossy());
                                }
                            }
                            summary.skipped_unchanged += 1;
                            self.processed_in_run.fetch_add(1, Ordering::SeqCst);
                            continue;
                        }
                    }
                }
            }
            to_process.push(path.clone());
        }

        // Remove database entries for files deleted on disk inside this folder
        if !self.stop_requested.load(Ordering::SeqCst) {
            if let Ok(removed) = self.repo.remove_missing_in_folder(folder_id, &present_paths) {
                summary.removed_missing = removed;
            }
        }

        // Process new or modified files in controlled parallel batches
        let batch_size = self
            .config
            .lock()
            .map(|c| c.max_concurrent_indexing.clamp(1, 8))
            .unwrap_or(4);

        self.set_stage("Generating thumbnails & metadata", None);

        for chunk in to_process.chunks(batch_size * 4) {
            if !self.wait_if_paused() {
                break;
            }

            let prepared: Vec<(PathBuf, Result<Screenshot>)> = chunk
                .par_iter()
                .map(|path| {
                    if self.stop_requested.load(Ordering::SeqCst) {
                        return (path.clone(), Err(anyhow::anyhow!("Stopped")));
                    }
                    let res = self.prepare_screenshot_record(path, folder_id);
                    (path.clone(), res)
                })
                .collect();

            for (path, res) in prepared {
                let fname = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string();
                self.set_stage("Saving metadata", Some(fname));

                match res {
                    Ok(ss) => {
                        if let Err(e) = self.repo.insert_screenshot(&ss) {
                            warn!("DB error indexing {}: {}", path.display(), e);
                            summary.failed += 1;
                        } else {
                            summary.added_or_updated += 1;
                        }
                    }
                    Err(e) => {
                        if e.to_string() != "Stopped" {
                            warn!("Failed to prepare {}: {}", path.display(), e);
                            summary.failed += 1;
                        }
                    }
                }
                self.processed_in_run.fetch_add(1, Ordering::SeqCst);
            }
        }

        self.repo.update_folder_scan(folder_id, total as i64)?;
        info!(
            "Folder scan complete for {}: {} total, {} new/updated, {} unchanged, {} removed, {} failed",
            folder_path.display(),
            summary.discovered,
            summary.added_or_updated,
            summary.skipped_unchanged,
            summary.removed_missing,
            summary.failed
        );
        Ok(summary)
    }

    /// Index or re-index a single file path (used by file watcher on live filesystem events).
    pub fn upsert_single_file(&self, file_path: &Path, folder_id: i64) -> Result<bool> {
        let path_str = file_path.to_string_lossy().to_string();
        if let Some(existing) = self.repo.find_by_path(&path_str)? {
            let meta = FolderScanner::get_file_metadata(file_path)?;
            if existing.file_size == meta.size && existing.modified_epoch == meta.modified_epoch {
                return Ok(false);
            }
            let current_hash = ImageHasher::sha256_file(file_path)?;
            if existing.file_hash == current_hash {
                return Ok(false);
            }
        }

        let ss = self.prepare_screenshot_record(file_path, folder_id)?;
        self.repo.insert_screenshot(&ss)?;
        Ok(true)
    }

    fn prepare_screenshot_record(&self, file_path: &Path, folder_id: i64) -> Result<Screenshot> {
        let path_str = file_path.to_string_lossy().to_string();
        let file_name = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();

        let meta = FolderScanner::get_file_metadata(file_path)?;
        let file_hash = ImageHasher::sha256_file(file_path)?;
        let format = FolderScanner::detect_format(file_path);

        // Decode once if thumbnail or perceptual hash is needed
        let thumb_path_candidate = self.thumb_gen.get_path(&file_hash);
        let mut dims = FolderScanner::get_image_dimensions(file_path).unwrap_or((0, 0));

        let mut thumbnail_path = if thumb_path_candidate.exists() {
            Some(thumb_path_candidate.to_string_lossy().to_string())
        } else {
            None
        };
        let mut perceptual_hash = None;
        let mut decode_error: Option<String> = None;

        match image::ImageReader::open(file_path)
            .and_then(|r| Ok(r.with_guessed_format()))
        {
            Ok(Ok(reader)) => match reader.decode() {
                Ok(img) => {
                    if dims.0 == 0 || dims.1 == 0 {
                        dims = (img.width(), img.height());
                    }
                    if thumbnail_path.is_none() {
                        match self.thumb_gen.generate_from_image(&img, &file_hash) {
                            Ok(tp) => thumbnail_path = Some(tp.to_string_lossy().to_string()),
                            Err(e) => warn!("Thumbnail failed for {}: {}", path_str, e),
                        }
                    }
                    perceptual_hash = Some(ImageHasher::perceptual_hash_from_image(&img));
                }
                Err(e) => {
                    decode_error = Some(format!("Corrupted/unreadable image: {}", e));
                }
            },
            Ok(Err(e)) => decode_error = Some(format!("Format error: {}", e)),
            Err(e) => decode_error = Some(format!("I/O error: {}", e)),
        }

        let (ocr_status, embedding_status) = if decode_error.is_some() {
            (IndexingStatus::Failed, IndexingStatus::Failed)
        } else {
            (IndexingStatus::Pending, IndexingStatus::Pending)
        };

        Ok(Screenshot {
            id: 0,
            file_path: path_str,
            file_name,
            folder_id,
            file_size: meta.size,
            file_hash,
            width: dims.0,
            height: dims.1,
            format,
            created_at: meta.created,
            modified_at: meta.modified,
            modified_epoch: meta.modified_epoch,
            indexed_at: Utc::now(),
            thumbnail_path,
            perceptual_hash,
            ocr_status,
            embedding_status,
            ocr_text: None,
            ocr_confidence: None,
            ocr_engine: None,
            embedding_model: None,
            last_error: decode_error,
        })
    }

    /// Run pending OCR and embedding stages across all pending items in the database
    /// with pause, stop, error isolation, and live progress telemetry.
    pub fn process_ai_queues(
        &self,
        ocr: &OcrEngine,
        embeddings: &EmbeddingEngine,
        batch_limit: usize,
    ) -> Result<(usize, usize)> {
        self.is_running.store(true, Ordering::SeqCst);
        self.stop_requested.store(false, Ordering::SeqCst);
        self.processed_in_run.store(0, Ordering::SeqCst);
        if let Ok(mut t) = self.run_started_at.lock() {
            *t = Some(Instant::now());
        }

        let mut ocr_done = 0usize;
        let mut emb_done = 0usize;

        let (ocr_enabled, emb_enabled) = self
            .config
            .lock()
            .map(|c| (c.ocr_enabled, c.embedding_enabled))
            .unwrap_or((true, true));

        // Stage A: OCR queue
        if ocr_enabled && ocr.is_available() {
            loop {
                if !self.wait_if_paused() {
                    break;
                }
                let pending = self.repo.get_pending_ocr(batch_limit.max(10))?;
                if pending.is_empty() {
                    break;
                }

                for ss in pending {
                    if !self.wait_if_paused() {
                        break;
                    }
                    self.set_stage("Running OCR", Some(ss.file_name.clone()));
                    let _ = self.repo.set_ocr_processing(ss.id);

                    match ocr.process_single(&ss) {
                        Ok(res) => {
                            if let Err(e) = self.repo.update_ocr_result_with_engine(
                                ss.id,
                                &res.full_text,
                                res.average_confidence,
                                &res.engine_name,
                                &res.regions,
                            ) {
                                error!("Failed to persist OCR for {}: {}", ss.file_name, e);
                                let _ = self
                                    .repo
                                    .set_ocr_failed_with_reason(ss.id, &e.to_string());
                            } else {
                                ocr_done += 1;
                            }
                        }
                        Err(e) => {
                            warn!("OCR failed for {}: {}", ss.file_name, e);
                            let _ = self
                                .repo
                                .set_ocr_failed_with_reason(ss.id, &e.to_string());
                        }
                    }
                    self.processed_in_run.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        // Stage B: Visual Embedding queue (when CLIP ONNX model is installed)
        if emb_enabled && embeddings.is_ready() {
            loop {
                if !self.wait_if_paused() {
                    break;
                }
                let pending = self.repo.get_pending_embeddings(batch_limit.max(10))?;
                if pending.is_empty() {
                    break;
                }

                for ss in pending {
                    if !self.wait_if_paused() {
                        break;
                    }
                    self.set_stage("Generating CLIP visual embeddings", Some(ss.file_name.clone()));
                    let _ = self.repo.set_embedding_processing(ss.id);

                    match embeddings.embed_image(Path::new(&ss.file_path)) {
                        Ok(vec) => {
                            if let Err(e) =
                                self.repo
                                    .store_embedding(ss.id, &vec, embeddings.model_name())
                            {
                                error!("Failed to store embedding for {}: {}", ss.file_name, e);
                                let _ = self
                                    .repo
                                    .set_embedding_failed_with_reason(ss.id, &e.to_string());
                            } else {
                                embeddings.cache_embedding(ss.id, vec);
                                emb_done += 1;
                            }
                        }
                        Err(e) => {
                            warn!("Embedding failed for {}: {}", ss.file_name, e);
                            let _ = self
                                .repo
                                .set_embedding_failed_with_reason(ss.id, &e.to_string());
                        }
                    }
                    self.processed_in_run.fetch_add(1, Ordering::SeqCst);
                }
            }
        }

        self.is_running.store(false, Ordering::SeqCst);
        self.set_stage("Idle", None);
        if let Ok(mut t) = self.run_started_at.lock() {
            *t = None;
        }
        Ok((ocr_done, emb_done))
    }

    /// Return current live progress combined with SQLite counts and ETA estimate.
    pub fn get_progress(&self) -> IndexingProgress {
        let mut progress = self.repo.get_indexing_progress().unwrap_or_default();
        let running = self.is_running.load(Ordering::SeqCst);
        let paused = self.is_paused.load(Ordering::SeqCst);
        let processed = self.processed_in_run.load(Ordering::SeqCst);
        let discovered = self.discovered_in_run.load(Ordering::SeqCst);

        progress.is_running = running;
        progress.is_paused = paused;
        progress.processed_in_run = processed;
        if discovered > progress.total_discovered {
            progress.total_discovered = discovered;
        }

        if let Ok(g) = self.current_file.lock() {
            progress.current_file = g.clone();
        }
        if let Ok(g) = self.current_stage.lock() {
            progress.current_stage = g.clone();
        }

        if running && !paused && processed > 0 {
            if let Ok(guard) = self.run_started_at.lock() {
                if let Some(started) = *guard {
                    let secs = started.elapsed().as_secs_f64();
                    if secs > 0.25 {
                        let rate = processed as f64 / secs;
                        progress.rate_per_sec = rate;
                        let remaining_items = progress.pending_ocr.max(progress.pending_embedding);
                        if remaining_items > 0 && rate > 0.01 {
                            progress.estimated_remaining_secs = Some(remaining_items as f64 / rate);
                        }
                    }
                }
            }
        }

        progress
    }

    pub fn pause(&self) {
        self.is_paused.store(true, Ordering::SeqCst);
        self.set_stage("Paused", None);
        info!("Indexing paused");
    }

    pub fn resume(&self) {
        self.is_paused.store(false, Ordering::SeqCst);
        self.set_stage("Resuming", None);
        info!("Indexing resumed");
    }

    pub fn stop(&self) {
        self.stop_requested.store(true, Ordering::SeqCst);
        self.is_paused.store(false, Ordering::SeqCst);
        self.is_running.store(false, Ordering::SeqCst);
        self.set_stage("Stopped", None);
        info!("Indexing stop requested");
    }

    pub fn is_running(&self) -> bool {
        self.is_running.load(Ordering::SeqCst)
    }

    pub fn is_paused(&self) -> bool {
        self.is_paused.load(Ordering::SeqCst)
    }
}
