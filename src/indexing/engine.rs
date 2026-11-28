// Indexing engine - orchestrates scanning, thumbnailing, OCR, and embedding
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use tracing::{error, info, warn};

use crate::db::Repository;
use crate::models::{AppConfig, IndexingProgress, IndexingStatus, Screenshot};
use crate::processing::{FolderScanner, ImageHasher, ThumbnailGenerator};

/// Coordinates the entire indexing pipeline
pub struct IndexingEngine {
    repo: Arc<Repository>,
    thumb_gen: Arc<ThumbnailGenerator>,
    config: AppConfig,
    is_running: Arc<AtomicBool>,
    is_paused: Arc<AtomicBool>,
    processed_count: Arc<AtomicUsize>,
    total_to_process: Arc<AtomicUsize>,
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
            config,
            is_running: Arc::new(AtomicBool::new(false)),
            is_paused: Arc::new(AtomicBool::new(false)),
            processed_count: Arc::new(AtomicUsize::new(0)),
            total_to_process: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Scan a folder and index all discovered images
    pub fn scan_and_index_folder(&self, folder_path: &Path, folder_id: i64) -> Result<usize> {
        info!("Starting scan of folder: {}", folder_path.display());
        self.is_running.store(true, Ordering::SeqCst);
        self.processed_count.store(0, Ordering::SeqCst);

        let files = FolderScanner::scan_folder(folder_path)?;
        let total = files.len();
        self.total_to_process.store(total, Ordering::SeqCst);

        info!("Found {} images in {}", total, folder_path.display());

        let mut indexed_count = 0;

        for file_path in &files {
            // Check if paused
            while self.is_paused.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }

            // Check if stopped
            if !self.is_running.load(Ordering::SeqCst) {
                info!("Indexing stopped by user");
                break;
            }

            match self.index_single_file(file_path, folder_id) {
                Ok(true) => {
                    indexed_count += 1;
                }
                Ok(false) => {
                    // Already indexed, skip
                }
                Err(e) => {
                    warn!("Failed to index {}: {}", file_path.display(), e);
                }
            }

            self.processed_count.fetch_add(1, Ordering::SeqCst);
        }

        // Update folder stats
        self.repo.update_folder_scan(folder_id, total as i64)?;
        self.is_running.store(false, Ordering::SeqCst);

        info!("Indexing complete: {} new files indexed out of {} total", indexed_count, total);
        Ok(indexed_count)
    }

    /// Index a single file
    fn index_single_file(&self, file_path: &Path, folder_id: i64) -> Result<bool> {
        let path_str = file_path.to_string_lossy().to_string();

        // Check if already indexed
        if let Some(existing) = self.repo.find_by_path(&path_str)? {
            // Check if file has changed by comparing hash
            let current_hash = ImageHasher::sha256_file(file_path)?;
            if existing.file_hash == current_hash {
                return Ok(false); // Unchanged, skip
            }
            // File changed, re-index by deleting old record
            self.repo.delete_screenshot(existing.id)?;
        }

        // Compute file hash
        let file_hash = ImageHasher::sha256_file(file_path)?;

        // Check if content already indexed under different path
        if let Some(_existing) = self.repo.find_by_hash(&file_hash)? {
            // Same content, different path - still index but link
        }

        // Get file metadata
        let file_meta = FolderScanner::get_file_metadata(file_path)?;

        // Get image dimensions
        let (width, height) = FolderScanner::get_image_dimensions(file_path)
            .unwrap_or((0, 0));

        let format = FolderScanner::get_format(file_path);

        let file_name = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();

        // Generate thumbnail
        let thumbnail_path = match self.thumb_gen.generate(file_path, &file_hash) {
            Ok(path) => Some(path.to_string_lossy().to_string()),
            Err(e) => {
                warn!("Failed to generate thumbnail for {}: {}", path_str, e);
                None
            }
        };

        // Compute perceptual hash
        let perceptual_hash = match ImageHasher::perceptual_hash(file_path) {
            Ok(hash) => Some(hash),
            Err(e) => {
                warn!("Failed to compute perceptual hash for {}: {}", path_str, e);
                None
            }
        };

        // Create screenshot record
        let screenshot = Screenshot {
            id: 0,
            file_path: path_str,
            file_name,
            folder_id,
            file_size: file_meta.size,
            file_hash,
            width,
            height,
            format,
            created_at: file_meta.created,
            modified_at: file_meta.modified,
            indexed_at: chrono::Utc::now(),
            thumbnail_path,
            perceptual_hash,
            ocr_status: IndexingStatus::Pending,
            embedding_status: IndexingStatus::Pending,
            ocr_text: None,
            ocr_confidence: None,
        };

        let id = self.repo.insert_screenshot(&screenshot)?;
        info!("Indexed: {} (id={})", screenshot.file_name, id);

        Ok(true)
    }

    /// Get current indexing progress
    pub fn get_progress(&self) -> IndexingProgress {
        let mut progress = self.repo.get_indexing_progress().unwrap_or_default();
        progress.is_running = self.is_running.load(Ordering::SeqCst);
        progress.is_paused = self.is_paused.load(Ordering::SeqCst);
        progress.total_discovered = self.total_to_process.load(Ordering::SeqCst);
        progress
    }

    /// Pause indexing
    pub fn pause(&self) {
        self.is_paused.store(true, Ordering::SeqCst);
        info!("Indexing paused");
    }

    /// Resume indexing
    pub fn resume(&self) {
        self.is_paused.store(false, Ordering::SeqCst);
        info!("Indexing resumed");
    }

    /// Stop indexing
    pub fn stop(&self) {
        self.is_running.store(false, Ordering::SeqCst);
        self.is_paused.store(false, Ordering::SeqCst);
        info!("Indexing stopped");
    }

    /// Check if indexing is currently running
    pub fn is_running(&self) -> bool {
        self.is_running.load(Ordering::SeqCst)
    }
}
