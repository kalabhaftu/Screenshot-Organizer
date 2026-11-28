//! High-level application service coordinating database, indexing, OCR, CLIP embeddings,
//! hybrid search, duplicate clustering, file watching, and local model management.

use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use tracing::{error, info, warn};

use crate::ai::embeddings::{EmbeddingEngine, EmbeddingEngineConfig};
use crate::ai::model_manager::ModelManager;
use crate::ai::ocr::{OcrEngine, OcrEngineConfig};
use crate::db::Repository;
use crate::indexing::engine::{IndexingEngine, ScanSummary};
use crate::models::{
    AppConfig, DuplicateGroup, IndexingProgress, LocalModelId, LocalModelInfo, ManagedFolder,
    OcrRegion, Screenshot, SearchQuery, SearchResponse,
};
use crate::processing::{FolderWatcher, ImageHasher, ThumbnailGenerator, WatchEvent};
use crate::search::SearchEngine;

/// Coordinates all headless subsystems for Screenshot Organizer.
pub struct AppService {
    repo: Arc<Repository>,
    indexing: IndexingEngine,
    search: SearchEngine,
    ocr: OcrEngine,
    embeddings: EmbeddingEngine,
    model_manager: Arc<ModelManager>,
    thumb_gen: Arc<ThumbnailGenerator>,
    watcher: Option<FolderWatcher>,
    config: Mutex<AppConfig>,
    data_dir: PathBuf,
}

impl AppService {
    /// Initialize database, thumbnail cache, model manager, OCR & CLIP engines, and crash recovery.
    pub fn new(data_dir: &Path) -> Result<Self> {
        let db_path = data_dir.join("screenshots.db");
        let thumbnails_dir = data_dir.join("thumbnails");
        let models_dir = data_dir.join("models");

        std::fs::create_dir_all(&thumbnails_dir)?;
        std::fs::create_dir_all(&models_dir)?;

        let repo = Arc::new(Repository::open(&db_path)?);

        // Crash recovery: reset any rows left in 'processing' from an interrupted run
        match repo.reset_interrupted_jobs() {
            Ok(n) if n > 0 => info!("Recovered {} interrupted indexing jobs on startup", n),
            Ok(_) => {}
            Err(e) => warn!("Failed to recover interrupted jobs: {}", e),
        }

        let config = repo.load_config();
        let thumb_gen = Arc::new(ThumbnailGenerator::new(
            &thumbnails_dir,
            config.thumbnail_size,
            config.thumbnail_quality,
        )?);

        let model_manager = Arc::new(ModelManager::new(&models_dir)?);
        let indexing = IndexingEngine::new(Arc::clone(&repo), Arc::clone(&thumb_gen), config.clone());
        let search = SearchEngine::new(Arc::clone(&repo), config.ranking_weights);

        let mut ocr = OcrEngine::new(
            OcrEngineConfig {
                models_dir: model_manager.ocr_model_dir(&config.ocr_model_set),
                model_set: config.ocr_model_set.clone(),
                backend: config.ocr_backend,
            },
            Arc::clone(&repo),
        );
        if let Err(e) = ocr.initialize() {
            warn!("OCR initialization warning: {}", e);
        }

        let mut embeddings = EmbeddingEngine::new(
            EmbeddingEngineConfig {
                models_dir: model_manager.clip_model_dir(),
                embedding_dimension: config.embedding_dimension,
            },
            Arc::clone(&repo),
        );
        if let Err(e) = embeddings.initialize() {
            warn!("Embedding engine initialization warning: {}", e);
        }
        if let Err(e) = embeddings.load_cache_from_db() {
            warn!("Failed to warm embedding cache: {}", e);
        }

        Ok(Self {
            repo,
            indexing,
            search,
            ocr,
            embeddings,
            model_manager,
            thumb_gen,
            watcher: None,
            config: Mutex::new(config),
            data_dir: data_dir.to_path_buf(),
        })
    }

    /// Create an in-memory `AppService` backed by a temporary directory (for automated testing).
    pub fn new_for_test(temp_data_dir: &Path) -> Result<Self> {
        Self::new(temp_data_dir)
    }

    /// Start filesystem watching across all active folders, delivering events over `tx`.
    pub fn start_watcher(&mut self, tx: mpsc::Sender<WatchEvent>) -> Result<()> {
        let watcher = FolderWatcher::new(tx)?;
        let folders = self.repo.get_folders()?;
        let paths: Vec<PathBuf> = folders
            .into_iter()
            .filter(|f| f.is_active)
            .map(|f| PathBuf::from(f.path))
            .collect();
        watcher.sync_folders(&paths)?;
        self.watcher = Some(watcher);
        Ok(())
    }

    /// Resynchronize watched directories with current managed folders.
    pub fn sync_watcher(&self) {
        if let Some(ref w) = self.watcher {
            if let Ok(folders) = self.repo.get_folders() {
                let paths: Vec<PathBuf> = folders
                    .into_iter()
                    .filter(|f| f.is_active)
                    .map(|f| PathBuf::from(f.path))
                    .collect();
                let _ = w.sync_folders(&paths);
            }
        }
    }

    // ==================== Folder Management ====================

    pub fn add_folder(&self, path: &str) -> Result<ManagedFolder> {
        info!("Adding managed folder: {}", path);
        let folder = self.repo.add_folder(path)?;
        self.sync_watcher();
        Ok(folder)
    }

    /// Remove folder from library index without deleting any original files on disk.
    pub fn remove_folder(&self, folder_id: i64) -> Result<()> {
        info!("Removing folder {} from index (originals untouched)", folder_id);
        self.repo.remove_folder(folder_id)?;
        let _ = self.embeddings.load_cache_from_db();
        self.sync_watcher();
        Ok(())
    }

    pub fn get_folders(&self) -> Result<Vec<ManagedFolder>> {
        self.repo.get_folders()
    }

    // ==================== Indexing & Background Processing ====================

    pub fn index_folder(&self, folder_path: &str, folder_id: i64) -> Result<ScanSummary> {
        self.indexing
            .scan_and_index_folder(Path::new(folder_path), folder_id)
    }

    pub fn index_all_folders(&self) -> Result<ScanSummary> {
        let folders = self.repo.get_folders()?;
        let mut total = ScanSummary::default();

        for folder in &folders {
            if folder.is_active {
                match self.index_folder(&folder.path, folder.id) {
                    Ok(s) => {
                        total.discovered += s.discovered;
                        total.added_or_updated += s.added_or_updated;
                        total.skipped_unchanged += s.skipped_unchanged;
                        total.removed_missing += s.removed_missing;
                        total.failed += s.failed;
                    }
                    Err(e) => error!("Failed to scan folder {}: {}", folder.path, e),
                }
            }
        }

        Ok(total)
    }

    /// Process pending OCR and CLIP embedding queues.
    pub fn process_ai_queues(&self, batch_limit: usize) -> Result<(usize, usize)> {
        self.indexing
            .process_ai_queues(&self.ocr, &self.embeddings, batch_limit)
    }

    /// Handle a single filesystem watch event incrementally.
    pub fn handle_watch_event(&self, event: WatchEvent) -> Result<bool> {
        match event {
            WatchEvent::Remove(path) => {
                let p = path.to_string_lossy().to_string();
                let deleted = self.repo.delete_by_path(&p)?;
                if deleted > 0 {
                    let _ = self.embeddings.load_cache_from_db();
                }
                Ok(deleted > 0)
            }
            WatchEvent::Upsert(path) => {
                let folders = self.repo.get_folders()?;
                // Match longest ancestor folder path
                let mut matched_folder: Option<ManagedFolder> = None;
                for f in folders {
                    if path.starts_with(Path::new(&f.path)) {
                        if matched_folder
                            .as_ref()
                            .is_none_or(|prev| f.path.len() > prev.path.len())
                        {
                            matched_folder = Some(f);
                        }
                    }
                }
                if let Some(folder) = matched_folder {
                    self.indexing.upsert_single_file(&path, folder.id)
                } else {
                    Ok(false)
                }
            }
        }
    }

    pub fn retry_failed_jobs(&self) -> Result<usize> {
        self.repo.retry_failed_jobs()
    }

    pub fn reindex_all_ocr(&self) -> Result<usize> {
        self.repo.reset_all_ocr()
    }

    pub fn process_ocr_batch(&self, limit: usize) -> Result<usize> {
        self.ocr.process_pending(limit)
    }

    pub fn process_embeddings_batch(&self, limit: usize) -> Result<usize> {
        self.embeddings.process_pending(limit)
    }

    pub fn pause_indexing(&self) {
        self.indexing.pause();
    }

    pub fn resume_indexing(&self) {
        self.indexing.resume();
    }

    pub fn stop_indexing(&self) {
        self.indexing.stop();
    }

    pub fn is_indexing(&self) -> bool {
        self.indexing.is_running()
    }

    pub fn get_progress(&self) -> IndexingProgress {
        self.indexing.get_progress()
    }

    pub fn cleanup_missing(&self) -> Result<usize> {
        let removed = self.repo.remove_missing_files()?;
        if removed > 0 {
            let _ = self.embeddings.load_cache_from_db();
        }
        Ok(removed)
    }

    // ==================== Search & Retrieval ====================

    pub fn search(&self, query: &SearchQuery) -> Result<SearchResponse> {
        self.search.search(query, Some(&self.embeddings))
    }

    pub fn get_screenshot(&self, id: i64) -> Result<Option<Screenshot>> {
        self.repo.get_screenshot(id)
    }

    pub fn get_screenshots(
        &self,
        folder_id: Option<i64>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Screenshot>> {
        self.repo.get_screenshots(folder_id, limit, offset)
    }

    pub fn get_total_count(&self) -> Result<i64> {
        self.repo.get_total_count()
    }

    pub fn get_ocr_regions(&self, screenshot_id: i64) -> Result<Vec<OcrRegion>> {
        self.repo.get_ocr_regions(screenshot_id)
    }

    // ==================== Duplicate Detection ====================

    /// Cluster exact file-hash duplicates and near-identical perceptual-hash duplicates.
    pub fn find_duplicates(&self) -> Result<Vec<DuplicateGroup>> {
        let all = self.repo.get_all_for_duplicate_scan()?;
        let threshold = self
            .config
            .lock()
            .map(|c| c.duplicate_hamming_threshold)
            .unwrap_or(18);

        let mut groups: Vec<DuplicateGroup> = Vec::new();
        let mut assigned_ids = std::collections::HashSet::new();
        let mut next_group_id = 1usize;

        // 1. Exact SHA-256 content duplicates (100% identical files)
        let mut by_sha: HashMap<&str, Vec<&Screenshot>> = HashMap::new();
        for ss in &all {
            by_sha.entry(&ss.file_hash).or_default().push(ss);
        }
        for (sha, list) in by_sha {
            if list.len() > 1 {
                for ss in &list {
                    assigned_ids.insert(ss.id);
                }
                groups.push(DuplicateGroup {
                    group_id: next_group_id,
                    hash: sha.to_string(),
                    similarity: 1.0,
                    is_exact_file_duplicate: true,
                    screenshots: list.into_iter().cloned().collect(),
                });
                next_group_id += 1;
            }
        }

        // 2. Near-identical perceptual hash clustering for remaining screenshots
        let remaining: Vec<&Screenshot> = all
            .iter()
            .filter(|s| !assigned_ids.contains(&s.id) && s.perceptual_hash.is_some())
            .collect();

        let mut visited = vec![false; remaining.len()];
        for i in 0..remaining.len() {
            if visited[i] {
                continue;
            }
            let hi = remaining[i].perceptual_hash.as_deref().unwrap_or("");
            let mut cluster = vec![remaining[i].clone()];
            let mut min_sim = 1.0f64;

            for j in (i + 1)..remaining.len() {
                if visited[j] {
                    continue;
                }
                let hj = remaining[j].perceptual_hash.as_deref().unwrap_or("");
                if let Ok(dist) = ImageHasher::hamming_distance(hi, hj) {
                    if dist <= threshold {
                        visited[j] = true;
                        let sim = ImageHasher::similarity(hi, hj).unwrap_or(0.95);
                        if sim < min_sim {
                            min_sim = sim;
                        }
                        cluster.push(remaining[j].clone());
                    }
                }
            }

            if cluster.len() > 1 {
                visited[i] = true;
                groups.push(DuplicateGroup {
                    group_id: next_group_id,
                    hash: hi.to_string(),
                    similarity: min_sim,
                    is_exact_file_duplicate: false,
                    screenshots: cluster,
                });
                next_group_id += 1;
            }
        }

        groups.sort_by(|a, b| {
            b.is_exact_file_duplicate
                .cmp(&a.is_exact_file_duplicate)
                .then_with(|| b.screenshots.len().cmp(&a.screenshots.len()))
        });

        Ok(groups)
    }

    /// Delete a specific duplicate screenshot file ONLY after explicit user confirmation.
    pub fn delete_screenshot_confirmed(&self, screenshot_id: i64, confirmed: bool) -> Result<()> {
        if !confirmed {
            bail!("Deletion refused: explicit user confirmation is required");
        }
        let Some(ss) = self.repo.get_screenshot(screenshot_id)? else {
            return Ok(());
        };
        let path = Path::new(&ss.file_path);
        if path.exists() {
            std::fs::remove_file(path)?;
            info!("User confirmed permanent deletion of {}", ss.file_path);
        }
        self.repo.delete_screenshot(screenshot_id)?;
        let _ = self.embeddings.load_cache_from_db();
        Ok(())
    }

    // ==================== Settings & Model Management ====================

    pub fn config(&self) -> AppConfig {
        self.config
            .lock()
            .map(|c| c.clone())
            .unwrap_or_default()
    }

    pub fn update_config(&mut self, new_config: AppConfig) -> Result<()> {
        self.repo.save_config(&new_config)?;
        self.search.update_weights(new_config.ranking_weights);
        self.indexing.update_config(new_config.clone());
        self.ocr.reconfigure(
            OcrEngineConfig {
                models_dir: self.model_manager.ocr_model_dir(&new_config.ocr_model_set),
                model_set: new_config.ocr_model_set.clone(),
                backend: new_config.ocr_backend,
            },
        )?;
        if let Ok(mut g) = self.config.lock() {
            *g = new_config;
        }
        Ok(())
    }

    pub fn reload_ai_models(&mut self) -> Result<()> {
        let cfg = self.config();
        self.ocr.reconfigure(OcrEngineConfig {
            models_dir: self.model_manager.ocr_model_dir(&cfg.ocr_model_set),
            model_set: cfg.ocr_model_set.clone(),
            backend: cfg.ocr_backend,
        })?;
        self.embeddings.initialize()?;
        self.embeddings.load_cache_from_db()?;
        Ok(())
    }

    pub fn list_models(&self) -> Vec<LocalModelInfo> {
        self.model_manager.list_models()
    }

    pub fn model_manager(&self) -> Arc<ModelManager> {
        Arc::clone(&self.model_manager)
    }

    pub fn delete_local_model(&mut self, id: LocalModelId) -> Result<()> {
        self.model_manager.delete_model(id)?;
        self.reload_ai_models()
    }

    pub fn ocr_available(&self) -> bool {
        self.ocr.is_available()
    }

    pub fn ocr_engine_label(&self) -> String {
        self.ocr.active_engine_label()
    }

    pub fn embeddings_available(&self) -> bool {
        self.embeddings.is_ready()
    }

    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    pub fn repository(&self) -> Arc<Repository> {
        Arc::clone(&self.repo)
    }

    pub fn thumbnail_generator(&self) -> Arc<ThumbnailGenerator> {
        Arc::clone(&self.thumb_gen)
    }

    pub fn embedding_engine(&self) -> &EmbeddingEngine {
        &self.embeddings
    }
}
