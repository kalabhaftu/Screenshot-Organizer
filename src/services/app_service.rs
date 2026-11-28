// Application service - coordinates all subsystems
use anyhow::Result;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{error, info};

use crate::ai::embeddings::{EmbeddingEngine, EmbeddingEngineConfig};
use crate::ai::ocr::{OcrEngine, OcrEngineConfig};
use crate::db::Repository;
use crate::indexing::IndexingEngine;
use crate::models::{AppConfig, IndexingProgress, ManagedFolder, Screenshot, SearchQuery, SearchResult, DuplicateGroup};
use crate::processing::ThumbnailGenerator;
use crate::search::SearchEngine;

/// Main application service that coordinates all subsystems
pub struct AppService {
    repo: Arc<Repository>,
    indexing: IndexingEngine,
    search: SearchEngine,
    ocr: OcrEngine,
    embeddings: EmbeddingEngine,
    thumb_gen: Arc<ThumbnailGenerator>,
    config: AppConfig,
    data_dir: PathBuf,
}

impl AppService {
    /// Create a new application service
    pub fn new(data_dir: &Path) -> Result<Self> {
        let config = AppConfig::default();

        // Setup directories
        let db_path = data_dir.join("screenshots.db");
        let thumbnails_dir = data_dir.join("thumbnails");
        let models_dir = data_dir.join("models");

        std::fs::create_dir_all(&thumbnails_dir)?;
        std::fs::create_dir_all(&models_dir)?;

        // Initialize repository
        let repo = Arc::new(Repository::open(&db_path)?);

        // Initialize thumbnail generator
        let thumb_gen = Arc::new(ThumbnailGenerator::new(
            &thumbnails_dir,
            config.thumbnail_size,
            config.thumbnail_quality,
        )?);

        // Initialize indexing engine
        let indexing = IndexingEngine::new(
            Arc::clone(&repo),
            Arc::clone(&thumb_gen),
            config.clone(),
        );

        // Initialize search engine
        let search = SearchEngine::new(Arc::clone(&repo), config.clone());

        // Initialize OCR engine
        let ocr = OcrEngine::new(
            OcrEngineConfig {
                models_dir: models_dir.join("ocr"),
                max_batch_size: 10,
            },
            Arc::clone(&repo),
        );

        // Initialize embedding engine
        let embeddings = EmbeddingEngine::new(
            EmbeddingEngineConfig {
                models_dir: models_dir.join("clip"),
                embedding_dimension: config.embedding_dimension,
            },
            Arc::clone(&repo),
        );

        Ok(Self {
            repo,
            indexing,
            search,
            ocr,
            embeddings,
            thumb_gen,
            config,
            data_dir: data_dir.to_path_buf(),
        })
    }

    /// Add a folder to the library
    pub fn add_folder(&self, path: &str) -> Result<ManagedFolder> {
        info!("Adding folder: {}", path);
        self.repo.add_folder(path)
    }

    /// Remove a folder from the library
    pub fn remove_folder(&self, folder_id: i64) -> Result<()> {
        info!("Removing folder: {}", folder_id);
        self.repo.remove_folder(folder_id)
    }

    /// Get all managed folders
    pub fn get_folders(&self) -> Result<Vec<ManagedFolder>> {
        self.repo.get_folders()
    }

    /// Start indexing a specific folder
    pub fn index_folder(&self, folder_path: &str, folder_id: i64) -> Result<usize> {
        let path = Path::new(folder_path);
        self.indexing.scan_and_index_folder(path, folder_id)
    }

    /// Index all active folders
    pub fn index_all_folders(&self) -> Result<usize> {
        let folders = self.repo.get_folders()?;
        let mut total = 0;

        for folder in &folders {
            if folder.is_active {
                match self.index_folder(&folder.path, folder.id) {
                    Ok(count) => total += count,
                    Err(e) => error!("Failed to index folder {}: {}", folder.path, e),
                }
            }
        }

        Ok(total)
    }

    /// Run OCR on pending screenshots
    pub fn process_ocr(&self, limit: usize) -> Result<usize> {
        self.ocr.process_pending(limit)
    }

    /// Run embedding generation on pending screenshots
    pub fn process_embeddings(&self, limit: usize) -> Result<usize> {
        self.embeddings.process_pending(limit)
    }

    /// Execute a search query
    pub fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        self.search.search(query)
    }

    /// Get a screenshot by ID
    pub fn get_screenshot(&self, id: i64) -> Result<Option<Screenshot>> {
        self.repo.get_screenshot(id)
    }

    /// Get all screenshots (paginated)
    pub fn get_screenshots(&self, folder_id: Option<i64>, limit: usize, offset: usize) -> Result<Vec<Screenshot>> {
        self.repo.get_screenshots(folder_id, limit, offset)
    }

    /// Get indexing progress
    pub fn get_progress(&self) -> IndexingProgress {
        self.indexing.get_progress()
    }

    /// Get total screenshot count
    pub fn get_total_count(&self) -> Result<i64> {
        self.repo.get_total_count()
    }

    /// Find duplicate groups
    pub fn find_duplicates(&self) -> Result<Vec<DuplicateGroup>> {
        self.repo.find_duplicates()
    }

    /// Get OCR regions for a screenshot
    pub fn get_ocr_regions(&self, screenshot_id: i64) -> Result<Vec<crate::models::OcrRegion>> {
        self.repo.get_ocr_regions(screenshot_id)
    }

    /// Pause indexing
    pub fn pause_indexing(&self) {
        self.indexing.pause();
    }

    /// Resume indexing
    pub fn resume_indexing(&self) {
        self.indexing.resume();
    }

    /// Stop indexing
    pub fn stop_indexing(&self) {
        self.indexing.stop();
    }

    /// Check if indexing is running
    pub fn is_indexing(&self) -> bool {
        self.indexing.is_running()
    }

    /// Remove screenshots for files that no longer exist
    pub fn cleanup_missing(&self) -> Result<usize> {
        self.repo.remove_missing_files()
    }

    /// Get the data directory
    pub fn data_dir(&self) -> &Path {
        &self.data_dir
    }

    /// Get application config
    pub fn config(&self) -> &AppConfig {
        &self.config
    }

    /// Check if OCR models are available
    pub fn ocr_available(&self) -> bool {
        self.ocr.models_available()
    }

    /// Check if embedding models are available
    pub fn embeddings_available(&self) -> bool {
        self.embeddings.models_available()
    }
}
