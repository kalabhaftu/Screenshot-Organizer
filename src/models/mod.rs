// Data models for the application
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Represents a managed folder in the library
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedFolder {
    pub id: i64,
    pub path: String,
    pub added_at: DateTime<Utc>,
    pub last_scanned_at: Option<DateTime<Utc>>,
    pub is_active: bool,
    pub file_count: i64,
}

/// Represents a screenshot in the database
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Screenshot {
    pub id: i64,
    pub file_path: String,
    pub file_name: String,
    pub folder_id: i64,
    pub file_size: i64,
    pub file_hash: String,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub created_at: Option<DateTime<Utc>>,
    pub modified_at: Option<DateTime<Utc>>,
    pub indexed_at: DateTime<Utc>,
    pub thumbnail_path: Option<String>,
    pub perceptual_hash: Option<String>,
    pub ocr_status: IndexingStatus,
    pub embedding_status: IndexingStatus,
    pub ocr_text: Option<String>,
    pub ocr_confidence: Option<f64>,
}

/// Indexing status for OCR and embeddings
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IndexingStatus {
    Pending,
    Processing,
    Completed,
    Failed,
    Skipped,
}

impl IndexingStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Processing => "processing",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s {
            "pending" => Self::Pending,
            "processing" => Self::Processing,
            "completed" => Self::Completed,
            "failed" => Self::Failed,
            "skipped" => Self::Skipped,
            _ => Self::Pending,
        }
    }
}

impl std::fmt::Display for IndexingStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.as_str())
    }
}

/// OCR result for a single text region
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrRegion {
    pub text: String,
    pub confidence: f64,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Complete OCR result for an image
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub full_text: String,
    pub regions: Vec<OcrRegion>,
    pub average_confidence: f64,
}

/// Search query parameters
#[derive(Debug, Clone, Default)]
pub struct SearchQuery {
    pub text: String,
    pub use_semantic: bool,
    pub folder_id: Option<i64>,
    pub format_filter: Option<String>,
    pub date_from: Option<DateTime<Utc>>,
    pub date_to: Option<DateTime<Utc>>,
    pub min_width: Option<u32>,
    pub min_height: Option<u32>,
    pub max_width: Option<u32>,
    pub max_height: Option<u32>,
    pub duplicates_only: bool,
    pub status_filter: Option<IndexingStatus>,
    pub limit: usize,
    pub offset: usize,
}

/// Search result combining multiple signals
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub screenshot: Screenshot,
    pub text_score: f64,
    pub semantic_score: f64,
    pub filename_score: f64,
    pub combined_score: f64,
    pub matched_text: Option<String>,
}

/// Indexing progress statistics
#[derive(Debug, Clone, Default)]
pub struct IndexingProgress {
    pub total_discovered: usize,
    pub total_indexed: usize,
    pub pending_ocr: usize,
    pub pending_embedding: usize,
    pub completed_ocr: usize,
    pub completed_embedding: usize,
    pub failed: usize,
    pub is_running: bool,
    pub is_paused: bool,
    pub current_file: Option<String>,
    pub estimated_remaining_secs: Option<f64>,
}

/// Duplicate group
#[derive(Debug, Clone)]
pub struct DuplicateGroup {
    pub hash: String,
    pub screenshots: Vec<Screenshot>,
}

/// Application configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub thumbnail_size: u32,
    pub thumbnail_quality: u8,
    pub max_concurrent_indexing: usize,
    pub ocr_enabled: bool,
    pub embedding_enabled: bool,
    pub file_watch_enabled: bool,
    pub search_text_weight: f64,
    pub search_semantic_weight: f64,
    pub search_filename_weight: f64,
    pub dark_mode: bool,
    pub embedding_dimension: usize,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            thumbnail_size: 256,
            thumbnail_quality: 85,
            max_concurrent_indexing: 4,
            ocr_enabled: true,
            embedding_enabled: true,
            file_watch_enabled: true,
            search_text_weight: 0.5,
            search_semantic_weight: 0.35,
            search_filename_weight: 0.15,
            dark_mode: true,
            embedding_dimension: 512,
        }
    }
}
