//! Core domain models for Screenshot Organizer.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// Represents a managed root folder in the screenshot library.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManagedFolder {
    pub id: i64,
    pub path: String,
    pub added_at: DateTime<Utc>,
    pub last_scanned_at: Option<DateTime<Utc>>,
    pub is_active: bool,
    pub file_count: i64,
}

/// Represents a single indexed screenshot record in SQLite.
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
    pub modified_epoch: Option<i64>,
    pub indexed_at: DateTime<Utc>,
    pub thumbnail_path: Option<String>,
    pub perceptual_hash: Option<String>,
    pub ocr_status: IndexingStatus,
    pub embedding_status: IndexingStatus,
    pub ocr_text: Option<String>,
    pub ocr_confidence: Option<f64>,
    pub ocr_engine: Option<String>,
    pub embedding_model: Option<String>,
    pub last_error: Option<String>,
}

/// Processing status for OCR and visual embedding stages.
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
        match s.trim().to_ascii_lowercase().as_str() {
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
        f.write_str(self.as_str())
    }
}

/// Single OCR recognized line/word region in original image pixel coordinates.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrRegion {
    pub text: String,
    pub confidence: f64,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

/// Complete OCR output for a single image.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OcrResult {
    pub full_text: String,
    pub regions: Vec<OcrRegion>,
    pub average_confidence: f64,
    pub engine_name: String,
}

/// Preferred OCR engine backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum OcrBackend {
    /// Automatically prefer RapidOCR (ONNX) when installed, falling back to Windows OCR on Windows.
    #[default]
    Auto,
    /// RapidOCR / PaddleOCR ONNX pipeline (`rapidocr-core`).
    RapidOcr,
    /// Built-in Windows 10/11 Media OCR (`Windows.Media.Ocr.OcrEngine`).
    WindowsOcr,
}

impl OcrBackend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::RapidOcr => "rapidocr",
            Self::WindowsOcr => "windows_ocr",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "rapidocr" => Self::RapidOcr,
            "windows_ocr" | "windows" => Self::WindowsOcr,
            _ => Self::Auto,
        }
    }
}

/// Sorting mode for gallery & search results.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum SortOrder {
    #[default]
    Relevance,
    Newest,
    Oldest,
    FilenameAsc,
    Largest,
}

impl SortOrder {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Relevance => "relevance",
            Self::Newest => "newest",
            Self::Oldest => "oldest",
            Self::FilenameAsc => "filename",
            Self::Largest => "largest",
        }
    }

    pub fn from_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "newest" => Self::Newest,
            "oldest" => Self::Oldest,
            "filename" | "name" => Self::FilenameAsc,
            "largest" | "size" => Self::Largest,
            _ => Self::Relevance,
        }
    }
}

/// Modular weights controlling hybrid search relevance ranking.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RankingWeights {
    pub exact_ocr_weight: f64,
    pub fts_weight: f64,
    pub fuzzy_weight: f64,
    pub semantic_weight: f64,
    pub filename_weight: f64,
}

impl Default for RankingWeights {
    fn default() -> Self {
        Self {
            exact_ocr_weight: 0.45,
            fts_weight: 0.25,
            fuzzy_weight: 0.12,
            semantic_weight: 0.30,
            filename_weight: 0.15,
        }
    }
}

/// Full search query and combined filter specification.
#[derive(Debug, Clone, Default)]
pub struct SearchQuery {
    pub text: String,
    pub use_semantic: bool,
    pub use_fuzzy: bool,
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
    pub sort_order: SortOrder,
    pub limit: usize,
    pub offset: usize,
}

/// Ranked search result with score breakdown and matched OCR regions.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub screenshot: Screenshot,
    pub exact_ocr_score: f64,
    pub fts_score: f64,
    pub fuzzy_score: f64,
    pub semantic_score: f64,
    pub filename_score: f64,
    pub combined_score: f64,
    pub matched_text: Option<String>,
    pub matched_regions: Vec<OcrRegion>,
}

/// Paginated search output including total matched count and measured latency.
#[derive(Debug, Clone, Default)]
pub struct SearchResponse {
    pub results: Vec<SearchResult>,
    pub total_matches: usize,
    pub elapsed_ms: f64,
    pub used_semantic: bool,
}

/// Live indexing progress and pipeline telemetry.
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
    pub current_stage: String,
    pub processed_in_run: usize,
    pub rate_per_sec: f64,
    pub estimated_remaining_secs: Option<f64>,
    pub recent_errors: Vec<(String, String)>,
}

/// Group of visually identical or near-identical screenshots.
#[derive(Debug, Clone)]
pub struct DuplicateGroup {
    pub group_id: usize,
    pub hash: String,
    pub similarity: f64,
    pub is_exact_file_duplicate: bool,
    pub screenshots: Vec<Screenshot>,
}

/// Identifier for downloadable local AI models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LocalModelId {
    RapidOcrPpOcrV4En,
    RapidOcrPpOcrV6Small,
    ClipVitB32Quantized,
}

impl LocalModelId {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RapidOcrPpOcrV4En => "ppocrv4-en-mobile",
            Self::RapidOcrPpOcrV6Small => "ppocrv6-small",
            Self::ClipVitB32Quantized => "clip-vit-b32-quantized",
        }
    }

    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim() {
            "ppocrv4-en-mobile" => Some(Self::RapidOcrPpOcrV4En),
            "ppocrv6-small" => Some(Self::RapidOcrPpOcrV6Small),
            "clip-vit-b32-quantized" => Some(Self::ClipVitB32Quantized),
            _ => None,
        }
    }
}

/// Local model metadata, storage requirement, and installation state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LocalModelInfo {
    pub id: String,
    pub name: String,
    pub category: String,
    pub description: String,
    pub license_info: String,
    pub storage_bytes: u64,
    pub downloaded_bytes: u64,
    pub is_installed: bool,
    pub is_downloading: bool,
    pub install_dir: String,
    pub status_message: String,
}

/// Persistent desktop window geometry and state.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct WindowState {
    pub width: f32,
    pub height: f32,
    pub x: Option<i32>,
    pub y: Option<i32>,
    pub maximized: bool,
}

impl Default for WindowState {
    fn default() -> Self {
        Self {
            width: 1024.0,
            height: 680.0,
            x: None,
            y: None,
            maximized: false,
        }
    }
}

/// Persistent user application configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub thumbnail_size: u32,
    pub thumbnail_quality: u8,
    pub max_concurrent_indexing: usize,
    pub ocr_enabled: bool,
    pub ocr_backend: OcrBackend,
    pub ocr_model_set: String,
    pub embedding_enabled: bool,
    pub file_watch_enabled: bool,
    pub ranking_weights: RankingWeights,
    pub dark_mode: bool,
    pub embedding_dimension: usize,
    pub duplicate_hamming_threshold: u32,
    pub window_state: WindowState,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            thumbnail_size: 280,
            thumbnail_quality: 85,
            max_concurrent_indexing: 4,
            ocr_enabled: true,
            ocr_backend: OcrBackend::Auto,
            ocr_model_set: "ppocrv4-en-mobile".to_string(),
            embedding_enabled: true,
            file_watch_enabled: true,
            ranking_weights: RankingWeights::default(),
            dark_mode: true,
            embedding_dimension: 512,
            duplicate_hamming_threshold: 18,
            window_state: WindowState::default(),
        }
    }
}
