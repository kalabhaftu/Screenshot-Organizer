// Folder scanner - discovers image files recursively
use anyhow::Result;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;
use tracing::{info, warn};

/// Supported image extensions
const SUPPORTED_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"];

/// Scans folders for image files
pub struct FolderScanner;

impl FolderScanner {
    /// Recursively scan a folder for supported image files
    pub fn scan_folder(folder_path: &Path) -> Result<Vec<PathBuf>> {
        let mut images = Vec::new();

        if !folder_path.exists() {
            warn!("Folder does not exist: {}", folder_path.display());
            return Ok(images);
        }

        if !folder_path.is_dir() {
            warn!("Path is not a directory: {}", folder_path.display());
            return Ok(images);
        }

        for entry in WalkDir::new(folder_path)
            .follow_links(false)
            .into_iter()
            .filter_map(|e| e.ok())
        {
            let path = entry.path();

            if !path.is_file() {
                continue;
            }

            if Self::is_supported_image(path) {
                images.push(path.to_path_buf());
            }
        }

        info!("Discovered {} images in {}", images.len(), folder_path.display());
        Ok(images)
    }

    /// Check if a file has a supported image extension
    pub fn is_supported_image(path: &Path) -> bool {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| {
                SUPPORTED_EXTENSIONS.contains(&ext.to_lowercase().as_str())
            })
            .unwrap_or(false)
    }

    /// Get the image format from file extension
    pub fn get_format(path: &Path) -> String {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_lowercase())
            .unwrap_or_else(|| "unknown".to_string())
    }

    /// Get file metadata
    pub fn get_file_metadata(path: &Path) -> Result<FileMetadata> {
        let metadata = std::fs::metadata(path)?;

        let created = metadata.created()
            .ok()
            .map(|t| chrono::DateTime::<chrono::Utc>::from(t));

        let modified = metadata.modified()
            .ok()
            .map(|t| chrono::DateTime::<chrono::Utc>::from(t));

        Ok(FileMetadata {
            size: metadata.len() as i64,
            created,
            modified,
        })
    }

    /// Get image dimensions without fully decoding
    pub fn get_image_dimensions(path: &Path) -> Result<(u32, u32)> {
        let reader = image::ImageReader::open(path)?;
        let dims = reader.into_dimensions()?;
        Ok(dims)
    }
}

/// Basic file metadata
#[derive(Debug)]
pub struct FileMetadata {
    pub size: i64,
    pub created: Option<chrono::DateTime<chrono::Utc>>,
    pub modified: Option<chrono::DateTime<chrono::Utc>>,
}
