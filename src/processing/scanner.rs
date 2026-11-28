//! Recursive image discovery and header-only metadata extraction.

use anyhow::Result;
use chrono::{DateTime, Utc};
use std::path::{Path, PathBuf};
use tracing::{info, warn};
use walkdir::WalkDir;

/// Supported screenshot image extensions.
pub const SUPPORTED_EXTENSIONS: &[&str] = &["png", "jpg", "jpeg", "webp", "bmp", "tiff", "tif"];

/// Basic file system metadata for incremental change detection.
#[derive(Debug, Clone)]
pub struct FileMetadata {
    pub size: i64,
    pub created: Option<DateTime<Utc>>,
    pub modified: Option<DateTime<Utc>>,
    pub modified_epoch: Option<i64>,
}

/// Discovers supported image files without altering originals.
pub struct FolderScanner;

impl FolderScanner {
    /// Recursively scan `folder_path` for supported image files.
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

        for entry in WalkDir::new(folder_path).follow_links(false) {
            let entry = match entry {
                Ok(e) => e,
                Err(e) => {
                    warn!("Skipping unreadable entry in {}: {}", folder_path.display(), e);
                    continue;
                }
            };

            let path = entry.path();
            if path.is_file() && Self::is_supported_image(path) {
                images.push(path.to_path_buf());
            }
        }

        info!(
            "Discovered {} images in {}",
            images.len(),
            folder_path.display()
        );
        Ok(images)
    }

    /// Return `true` if `path` has a supported screenshot extension.
    pub fn is_supported_image(path: &Path) -> bool {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| SUPPORTED_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
            .unwrap_or(false)
    }

    /// Detect actual image format using header sniffing first, falling back to extension.
    pub fn detect_format(path: &Path) -> String {
        if let Ok(reader) = image::ImageReader::open(path) {
            if let Ok(guessed) = reader.with_guessed_format() {
                if let Some(fmt) = guessed.format() {
                    return match fmt {
                        image::ImageFormat::Png => "png".to_string(),
                        image::ImageFormat::Jpeg => "jpg".to_string(),
                        image::ImageFormat::WebP => "webp".to_string(),
                        image::ImageFormat::Bmp => "bmp".to_string(),
                        image::ImageFormat::Tiff => "tiff".to_string(),
                        other => format!("{:?}", other).to_ascii_lowercase(),
                    };
                }
            }
        }
        Self::get_format(path)
    }

    /// Return lowercase extension format string.
    pub fn get_format(path: &Path) -> String {
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase())
            .unwrap_or_else(|| "unknown".to_string())
    }

    /// Read file size and created/modified timestamps without opening file contents.
    pub fn get_file_metadata(path: &Path) -> Result<FileMetadata> {
        let metadata = std::fs::metadata(path)?;
        let created = metadata.created().ok().map(DateTime::<Utc>::from);
        let modified = metadata.modified().ok().map(DateTime::<Utc>::from);
        let modified_epoch = modified.map(|dt| dt.timestamp());

        Ok(FileMetadata {
            size: metadata.len() as i64,
            created,
            modified,
            modified_epoch,
        })
    }

    /// Read `(width, height)` from image headers without decoding pixel buffers.
    pub fn get_image_dimensions(path: &Path) -> Result<(u32, u32)> {
        if let Ok(size) = imagesize::size(path) {
            if size.width > 0 && size.height > 0 {
                return Ok((size.width as u32, size.height as u32));
            }
        }
        let reader = image::ImageReader::open(path)?.with_guessed_format()?;
        let dims = reader.into_dimensions()?;
        Ok(dims)
    }
}
