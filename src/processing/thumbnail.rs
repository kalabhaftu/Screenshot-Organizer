// Thumbnail generation
use anyhow::Result;
use image::imageops::FilterType;
use std::path::{Path, PathBuf};
use tracing::debug;

/// Generates and manages thumbnails for screenshots
pub struct ThumbnailGenerator {
    thumbnail_dir: PathBuf,
    size: u32,
    quality: u8,
}

impl ThumbnailGenerator {
    pub fn new(thumbnail_dir: &Path, size: u32, quality: u8) -> Result<Self> {
        std::fs::create_dir_all(thumbnail_dir)?;
        Ok(Self {
            thumbnail_dir: thumbnail_dir.to_path_buf(),
            size,
            quality,
        })
    }

    /// Generate a thumbnail for the given image
    pub fn generate(&self, source_path: &Path, file_hash: &str) -> Result<PathBuf> {
        let thumb_filename = format!("{}.jpg", file_hash);
        let thumb_path = self.thumbnail_dir.join(&thumb_filename);

        // Skip if thumbnail already exists
        if thumb_path.exists() {
            return Ok(thumb_path);
        }

        debug!("Generating thumbnail for: {}", source_path.display());

        let img = image::open(source_path)?;
        let thumbnail = img.resize(self.size, self.size, FilterType::Lanczos3);

        // Save as JPEG for consistent small size
        thumbnail.save(&thumb_path)?;

        Ok(thumb_path)
    }

    /// Get the thumbnail path for a given hash (without generating)
    pub fn get_path(&self, file_hash: &str) -> PathBuf {
        self.thumbnail_dir.join(format!("{}.jpg", file_hash))
    }

    /// Delete a specific thumbnail
    pub fn delete(&self, file_hash: &str) -> Result<()> {
        let path = self.get_path(file_hash);
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        Ok(())
    }

    /// Get the thumbnail directory path
    pub fn thumbnail_dir(&self) -> &Path {
        &self.thumbnail_dir
    }
}
