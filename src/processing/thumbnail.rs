//! Cached thumbnail generator that avoids decoding full-resolution screenshots during browsing.

use anyhow::{Context, Result};
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{DynamicImage, ImageReader};
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use tracing::debug;

/// Generates and caches JPEG thumbnails keyed by content hash.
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
            size: size.max(64),
            quality: quality.clamp(30, 98),
        })
    }

    /// Generate a thumbnail from `source_path` (or return existing cached thumbnail).
    pub fn generate(&self, source_path: &Path, file_hash: &str) -> Result<PathBuf> {
        let thumb_path = self.get_path(file_hash);
        if thumb_path.exists() {
            return Ok(thumb_path);
        }

        let img = ImageReader::open(source_path)
            .with_context(|| format!("Failed to open image {}", source_path.display()))?
            .with_guessed_format()
            .context("Failed to detect image format")?
            .decode()
            .with_context(|| format!("Failed to decode image {}", source_path.display()))?;

        self.generate_from_image(&img, file_hash)
    }

    /// Generate a thumbnail directly from an already-decoded `DynamicImage`.
    pub fn generate_from_image(&self, img: &DynamicImage, file_hash: &str) -> Result<PathBuf> {
        let thumb_path = self.get_path(file_hash);
        if thumb_path.exists() {
            return Ok(thumb_path);
        }

        debug!("Generating thumbnail {}x{} for hash {}", self.size, self.size, file_hash);

        let thumbnail = if img.width() > self.size || img.height() > self.size {
            img.resize(self.size, self.size, FilterType::Triangle)
        } else {
            img.clone()
        };

        // Composite onto near-black background so transparent PNGs render cleanly as JPEG
        let rgb = Self::flatten_to_rgb8(&thumbnail);

        let tmp_path = self.thumbnail_dir.join(format!("{}.tmp.jpg", file_hash));
        {
            let file = File::create(&tmp_path)?;
            let writer = BufWriter::new(file);
            let mut encoder = JpegEncoder::new_with_quality(writer, self.quality);
            encoder.encode_image(&rgb)?;
        }
        std::fs::rename(&tmp_path, &thumb_path)?;

        Ok(thumb_path)
    }

    fn flatten_to_rgb8(img: &DynamicImage) -> image::RgbImage {
        let rgba = img.to_rgba8();
        let (w, h) = rgba.dimensions();
        let mut rgb = image::RgbImage::new(w, h);
        for (x, y, px) in rgba.enumerate_pixels() {
            let a = px[3] as u16;
            if a == 255 {
                rgb.put_pixel(x, y, image::Rgb([px[0], px[1], px[2]]));
            } else {
                // Blend over #0B0B0E surface background
                let bg = [11u16, 11u16, 14u16];
                let r = ((px[0] as u16 * a + bg[0] * (255 - a)) / 255) as u8;
                let g = ((px[1] as u16 * a + bg[1] * (255 - a)) / 255) as u8;
                let b = ((px[2] as u16 * a + bg[2] * (255 - a)) / 255) as u8;
                rgb.put_pixel(x, y, image::Rgb([r, g, b]));
            }
        }
        rgb
    }

    /// Return expected thumbnail path for a file hash.
    pub fn get_path(&self, file_hash: &str) -> PathBuf {
        self.thumbnail_dir.join(format!("{}.jpg", file_hash))
    }

    /// Delete a cached thumbnail if present.
    pub fn delete(&self, file_hash: &str) -> Result<()> {
        let path = self.get_path(file_hash);
        if path.exists() {
            std::fs::remove_file(&path)?;
        }
        Ok(())
    }

    pub fn thumbnail_dir(&self) -> &Path {
        &self.thumbnail_dir
    }
}
