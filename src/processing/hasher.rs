// Image hashing - SHA256 for content identity, perceptual hash (dHash) for similarity
use anyhow::Result;
use image::imageops::FilterType;
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::Path;

/// Provides file hashing and perceptual hashing
pub struct ImageHasher;

impl ImageHasher {
    /// Compute SHA256 hash of file contents
    pub fn sha256_file(path: &Path) -> Result<String> {
        let mut file = std::fs::File::open(path)?;
        let mut hasher = Sha256::new();
        let mut buffer = [0u8; 65536];

        loop {
            let bytes_read = file.read(&mut buffer)?;
            if bytes_read == 0 {
                break;
            }
            hasher.update(&buffer[..bytes_read]);
        }

        Ok(hex::encode(hasher.finalize()))
    }

    /// Compute 256-bit perceptual difference hash (horizontal + vertical gradients on 16x16 grid)
    /// Returned as 64 lowercase hex characters (32 bytes = 256 bits).
    pub fn perceptual_hash(path: &Path) -> Result<String> {
        let img = image::open(path)?;
        Ok(Self::perceptual_hash_from_image(&img))
    }

    /// Compute 256-bit perceptual hash from an already decoded DynamicImage
    pub fn perceptual_hash_from_image(img: &image::DynamicImage) -> String {
        // Resize to 17x16 grayscale for 16x16 horizontal gradient bits (256 bits) ->
        // plus 16x17 for vertical? Keep a 256-bit combined gradient (16x8 horizontal + 8x16 vertical = 256 bits)
        // Using 17x17 grayscale gives 16*8=128 horizontal + 8*16=128 vertical = 256 bits total.
        let gray = img.resize_exact(17, 17, FilterType::Triangle).to_luma8();
        let mut bytes = [0u8; 32];
        let mut bit_idx = 0usize;

        // 128 horizontal gradient bits (8 rows sampled evenly across y=0,2,4..14, 16 cols)
        for row_idx in 0..8 {
            let y = (row_idx * 2) as u32;
            for x in 0..16u32 {
                let left = gray.get_pixel(x, y)[0];
                let right = gray.get_pixel(x + 1, y)[0];
                if left > right {
                    bytes[bit_idx / 8] |= 1 << (7 - (bit_idx % 8));
                }
                bit_idx += 1;
            }
        }

        // 128 vertical gradient bits (16 rows, 8 cols sampled evenly across x=0,2,4..14)
        for y in 0..16u32 {
            for col_idx in 0..8 {
                let x = (col_idx * 2) as u32;
                let top = gray.get_pixel(x, y)[0];
                let bottom = gray.get_pixel(x, y + 1)[0];
                if top > bottom {
                    bytes[bit_idx / 8] |= 1 << (7 - (bit_idx % 8));
                }
                bit_idx += 1;
            }
        }

        hex::encode(bytes)
    }

    /// Compute Hamming distance between two hex-encoded perceptual hashes
    pub fn hamming_distance(hash1: &str, hash2: &str) -> Result<u32> {
        let b1 = hex::decode(hash1).map_err(|e| anyhow::anyhow!("Invalid hash1: {}", e))?;
        let b2 = hex::decode(hash2).map_err(|e| anyhow::anyhow!("Invalid hash2: {}", e))?;

        if b1.len() != b2.len() {
            return Err(anyhow::anyhow!("Hash length mismatch: {} vs {}", b1.len(), b2.len()));
        }

        let dist: u32 = b1
            .iter()
            .zip(b2.iter())
            .map(|(a, b)| (a ^ b).count_ones())
            .sum();
        Ok(dist)
    }

    /// Compute similarity in 0.0..=1.0 range from two perceptual hashes
    pub fn similarity(hash1: &str, hash2: &str) -> Result<f64> {
        let b1 = hex::decode(hash1).map_err(|e| anyhow::anyhow!("Invalid hash1: {}", e))?;
        let total_bits = (b1.len() * 8) as f64;
        if total_bits == 0.0 {
            return Ok(0.0);
        }
        let dist = Self::hamming_distance(hash1, hash2)? as f64;
        Ok((1.0 - dist / total_bits).max(0.0))
    }

    /// Check if two images are likely duplicates based on perceptual hash distance
    pub fn are_duplicates(hash1: &str, hash2: &str, threshold: u32) -> Result<bool> {
        let distance = Self::hamming_distance(hash1, hash2)?;
        Ok(distance <= threshold)
    }
}
