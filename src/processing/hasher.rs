// Image hashing - SHA256 for content identity, perceptual hash for similarity
use anyhow::Result;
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
        let mut buffer = [0u8; 8192];

        loop {
            let bytes_read = file.read(&mut buffer)?;
            if bytes_read == 0 {
                break;
            }
            hasher.update(&buffer[..bytes_read]);
        }

        Ok(hex::encode(hasher.finalize()))
    }

    /// Compute perceptual hash of an image for duplicate detection
    pub fn perceptual_hash(path: &Path) -> Result<String> {
        let img = image::open(path)?;
        let hasher = image_hasher::HasherConfig::new()
            .hash_size(16, 16)
            .hash_alg(image_hasher::HashAlg::DoubleGradient)
            .to_hasher();

        let hash = hasher.hash_image(&img);
        Ok(hash.to_base64())
    }

    /// Compute Hamming distance between two perceptual hashes
    pub fn hamming_distance(hash1: &str, hash2: &str) -> Result<u32> {
        let h1 = image_hasher::ImageHash::<Vec<u8>>::from_base64(hash1)
            .map_err(|e| anyhow::anyhow!("Invalid hash: {}", e))?;
        let h2 = image_hasher::ImageHash::<Vec<u8>>::from_base64(hash2)
            .map_err(|e| anyhow::anyhow!("Invalid hash: {}", e))?;

        Ok(h1.dist(&h2))
    }

    /// Check if two images are likely duplicates based on perceptual hash distance
    pub fn are_duplicates(hash1: &str, hash2: &str, threshold: u32) -> Result<bool> {
        let distance = Self::hamming_distance(hash1, hash2)?;
        Ok(distance <= threshold)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_consistency() {
        // Create a temp file
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.txt");
        std::fs::write(&path, b"hello world").unwrap();

        let hash1 = ImageHasher::sha256_file(&path).unwrap();
        let hash2 = ImageHasher::sha256_file(&path).unwrap();
        assert_eq!(hash1, hash2);
    }
}
