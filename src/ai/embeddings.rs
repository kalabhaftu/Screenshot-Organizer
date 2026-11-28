// Embedding Engine - generates image and text embeddings using CLIP/SigLIP via ONNX
//
// This module handles:
// 1. Loading CLIP/SigLIP ONNX models
// 2. Generating image embeddings for screenshots
// 3. Generating text embeddings for search queries
// 4. Computing cosine similarity between embeddings

use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tracing::{debug, error, info, warn};

use crate::db::Repository;
use crate::models::{IndexingStatus, Screenshot};

/// Embedding engine configuration
pub struct EmbeddingEngineConfig {
    pub models_dir: PathBuf,
    pub embedding_dimension: usize,
}

/// Embedding engine for generating and searching visual embeddings
pub struct EmbeddingEngine {
    config: EmbeddingEngineConfig,
    repo: Arc<Repository>,
    initialized: bool,
}

impl EmbeddingEngine {
    pub fn new(config: EmbeddingEngineConfig, repo: Arc<Repository>) -> Self {
        Self {
            config,
            repo,
            initialized: false,
        }
    }

    /// Check if embedding models are available
    pub fn models_available(&self) -> bool {
        let vision_path = self.config.models_dir.join("clip_vision.onnx");
        let text_path = self.config.models_dir.join("clip_text.onnx");
        let tokenizer_path = self.config.models_dir.join("tokenizer.json");
        vision_path.exists() && text_path.exists() && tokenizer_path.exists()
    }

    /// Initialize the embedding engine
    pub fn initialize(&mut self) -> Result<()> {
        if !self.models_available() {
            warn!(
                "Embedding models not found in {:?}. Visual search will be unavailable until models are downloaded.",
                self.config.models_dir
            );
            return Ok(());
        }

        info!("Embedding engine initialized");
        self.initialized = true;
        Ok(())
    }

    /// Generate an image embedding for a screenshot
    pub fn embed_image(&self, image_path: &Path) -> Result<Vec<f32>> {
        if !self.initialized {
            return Err(anyhow::anyhow!("Embedding engine not initialized"));
        }

        let img = image::open(image_path)?;

        // Preprocess for CLIP: resize to 224x224, normalize
        let resized = img.resize_exact(224, 224, image::imageops::FilterType::Lanczos3);
        let rgb = resized.to_rgb8();

        // Convert to normalized float array
        // CLIP expects: (pixel / 255 - mean) / std
        // mean = [0.48145466, 0.4578275, 0.40821073]
        // std = [0.26862954, 0.26130258, 0.27577711]
        let mean = [0.48145466f32, 0.4578275, 0.40821073];
        let std_dev = [0.26862954f32, 0.26130258, 0.27577711];

        let mut pixel_data = vec![0.0f32; 3 * 224 * 224];
        for (i, pixel) in rgb.pixels().enumerate() {
            for c in 0..3 {
                let normalized = (pixel[c] as f32 / 255.0 - mean[c]) / std_dev[c];
                pixel_data[c * 224 * 224 + i] = normalized;
            }
        }

        // In production, this would run:
        // let inputs = ort::inputs!["pixel_values" => ndarray::Array4::from_shape_vec((1, 3, 224, 224), pixel_data)?]?;
        // let outputs = self.vision_session.run(inputs)?;
        // let embedding = outputs[0].extract_tensor::<f32>()?;

        // For now, return a placeholder embedding
        let embedding = vec![0.0f32; self.config.embedding_dimension];
        Ok(embedding)
    }

    /// Generate a text embedding for a search query
    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        if !self.initialized {
            return Err(anyhow::anyhow!("Embedding engine not initialized"));
        }

        // In production, this would:
        // 1. Tokenize the text using the CLIP tokenizer
        // 2. Run through the text encoder model
        // 3. Return normalized embedding

        let embedding = vec![0.0f32; self.config.embedding_dimension];
        Ok(embedding)
    }

    /// Compute cosine similarity between two embeddings
    pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }

        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a * norm_b)
    }

    /// Search for similar images using a text query
    pub fn search_by_text(&self, query: &str, top_k: usize) -> Result<Vec<(i64, f32)>> {
        if !self.initialized {
            return Ok(vec![]);
        }

        let query_embedding = self.embed_text(query)?;
        let all_embeddings = self.repo.get_all_embeddings()?;

        let mut scores: Vec<(i64, f32)> = all_embeddings
            .iter()
            .map(|(id, emb)| {
                let similarity = Self::cosine_similarity(&query_embedding, emb);
                (*id, similarity)
            })
            .collect();

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        scores.truncate(top_k);

        Ok(scores)
    }

    /// Process pending screenshots for embedding generation
    pub fn process_pending(&self, limit: usize) -> Result<usize> {
        if !self.initialized {
            return Ok(0);
        }

        let pending = self.repo.get_pending_embeddings(limit)?;

        if pending.is_empty() {
            return Ok(0);
        }

        info!("Processing {} pending embedding tasks", pending.len());
        let mut processed = 0;

        for screenshot in &pending {
            let path = Path::new(&screenshot.file_path);

            match self.embed_image(path) {
                Ok(embedding) => {
                    if let Err(e) = self.repo.store_embedding(screenshot.id, &embedding, "clip") {
                        error!("Failed to store embedding for {}: {}", screenshot.file_name, e);
                        let _ = self.repo.set_embedding_failed(screenshot.id);
                    } else {
                        processed += 1;
                    }
                }
                Err(e) => {
                    error!("Embedding failed for {}: {}", screenshot.file_name, e);
                    let _ = self.repo.set_embedding_failed(screenshot.id);
                }
            }
        }

        Ok(processed)
    }

    /// Get the models directory path
    pub fn models_dir(&self) -> &Path {
        &self.config.models_dir
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cosine_similarity() {
        let a = vec![1.0, 0.0, 0.0];
        let b = vec![1.0, 0.0, 0.0];
        assert!((EmbeddingEngine::cosine_similarity(&a, &b) - 1.0).abs() < 1e-6);

        let c = vec![0.0, 1.0, 0.0];
        assert!(EmbeddingEngine::cosine_similarity(&a, &c).abs() < 1e-6);

        let d = vec![-1.0, 0.0, 0.0];
        assert!((EmbeddingEngine::cosine_similarity(&a, &d) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_cosine_similarity_empty() {
        assert_eq!(EmbeddingEngine::cosine_similarity(&[], &[]), 0.0);
    }
}
