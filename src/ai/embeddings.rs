//! Real local visual & text embedding engine using CLIP ViT-B/32 ONNX via `ort` + `tokenizers`.
//!
//! Generates 512-dimensional L2-normalized image and text embeddings locally,
//! caches embeddings in RAM & SQLite, and executes sub-millisecond cosine similarity search.

use anyhow::{bail, Context, Result};
use image::imageops::FilterType;
use image::{DynamicImage, ImageReader};
use ndarray::{Array2, Array4};
use ort::environment::Environment;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use tokenizers::Tokenizer;
use tracing::{debug, error, info, warn};

use crate::db::Repository;

const CLIP_IMAGE_SIZE: u32 = 224;
const CLIP_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const CLIP_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];
const CLIP_MAX_SEQ_LEN: usize = 77;
const CLIP_BOS_TOKEN_ID: i64 = 49406;
const CLIP_EOS_TOKEN_ID: i64 = 49407;

static ORT_ENV: OnceLock<std::result::Result<Environment, String>> = OnceLock::new();

fn shared_ort_env() -> Result<Environment> {
    let res = ORT_ENV.get_or_init(|| {
        ort::init()
            .with_name("screenshot-organizer")
            .with_telemetry(false)
            .build()
            .map_err(|e| e.to_string())
    });
    match res {
        Ok(env) => Ok(env.clone()),
        Err(msg) => bail!("Failed to initialize ONNX Runtime environment: {}", msg),
    }
}

/// Configuration for the CLIP/SigLIP ONNX embedding engine.
#[derive(Debug, Clone)]
pub struct EmbeddingEngineConfig {
    pub models_dir: PathBuf,
    pub embedding_dimension: usize,
}

struct LoadedClip {
    vision_session: Session,
    text_session: Session,
    tokenizer: Tokenizer,
    vision_input_name: String,
    vision_output_name: String,
    text_has_attention_mask: bool,
    text_output_name: String,
    model_name: String,
}

/// Local visual embedding engine with lazy ONNX session reuse and in-memory vector cache.
pub struct EmbeddingEngine {
    config: EmbeddingEngineConfig,
    repo: Arc<Repository>,
    runtime: Mutex<Option<LoadedClip>>,
    vector_cache: RwLock<HashMap<i64, Vec<f32>>>,
}

impl EmbeddingEngine {
    pub fn new(config: EmbeddingEngineConfig, repo: Arc<Repository>) -> Self {
        Self {
            config,
            repo,
            runtime: Mutex::new(None),
            vector_cache: RwLock::new(HashMap::new()),
        }
    }

    fn resolve_model_files(&self) -> Option<(PathBuf, PathBuf, PathBuf, String)> {
        let dir = &self.config.models_dir;
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            return None;
        }

        let vision_candidates = [
            "vision_model_quantized.onnx",
            "vision_model_int8.onnx",
            "vision_model.onnx",
            "clip_vision.onnx",
        ];
        let text_candidates = [
            "text_model_quantized.onnx",
            "text_model_int8.onnx",
            "text_model.onnx",
            "clip_text.onnx",
        ];

        let vision_path = vision_candidates
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists() && p.metadata().map(|m| m.len() > 0).unwrap_or(false))?;
        let text_path = text_candidates
            .iter()
            .map(|f| dir.join(f))
            .find(|p| p.exists() && p.metadata().map(|m| m.len() > 0).unwrap_or(false))?;

        let label = if vision_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.contains("quantized") || n.contains("int8"))
        {
            "clip-vit-base-patch32-quantized".to_string()
        } else {
            "clip-vit-base-patch32".to_string()
        };

        Some((vision_path, text_path, tokenizer_path, label))
    }

    /// Check if CLIP/SigLIP ONNX models are present on disk.
    pub fn models_available(&self) -> bool {
        self.resolve_model_files().is_some()
    }

    /// Return `true` when ONNX Runtime models are loaded and ready for inference.
    pub fn is_ready(&self) -> bool {
        self.runtime
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false)
    }

    pub fn model_name(&self) -> &str {
        "clip-vit-base-patch32-quantized"
    }

    /// Initialize ONNX sessions and tokenizer from locally installed model files.
    pub fn initialize(&mut self) -> Result<()> {
        let Some((vision_path, text_path, tokenizer_path, model_name)) = self.resolve_model_files()
        else {
            if let Ok(mut g) = self.runtime.lock() {
                *g = None;
            }
            debug!(
                "CLIP ONNX models not present in {:?}; visual embeddings disabled until user downloads them.",
                self.config.models_dir
            );
            return Ok(());
        };

        let env = shared_ort_env()?;
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(1, 4))
            .unwrap_or(2);

        let vision_session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .commit_from_file(&vision_path)
            .map_err(|e| anyhow::anyhow!(e.to_string()))
            .with_context(|| format!("Failed to load vision model {}", vision_path.display()))?;

        let text_session = Session::builder(&env)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .with_intra_threads(threads)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?
            .commit_from_file(&text_path)
            .map_err(|e| anyhow::anyhow!(e.to_string()))
            .with_context(|| format!("Failed to load text model {}", text_path.display()))?;

        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer {:?}: {}", tokenizer_path, e))?;

        let vision_input_name = vision_session
            .inputs()
            .first()
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "pixel_values".to_string());

        let vision_output_name = vision_session
            .outputs()
            .iter()
            .find(|o| o.name() == "image_embeds" || o.name() == "pooler_output")
            .or_else(|| vision_session.outputs().first())
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "image_embeds".to_string());

        let text_has_attention_mask = text_session
            .inputs()
            .iter()
            .any(|o| o.name() == "attention_mask");

        let text_output_name = text_session
            .outputs()
            .iter()
            .find(|o| o.name() == "text_embeds" || o.name() == "pooler_output")
            .or_else(|| text_session.outputs().first())
            .map(|o| o.name().to_string())
            .unwrap_or_else(|| "text_embeds".to_string());

        info!(
            "Initialized CLIP ONNX engine ({}): vision_out={}, text_out={}, attention_mask={}",
            model_name, vision_output_name, text_output_name, text_has_attention_mask
        );

        let mut guard = self.runtime.lock().unwrap_or_else(|p| p.into_inner());
        *guard = Some(LoadedClip {
            vision_session,
            text_session,
            tokenizer,
            vision_input_name,
            vision_output_name,
            text_has_attention_mask,
            text_output_name,
            model_name,
        });

        Ok(())
    }

    /// Warm the in-memory vector cache from SQLite at startup or after removals.
    pub fn load_cache_from_db(&self) -> Result<usize> {
        let all = self.repo.get_all_embeddings()?;
        let count = all.len();
        if let Ok(mut cache) = self.vector_cache.write() {
            cache.clear();
            for (id, vec) in all {
                cache.insert(id, Self::l2_normalize(&vec));
            }
        }
        debug!("Loaded {} visual embeddings into RAM cache", count);
        Ok(count)
    }

    /// Insert/update one vector into the in-memory vector cache.
    pub fn cache_embedding(&self, screenshot_id: i64, embedding: Vec<f32>) {
        let norm = Self::l2_normalize(&embedding);
        if let Ok(mut cache) = self.vector_cache.write() {
            cache.insert(screenshot_id, norm);
        }
    }

    /// Preprocess an image according to CLIP `preprocessor_config.json`:
    /// shortest edge 224 (CatmullRom), center crop 224x224, RGB rescale, normalize.
    pub fn preprocess_clip_image(img: &DynamicImage) -> Array4<f32> {
        let (w, h) = (img.width().max(1), img.height().max(1));
        let scale = CLIP_IMAGE_SIZE as f32 / w.min(h) as f32;
        let new_w = ((w as f32 * scale).round() as u32).max(CLIP_IMAGE_SIZE);
        let new_h = ((h as f32 * scale).round() as u32).max(CLIP_IMAGE_SIZE);

        let resized = img.resize_exact(new_w, new_h, FilterType::CatmullRom);
        let crop_x = (new_w.saturating_sub(CLIP_IMAGE_SIZE)) / 2;
        let crop_y = (new_h.saturating_sub(CLIP_IMAGE_SIZE)) / 2;
        let cropped = resized.crop_imm(crop_x, crop_y, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE);
        let rgb = cropped.to_rgb8();

        let side = CLIP_IMAGE_SIZE as usize;
        let plane = side * side;
        let mut data = vec![0.0f32; 3 * plane];

        for y in 0..side {
            for x in 0..side {
                let px = rgb.get_pixel(x as u32, y as u32);
                let idx = y * side + x;
                for c in 0..3 {
                    let v = (px[c] as f32 / 255.0 - CLIP_MEAN[c]) / CLIP_STD[c];
                    data[c * plane + idx] = v;
                }
            }
        }

        Array4::from_shape_vec((1, 3, side, side), data).expect("fixed 1x3x224x224 tensor shape")
    }

    /// Generate an L2-normalized CLIP image embedding for a local screenshot file.
    pub fn embed_image(&self, image_path: &Path) -> Result<Vec<f32>> {
        if !image_path.exists() {
            bail!("Image file not found: {}", image_path.display());
        }

        let img = ImageReader::open(image_path)
            .with_context(|| format!("Failed to open image {}", image_path.display()))?
            .with_guessed_format()?
            .decode()
            .with_context(|| format!("Failed to decode image {}", image_path.display()))?;

        let pixel_tensor = Self::preprocess_clip_image(&img);

        let mut guard = self.runtime.lock().unwrap_or_else(|p| p.into_inner());
        let Some(ref mut clip) = *guard else {
            bail!("CLIP vision model is not loaded; install it in the Models view");
        };

        let input_name = clip.vision_input_name.clone();
        let output_name = clip.vision_output_name.clone();
        let input_val = TensorRef::from_array_view(&pixel_tensor)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;

        let outputs = clip
            .vision_session
            .run(ort::inputs![input_name.as_str() => input_val])
            .map_err(|e| anyhow::anyhow!("CLIP vision inference failed: {}", e))?;

        let out_val = outputs
            .get(&output_name)
            .unwrap_or(&outputs[0]);
        let (_shape, raw_slice) = out_val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract image embedding: {}", e))?;

        Ok(Self::l2_normalize(raw_slice))
    }

    /// Generate an L2-normalized CLIP text embedding for a natural-language search query.
    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>> {
        let mut guard = self.runtime.lock().unwrap_or_else(|p| p.into_inner());
        let Some(ref mut clip) = *guard else {
            bail!("CLIP text model is not loaded; install it in the Models view");
        };

        let encoding = clip
            .tokenizer
            .encode(text.trim(), true)
            .map_err(|e| anyhow::anyhow!("CLIP tokenization failed: {}", e))?;

        let raw_ids = encoding.get_ids();
        let mut ids = Vec::with_capacity(CLIP_MAX_SEQ_LEN);

        // Ensure BOS/EOS framing even if tokenizer config doesn't inject them
        let has_bos = raw_ids.first().copied() == Some(CLIP_BOS_TOKEN_ID as u32);
        if !has_bos {
            ids.push(CLIP_BOS_TOKEN_ID);
        }
        for &tok in raw_ids {
            if ids.len() >= CLIP_MAX_SEQ_LEN - 1 {
                break;
            }
            ids.push(tok as i64);
        }
        if ids.last().copied() != Some(CLIP_EOS_TOKEN_ID) {
            ids.push(CLIP_EOS_TOKEN_ID);
        }

        let valid_len = ids.len();
        let mut mask = vec![1i64; valid_len];
        while ids.len() < CLIP_MAX_SEQ_LEN {
            ids.push(CLIP_EOS_TOKEN_ID);
            mask.push(0);
        }

        let input_ids = Array2::from_shape_vec((1, CLIP_MAX_SEQ_LEN), ids)?;
        let attention_mask = Array2::from_shape_vec((1, CLIP_MAX_SEQ_LEN), mask)?;

        let output_name = clip.text_output_name.clone();
        let use_mask = clip.text_has_attention_mask;

        let id_val = TensorRef::from_array_view(&input_ids)
            .map_err(|e| anyhow::anyhow!(e.to_string()))?;

        let outputs = if use_mask {
            let mask_val = TensorRef::from_array_view(&attention_mask)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            clip.text_session
                .run(ort::inputs![
                    "input_ids" => id_val,
                    "attention_mask" => mask_val
                ])
                .map_err(|e| anyhow::anyhow!("CLIP text inference failed: {}", e))?
        } else {
            clip.text_session
                .run(ort::inputs!["input_ids" => id_val])
                .map_err(|e| anyhow::anyhow!("CLIP text inference failed: {}", e))?
        };

        let out_val = outputs.get(&output_name).unwrap_or(&outputs[0]);
        let (_shape, raw_slice) = out_val
            .try_extract_tensor::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract text embedding: {}", e))?;

        Ok(Self::l2_normalize(raw_slice))
    }

    /// L2-normalize a vector to unit length.
    pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
        let norm = v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
        if norm <= 1e-12 {
            return v.to_vec();
        }
        let inv = (1.0 / norm) as f32;
        v.iter().map(|x| x * inv).collect()
    }

    /// Compute cosine similarity between two embeddings.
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

    /// Search cached embeddings against a natural-language query in parallel.
    pub fn search_by_text(&self, query: &str, top_k: usize) -> Result<Vec<(i64, f32)>> {
        if !self.is_ready() || query.trim().is_empty() {
            return Ok(Vec::new());
        }

        let query_vec = self.embed_text(query)?;
        let cache = self
            .vector_cache
            .read()
            .map_err(|e| anyhow::anyhow!("Vector cache lock poisoned: {}", e))?;

        if cache.is_empty() {
            return Ok(Vec::new());
        }

        // Fast dot product over pre-normalized unit vectors in RAM
        let mut scores: Vec<(i64, f32)> = cache
            .par_iter()
            .filter_map(|(&id, vec)| {
                if vec.len() != query_vec.len() {
                    return None;
                }
                let dot: f32 = query_vec.iter().zip(vec.iter()).map(|(a, b)| a * b).sum();
                Some((id, dot))
            })
            .collect();

        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(top_k);
        Ok(scores)
    }

    /// Generate embeddings for up to `limit` pending screenshots in SQLite.
    pub fn process_pending(&self, limit: usize) -> Result<usize> {
        if !self.is_ready() {
            return Ok(0);
        }

        let pending = self.repo.get_pending_embeddings(limit)?;
        if pending.is_empty() {
            return Ok(0);
        }

        let model_label = {
            let guard = self.runtime.lock().unwrap_or_else(|p| p.into_inner());
            guard
                .as_ref()
                .map(|c| c.model_name.clone())
                .unwrap_or_else(|| self.model_name().to_string())
        };

        let mut processed = 0usize;
        for ss in &pending {
            let _ = self.repo.set_embedding_processing(ss.id);
            match self.embed_image(Path::new(&ss.file_path)) {
                Ok(vec) => {
                    if let Err(e) = self.repo.store_embedding(ss.id, &vec, &model_label) {
                        error!("Failed to store embedding for {}: {}", ss.file_name, e);
                        let _ = self
                            .repo
                            .set_embedding_failed_with_reason(ss.id, &e.to_string());
                    } else {
                        self.cache_embedding(ss.id, vec);
                        processed += 1;
                    }
                }
                Err(e) => {
                    warn!("Embedding failed for {}: {}", ss.file_name, e);
                    let _ = self
                        .repo
                        .set_embedding_failed_with_reason(ss.id, &e.to_string());
                }
            }
        }

        Ok(processed)
    }

    pub fn models_dir(&self) -> &Path {
        &self.config.models_dir
    }
}
