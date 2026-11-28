//! Local AI subsystem: model management, local OCR (RapidOCR ONNX + Windows OCR),
//! and CLIP visual/text embeddings via ONNX Runtime.

pub mod embeddings;
pub mod model_manager;
pub mod ocr;

pub use embeddings::EmbeddingEngine;
pub use model_manager::ModelManager;
pub use ocr::OcrEngine;
