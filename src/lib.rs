//! Screenshot Organizer core library.
//!
//! Decouples database persistence, file scanning, thumbnail generation,
//! perceptual hashing, local OCR, local CLIP visual embeddings, hybrid
//! search ranking, file watching, and service orchestration from the Slint
//! desktop host.

pub mod ai;
pub mod db;
pub mod indexing;
pub mod models;
pub mod processing;
pub mod search;
pub mod services;
pub mod utils;
