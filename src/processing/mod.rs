//! Processing subsystem: folder scanning, thumbnail caching, perceptual/SHA hashing, and file watching.

pub mod hasher;
pub mod scanner;
pub mod thumbnail;
pub mod watcher;

pub use hasher::ImageHasher;
pub use scanner::{FileMetadata, FolderScanner};
pub use thumbnail::ThumbnailGenerator;
pub use watcher::{FolderWatcher, WatchEvent};
