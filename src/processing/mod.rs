// Image processing module - scanning, thumbnails, hashing, metadata
pub mod scanner;
pub mod thumbnail;
pub mod hasher;

pub use scanner::FolderScanner;
pub use thumbnail::ThumbnailGenerator;
pub use hasher::ImageHasher;
