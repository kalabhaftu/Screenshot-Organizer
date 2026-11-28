//! Background filesystem watcher for detecting new, modified, and removed screenshots.

use anyhow::Result;
use notify::{Event, EventKind, RecommendedWatcher, RecursiveMode, Watcher};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Mutex};
use tracing::{info, warn};

use crate::processing::FolderScanner;

/// Filesystem change event normalized for the indexing worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchEvent {
    Upsert(PathBuf),
    Remove(PathBuf),
}

/// Manages a recursive OS filesystem watcher across all active managed folders.
pub struct FolderWatcher {
    watcher: Mutex<RecommendedWatcher>,
    watched_roots: Mutex<HashSet<PathBuf>>,
}

impl FolderWatcher {
    /// Start watching filesystem events and sending supported screenshot changes over `tx`.
    pub fn new(tx: mpsc::Sender<WatchEvent>) -> Result<Self> {
        let watcher = notify::recommended_watcher(move |res: notify::Result<Event>| match res {
            Ok(event) => Self::handle_raw_event(event, &tx),
            Err(e) => warn!("File watcher error: {}", e),
        })?;

        Ok(Self {
            watcher: Mutex::new(watcher),
            watched_roots: Mutex::new(HashSet::new()),
        })
    }

    fn handle_raw_event(event: Event, tx: &mpsc::Sender<WatchEvent>) {
        let is_remove = matches!(event.kind, EventKind::Remove(_));
        let is_upsert = matches!(
            event.kind,
            EventKind::Create(_) | EventKind::Modify(_) | EventKind::Any
        );

        if !is_remove && !is_upsert {
            return;
        }

        for path in event.paths {
            if !FolderScanner::is_supported_image(&path) {
                continue;
            }
            if is_remove || !path.exists() {
                let _ = tx.send(WatchEvent::Remove(path));
            } else {
                let _ = tx.send(WatchEvent::Upsert(path));
            }
        }
    }

    /// Synchronize watched root directories to match `folders`.
    pub fn sync_folders(&self, folders: &[PathBuf]) -> Result<()> {
        let desired: HashSet<PathBuf> = folders
            .iter()
            .filter(|p| p.exists() && p.is_dir())
            .cloned()
            .collect();

        let mut watcher = self
            .watcher
            .lock()
            .map_err(|e| anyhow::anyhow!("Watcher lock poisoned: {}", e))?;
        let mut current = self
            .watched_roots
            .lock()
            .map_err(|e| anyhow::anyhow!("Watched roots lock poisoned: {}", e))?;

        let to_remove: Vec<PathBuf> = current.difference(&desired).cloned().collect();
        for path in to_remove {
            if let Err(e) = watcher.unwatch(&path) {
                warn!("Failed to unwatch {}: {}", path.display(), e);
            }
            current.remove(&path);
        }

        let to_add: Vec<PathBuf> = desired.difference(&current).cloned().collect();
        for path in to_add {
            match watcher.watch(&path, RecursiveMode::Recursive) {
                Ok(()) => {
                    info!("Watching folder for live changes: {}", path.display());
                    current.insert(path);
                }
                Err(e) => warn!("Failed to watch {}: {}", path.display(), e),
            }
        }

        Ok(())
    }

    /// Watch a single directory recursively.
    pub fn watch_folder(&self, path: &Path) -> Result<()> {
        if !path.exists() || !path.is_dir() {
            return Ok(());
        }
        let mut watcher = self
            .watcher
            .lock()
            .map_err(|e| anyhow::anyhow!("Watcher lock poisoned: {}", e))?;
        let mut current = self
            .watched_roots
            .lock()
            .map_err(|e| anyhow::anyhow!("Watched roots lock poisoned: {}", e))?;

        if !current.contains(path) {
            watcher.watch(path, RecursiveMode::Recursive)?;
            current.insert(path.to_path_buf());
        }
        Ok(())
    }
}
