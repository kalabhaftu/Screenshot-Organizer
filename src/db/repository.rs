// Database repository - all database operations
use anyhow::{Context, Result};
use rusqlite::{params, Connection, OptionalExtension};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::db::schema;
use crate::models::{
    AppConfig, DuplicateGroup, IndexingProgress, IndexingStatus, ManagedFolder, OcrRegion,
    Screenshot, SearchQuery, SearchResult,
};

/// Thread-safe database repository
pub struct Repository {
    conn: Arc<Mutex<Connection>>,
    db_path: PathBuf,
}

impl Repository {
    /// Open or create the database at the given path
    pub fn open(db_path: &Path) -> Result<Self> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }

        let conn = Connection::open(db_path)?;
        schema::initialize_schema(&conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            db_path: db_path.to_path_buf(),
        })
    }

    /// Open an in-memory database (for testing)
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        schema::initialize_schema(&conn)?;

        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            db_path: PathBuf::from(":memory:"),
        })
    }

    fn with_conn<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T>,
    {
        let conn = self.conn.lock().map_err(|e| anyhow::anyhow!("DB lock poisoned: {}", e))?;
        f(&conn)
    }

    // ==================== Folder Operations ====================

    /// Add a new folder to monitor
    pub fn add_folder(&self, path: &str) -> Result<ManagedFolder> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT OR IGNORE INTO folders (path) VALUES (?1)",
                params![path],
            )?;

            let folder = conn.query_row(
                "SELECT id, path, added_at, last_scanned_at, is_active, file_count FROM folders WHERE path = ?1",
                params![path],
                |row| {
                    Ok(ManagedFolder {
                        id: row.get(0)?,
                        path: row.get(1)?,
                        added_at: row.get::<_, String>(2)?.parse().unwrap_or_default(),
                        last_scanned_at: row.get::<_, Option<String>>(3)?.and_then(|s| s.parse().ok()),
                        is_active: row.get::<_, bool>(4)?,
                        file_count: row.get(5)?,
                    })
                },
            )?;

            Ok(folder)
        })
    }

    /// Get all managed folders
    pub fn get_folders(&self) -> Result<Vec<ManagedFolder>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, path, added_at, last_scanned_at, is_active, file_count FROM folders ORDER BY path"
            )?;

            let folders = stmt.query_map([], |row| {
                Ok(ManagedFolder {
                    id: row.get(0)?,
                    path: row.get(1)?,
                    added_at: row.get::<_, String>(2)?.parse().unwrap_or_default(),
                    last_scanned_at: row.get::<_, Option<String>>(3)?.and_then(|s| s.parse().ok()),
                    is_active: row.get::<_, bool>(4)?,
                    file_count: row.get(5)?,
                })
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(folders)
        })
    }

    /// Remove a folder (cascades to delete screenshots)
    pub fn remove_folder(&self, folder_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute("DELETE FROM folders WHERE id = ?1", params![folder_id])?;
            Ok(())
        })
    }

    /// Update folder scan timestamp and file count
    pub fn update_folder_scan(&self, folder_id: i64, file_count: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE folders SET last_scanned_at = datetime('now'), file_count = ?2 WHERE id = ?1",
                params![folder_id, file_count],
            )?;
            Ok(())
        })
    }

    // ==================== Screenshot Operations ====================

    /// Insert a new screenshot record
    pub fn insert_screenshot(&self, screenshot: &Screenshot) -> Result<i64> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT OR REPLACE INTO screenshots (
                    file_path, file_name, folder_id, file_size, file_hash,
                    width, height, format, created_at, modified_at,
                    indexed_at, thumbnail_path, perceptual_hash,
                    ocr_status, embedding_status, ocr_text, ocr_confidence
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17)",
                params![
                    screenshot.file_path,
                    screenshot.file_name,
                    screenshot.folder_id,
                    screenshot.file_size,
                    screenshot.file_hash,
                    screenshot.width,
                    screenshot.height,
                    screenshot.format,
                    screenshot.created_at.map(|d| d.to_rfc3339()),
                    screenshot.modified_at.map(|d| d.to_rfc3339()),
                    screenshot.indexed_at.to_rfc3339(),
                    screenshot.thumbnail_path,
                    screenshot.perceptual_hash,
                    screenshot.ocr_status.as_str(),
                    screenshot.embedding_status.as_str(),
                    screenshot.ocr_text,
                    screenshot.ocr_confidence,
                ],
            )?;

            let id = conn.last_insert_rowid();
            Ok(id)
        })
    }

    /// Get a screenshot by ID
    pub fn get_screenshot(&self, id: i64) -> Result<Option<Screenshot>> {
        self.with_conn(|conn| {
            let result = conn.query_row(
                "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                        width, height, format, created_at, modified_at,
                        indexed_at, thumbnail_path, perceptual_hash,
                        ocr_status, embedding_status, ocr_text, ocr_confidence
                 FROM screenshots WHERE id = ?1",
                params![id],
                |row| Self::row_to_screenshot(row),
            ).optional()?;

            Ok(result)
        })
    }

    /// Check if a file is already indexed by its hash
    pub fn find_by_hash(&self, hash: &str) -> Result<Option<Screenshot>> {
        self.with_conn(|conn| {
            let result = conn.query_row(
                "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                        width, height, format, created_at, modified_at,
                        indexed_at, thumbnail_path, perceptual_hash,
                        ocr_status, embedding_status, ocr_text, ocr_confidence
                 FROM screenshots WHERE file_hash = ?1 LIMIT 1",
                params![hash],
                |row| Self::row_to_screenshot(row),
            ).optional()?;

            Ok(result)
        })
    }

    /// Check if a file path is already indexed
    pub fn find_by_path(&self, path: &str) -> Result<Option<Screenshot>> {
        self.with_conn(|conn| {
            let result = conn.query_row(
                "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                        width, height, format, created_at, modified_at,
                        indexed_at, thumbnail_path, perceptual_hash,
                        ocr_status, embedding_status, ocr_text, ocr_confidence
                 FROM screenshots WHERE file_path = ?1 LIMIT 1",
                params![path],
                |row| Self::row_to_screenshot(row),
            ).optional()?;

            Ok(result)
        })
    }

    /// Get all screenshots, optionally filtered by folder
    pub fn get_screenshots(&self, folder_id: Option<i64>, limit: usize, offset: usize) -> Result<Vec<Screenshot>> {
        self.with_conn(|conn| {
            let (sql, params_vec): (String, Vec<Box<dyn rusqlite::types::ToSql>>) = if let Some(fid) = folder_id {
                (
                    format!(
                        "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                                width, height, format, created_at, modified_at,
                                indexed_at, thumbnail_path, perceptual_hash,
                                ocr_status, embedding_status, ocr_text, ocr_confidence
                         FROM screenshots WHERE folder_id = ?1
                         ORDER BY modified_at DESC NULLS LAST, id DESC
                         LIMIT ?2 OFFSET ?3"
                    ),
                    vec![
                        Box::new(fid) as Box<dyn rusqlite::types::ToSql>,
                        Box::new(limit as i64),
                        Box::new(offset as i64),
                    ],
                )
            } else {
                (
                    format!(
                        "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                                width, height, format, created_at, modified_at,
                                indexed_at, thumbnail_path, perceptual_hash,
                                ocr_status, embedding_status, ocr_text, ocr_confidence
                         FROM screenshots
                         ORDER BY modified_at DESC NULLS LAST, id DESC
                         LIMIT ?1 OFFSET ?2"
                    ),
                    vec![
                        Box::new(limit as i64) as Box<dyn rusqlite::types::ToSql>,
                        Box::new(offset as i64),
                    ],
                )
            };

            let mut stmt = conn.prepare(&sql)?;
            let params_refs: Vec<&dyn rusqlite::types::ToSql> = params_vec.iter().map(|p| p.as_ref()).collect();
            let screenshots = stmt.query_map(params_refs.as_slice(), |row| {
                Self::row_to_screenshot(row)
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(screenshots)
        })
    }

    /// Update OCR results for a screenshot
    pub fn update_ocr_result(
        &self,
        screenshot_id: i64,
        ocr_text: &str,
        confidence: f64,
        regions: &[OcrRegion],
    ) -> Result<()> {
        self.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;

            tx.execute(
                "UPDATE screenshots SET ocr_text = ?2, ocr_confidence = ?3, ocr_status = 'completed' WHERE id = ?1",
                params![screenshot_id, ocr_text, confidence],
            )?;

            // Clear old regions
            tx.execute(
                "DELETE FROM ocr_regions WHERE screenshot_id = ?1",
                params![screenshot_id],
            )?;

            // Insert new regions
            let mut stmt = tx.prepare(
                "INSERT INTO ocr_regions (screenshot_id, text, confidence, x, y, width, height)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)"
            )?;

            for region in regions {
                stmt.execute(params![
                    screenshot_id,
                    region.text,
                    region.confidence,
                    region.x,
                    region.y,
                    region.width,
                    region.height,
                ])?;
            }

            drop(stmt);
            tx.commit()?;
            Ok(())
        })
    }

    /// Update OCR status to failed
    pub fn set_ocr_failed(&self, screenshot_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET ocr_status = 'failed' WHERE id = ?1",
                params![screenshot_id],
            )?;
            Ok(())
        })
    }

    /// Store an embedding vector for a screenshot
    pub fn store_embedding(&self, screenshot_id: i64, embedding: &[f32], model_name: &str) -> Result<()> {
        self.with_conn(|conn| {
            let embedding_bytes: Vec<u8> = embedding
                .iter()
                .flat_map(|f| f.to_le_bytes())
                .collect();

            conn.execute(
                "INSERT OR REPLACE INTO embeddings (screenshot_id, embedding, model_name)
                 VALUES (?1, ?2, ?3)",
                params![screenshot_id, embedding_bytes, model_name],
            )?;

            conn.execute(
                "UPDATE screenshots SET embedding_status = 'completed' WHERE id = ?1",
                params![screenshot_id],
            )?;

            Ok(())
        })
    }

    /// Set embedding status to failed
    pub fn set_embedding_failed(&self, screenshot_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET embedding_status = 'failed' WHERE id = ?1",
                params![screenshot_id],
            )?;
            Ok(())
        })
    }

    /// Get embedding for a screenshot
    pub fn get_embedding(&self, screenshot_id: i64) -> Result<Option<Vec<f32>>> {
        self.with_conn(|conn| {
            let result = conn.query_row(
                "SELECT embedding FROM embeddings WHERE screenshot_id = ?1",
                params![screenshot_id],
                |row| {
                    let bytes: Vec<u8> = row.get(0)?;
                    Ok(bytes)
                },
            ).optional()?;

            Ok(result.map(|bytes| {
                bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect()
            }))
        })
    }

    /// Get all embeddings for vector search
    pub fn get_all_embeddings(&self) -> Result<Vec<(i64, Vec<f32>)>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT screenshot_id, embedding FROM embeddings"
            )?;

            let results = stmt.query_map([], |row| {
                let id: i64 = row.get(0)?;
                let bytes: Vec<u8> = row.get(1)?;
                let embedding: Vec<f32> = bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect();
                Ok((id, embedding))
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(results)
        })
    }

    /// Get screenshots pending OCR
    pub fn get_pending_ocr(&self, limit: usize) -> Result<Vec<Screenshot>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                        width, height, format, created_at, modified_at,
                        indexed_at, thumbnail_path, perceptual_hash,
                        ocr_status, embedding_status, ocr_text, ocr_confidence
                 FROM screenshots WHERE ocr_status = 'pending'
                 ORDER BY id ASC LIMIT ?1"
            )?;

            let screenshots = stmt.query_map(params![limit as i64], |row| {
                Self::row_to_screenshot(row)
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(screenshots)
        })
    }

    /// Get screenshots pending embedding generation
    pub fn get_pending_embeddings(&self, limit: usize) -> Result<Vec<Screenshot>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                        width, height, format, created_at, modified_at,
                        indexed_at, thumbnail_path, perceptual_hash,
                        ocr_status, embedding_status, ocr_text, ocr_confidence
                 FROM screenshots WHERE embedding_status = 'pending'
                 ORDER BY id ASC LIMIT ?1"
            )?;

            let screenshots = stmt.query_map(params![limit as i64], |row| {
                Self::row_to_screenshot(row)
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(screenshots)
        })
    }

    /// Update thumbnail path
    pub fn update_thumbnail(&self, screenshot_id: i64, thumbnail_path: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET thumbnail_path = ?2 WHERE id = ?1",
                params![screenshot_id, thumbnail_path],
            )?;
            Ok(())
        })
    }

    /// Update perceptual hash
    pub fn update_perceptual_hash(&self, screenshot_id: i64, hash: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET perceptual_hash = ?2 WHERE id = ?1",
                params![screenshot_id, hash],
            )?;
            Ok(())
        })
    }

    /// Get indexing progress
    pub fn get_indexing_progress(&self) -> Result<IndexingProgress> {
        self.with_conn(|conn| {
            let total_indexed: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots", [], |row| row.get(0)
            )?;
            let pending_ocr: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE ocr_status = 'pending'", [], |row| row.get(0)
            )?;
            let pending_embedding: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE embedding_status = 'pending'", [], |row| row.get(0)
            )?;
            let completed_ocr: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE ocr_status = 'completed'", [], |row| row.get(0)
            )?;
            let completed_embedding: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE embedding_status = 'completed'", [], |row| row.get(0)
            )?;
            let failed: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE ocr_status = 'failed' OR embedding_status = 'failed'",
                [], |row| row.get(0)
            )?;

            Ok(IndexingProgress {
                total_discovered: 0, // set by scanner
                total_indexed: total_indexed as usize,
                pending_ocr: pending_ocr as usize,
                pending_embedding: pending_embedding as usize,
                completed_ocr: completed_ocr as usize,
                completed_embedding: completed_embedding as usize,
                failed: failed as usize,
                is_running: false,
                is_paused: false,
                current_file: None,
                estimated_remaining_secs: None,
            })
        })
    }

    /// Find duplicate groups based on perceptual hash
    pub fn find_duplicates(&self) -> Result<Vec<DuplicateGroup>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT perceptual_hash FROM screenshots
                 WHERE perceptual_hash IS NOT NULL
                 GROUP BY perceptual_hash
                 HAVING COUNT(*) > 1
                 ORDER BY COUNT(*) DESC"
            )?;

            let hashes: Vec<String> = stmt.query_map([], |row| {
                row.get(0)
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            let mut groups = Vec::new();
            for hash in hashes {
                let mut sstmt = conn.prepare(
                    "SELECT id, file_path, file_name, folder_id, file_size, file_hash,
                            width, height, format, created_at, modified_at,
                            indexed_at, thumbnail_path, perceptual_hash,
                            ocr_status, embedding_status, ocr_text, ocr_confidence
                     FROM screenshots WHERE perceptual_hash = ?1"
                )?;

                let screenshots = sstmt.query_map(params![hash], |row| {
                    Self::row_to_screenshot(row)
                })?.collect::<std::result::Result<Vec<_>, _>>()?;

                groups.push(DuplicateGroup {
                    hash: hash.clone(),
                    screenshots,
                });
            }

            Ok(groups)
        })
    }

    /// FTS5 text search
    pub fn search_text(&self, query: &str, limit: usize) -> Result<Vec<(i64, f64)>> {
        self.with_conn(|conn| {
            // Escape the query for FTS5
            let fts_query = Self::prepare_fts_query(query);

            let mut stmt = conn.prepare(
                "SELECT rowid, rank FROM screenshots_fts
                 WHERE screenshots_fts MATCH ?1
                 ORDER BY rank
                 LIMIT ?2"
            )?;

            let results = stmt.query_map(params![fts_query, limit as i64], |row| {
                Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)?))
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(results)
        })
    }

    /// Get total screenshot count
    pub fn get_total_count(&self) -> Result<i64> {
        self.with_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM screenshots", [], |row| row.get(0))
                .map_err(Into::into)
        })
    }

    /// Get OCR regions for a screenshot
    pub fn get_ocr_regions(&self, screenshot_id: i64) -> Result<Vec<OcrRegion>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT text, confidence, x, y, width, height FROM ocr_regions WHERE screenshot_id = ?1"
            )?;

            let regions = stmt.query_map(params![screenshot_id], |row| {
                Ok(OcrRegion {
                    text: row.get(0)?,
                    confidence: row.get(1)?,
                    x: row.get(2)?,
                    y: row.get(3)?,
                    width: row.get(4)?,
                    height: row.get(5)?,
                })
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(regions)
        })
    }

    /// Delete a screenshot record
    pub fn delete_screenshot(&self, screenshot_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute("DELETE FROM screenshots WHERE id = ?1", params![screenshot_id])?;
            Ok(())
        })
    }

    /// Remove screenshots whose files no longer exist
    pub fn remove_missing_files(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT id, file_path FROM screenshots")?;
            let all: Vec<(i64, String)> = stmt.query_map([], |row| {
                Ok((row.get(0)?, row.get(1)?))
            })?.collect::<std::result::Result<Vec<_>, _>>()?;

            let mut removed = 0;
            for (id, path) in &all {
                if !Path::new(path).exists() {
                    conn.execute("DELETE FROM screenshots WHERE id = ?1", params![id])?;
                    removed += 1;
                }
            }

            Ok(removed)
        })
    }

    // ==================== Settings ====================

    pub fn get_setting(&self, key: &str) -> Result<Option<String>> {
        self.with_conn(|conn| {
            let result = conn.query_row(
                "SELECT value FROM app_settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            ).optional()?;
            Ok(result)
        })
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "INSERT OR REPLACE INTO app_settings (key, value) VALUES (?1, ?2)",
                params![key, value],
            )?;
            Ok(())
        })
    }

    // ==================== Helpers ====================

    fn row_to_screenshot(row: &rusqlite::Row) -> rusqlite::Result<Screenshot> {
        Ok(Screenshot {
            id: row.get(0)?,
            file_path: row.get(1)?,
            file_name: row.get(2)?,
            folder_id: row.get(3)?,
            file_size: row.get(4)?,
            file_hash: row.get(5)?,
            width: row.get::<_, u32>(6)?,
            height: row.get::<_, u32>(7)?,
            format: row.get(8)?,
            created_at: row.get::<_, Option<String>>(9)?.and_then(|s| s.parse().ok()),
            modified_at: row.get::<_, Option<String>>(10)?.and_then(|s| s.parse().ok()),
            indexed_at: row.get::<_, String>(11)?.parse().unwrap_or_default(),
            thumbnail_path: row.get(12)?,
            perceptual_hash: row.get(13)?,
            ocr_status: IndexingStatus::from_str(&row.get::<_, String>(14)?),
            embedding_status: IndexingStatus::from_str(&row.get::<_, String>(15)?),
            ocr_text: row.get(16)?,
            ocr_confidence: row.get(17)?,
        })
    }

    /// Prepare a user query for FTS5 search
    /// Handles phrase matching, partial matching, and special characters
    fn prepare_fts_query(query: &str) -> String {
        let query = query.trim();
        if query.is_empty() {
            return String::new();
        }

        // If the query looks like a phrase (has spaces), use phrase matching
        // Also support prefix matching with *
        let terms: Vec<&str> = query.split_whitespace().collect();

        if terms.len() == 1 {
            // Single term: add prefix matching
            let term = terms[0];
            let clean = term.replace('"', "");
            if clean.is_empty() {
                return String::new();
            }
            format!("\"{}\"*", clean)
        } else {
            // Multiple terms: search for each with prefix matching, combine with AND
            let parts: Vec<String> = terms
                .iter()
                .map(|t| {
                    let clean = t.replace('"', "");
                    format!("\"{}\"*", clean)
                })
                .collect();
            parts.join(" ")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    fn test_screenshot(folder_id: i64) -> Screenshot {
        Screenshot {
            id: 0,
            file_path: "/test/image.png".to_string(),
            file_name: "image.png".to_string(),
            folder_id,
            file_size: 1024,
            file_hash: "abc123".to_string(),
            width: 1920,
            height: 1080,
            format: "png".to_string(),
            created_at: Some(Utc::now()),
            modified_at: Some(Utc::now()),
            indexed_at: Utc::now(),
            thumbnail_path: None,
            perceptual_hash: None,
            ocr_status: IndexingStatus::Pending,
            embedding_status: IndexingStatus::Pending,
            ocr_text: None,
            ocr_confidence: None,
        }
    }

    #[test]
    fn test_create_database() {
        let repo = Repository::open_in_memory().unwrap();
        assert!(repo.get_total_count().unwrap() == 0);
    }

    #[test]
    fn test_folder_operations() {
        let repo = Repository::open_in_memory().unwrap();

        let folder = repo.add_folder("/test/screenshots").unwrap();
        assert_eq!(folder.path, "/test/screenshots");
        assert!(folder.is_active);

        let folders = repo.get_folders().unwrap();
        assert_eq!(folders.len(), 1);

        repo.remove_folder(folder.id).unwrap();
        let folders = repo.get_folders().unwrap();
        assert_eq!(folders.len(), 0);
    }

    #[test]
    fn test_screenshot_crud() {
        let repo = Repository::open_in_memory().unwrap();
        let folder = repo.add_folder("/test").unwrap();

        let ss = test_screenshot(folder.id);
        let id = repo.insert_screenshot(&ss).unwrap();
        assert!(id > 0);

        let found = repo.get_screenshot(id).unwrap();
        assert!(found.is_some());
        assert_eq!(found.unwrap().file_name, "image.png");

        let by_path = repo.find_by_path("/test/image.png").unwrap();
        assert!(by_path.is_some());

        let by_hash = repo.find_by_hash("abc123").unwrap();
        assert!(by_hash.is_some());
    }

    #[test]
    fn test_ocr_update() {
        let repo = Repository::open_in_memory().unwrap();
        let folder = repo.add_folder("/test").unwrap();

        let ss = test_screenshot(folder.id);
        let id = repo.insert_screenshot(&ss).unwrap();

        let regions = vec![
            OcrRegion {
                text: "Hello World".to_string(),
                confidence: 0.95,
                x: 10.0, y: 20.0, width: 100.0, height: 30.0,
            },
        ];

        repo.update_ocr_result(id, "Hello World", 0.95, &regions).unwrap();

        let updated = repo.get_screenshot(id).unwrap().unwrap();
        assert_eq!(updated.ocr_status, IndexingStatus::Completed);
        assert_eq!(updated.ocr_text.as_deref(), Some("Hello World"));
    }

    #[test]
    fn test_embedding_operations() {
        let repo = Repository::open_in_memory().unwrap();
        let folder = repo.add_folder("/test").unwrap();

        let ss = test_screenshot(folder.id);
        let id = repo.insert_screenshot(&ss).unwrap();

        let embedding = vec![0.1f32; 512];
        repo.store_embedding(id, &embedding, "clip").unwrap();

        let retrieved = repo.get_embedding(id).unwrap();
        assert!(retrieved.is_some());
        assert_eq!(retrieved.unwrap().len(), 512);
    }

    #[test]
    fn test_fts_search() {
        let repo = Repository::open_in_memory().unwrap();
        let folder = repo.add_folder("/test").unwrap();

        let mut ss = test_screenshot(folder.id);
        ss.ocr_text = Some("Hello World Configuration Settings".to_string());
        ss.ocr_status = IndexingStatus::Completed;
        let _id = repo.insert_screenshot(&ss).unwrap();

        let results = repo.search_text("configuration", 10).unwrap();
        assert!(!results.is_empty());
    }

    #[test]
    fn test_prepare_fts_query() {
        assert_eq!(Repository::prepare_fts_query("hello"), "\"hello\"*");
        assert_eq!(Repository::prepare_fts_query("hello world"), "\"hello\"* \"world\"*");
        assert_eq!(Repository::prepare_fts_query(""), "");
    }
}
