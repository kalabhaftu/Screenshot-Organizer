//! Thread-safe SQLite repository for folders, screenshots, OCR regions, embeddings, and settings.

use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::{params, types::ToSql, Connection, OptionalExtension};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::db::schema;
use crate::models::{
    AppConfig, IndexingProgress, IndexingStatus, ManagedFolder, OcrRegion, Screenshot,
    SearchQuery, SortOrder,
};

const SCREENSHOT_SELECT_COLS: &str = "
    id, file_path, file_name, folder_id, file_size, file_hash,
    width, height, format, created_at, modified_at, modified_epoch,
    indexed_at, thumbnail_path, perceptual_hash,
    ocr_status, embedding_status, ocr_text, ocr_confidence,
    ocr_engine, embedding_model, last_error
";

/// Lightweight projection for fast in-memory text/fuzzy matching and duplicate clustering.
#[derive(Debug, Clone)]
pub struct SearchableDoc {
    pub id: i64,
    pub file_name: String,
    pub ocr_text: String,
}

/// Thread-safe database repository backed by SQLite WAL.
pub struct Repository {
    conn: Arc<Mutex<Connection>>,
    db_path: PathBuf,
}

impl Repository {
    /// Open or create the database at the given path.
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

    /// Open an isolated in-memory database (used for tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        schema::initialize_schema(&conn)?;
        Ok(Self {
            conn: Arc::new(Mutex::new(conn)),
            db_path: PathBuf::from(":memory:"),
        })
    }

    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    fn with_conn<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&Connection) -> Result<T>,
    {
        let conn = self
            .conn
            .lock()
            .map_err(|e| anyhow::anyhow!("DB lock poisoned: {}", e))?;
        f(&conn)
    }

    // ==================== Folder Operations ====================

    /// Add a new folder to the indexed library (or return existing record).
    pub fn add_folder(&self, path: &str) -> Result<ManagedFolder> {
        self.with_conn(|conn| {
            conn.execute("INSERT OR IGNORE INTO folders (path) VALUES (?1)", params![path])?;
            let folder = conn.query_row(
                "SELECT id, path, added_at, last_scanned_at, is_active, file_count
                 FROM folders WHERE path = ?1",
                params![path],
                Self::row_to_folder,
            )?;
            Ok(folder)
        })
    }

    /// Return all managed folders ordered by path.
    pub fn get_folders(&self) -> Result<Vec<ManagedFolder>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT f.id, f.path, f.added_at, f.last_scanned_at, f.is_active,
                        (SELECT COUNT(*) FROM screenshots s WHERE s.folder_id = f.id) AS live_count
                 FROM folders f ORDER BY f.path",
            )?;
            let folders = stmt
                .query_map([], Self::row_to_folder)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(folders)
        })
    }

    /// Remove a folder from the library (cascades DB rows only; never touches original files).
    pub fn remove_folder(&self, folder_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute("DELETE FROM folders WHERE id = ?1", params![folder_id])?;
            Ok(())
        })
    }

    /// Update folder scan timestamp and discovered file count.
    pub fn update_folder_scan(&self, folder_id: i64, file_count: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE folders SET last_scanned_at = ?2, file_count = ?3 WHERE id = ?1",
                params![folder_id, Utc::now().to_rfc3339(), file_count],
            )?;
            Ok(())
        })
    }

    // ==================== Screenshot Operations ====================

    /// Insert or update a screenshot record and return its row id.
    pub fn insert_screenshot(&self, screenshot: &Screenshot) -> Result<i64> {
        self.with_conn(|conn| {
            let existing_id: Option<i64> = conn
                .query_row(
                    "SELECT id FROM screenshots WHERE file_path = ?1",
                    params![screenshot.file_path],
                    |row| row.get(0),
                )
                .optional()?;

            if let Some(id) = existing_id {
                conn.execute(
                    "UPDATE screenshots SET
                        file_name = ?2, folder_id = ?3, file_size = ?4, file_hash = ?5,
                        width = ?6, height = ?7, format = ?8, created_at = ?9,
                        modified_at = ?10, modified_epoch = ?11, indexed_at = ?12,
                        thumbnail_path = ?13, perceptual_hash = ?14,
                        ocr_status = ?15, embedding_status = ?16,
                        ocr_text = ?17, ocr_confidence = ?18,
                        ocr_engine = ?19, embedding_model = ?20, last_error = ?21
                     WHERE id = ?1",
                    params![
                        id,
                        screenshot.file_name,
                        screenshot.folder_id,
                        screenshot.file_size,
                        screenshot.file_hash,
                        screenshot.width,
                        screenshot.height,
                        screenshot.format,
                        screenshot.created_at.map(|d| d.to_rfc3339()),
                        screenshot.modified_at.map(|d| d.to_rfc3339()),
                        screenshot.modified_epoch,
                        screenshot.indexed_at.to_rfc3339(),
                        screenshot.thumbnail_path,
                        screenshot.perceptual_hash,
                        screenshot.ocr_status.as_str(),
                        screenshot.embedding_status.as_str(),
                        screenshot.ocr_text,
                        screenshot.ocr_confidence,
                        screenshot.ocr_engine,
                        screenshot.embedding_model,
                        screenshot.last_error,
                    ],
                )?;
                Ok(id)
            } else {
                conn.execute(
                    "INSERT INTO screenshots (
                        file_path, file_name, folder_id, file_size, file_hash,
                        width, height, format, created_at, modified_at, modified_epoch,
                        indexed_at, thumbnail_path, perceptual_hash,
                        ocr_status, embedding_status, ocr_text, ocr_confidence,
                        ocr_engine, embedding_model, last_error
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19, ?20, ?21)",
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
                        screenshot.modified_epoch,
                        screenshot.indexed_at.to_rfc3339(),
                        screenshot.thumbnail_path,
                        screenshot.perceptual_hash,
                        screenshot.ocr_status.as_str(),
                        screenshot.embedding_status.as_str(),
                        screenshot.ocr_text,
                        screenshot.ocr_confidence,
                        screenshot.ocr_engine,
                        screenshot.embedding_model,
                        screenshot.last_error,
                    ],
                )?;
                Ok(conn.last_insert_rowid())
            }
        })
    }

    /// Retrieve a screenshot by ID.
    pub fn get_screenshot(&self, id: i64) -> Result<Option<Screenshot>> {
        self.with_conn(|conn| {
            let sql = format!("SELECT {} FROM screenshots WHERE id = ?1", SCREENSHOT_SELECT_COLS);
            let result = conn
                .query_row(&sql, params![id], Self::row_to_screenshot)
                .optional()?;
            Ok(result)
        })
    }

    /// Batch load screenshots by IDs preserving nothing about order (caller orders by score).
    pub fn get_screenshots_by_ids(&self, ids: &[i64]) -> Result<HashMap<i64, Screenshot>> {
        if ids.is_empty() {
            return Ok(HashMap::new());
        }
        self.with_conn(|conn| {
            let mut map = HashMap::with_capacity(ids.len());
            for chunk in ids.chunks(500) {
                let placeholders: Vec<String> = (1..=chunk.len()).map(|i| format!("?{}", i)).collect();
                let sql = format!(
                    "SELECT {} FROM screenshots WHERE id IN ({})",
                    SCREENSHOT_SELECT_COLS,
                    placeholders.join(",")
                );
                let mut stmt = conn.prepare(&sql)?;
                let params_vec: Vec<&dyn ToSql> = chunk.iter().map(|id| id as &dyn ToSql).collect();
                let rows = stmt.query_map(params_vec.as_slice(), Self::row_to_screenshot)?;
                for row in rows {
                    let ss = row?;
                    map.insert(ss.id, ss);
                }
            }
            Ok(map)
        })
    }

    /// Find an existing screenshot by its SHA-256 content hash.
    pub fn find_by_hash(&self, hash: &str) -> Result<Option<Screenshot>> {
        self.with_conn(|conn| {
            let sql = format!(
                "SELECT {} FROM screenshots WHERE file_hash = ?1 LIMIT 1",
                SCREENSHOT_SELECT_COLS
            );
            let result = conn
                .query_row(&sql, params![hash], Self::row_to_screenshot)
                .optional()?;
            Ok(result)
        })
    }

    /// Find an existing screenshot by its file path.
    pub fn find_by_path(&self, path: &str) -> Result<Option<Screenshot>> {
        self.with_conn(|conn| {
            let sql = format!(
                "SELECT {} FROM screenshots WHERE file_path = ?1 LIMIT 1",
                SCREENSHOT_SELECT_COLS
            );
            let result = conn
                .query_row(&sql, params![path], Self::row_to_screenshot)
                .optional()?;
            Ok(result)
        })
    }

    /// Return a map of `file_path -> (id, file_size, modified_epoch, file_hash, thumbnail_path)`
    /// for a folder so startup incremental scanning can skip unchanged files in O(1) without hashing.
    pub fn get_folder_index_snapshot(
        &self,
        folder_id: i64,
    ) -> Result<HashMap<String, (i64, i64, Option<i64>, String, Option<String>)>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, file_path, file_size, modified_epoch, file_hash, thumbnail_path
                 FROM screenshots WHERE folder_id = ?1",
            )?;
            let mut map = HashMap::new();
            let rows = stmt.query_map(params![folder_id], |row| {
                Ok((
                    row.get::<_, i64>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, Option<i64>>(3)?,
                    row.get::<_, String>(4)?,
                    row.get::<_, Option<String>>(5)?,
                ))
            })?;
            for r in rows {
                let (id, path, size, mtime, hash, thumb) = r?;
                map.insert(path, (id, size, mtime, hash, thumb));
            }
            Ok(map)
        })
    }

    /// Browse screenshots with optional folder filter and pagination.
    pub fn get_screenshots(
        &self,
        folder_id: Option<i64>,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<Screenshot>> {
        let query = SearchQuery {
            folder_id,
            sort_order: SortOrder::Newest,
            limit,
            offset,
            ..Default::default()
        };
        let (items, _) = self.browse_filtered(&query)?;
        Ok(items)
    }

    /// Browse screenshots with full SQL-level filtering and pagination.
    pub fn browse_filtered(&self, query: &SearchQuery) -> Result<(Vec<Screenshot>, usize)> {
        self.with_conn(|conn| {
            let (where_clause, mut params_vec) = Self::build_filter_sql(query, conn)?;

            let count_sql = format!("SELECT COUNT(*) FROM screenshots s {}", where_clause);
            let total_count: i64 = {
                let refs: Vec<&dyn ToSql> = params_vec.iter().map(|b| b.as_ref()).collect();
                conn.query_row(&count_sql, refs.as_slice(), |row| row.get(0))?
            };

            let order_by = match query.sort_order {
                SortOrder::Relevance | SortOrder::Newest => {
                    "ORDER BY COALESCE(s.modified_at, s.created_at, s.indexed_at) DESC, s.id DESC"
                }
                SortOrder::Oldest => {
                    "ORDER BY COALESCE(s.modified_at, s.created_at, s.indexed_at) ASC, s.id ASC"
                }
                SortOrder::FilenameAsc => "ORDER BY LOWER(s.file_name) ASC, s.id ASC",
                SortOrder::Largest => "ORDER BY s.file_size DESC, s.id DESC",
            };

            let limit = if query.limit == 0 { 200 } else { query.limit };
            let limit_idx = params_vec.len() + 1;
            let offset_idx = params_vec.len() + 2;
            params_vec.push(Box::new(limit as i64));
            params_vec.push(Box::new(query.offset as i64));

            let sql = format!(
                "SELECT {} FROM screenshots s {} {} LIMIT ?{} OFFSET ?{}",
                SCREENSHOT_SELECT_COLS
                    .split(',')
                    .map(|c| format!("s.{}", c.trim()))
                    .collect::<Vec<_>>()
                    .join(", "),
                where_clause,
                order_by,
                limit_idx,
                offset_idx
            );

            let mut stmt = conn.prepare(&sql)?;
            let refs: Vec<&dyn ToSql> = params_vec.iter().map(|b| b.as_ref()).collect();
            let items = stmt
                .query_map(refs.as_slice(), Self::row_to_screenshot)?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            Ok((items, total_count.max(0) as usize))
        })
    }

    fn build_filter_sql(
        query: &SearchQuery,
        conn: &Connection,
    ) -> Result<(String, Vec<Box<dyn ToSql>>)> {
        let mut clauses: Vec<String> = Vec::new();
        let mut params_vec: Vec<Box<dyn ToSql>> = Vec::new();

        if let Some(fid) = query.folder_id {
            params_vec.push(Box::new(fid));
            clauses.push(format!("s.folder_id = ?{}", params_vec.len()));
        }

        if let Some(ref fmt) = query.format_filter {
            let fmt_clean = fmt.trim().to_ascii_lowercase();
            if !fmt_clean.is_empty() && fmt_clean != "all" {
                if fmt_clean == "jpg" || fmt_clean == "jpeg" {
                    clauses.push("(LOWER(s.format) = 'jpg' OR LOWER(s.format) = 'jpeg')".to_string());
                } else if fmt_clean == "tiff" || fmt_clean == "tif" {
                    clauses.push("(LOWER(s.format) = 'tiff' OR LOWER(s.format) = 'tif')".to_string());
                } else {
                    params_vec.push(Box::new(fmt_clean));
                    clauses.push(format!("LOWER(s.format) = ?{}", params_vec.len()));
                }
            }
        }

        if let Some(ref from) = query.date_from {
            params_vec.push(Box::new(from.to_rfc3339()));
            clauses.push(format!(
                "COALESCE(s.modified_at, s.created_at, s.indexed_at) >= ?{}",
                params_vec.len()
            ));
        }

        if let Some(ref to) = query.date_to {
            params_vec.push(Box::new(to.to_rfc3339()));
            clauses.push(format!(
                "COALESCE(s.modified_at, s.created_at, s.indexed_at) <= ?{}",
                params_vec.len()
            ));
        }

        if let Some(min_w) = query.min_width {
            params_vec.push(Box::new(min_w as i64));
            clauses.push(format!("s.width >= ?{}", params_vec.len()));
        }
        if let Some(min_h) = query.min_height {
            params_vec.push(Box::new(min_h as i64));
            clauses.push(format!("s.height >= ?{}", params_vec.len()));
        }
        if let Some(max_w) = query.max_width {
            params_vec.push(Box::new(max_w as i64));
            clauses.push(format!("s.width <= ?{}", params_vec.len()));
        }
        if let Some(max_h) = query.max_height {
            params_vec.push(Box::new(max_h as i64));
            clauses.push(format!("s.height <= ?{}", params_vec.len()));
        }

        if let Some(status) = query.status_filter {
            match status {
                IndexingStatus::Failed => {
                    clauses.push("(s.ocr_status = 'failed' OR s.embedding_status = 'failed')".to_string());
                }
                IndexingStatus::Pending => {
                    clauses.push("(s.ocr_status = 'pending' OR s.embedding_status = 'pending')".to_string());
                }
                other => {
                    params_vec.push(Box::new(other.as_str().to_string()));
                    clauses.push(format!("s.ocr_status = ?{}", params_vec.len()));
                }
            }
        }

        if query.duplicates_only {
            // Find perceptual hashes or file hashes appearing more than once
            let mut stmt = conn.prepare(
                "SELECT id FROM screenshots WHERE file_hash IN (
                    SELECT file_hash FROM screenshots GROUP BY file_hash HAVING COUNT(*) > 1
                 ) OR (perceptual_hash IS NOT NULL AND perceptual_hash IN (
                    SELECT perceptual_hash FROM screenshots WHERE perceptual_hash IS NOT NULL GROUP BY perceptual_hash HAVING COUNT(*) > 1
                 ))",
            )?;
            let dup_ids: Vec<i64> = stmt
                .query_map([], |r| r.get(0))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            if dup_ids.is_empty() {
                clauses.push("1 = 0".to_string());
            } else {
                let id_list = dup_ids
                    .iter()
                    .map(|id| id.to_string())
                    .collect::<Vec<_>>()
                    .join(",");
                clauses.push(format!("s.id IN ({})", id_list));
            }
        }

        let where_sql = if clauses.is_empty() {
            String::new()
        } else {
            format!("WHERE {}", clauses.join(" AND "))
        };
        Ok((where_sql, params_vec))
    }

    // ==================== OCR & Embeddings ====================

    /// Reset any rows stuck in 'processing' back to 'pending' (crash recovery on startup).
    pub fn reset_interrupted_jobs(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let c1 = conn.execute(
                "UPDATE screenshots SET ocr_status = 'pending' WHERE ocr_status = 'processing'",
                [],
            )?;
            let c2 = conn.execute(
                "UPDATE screenshots SET embedding_status = 'pending' WHERE embedding_status = 'processing'",
                [],
            )?;
            Ok(c1 + c2)
        })
    }

    /// Mark an OCR job as currently processing.
    pub fn set_ocr_processing(&self, screenshot_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET ocr_status = 'processing' WHERE id = ?1",
                params![screenshot_id],
            )?;
            Ok(())
        })
    }

    /// Transactionally store OCR text, confidence, engine name, and bounding-box regions.
    pub fn update_ocr_result_with_engine(
        &self,
        screenshot_id: i64,
        ocr_text: &str,
        confidence: f64,
        engine_name: &str,
        regions: &[OcrRegion],
    ) -> Result<()> {
        self.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;

            tx.execute(
                "UPDATE screenshots
                 SET ocr_text = ?2, ocr_confidence = ?3, ocr_engine = ?4,
                     ocr_status = 'completed', last_error = NULL
                 WHERE id = ?1",
                params![screenshot_id, ocr_text, confidence, engine_name],
            )?;

            tx.execute(
                "DELETE FROM ocr_regions WHERE screenshot_id = ?1",
                params![screenshot_id],
            )?;

            {
                let mut stmt = tx.prepare(
                    "INSERT INTO ocr_regions (screenshot_id, text, confidence, x, y, width, height)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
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
            }

            tx.commit()?;
            Ok(())
        })
    }

    /// Convenience wrapper preserving signature compatibility.
    pub fn update_ocr_result(
        &self,
        screenshot_id: i64,
        ocr_text: &str,
        confidence: f64,
        regions: &[OcrRegion],
    ) -> Result<()> {
        self.update_ocr_result_with_engine(screenshot_id, ocr_text, confidence, "local", regions)
    }

    /// Mark OCR status as failed and record the error message.
    pub fn set_ocr_failed_with_reason(&self, screenshot_id: i64, error: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET ocr_status = 'failed', last_error = ?2 WHERE id = ?1",
                params![screenshot_id, error],
            )?;
            Ok(())
        })
    }

    pub fn set_ocr_failed(&self, screenshot_id: i64) -> Result<()> {
        self.set_ocr_failed_with_reason(screenshot_id, "OCR processing failed")
    }

    /// Mark an embedding job as currently processing.
    pub fn set_embedding_processing(&self, screenshot_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET embedding_status = 'processing' WHERE id = ?1",
                params![screenshot_id],
            )?;
            Ok(())
        })
    }

    /// Transactionally store a float32 embedding vector for a screenshot.
    pub fn store_embedding(
        &self,
        screenshot_id: i64,
        embedding: &[f32],
        model_name: &str,
    ) -> Result<()> {
        self.with_conn(|conn| {
            let tx = conn.unchecked_transaction()?;
            let mut embedding_bytes = Vec::with_capacity(embedding.len() * 4);
            for &val in embedding {
                embedding_bytes.extend_from_slice(&val.to_le_bytes());
            }

            tx.execute(
                "INSERT OR REPLACE INTO embeddings (screenshot_id, embedding, model_name, dimension)
                 VALUES (?1, ?2, ?3, ?4)",
                params![screenshot_id, embedding_bytes, model_name, embedding.len() as i64],
            )?;

            tx.execute(
                "UPDATE screenshots
                 SET embedding_status = 'completed', embedding_model = ?2, last_error = NULL
                 WHERE id = ?1",
                params![screenshot_id, model_name],
            )?;

            tx.commit()?;
            Ok(())
        })
    }

    /// Mark embedding status as failed and record reason.
    pub fn set_embedding_failed_with_reason(&self, screenshot_id: i64, error: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET embedding_status = 'failed', last_error = ?2 WHERE id = ?1",
                params![screenshot_id, error],
            )?;
            Ok(())
        })
    }

    pub fn set_embedding_failed(&self, screenshot_id: i64) -> Result<()> {
        self.set_embedding_failed_with_reason(screenshot_id, "Embedding generation failed")
    }

    /// Reset all failed OCR/embedding jobs back to pending so they can be retried.
    pub fn retry_failed_jobs(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let count = conn.execute(
                "UPDATE screenshots
                 SET ocr_status = CASE WHEN ocr_status = 'failed' THEN 'pending' ELSE ocr_status END,
                     embedding_status = CASE WHEN embedding_status = 'failed' THEN 'pending' ELSE embedding_status END,
                     last_error = NULL
                 WHERE ocr_status = 'failed' OR embedding_status = 'failed'",
                [],
            )?;
            Ok(count)
        })
    }

    /// Mark all screenshots for re-OCR (for example after switching to RapidOCR ONNX).
    pub fn reset_all_ocr(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let count = conn.execute("UPDATE screenshots SET ocr_status = 'pending'", [])?;
            Ok(count)
        })
    }

    /// Mark all screenshots for re-embedding.
    pub fn reset_all_embeddings(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let count = conn.execute("UPDATE screenshots SET embedding_status = 'pending'", [])?;
            Ok(count)
        })
    }

    /// Retrieve stored embedding vector for one screenshot.
    pub fn get_embedding(&self, screenshot_id: i64) -> Result<Option<Vec<f32>>> {
        self.with_conn(|conn| {
            let result = conn
                .query_row(
                    "SELECT embedding FROM embeddings WHERE screenshot_id = ?1",
                    params![screenshot_id],
                    |row| row.get::<_, Vec<u8>>(0),
                )
                .optional()?;
            Ok(result.map(Self::bytes_to_f32_vec))
        })
    }

    /// Load all stored embeddings `(screenshot_id, vector)`.
    pub fn get_all_embeddings(&self) -> Result<Vec<(i64, Vec<f32>)>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT screenshot_id, embedding FROM embeddings")?;
            let results = stmt
                .query_map([], |row| {
                    let id: i64 = row.get(0)?;
                    let bytes: Vec<u8> = row.get(1)?;
                    Ok((id, Self::bytes_to_f32_vec(bytes)))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(results)
        })
    }

    fn bytes_to_f32_vec(bytes: Vec<u8>) -> Vec<f32> {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Fetch screenshots pending OCR.
    pub fn get_pending_ocr(&self, limit: usize) -> Result<Vec<Screenshot>> {
        self.with_conn(|conn| {
            let sql = format!(
                "SELECT {} FROM screenshots WHERE ocr_status = 'pending' ORDER BY id ASC LIMIT ?1",
                SCREENSHOT_SELECT_COLS
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![limit as i64], Self::row_to_screenshot)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Fetch screenshots pending visual embedding generation.
    pub fn get_pending_embeddings(&self, limit: usize) -> Result<Vec<Screenshot>> {
        self.with_conn(|conn| {
            let sql = format!(
                "SELECT {} FROM screenshots WHERE embedding_status = 'pending' ORDER BY id ASC LIMIT ?1",
                SCREENSHOT_SELECT_COLS
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map(params![limit as i64], Self::row_to_screenshot)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Fetch screenshots with failed OCR or embedding along with error reason.
    pub fn get_failed_screenshots(&self, limit: usize) -> Result<Vec<(String, String)>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT file_name, COALESCE(last_error, 'Processing error')
                 FROM screenshots
                 WHERE ocr_status = 'failed' OR embedding_status = 'failed'
                 ORDER BY id DESC LIMIT ?1",
            )?;
            let rows = stmt
                .query_map(params![limit as i64], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Update thumbnail path.
    pub fn update_thumbnail(&self, screenshot_id: i64, thumbnail_path: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET thumbnail_path = ?2 WHERE id = ?1",
                params![screenshot_id, thumbnail_path],
            )?;
            Ok(())
        })
    }

    /// Update perceptual hash.
    pub fn update_perceptual_hash(&self, screenshot_id: i64, hash: &str) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute(
                "UPDATE screenshots SET perceptual_hash = ?2 WHERE id = ?1",
                params![screenshot_id, hash],
            )?;
            Ok(())
        })
    }

    /// Get aggregate indexing progress counts from SQLite.
    pub fn get_indexing_progress(&self) -> Result<IndexingProgress> {
        self.with_conn(|conn| {
            let total_indexed: i64 =
                conn.query_row("SELECT COUNT(*) FROM screenshots", [], |r| r.get(0))?;
            let pending_ocr: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE ocr_status IN ('pending', 'processing')",
                [],
                |r| r.get(0),
            )?;
            let pending_embedding: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE embedding_status IN ('pending', 'processing')",
                [],
                |r| r.get(0),
            )?;
            let completed_ocr: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE ocr_status = 'completed'",
                [],
                |r| r.get(0),
            )?;
            let completed_embedding: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE embedding_status = 'completed'",
                [],
                |r| r.get(0),
            )?;
            let failed: i64 = conn.query_row(
                "SELECT COUNT(*) FROM screenshots WHERE ocr_status = 'failed' OR embedding_status = 'failed'",
                [],
                |r| r.get(0),
            )?;

            let mut stmt = conn.prepare(
                "SELECT file_name, COALESCE(last_error, 'Error')
                 FROM screenshots
                 WHERE ocr_status = 'failed' OR embedding_status = 'failed'
                 ORDER BY id DESC LIMIT 20",
            )?;
            let recent_errors = stmt
                .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            Ok(IndexingProgress {
                total_discovered: total_indexed as usize,
                total_indexed: total_indexed as usize,
                pending_ocr: pending_ocr as usize,
                pending_embedding: pending_embedding as usize,
                completed_ocr: completed_ocr as usize,
                completed_embedding: completed_embedding as usize,
                failed: failed as usize,
                is_running: false,
                is_paused: false,
                current_file: None,
                current_stage: "Idle".to_string(),
                processed_in_run: 0,
                rate_per_sec: 0.0,
                estimated_remaining_secs: None,
                recent_errors,
            })
        })
    }

    /// Return all screenshots that have a perceptual hash or file hash for duplicate clustering.
    pub fn get_all_for_duplicate_scan(&self) -> Result<Vec<Screenshot>> {
        self.with_conn(|conn| {
            let sql = format!(
                "SELECT {} FROM screenshots ORDER BY id ASC",
                SCREENSHOT_SELECT_COLS
            );
            let mut stmt = conn.prepare(&sql)?;
            let rows = stmt
                .query_map([], Self::row_to_screenshot)?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Execute FTS5 full-text query returning `(screenshot_id, bm25_rank)`.
    pub fn search_text(&self, query: &str, limit: usize) -> Result<Vec<(i64, f64)>> {
        let fts_query = Self::prepare_fts_query(query);
        if fts_query.is_empty() {
            return Ok(Vec::new());
        }

        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT rowid, bm25(screenshots_fts, 1.2, 2.0) AS score
                 FROM screenshots_fts
                 WHERE screenshots_fts MATCH ?1
                 ORDER BY score ASC
                 LIMIT ?2",
            )?;
            let rows = stmt
                .query_map(params![fts_query, limit as i64], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Execute FTS5 phrase search for multi-word queries returning `(screenshot_id, bm25_rank)`.
    pub fn search_phrase(&self, phrase: &str, limit: usize) -> Result<Vec<(i64, f64)>> {
        let clean = phrase.replace('"', " ").trim().to_string();
        if clean.is_empty() {
            return Ok(Vec::new());
        }
        let fts_phrase = format!("\"{}\"", clean);
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT rowid, bm25(screenshots_fts, 1.2, 2.0) AS score
                 FROM screenshots_fts
                 WHERE screenshots_fts MATCH ?1
                 ORDER BY score ASC
                 LIMIT ?2",
            )?;
            let rows = stmt
                .query_map(params![fts_phrase, limit as i64], |row| {
                    Ok((row.get::<_, i64>(0)?, row.get::<_, f64>(1)?))
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(rows)
        })
    }

    /// Lightweight projection of all screenshots (`id`, `file_name`, `ocr_text`) for exact substring,
    /// `@username` symbol matching, and fuzzy typo tolerance.
    pub fn get_all_searchable_docs(&self) -> Result<Vec<SearchableDoc>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT id, file_name, COALESCE(ocr_text, '') FROM screenshots",
            )?;
            let docs = stmt
                .query_map([], |row| {
                    Ok(SearchableDoc {
                        id: row.get(0)?,
                        file_name: row.get(1)?,
                        ocr_text: row.get(2)?,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(docs)
        })
    }

    /// Total screenshots in database.
    pub fn get_total_count(&self) -> Result<i64> {
        self.with_conn(|conn| {
            conn.query_row("SELECT COUNT(*) FROM screenshots", [], |row| row.get(0))
                .map_err(Into::into)
        })
    }

    /// OCR bounding-box regions for one screenshot.
    pub fn get_ocr_regions(&self, screenshot_id: i64) -> Result<Vec<OcrRegion>> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare(
                "SELECT text, confidence, x, y, width, height
                 FROM ocr_regions WHERE screenshot_id = ?1 ORDER BY id ASC",
            )?;
            let regions = stmt
                .query_map(params![screenshot_id], |row| {
                    Ok(OcrRegion {
                        text: row.get(0)?,
                        confidence: row.get(1)?,
                        x: row.get(2)?,
                        y: row.get(3)?,
                        width: row.get(4)?,
                        height: row.get(5)?,
                    })
                })?
                .collect::<std::result::Result<Vec<_>, _>>()?;
            Ok(regions)
        })
    }

    /// Delete one screenshot record from DB (never deletes the file on disk).
    pub fn delete_screenshot(&self, screenshot_id: i64) -> Result<()> {
        self.with_conn(|conn| {
            conn.execute("DELETE FROM screenshots WHERE id = ?1", params![screenshot_id])?;
            Ok(())
        })
    }

    /// Delete a screenshot record by path.
    pub fn delete_by_path(&self, file_path: &str) -> Result<usize> {
        self.with_conn(|conn| {
            let deleted = conn.execute(
                "DELETE FROM screenshots WHERE file_path = ?1",
                params![file_path],
            )?;
            Ok(deleted)
        })
    }

    /// Remove screenshots from DB whose files were removed on disk (does not touch disk).
    pub fn remove_missing_files(&self) -> Result<usize> {
        self.with_conn(|conn| {
            let mut stmt = conn.prepare("SELECT id, file_path FROM screenshots")?;
            let all: Vec<(i64, String)> = stmt
                .query_map([], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            let mut missing_ids = Vec::new();
            for (id, path) in all {
                if !Path::new(&path).exists() {
                    missing_ids.push(id);
                }
            }

            let count = missing_ids.len();
            if count > 0 {
                let tx = conn.unchecked_transaction()?;
                for id in missing_ids {
                    tx.execute("DELETE FROM screenshots WHERE id = ?1", params![id])?;
                }
                tx.commit()?;
            }
            Ok(count)
        })
    }

    /// Remove any DB entries inside `folder_id` whose path is not in `present_paths`.
    pub fn remove_missing_in_folder(
        &self,
        folder_id: i64,
        present_paths: &HashSet<String>,
    ) -> Result<usize> {
        self.with_conn(|conn| {
            let mut stmt =
                conn.prepare("SELECT id, file_path FROM screenshots WHERE folder_id = ?1")?;
            let rows: Vec<(i64, String)> = stmt
                .query_map(params![folder_id], |row| Ok((row.get(0)?, row.get(1)?)))?
                .collect::<std::result::Result<Vec<_>, _>>()?;

            let to_delete: Vec<i64> = rows
                .into_iter()
                .filter(|(_, p)| !present_paths.contains(p))
                .map(|(id, _)| id)
                .collect();

            let count = to_delete.len();
            if count > 0 {
                let tx = conn.unchecked_transaction()?;
                for id in to_delete {
                    tx.execute("DELETE FROM screenshots WHERE id = ?1", params![id])?;
                }
                tx.commit()?;
            }
            Ok(count)
        })
    }

    // ==================== Settings ====================

    pub fn get_setting(&self, key: &str) -> Result<Option<String>> {
        self.with_conn(|conn| {
            let result = conn
                .query_row(
                    "SELECT value FROM app_settings WHERE key = ?1",
                    params![key],
                    |row| row.get(0),
                )
                .optional()?;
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

    pub fn load_config(&self) -> AppConfig {
        match self.get_setting("app_config_json") {
            Ok(Some(json)) => serde_json::from_str(&json).unwrap_or_default(),
            _ => AppConfig::default(),
        }
    }

    pub fn save_config(&self, config: &AppConfig) -> Result<()> {
        let json = serde_json::to_string(config)?;
        self.set_setting("app_config_json", &json)
    }

    // ==================== Helpers ====================

    fn row_to_folder(row: &rusqlite::Row) -> rusqlite::Result<ManagedFolder> {
        Ok(ManagedFolder {
            id: row.get(0)?,
            path: row.get(1)?,
            added_at: row
                .get::<_, String>(2)?
                .parse::<DateTime<Utc>>()
                .unwrap_or_else(|_| Utc::now()),
            last_scanned_at: row
                .get::<_, Option<String>>(3)?
                .and_then(|s| s.parse::<DateTime<Utc>>().ok()),
            is_active: row.get::<_, bool>(4)?,
            file_count: row.get(5)?,
        })
    }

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
            created_at: row
                .get::<_, Option<String>>(9)?
                .and_then(|s| s.parse::<DateTime<Utc>>().ok()),
            modified_at: row
                .get::<_, Option<String>>(10)?
                .and_then(|s| s.parse::<DateTime<Utc>>().ok()),
            modified_epoch: row.get(11)?,
            indexed_at: row
                .get::<_, String>(12)?
                .parse::<DateTime<Utc>>()
                .unwrap_or_else(|_| Utc::now()),
            thumbnail_path: row.get(13)?,
            perceptual_hash: row.get(14)?,
            ocr_status: IndexingStatus::from_str(&row.get::<_, String>(15)?),
            embedding_status: IndexingStatus::from_str(&row.get::<_, String>(16)?),
            ocr_text: row.get(17)?,
            ocr_confidence: row.get(18)?,
            ocr_engine: row.get(19)?,
            embedding_model: row.get(20)?,
            last_error: row.get(21)?,
        })
    }

    /// Build a safe FTS5 MATCH query from user input with prefix matching.
    pub fn prepare_fts_query(query: &str) -> String {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return String::new();
        }

        // Strip FTS5 special operators while keeping alphanumeric tokens intact
        let tokens: Vec<String> = trimmed
            .split_whitespace()
            .filter_map(|raw| {
                let cleaned: String = raw
                    .chars()
                    .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                    .collect();
                if cleaned.is_empty() {
                    None
                } else {
                    Some(format!("\"{}\"*", cleaned))
                }
            })
            .collect();

        tokens.join(" ")
    }
}
