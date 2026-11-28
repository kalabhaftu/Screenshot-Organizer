// Database schema creation and migrations
use rusqlite::Connection;
use anyhow::Result;

/// Initialize the database schema
pub fn initialize_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch("PRAGMA journal_mode=WAL;")?;
    conn.execute_batch("PRAGMA synchronous=NORMAL;")?;
    conn.execute_batch("PRAGMA foreign_keys=ON;")?;
    conn.execute_batch("PRAGMA cache_size=-64000;")?; // 64MB cache

    conn.execute_batch(
        "
        -- Managed folders table
        CREATE TABLE IF NOT EXISTS folders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT NOT NULL UNIQUE,
            added_at TEXT NOT NULL DEFAULT (datetime('now')),
            last_scanned_at TEXT,
            is_active INTEGER NOT NULL DEFAULT 1,
            file_count INTEGER NOT NULL DEFAULT 0
        );

        -- Screenshots table
        CREATE TABLE IF NOT EXISTS screenshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT NOT NULL UNIQUE,
            file_name TEXT NOT NULL,
            folder_id INTEGER NOT NULL,
            file_size INTEGER NOT NULL,
            file_hash TEXT NOT NULL,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            format TEXT NOT NULL DEFAULT '',
            created_at TEXT,
            modified_at TEXT,
            indexed_at TEXT NOT NULL DEFAULT (datetime('now')),
            thumbnail_path TEXT,
            perceptual_hash TEXT,
            ocr_status TEXT NOT NULL DEFAULT 'pending',
            embedding_status TEXT NOT NULL DEFAULT 'pending',
            ocr_text TEXT,
            ocr_confidence REAL,
            FOREIGN KEY (folder_id) REFERENCES folders(id) ON DELETE CASCADE
        );

        -- OCR regions table (stores bounding boxes)
        CREATE TABLE IF NOT EXISTS ocr_regions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            screenshot_id INTEGER NOT NULL,
            text TEXT NOT NULL,
            confidence REAL NOT NULL DEFAULT 0.0,
            x REAL NOT NULL DEFAULT 0.0,
            y REAL NOT NULL DEFAULT 0.0,
            width REAL NOT NULL DEFAULT 0.0,
            height REAL NOT NULL DEFAULT 0.0,
            FOREIGN KEY (screenshot_id) REFERENCES screenshots(id) ON DELETE CASCADE
        );

        -- Image embeddings table (stores CLIP/SigLIP vectors)
        CREATE TABLE IF NOT EXISTS embeddings (
            screenshot_id INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL,
            model_name TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT (datetime('now')),
            FOREIGN KEY (screenshot_id) REFERENCES screenshots(id) ON DELETE CASCADE
        );

        -- FTS5 full-text search index
        CREATE VIRTUAL TABLE IF NOT EXISTS screenshots_fts USING fts5(
            file_name,
            ocr_text,
            content=screenshots,
            content_rowid=id,
            tokenize='porter unicode61 remove_diacritics 2'
        );

        -- Triggers to keep FTS5 index synchronized
        CREATE TRIGGER IF NOT EXISTS screenshots_fts_insert AFTER INSERT ON screenshots BEGIN
            INSERT INTO screenshots_fts(rowid, file_name, ocr_text)
            VALUES (new.id, new.file_name, new.ocr_text);
        END;

        CREATE TRIGGER IF NOT EXISTS screenshots_fts_delete AFTER DELETE ON screenshots BEGIN
            INSERT INTO screenshots_fts(screenshots_fts, rowid, file_name, ocr_text)
            VALUES ('delete', old.id, old.file_name, old.ocr_text);
        END;

        CREATE TRIGGER IF NOT EXISTS screenshots_fts_update AFTER UPDATE OF file_name, ocr_text ON screenshots BEGIN
            INSERT INTO screenshots_fts(screenshots_fts, rowid, file_name, ocr_text)
            VALUES ('delete', old.id, old.file_name, old.ocr_text);
            INSERT INTO screenshots_fts(rowid, file_name, ocr_text)
            VALUES (new.id, new.file_name, new.ocr_text);
        END;

        -- Indexes for common queries
        CREATE INDEX IF NOT EXISTS idx_screenshots_folder ON screenshots(folder_id);
        CREATE INDEX IF NOT EXISTS idx_screenshots_hash ON screenshots(file_hash);
        CREATE INDEX IF NOT EXISTS idx_screenshots_phash ON screenshots(perceptual_hash);
        CREATE INDEX IF NOT EXISTS idx_screenshots_ocr_status ON screenshots(ocr_status);
        CREATE INDEX IF NOT EXISTS idx_screenshots_embedding_status ON screenshots(embedding_status);
        CREATE INDEX IF NOT EXISTS idx_screenshots_format ON screenshots(format);
        CREATE INDEX IF NOT EXISTS idx_screenshots_created ON screenshots(created_at);
        CREATE INDEX IF NOT EXISTS idx_ocr_regions_screenshot ON ocr_regions(screenshot_id);

        -- Application settings table
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        -- Schema version tracking
        INSERT OR IGNORE INTO app_settings(key, value) VALUES ('schema_version', '1');
        "
    )?;

    Ok(())
}
