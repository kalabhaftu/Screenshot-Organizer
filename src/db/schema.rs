//! SQLite schema initialization, FTS5 setup, and idempotent migrations.

use anyhow::Result;
use rusqlite::Connection;
use std::time::Duration;

/// Initialize SQLite pragmas, core tables, FTS5 triggers, indexes, and migrations.
pub fn initialize_schema(conn: &Connection) -> Result<()> {
    conn.busy_timeout(Duration::from_millis(5000))?;
    conn.execute_batch(
        "
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA foreign_keys=ON;
        PRAGMA cache_size=-64000;
        PRAGMA temp_store=MEMORY;
        ",
    )?;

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
            modified_epoch INTEGER,
            indexed_at TEXT NOT NULL DEFAULT (datetime('now')),
            thumbnail_path TEXT,
            perceptual_hash TEXT,
            ocr_status TEXT NOT NULL DEFAULT 'pending',
            embedding_status TEXT NOT NULL DEFAULT 'pending',
            ocr_text TEXT,
            ocr_confidence REAL,
            ocr_engine TEXT,
            embedding_model TEXT,
            last_error TEXT,
            FOREIGN KEY (folder_id) REFERENCES folders(id) ON DELETE CASCADE
        );

        -- OCR regions table (pixel bounding boxes in source screenshot space)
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

        -- Image embeddings table (L2-normalized float32 little-endian BLOBs)
        CREATE TABLE IF NOT EXISTS embeddings (
            screenshot_id INTEGER PRIMARY KEY,
            embedding BLOB NOT NULL,
            model_name TEXT NOT NULL DEFAULT '',
            dimension INTEGER NOT NULL DEFAULT 512,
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

        -- Triggers to keep FTS5 index synchronized automatically
        CREATE TRIGGER IF NOT EXISTS screenshots_fts_insert AFTER INSERT ON screenshots BEGIN
            INSERT INTO screenshots_fts(rowid, file_name, ocr_text)
            VALUES (new.id, new.file_name, COALESCE(new.ocr_text, ''));
        END;

        CREATE TRIGGER IF NOT EXISTS screenshots_fts_delete AFTER DELETE ON screenshots BEGIN
            INSERT INTO screenshots_fts(screenshots_fts, rowid, file_name, ocr_text)
            VALUES ('delete', old.id, old.file_name, COALESCE(old.ocr_text, ''));
        END;

        CREATE TRIGGER IF NOT EXISTS screenshots_fts_update AFTER UPDATE OF file_name, ocr_text ON screenshots BEGIN
            INSERT INTO screenshots_fts(screenshots_fts, rowid, file_name, ocr_text)
            VALUES ('delete', old.id, old.file_name, COALESCE(old.ocr_text, ''));
            INSERT INTO screenshots_fts(rowid, file_name, ocr_text)
            VALUES (new.id, new.file_name, COALESCE(new.ocr_text, ''));
        END;

        -- Indexes for common queries & filters
        CREATE INDEX IF NOT EXISTS idx_screenshots_folder ON screenshots(folder_id);
        CREATE INDEX IF NOT EXISTS idx_screenshots_hash ON screenshots(file_hash);
        CREATE INDEX IF NOT EXISTS idx_screenshots_phash ON screenshots(perceptual_hash);
        CREATE INDEX IF NOT EXISTS idx_screenshots_ocr_status ON screenshots(ocr_status);
        CREATE INDEX IF NOT EXISTS idx_screenshots_embedding_status ON screenshots(embedding_status);
        CREATE INDEX IF NOT EXISTS idx_screenshots_format ON screenshots(format);
        CREATE INDEX IF NOT EXISTS idx_screenshots_created ON screenshots(created_at);
        CREATE INDEX IF NOT EXISTS idx_screenshots_modified ON screenshots(modified_at);
        CREATE INDEX IF NOT EXISTS idx_screenshots_dims ON screenshots(width, height);
        CREATE INDEX IF NOT EXISTS idx_ocr_regions_screenshot ON ocr_regions(screenshot_id);

        -- Application settings table
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        INSERT OR IGNORE INTO app_settings(key, value) VALUES ('schema_version', '2');
        ",
    )?;

    migrate_columns(conn)?;
    Ok(())
}

/// Safely add new columns to databases created with schema v1.
fn migrate_columns(conn: &Connection) -> Result<()> {
    let existing_cols: Vec<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(screenshots)")?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows
    };

    let migrations = [
        ("modified_epoch", "ALTER TABLE screenshots ADD COLUMN modified_epoch INTEGER"),
        ("ocr_engine", "ALTER TABLE screenshots ADD COLUMN ocr_engine TEXT"),
        ("embedding_model", "ALTER TABLE screenshots ADD COLUMN embedding_model TEXT"),
        ("last_error", "ALTER TABLE screenshots ADD COLUMN last_error TEXT"),
    ];

    for (col, sql) in migrations {
        if !existing_cols.iter().any(|c| c == col) {
            conn.execute(sql, [])?;
        }
    }

    let emb_cols: Vec<String> = {
        let mut stmt = conn.prepare("PRAGMA table_info(embeddings)")?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(1))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows
    };
    if !emb_cols.iter().any(|c| c == "dimension") {
        conn.execute(
            "ALTER TABLE embeddings ADD COLUMN dimension INTEGER NOT NULL DEFAULT 512",
            [],
        )?;
    }

    conn.execute(
        "INSERT OR REPLACE INTO app_settings(key, value) VALUES ('schema_version', '2')",
        [],
    )?;

    Ok(())
}
