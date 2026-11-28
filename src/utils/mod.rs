//! Utility helpers for paths, formatting, and date parsing.

use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use std::path::PathBuf;

/// Returns the default local data directory (`%LOCALAPPDATA%/ScreenshotOrganizer`).
pub fn get_data_dir() -> PathBuf {
    let base = dirs::data_local_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("ScreenshotOrganizer")
}

/// Format byte size into a human-readable string.
pub fn format_file_size(bytes: i64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;

    let b = bytes.max(0) as f64;
    if b >= GB {
        format!("{:.2} GB", b / GB)
    } else if b >= MB {
        format!("{:.1} MB", b / MB)
    } else if b >= KB {
        format!("{:.1} KB", b / KB)
    } else {
        format!("{} B", bytes.max(0))
    }
}

/// Format image dimensions for UI display.
pub fn format_dimensions(width: u32, height: u32) -> String {
    if width == 0 || height == 0 {
        "Unknown".to_string()
    } else {
        format!("{} × {}", width, height)
    }
}

/// Format estimated seconds remaining for indexing telemetry.
pub fn format_eta(seconds: Option<f64>) -> String {
    match seconds {
        None => "—".to_string(),
        Some(s) if s <= 1.0 => "< 1s".to_string(),
        Some(s) if s < 60.0 => format!("{}s", s.round() as u64),
        Some(s) if s < 3600.0 => {
            let m = (s / 60.0).floor() as u64;
            let rem = (s % 60.0).round() as u64;
            format!("{}m {}s", m, rem)
        }
        Some(s) => {
            let h = (s / 3600.0).floor() as u64;
            let m = ((s % 3600.0) / 60.0).round() as u64;
            format!("{}h {}m", h, m)
        }
    }
}

/// Parse an optional YYYY-MM-DD start-of-day UTC timestamp.
pub fn parse_date_start(date_str: &str) -> Option<DateTime<Utc>> {
    let trimmed = date_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let naive = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d").ok()?;
    let dt = naive.and_hms_opt(0, 0, 0)?;
    Some(Utc.from_utc_datetime(&dt))
}

/// Parse an optional YYYY-MM-DD end-of-day UTC timestamp.
pub fn parse_date_end(date_str: &str) -> Option<DateTime<Utc>> {
    let trimmed = date_str.trim();
    if trimmed.is_empty() {
        return None;
    }
    let naive = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d").ok()?;
    let dt = naive.and_hms_opt(23, 59, 59)?;
    Some(Utc.from_utc_datetime(&dt))
}
