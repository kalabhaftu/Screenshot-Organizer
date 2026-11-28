// Hybrid search engine combining text, semantic, and filename search
use anyhow::Result;
use std::collections::HashMap;
use std::sync::Arc;
use tracing::{debug, info};

use crate::db::Repository;
use crate::models::{AppConfig, Screenshot, SearchQuery, SearchResult};

/// Hybrid search engine combining multiple ranking signals
pub struct SearchEngine {
    repo: Arc<Repository>,
    config: AppConfig,
}

impl SearchEngine {
    pub fn new(repo: Arc<Repository>, config: AppConfig) -> Self {
        Self { repo, config }
    }

    /// Execute a hybrid search combining all available signals
    pub fn search(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        if query.text.trim().is_empty() {
            // No search text - return all screenshots with optional filters
            return self.browse(query);
        }

        let mut scores: HashMap<i64, SearchResult> = HashMap::new();

        // 1. FTS5 text search (OCR text + filename)
        let text_results = self.text_search(&query.text)?;
        for (id, text_score) in &text_results {
            if let Some(screenshot) = self.repo.get_screenshot(*id)? {
                let sr = scores.entry(*id).or_insert_with(|| SearchResult {
                    screenshot: screenshot.clone(),
                    text_score: 0.0,
                    semantic_score: 0.0,
                    filename_score: 0.0,
                    combined_score: 0.0,
                    matched_text: None,
                });
                // FTS5 rank is negative (more negative = better match)
                // Normalize to 0..1 range
                sr.text_score = Self::normalize_fts_score(*text_score);

                // Extract matched context
                sr.matched_text = screenshot.ocr_text.as_ref().and_then(|text| {
                    Self::extract_match_context(text, &query.text)
                });
            }
        }

        // 2. Filename matching
        let filename_results = self.filename_search(&query.text)?;
        for (id, fn_score) in &filename_results {
            if let Some(screenshot) = self.repo.get_screenshot(*id)? {
                let sr = scores.entry(*id).or_insert_with(|| SearchResult {
                    screenshot: screenshot.clone(),
                    text_score: 0.0,
                    semantic_score: 0.0,
                    filename_score: 0.0,
                    combined_score: 0.0,
                    matched_text: None,
                });
                sr.filename_score = *fn_score;
            }
        }

        // 3. Semantic search (if enabled and embeddings available)
        if query.use_semantic {
            let semantic_results = self.semantic_search(&query.text)?;
            for (id, sem_score) in &semantic_results {
                if let Some(screenshot) = self.repo.get_screenshot(*id)? {
                    let sr = scores.entry(*id).or_insert_with(|| SearchResult {
                        screenshot: screenshot.clone(),
                        text_score: 0.0,
                        semantic_score: 0.0,
                        filename_score: 0.0,
                        combined_score: 0.0,
                        matched_text: None,
                    });
                    sr.semantic_score = *sem_score;
                }
            }
        }

        // 4. Compute combined scores using weighted sum
        let mut results: Vec<SearchResult> = scores.into_values().collect();

        for result in &mut results {
            result.combined_score =
                result.text_score * self.config.search_text_weight
                + result.semantic_score * self.config.search_semantic_weight
                + result.filename_score * self.config.search_filename_weight;
        }

        // 5. Sort by combined score (descending)
        results.sort_by(|a, b| b.combined_score.partial_cmp(&a.combined_score).unwrap());

        // 6. Apply filters
        let results = self.apply_filters(results, query);

        // 7. Apply pagination
        let limit = if query.limit == 0 { 100 } else { query.limit };
        let results: Vec<SearchResult> = results
            .into_iter()
            .skip(query.offset)
            .take(limit)
            .collect();

        debug!("Search for '{}' returned {} results", query.text, results.len());
        Ok(results)
    }

    /// Browse all screenshots without text search
    fn browse(&self, query: &SearchQuery) -> Result<Vec<SearchResult>> {
        let limit = if query.limit == 0 { 100 } else { query.limit };
        let screenshots = self.repo.get_screenshots(
            query.folder_id,
            limit,
            query.offset,
        )?;

        let results: Vec<SearchResult> = screenshots
            .into_iter()
            .map(|s| SearchResult {
                screenshot: s,
                text_score: 0.0,
                semantic_score: 0.0,
                filename_score: 0.0,
                combined_score: 0.0,
                matched_text: None,
            })
            .collect();

        Ok(results)
    }

    /// FTS5 text search
    fn text_search(&self, query: &str) -> Result<Vec<(i64, f64)>> {
        self.repo.search_text(query, 200)
    }

    /// Filename matching using simple string similarity
    fn filename_search(&self, query: &str) -> Result<Vec<(i64, f64)>> {
        let query_lower = query.to_lowercase();
        let all = self.repo.get_screenshots(None, 10000, 0)?;

        let mut results = Vec::new();

        for screenshot in &all {
            let filename_lower = screenshot.file_name.to_lowercase();
            let score = Self::compute_filename_score(&filename_lower, &query_lower);
            if score > 0.0 {
                results.push((screenshot.id, score));
            }
        }

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        results.truncate(200);

        Ok(results)
    }

    /// Semantic search using embeddings
    fn semantic_search(&self, _query: &str) -> Result<Vec<(i64, f64)>> {
        // This will be implemented when CLIP/SigLIP integration is added
        // For now, return empty results
        // The actual implementation will:
        // 1. Convert query text to embedding using CLIP text encoder
        // 2. Compare against all stored image embeddings using cosine similarity
        // 3. Return top-k matches with scores
        Ok(vec![])
    }

    /// Apply search filters to results
    fn apply_filters(&self, results: Vec<SearchResult>, query: &SearchQuery) -> Vec<SearchResult> {
        results
            .into_iter()
            .filter(|r| {
                let s = &r.screenshot;

                // Folder filter
                if let Some(fid) = query.folder_id {
                    if s.folder_id != fid {
                        return false;
                    }
                }

                // Format filter
                if let Some(ref fmt) = query.format_filter {
                    if !s.format.eq_ignore_ascii_case(fmt) {
                        return false;
                    }
                }

                // Date range filter
                if let Some(ref from) = query.date_from {
                    if let Some(ref created) = s.created_at {
                        if created < from {
                            return false;
                        }
                    }
                }
                if let Some(ref to) = query.date_to {
                    if let Some(ref created) = s.created_at {
                        if created > to {
                            return false;
                        }
                    }
                }

                // Dimension filters
                if let Some(min_w) = query.min_width {
                    if s.width < min_w {
                        return false;
                    }
                }
                if let Some(min_h) = query.min_height {
                    if s.height < min_h {
                        return false;
                    }
                }
                if let Some(max_w) = query.max_width {
                    if s.width > max_w {
                        return false;
                    }
                }
                if let Some(max_h) = query.max_height {
                    if s.height > max_h {
                        return false;
                    }
                }

                // Status filter
                if let Some(ref status) = query.status_filter {
                    if s.ocr_status != *status {
                        return false;
                    }
                }

                true
            })
            .collect()
    }

    /// Normalize FTS5 rank score to 0..1 range
    fn normalize_fts_score(rank: f64) -> f64 {
        // FTS5 rank is negative, more negative = better
        // Convert to positive 0..1 scale
        let abs_rank = rank.abs();
        if abs_rank == 0.0 {
            return 0.0;
        }
        // Use inverse function to map to 0..1
        1.0 / (1.0 + abs_rank.recip())
    }

    /// Compute filename matching score
    fn compute_filename_score(filename: &str, query: &str) -> f64 {
        // Exact match
        if filename == query {
            return 1.0;
        }

        // Contains entire query
        if filename.contains(query) {
            return 0.8;
        }

        // Check individual words
        let query_words: Vec<&str> = query.split_whitespace().collect();
        let matched = query_words.iter().filter(|w| filename.contains(*w)).count();

        if matched > 0 {
            (matched as f64) / (query_words.len() as f64) * 0.5
        } else {
            0.0
        }
    }

    /// Extract matching context from OCR text
    fn extract_match_context(text: &str, query: &str) -> Option<String> {
        let text_lower = text.to_lowercase();
        let query_lower = query.to_lowercase();

        // Find the first occurrence of any query term
        let query_terms: Vec<&str> = query_lower.split_whitespace().collect();

        for term in &query_terms {
            if let Some(pos) = text_lower.find(term) {
                // Extract context around the match
                let start = pos.saturating_sub(40);
                let end = (pos + term.len() + 40).min(text.len());

                // Find word boundaries
                let context_start = if start > 0 {
                    text[start..].find(' ').map(|p| start + p + 1).unwrap_or(start)
                } else {
                    0
                };

                let context = &text[context_start..end];
                let prefix = if context_start > 0 { "…" } else { "" };
                let suffix = if end < text.len() { "…" } else { "" };

                return Some(format!("{}{}{}", prefix, context.trim(), suffix));
            }
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{IndexingStatus, Screenshot};
    use chrono::Utc;

    #[test]
    fn test_normalize_fts_score() {
        let score = SearchEngine::normalize_fts_score(-10.0);
        assert!(score > 0.0 && score <= 1.0);

        let score2 = SearchEngine::normalize_fts_score(-1.0);
        assert!(score2 > 0.0 && score2 <= 1.0);
    }

    #[test]
    fn test_filename_score() {
        assert_eq!(SearchEngine::compute_filename_score("test.png", "test.png"), 1.0);
        assert!(SearchEngine::compute_filename_score("my_test_file.png", "test") > 0.0);
        assert_eq!(SearchEngine::compute_filename_score("image.png", "xyz"), 0.0);
    }

    #[test]
    fn test_extract_match_context() {
        let text = "This is a long text with the word Configuration appearing somewhere in it.";
        let context = SearchEngine::extract_match_context(text, "configuration");
        assert!(context.is_some());
        assert!(context.unwrap().contains("Configuration"));
    }
}
