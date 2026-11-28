//! Hybrid search engine combining exact OCR matching, FTS5 BM25, typo-tolerant
//! fuzzy matching, CLIP semantic visual similarity, filename matching, and filters.

use anyhow::Result;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::Instant;
use strsim::damerau_levenshtein;
use tracing::debug;

use crate::ai::embeddings::EmbeddingEngine;
use crate::db::Repository;
use crate::models::{
    IndexingStatus, OcrRegion, RankingWeights, Screenshot, SearchQuery, SearchResponse,
    SearchResult, SortOrder,
};

/// Hybrid search engine combining lexical, fuzzy, filename, and visual neural signals.
pub struct SearchEngine {
    repo: Arc<Repository>,
    weights: std::sync::RwLock<RankingWeights>,
}

impl SearchEngine {
    pub fn new(repo: Arc<Repository>, weights: RankingWeights) -> Self {
        Self {
            repo,
            weights: std::sync::RwLock::new(weights),
        }
    }

    pub fn update_weights(&self, weights: RankingWeights) {
        if let Ok(mut guard) = self.weights.write() {
            *guard = weights;
        }
    }

    pub fn weights(&self) -> RankingWeights {
        *self.weights.read().unwrap_or_else(|p| p.into_inner())
    }

    /// Execute a hybrid search (or filtered browse if `query.text` is empty).
    pub fn search(
        &self,
        query: &SearchQuery,
        embeddings: Option<&EmbeddingEngine>,
    ) -> Result<SearchResponse> {
        let start = Instant::now();
        let trimmed = query.text.trim();

        if trimmed.is_empty() {
            return self.browse(query, start);
        }

        let weights = self.weights();
        let parsed = ParsedQuery::parse(trimmed);

        // Candidate score accumulator keyed by screenshot id
        let mut candidates: HashMap<i64, CandidateScores> = HashMap::new();

        // 1. SQLite FTS5 full-text search (phrase + BM25 prefix terms)
        if !parsed.fts_terms.is_empty() {
            if let Ok(fts_hits) = self.repo.search_text(trimmed, 400) {
                for (id, bm25) in fts_hits {
                    let entry = candidates.entry(id).or_default();
                    entry.fts = entry.fts.max(Self::normalize_bm25(bm25));
                }
            }
            if parsed.fts_terms.len() > 1 {
                if let Ok(phrase_hits) = self.repo.search_phrase(trimmed, 200) {
                    for (id, bm25) in phrase_hits {
                        let entry = candidates.entry(id).or_default();
                        let s = Self::normalize_bm25(bm25);
                        entry.fts = entry.fts.max((s * 1.15).min(1.0));
                        entry.exact_ocr = entry.exact_ocr.max(0.85);
                    }
                }
            }
        }

        // 2. Exact OCR / special token (@username, phrases) + Filename + Typo-tolerant fuzzy scan
        let docs = self.repo.get_all_searchable_docs()?;
        for doc in &docs {
            let fn_score = Self::compute_filename_score_parsed(&doc.file_name, &parsed);
            if fn_score > 0.0 {
                candidates.entry(doc.id).or_default().filename = fn_score;
            }

            if !doc.ocr_text.is_empty() {
                let exact_score = Self::compute_exact_ocr_score(&doc.ocr_text, &parsed);
                if exact_score > 0.0 {
                    let e = candidates.entry(doc.id).or_default();
                    e.exact_ocr = e.exact_ocr.max(exact_score);
                } else if query.use_fuzzy && !parsed.fuzzy_terms.is_empty() {
                    let fuzzy_score = Self::compute_fuzzy_ocr_score(&doc.ocr_text, &parsed);
                    if fuzzy_score > 0.0 {
                        candidates.entry(doc.id).or_default().fuzzy = fuzzy_score;
                    }
                }
            }
        }

        // 3. Semantic visual search (CLIP/SigLIP cosine similarity)
        let mut used_semantic = false;
        if query.use_semantic {
            if let Some(emb_engine) = embeddings {
                if emb_engine.is_ready() {
                    if let Ok(sem_hits) = emb_engine.search_by_text(trimmed, 300) {
                        used_semantic = true;
                        for (id, raw_cosine) in sem_hits {
                            let calibrated = Self::calibrate_clip_similarity(raw_cosine);
                            if calibrated > 0.05 {
                                candidates.entry(id).or_default().semantic = calibrated;
                            }
                        }
                    }
                }
            }
        }

        if candidates.is_empty() {
            return Ok(SearchResponse {
                results: Vec::new(),
                total_matches: 0,
                elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                used_semantic,
            });
        }

        // Fetch full Screenshot records for all candidate IDs
        let candidate_ids: Vec<i64> = candidates.keys().copied().collect();
        let screenshots_map = self.repo.get_screenshots_by_ids(&candidate_ids)?;

        // Prepare duplicate hash set only if duplicates_only filter is active
        let dup_ids = if query.duplicates_only {
            Some(self.find_duplicate_id_set()?)
        } else {
            None
        };

        let mut ranked: Vec<SearchResult> = Vec::with_capacity(candidates.len());
        for (id, sc) in candidates {
            let Some(ss) = screenshots_map.get(&id) else {
                continue;
            };
            if !Self::matches_filters(ss, query, dup_ids.as_ref()) {
                continue;
            }

            let combined = Self::combine_scores(&sc, &weights);
            if combined <= 0.001 {
                continue;
            }

            let matched_text = ss
                .ocr_text
                .as_deref()
                .and_then(|t| Self::extract_match_context_parsed(t, &parsed));

            ranked.push(SearchResult {
                screenshot: ss.clone(),
                exact_ocr_score: sc.exact_ocr,
                fts_score: sc.fts,
                fuzzy_score: sc.fuzzy,
                semantic_score: sc.semantic,
                filename_score: sc.filename,
                combined_score: combined,
                matched_text,
                matched_regions: Vec::new(),
            });
        }

        // Sort according to user sort selection (default Relevance)
        Self::sort_results(&mut ranked, query.sort_order);

        let total_matches = ranked.len();
        let limit = if query.limit == 0 { 100 } else { query.limit };
        let mut page: Vec<SearchResult> = ranked
            .into_iter()
            .skip(query.offset)
            .take(limit)
            .collect();

        // Populate matching OCR regions for displayed results so preview highlights immediately
        for res in &mut page {
            if res.exact_ocr_score > 0.0 || res.fts_score > 0.0 || res.fuzzy_score > 0.0 {
                if let Ok(regions) = self.repo.get_ocr_regions(res.screenshot.id) {
                    res.matched_regions = Self::filter_matching_regions(&regions, &parsed);
                }
            }
        }

        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        debug!(
            "Hybrid search '{}' -> {} hits (total {}) in {:.2} ms",
            trimmed,
            page.len(),
            total_matches,
            elapsed_ms
        );

        Ok(SearchResponse {
            results: page,
            total_matches,
            elapsed_ms,
            used_semantic,
        })
    }

    fn browse(&self, query: &SearchQuery, start: Instant) -> Result<SearchResponse> {
        let (items, total_count) = self.repo.browse_filtered(query)?;
        let results = items
            .into_iter()
            .map(|s| SearchResult {
                screenshot: s,
                exact_ocr_score: 0.0,
                fts_score: 0.0,
                fuzzy_score: 0.0,
                semantic_score: 0.0,
                filename_score: 0.0,
                combined_score: 0.0,
                matched_text: None,
                matched_regions: Vec::new(),
            })
            .collect();

        Ok(SearchResponse {
            results,
            total_matches: total_count,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            used_semantic: false,
        })
    }

    fn sort_results(results: &mut [SearchResult], order: SortOrder) {
        match order {
            SortOrder::Relevance => {
                results.sort_by(|a, b| {
                    b.combined_score
                        .total_cmp(&a.combined_score)
                        .then_with(|| b.screenshot.id.cmp(&a.screenshot.id))
                });
            }
            SortOrder::Newest => {
                results.sort_by(|a, b| {
                    let ta = a.screenshot.modified_at.or(a.screenshot.created_at);
                    let tb = b.screenshot.modified_at.or(b.screenshot.created_at);
                    tb.cmp(&ta).then_with(|| b.screenshot.id.cmp(&a.screenshot.id))
                });
            }
            SortOrder::Oldest => {
                results.sort_by(|a, b| {
                    let ta = a.screenshot.modified_at.or(a.screenshot.created_at);
                    let tb = b.screenshot.modified_at.or(b.screenshot.created_at);
                    ta.cmp(&tb).then_with(|| a.screenshot.id.cmp(&b.screenshot.id))
                });
            }
            SortOrder::FilenameAsc => {
                results.sort_by(|a, b| {
                    a.screenshot
                        .file_name
                        .to_ascii_lowercase()
                        .cmp(&b.screenshot.file_name.to_ascii_lowercase())
                });
            }
            SortOrder::Largest => {
                results.sort_by(|a, b| b.screenshot.file_size.cmp(&a.screenshot.file_size));
            }
        }
    }

    /// Combine component scores while guaranteeing exact OCR matches rank ahead of pure visual similarity.
    pub fn combine_scores(sc: &CandidateScores, w: &RankingWeights) -> f64 {
        let weighted_sum = sc.exact_ocr * w.exact_ocr_weight
            + sc.fts * w.fts_weight
            + sc.fuzzy * w.fuzzy_weight
            + sc.semantic * w.semantic_weight
            + sc.filename * w.filename_weight;

        let weight_total = (w.exact_ocr_weight
            + w.fts_weight
            + w.fuzzy_weight
            + w.semantic_weight
            + w.filename_weight)
            .max(1e-6);

        let base = (weighted_sum / weight_total).clamp(0.0, 1.0);

        // Priority tiering so exact OCR matches are never buried by semantic guesswork
        if sc.exact_ocr >= 0.85 {
            (0.65 + 0.35 * base).clamp(0.0, 1.0)
        } else if sc.exact_ocr > 0.0 || sc.fts > 0.4 {
            (0.35 + 0.60 * base).clamp(0.0, 1.0)
        } else {
            (base * 0.85).clamp(0.0, 1.0)
        }
    }

    /// Normalize SQLite BM25 (negative float; more negative = stronger match) to 0.0..=1.0.
    pub fn normalize_fts_score(bm25_rank: f64) -> f64 {
        Self::normalize_bm25(bm25_rank)
    }

    fn normalize_bm25(bm25_rank: f64) -> f64 {
        let mag = bm25_rank.abs();
        if mag == 0.0 {
            return 0.0;
        }
        (mag / (1.0 + mag)).clamp(0.0, 1.0)
    }

    /// Map CLIP cosine similarity (~0.17 baseline noise .. ~0.35 strong .. 1.0 exact)
    /// monotonically into `0.0..=1.0` while preserving ordering in the high-similarity tail.
    pub fn calibrate_clip_similarity(cosine: f32) -> f64 {
        let c = cosine as f64;
        if c <= 0.16 {
            0.0
        } else if c <= 0.36 {
            ((c - 0.16) / 0.20) * 0.85
        } else {
            (0.85 + ((c - 0.36) / 0.64) * 0.15).clamp(0.85, 1.0)
        }
    }

    /// Score exact substring, word-boundary, phrase, and symbol (`@username`) matches in OCR text.
    fn compute_exact_ocr_score(ocr_text: &str, parsed: &ParsedQuery) -> f64 {
        let text_lower = ocr_text.to_lowercase();

        // Quoted phrases must match verbatim
        for phrase in &parsed.phrases {
            if !text_lower.contains(phrase.as_str()) {
                return 0.0;
            }
        }
        if !parsed.phrases.is_empty() {
            return 1.0;
        }

        // Full unquoted phrase contiguous match (e.g., "TikTok profile")
        if parsed.terms.len() > 1 && text_lower.contains(&parsed.full_lower) {
            return 1.0;
        }

        if parsed.terms.is_empty() {
            return 0.0;
        }

        let mut matched_weight = 0.0;
        let mut exact_word_hits = 0usize;

        for term in &parsed.terms {
            if term.starts_with('@') || term.starts_with('#') || term.contains('.') || term.contains('_') {
                // Exact handle/identifier substring match
                if text_lower.contains(term.as_str()) {
                    matched_weight += 1.0;
                    exact_word_hits += 1;
                }
            } else if Self::contains_whole_word(&text_lower, term) {
                matched_weight += 1.0;
                exact_word_hits += 1;
            } else if term.len() >= 3 && text_lower.contains(term.as_str()) {
                matched_weight += 0.65;
            }
        }

        if matched_weight == 0.0 {
            return 0.0;
        }

        let coverage = matched_weight / parsed.terms.len() as f64;
        if exact_word_hits == parsed.terms.len() {
            0.95
        } else {
            (coverage * 0.85).clamp(0.0, 0.94)
        }
    }

    fn contains_whole_word(haystack_lower: &str, needle_lower: &str) -> bool {
        let mut start = 0usize;
        while let Some(pos) = haystack_lower[start..].find(needle_lower) {
            let abs = start + pos;
            let before_ok = abs == 0
                || !haystack_lower[..abs]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            let end = abs + needle_lower.len();
            let after_ok = end >= haystack_lower.len()
                || !haystack_lower[end..]
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            if before_ok && after_ok {
                return true;
            }
            start = abs + needle_lower.len().max(1);
        }
        false
    }

    /// Typo-tolerant fuzzy word matching against OCR text using Damerau-Levenshtein distance.
    fn compute_fuzzy_ocr_score(ocr_text: &str, parsed: &ParsedQuery) -> f64 {
        let words: Vec<String> = ocr_text
            .split(|c: char| !c.is_alphanumeric() && c != '@' && c != '_' && c != '-')
            .filter(|w| w.len() >= 3)
            .map(|w| w.to_lowercase())
            .collect();

        if words.is_empty() || parsed.fuzzy_terms.is_empty() {
            return 0.0;
        }

        let mut total = 0.0;
        for qterm in &parsed.fuzzy_terms {
            let max_dist = if qterm.len() >= 7 { 2 } else { 1 };
            let mut best = 0.0f64;
            for word in &words {
                if word.len().abs_diff(qterm.len()) > max_dist {
                    continue;
                }
                let dist = damerau_levenshtein(qterm, word);
                if dist <= max_dist {
                    let sim = 1.0 - (dist as f64 / qterm.len().max(word.len()) as f64);
                    if sim > best {
                        best = sim;
                    }
                }
            }
            total += best;
        }

        (total / parsed.fuzzy_terms.len() as f64).clamp(0.0, 1.0)
    }

    /// Filename matching score (`0.0..=1.0`) supporting exact, substring, multi-term, and typo tolerance.
    pub fn compute_filename_score(filename: &str, query: &str) -> f64 {
        let parsed = ParsedQuery::parse(query);
        Self::compute_filename_score_parsed(filename, &parsed)
    }

    fn compute_filename_score_parsed(filename: &str, parsed: &ParsedQuery) -> f64 {
        let fname_lower = filename.to_lowercase();
        let stem = fname_lower
            .rsplit_once('.')
            .map(|(s, _)| s)
            .unwrap_or(&fname_lower);

        if stem == parsed.full_lower || fname_lower == parsed.full_lower {
            return 1.0;
        }
        if fname_lower.contains(&parsed.full_lower) && !parsed.full_lower.is_empty() {
            return 0.85;
        }

        if parsed.terms.is_empty() {
            return 0.0;
        }
        let matched = parsed
            .terms
            .iter()
            .filter(|t| fname_lower.contains(t.as_str()))
            .count();
        if matched > 0 {
            return (matched as f64 / parsed.terms.len() as f64) * 0.65;
        }
        0.0
    }

    fn matches_filters(
        s: &Screenshot,
        query: &SearchQuery,
        dup_ids: Option<&HashSet<i64>>,
    ) -> bool {
        if let Some(fid) = query.folder_id {
            if s.folder_id != fid {
                return false;
            }
        }
        if let Some(ref fmt) = query.format_filter {
            let f = fmt.trim().to_ascii_lowercase();
            if !f.is_empty() && f != "all" {
                let sf = s.format.to_ascii_lowercase();
                let matches_fmt = match f.as_str() {
                    "jpg" | "jpeg" => sf == "jpg" || sf == "jpeg",
                    "tiff" | "tif" => sf == "tiff" || sf == "tif",
                    other => sf == other,
                };
                if !matches_fmt {
                    return false;
                }
            }
        }
        let ts = s.modified_at.or(s.created_at).unwrap_or(s.indexed_at);
        if let Some(ref from) = query.date_from {
            if ts < *from {
                return false;
            }
        }
        if let Some(ref to) = query.date_to {
            if ts > *to {
                return false;
            }
        }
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
        if let Some(status) = query.status_filter {
            match status {
                IndexingStatus::Failed => {
                    if s.ocr_status != IndexingStatus::Failed
                        && s.embedding_status != IndexingStatus::Failed
                    {
                        return false;
                    }
                }
                IndexingStatus::Pending => {
                    if s.ocr_status != IndexingStatus::Pending
                        && s.embedding_status != IndexingStatus::Pending
                    {
                        return false;
                    }
                }
                other => {
                    if s.ocr_status != other {
                        return false;
                    }
                }
            }
        }
        if let Some(dups) = dup_ids {
            if !dups.contains(&s.id) {
                return false;
            }
        }
        true
    }

    fn find_duplicate_id_set(&self) -> Result<HashSet<i64>> {
        let all = self.repo.get_all_for_duplicate_scan()?;
        let mut by_file_hash: HashMap<&str, Vec<i64>> = HashMap::new();
        let mut by_phash: HashMap<&str, Vec<i64>> = HashMap::new();
        for s in &all {
            by_file_hash.entry(&s.file_hash).or_default().push(s.id);
            if let Some(ref ph) = s.perceptual_hash {
                by_phash.entry(ph).or_default().push(s.id);
            }
        }
        let mut set = HashSet::new();
        for ids in by_file_hash.values().chain(by_phash.values()) {
            if ids.len() > 1 {
                for &id in ids {
                    set.insert(id);
                }
            }
        }
        Ok(set)
    }

    /// Extract a readable snippet around the first matching OCR term.
    pub fn extract_match_context(text: &str, query: &str) -> Option<String> {
        let parsed = ParsedQuery::parse(query);
        Self::extract_match_context_parsed(text, &parsed)
    }

    fn extract_match_context_parsed(text: &str, parsed: &ParsedQuery) -> Option<String> {
        let text_lower = text.to_lowercase();
        let candidates: Vec<&str> = parsed
            .phrases
            .iter()
            .map(|s| s.as_str())
            .chain(parsed.terms.iter().map(|s| s.as_str()))
            .collect();

        for term in candidates {
            if term.is_empty() {
                continue;
            }
            if let Some(pos) = text_lower.find(term) {
                // Walk char boundaries safely
                let mut start = pos.saturating_sub(36);
                while start > 0 && !text.is_char_boundary(start) {
                    start -= 1;
                }
                let mut end = (pos + term.len() + 44).min(text.len());
                while end < text.len() && !text.is_char_boundary(end) {
                    end += 1;
                }
                let snippet = text[start..end].replace(['\n', '\r'], " ");
                let prefix = if start > 0 { "…" } else { "" };
                let suffix = if end < text.len() { "…" } else { "" };
                return Some(format!("{}{}{}", prefix, snippet.trim(), suffix));
            }
        }
        None
    }

    fn filter_matching_regions(regions: &[OcrRegion], parsed: &ParsedQuery) -> Vec<OcrRegion> {
        regions
            .iter()
            .filter(|r| {
                let r_lower = r.text.to_lowercase();
                if parsed.phrases.iter().any(|p| r_lower.contains(p.as_str())) {
                    return true;
                }
                parsed.terms.iter().any(|t| r_lower.contains(t.as_str()))
            })
            .cloned()
            .collect()
    }
}

/// Breakdown of search scores before hybrid weighting.
#[derive(Debug, Clone, Default)]
pub struct CandidateScores {
    pub exact_ocr: f64,
    pub fts: f64,
    pub fuzzy: f64,
    pub semantic: f64,
    pub filename: f64,
}

#[derive(Debug, Clone)]
struct ParsedQuery {
    full_lower: String,
    phrases: Vec<String>,
    terms: Vec<String>,
    fts_terms: Vec<String>,
    fuzzy_terms: Vec<String>,
}

impl ParsedQuery {
    fn parse(raw: &str) -> Self {
        let lower = raw.trim().to_lowercase();
        let mut phrases = Vec::new();
        let mut remainder = String::new();
        let mut in_quotes = false;
        let mut current_phrase = String::new();

        for ch in lower.chars() {
            if ch == '"' {
                if in_quotes {
                    let p = current_phrase.trim().to_string();
                    if !p.is_empty() {
                        phrases.push(p);
                    }
                    current_phrase.clear();
                    in_quotes = false;
                } else {
                    in_quotes = true;
                }
            } else if in_quotes {
                current_phrase.push(ch);
            } else {
                remainder.push(ch);
            }
        }
        if !current_phrase.trim().is_empty() {
            remainder.push(' ');
            remainder.push_str(&current_phrase);
        }

        let mut terms: Vec<String> = remainder
            .split_whitespace()
            .map(|s| s.to_string())
            .filter(|s| !s.is_empty())
            .collect();

        for p in &phrases {
            for w in p.split_whitespace() {
                if !terms.iter().any(|t| t == w) {
                    terms.push(w.to_string());
                }
            }
        }

        let fts_terms: Vec<String> = terms
            .iter()
            .filter_map(|t| {
                let c: String = t
                    .chars()
                    .filter(|ch| ch.is_alphanumeric() || *ch == '_' || *ch == '-')
                    .collect();
                if c.is_empty() {
                    None
                } else {
                    Some(c)
                }
            })
            .collect();

        let fuzzy_terms: Vec<String> = fts_terms
            .iter()
            .filter(|t| t.len() >= 4)
            .cloned()
            .collect();

        Self {
            full_lower: lower,
            phrases,
            terms,
            fts_terms,
            fuzzy_terms,
        }
    }
}
