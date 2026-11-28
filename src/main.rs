#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use screenshot_organizer::models::{
    AppConfig, DuplicateGroup, IndexingStatus, LocalModelId, LocalModelInfo, ManagedFolder,
    OcrBackend, RankingWeights, Screenshot, SearchQuery, SearchResult, SortOrder,
};
use screenshot_organizer::processing::WatchEvent;
use screenshot_organizer::services::AppService;
use screenshot_organizer::utils::{
    format_dimensions, format_eta, format_file_size, get_data_dir, parse_date_end, parse_date_start,
};
use slint::{Image, Model, ModelRc, SharedString, Timer, TimerMode, VecModel};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, RwLock};
use std::time::Duration;
use tracing::{error, info, warn};

slint::include_modules!();

const PAGE_SIZE: usize = 120;

enum IndexJob {
    ScanAllAndProcess,
    ScanFolder { path: String, id: i64 },
    ProcessAiOnly,
    RetryFailed,
    ReindexAllOcr,
}

fn load_slint_image(path: &str) -> (Image, bool) {
    let p = Path::new(path);
    if path.is_empty() || !p.exists() {
        return (Image::default(), false);
    }
    match Image::load_from_path(p) {
        Ok(img) => (img, true),
        Err(e) => {
            warn!("Failed to load image {:?}: {}", p, e);
            (Image::default(), false)
        }
    }
}

fn screenshot_to_grid_item(
    s: &Screenshot,
    matched_text: Option<&str>,
    score_pct: i32,
) -> GridItem {
    let thumb_path = s.thumbnail_path.as_deref().unwrap_or("");
    let (thumbnail, has_thumbnail) = load_slint_image(thumb_path);
    let date = s
        .modified_at
        .or(s.created_at)
        .unwrap_or(s.indexed_at)
        .format("%Y-%m-%d")
        .to_string();

    GridItem {
        id: s.id as i32,
        file_name: SharedString::from(s.file_name.as_str()),
        file_path: SharedString::from(s.file_path.as_str()),
        thumbnail_path: SharedString::from(thumb_path),
        thumbnail,
        has_thumbnail,
        width: s.width as i32,
        height: s.height as i32,
        format: SharedString::from(s.format.to_ascii_uppercase()),
        date: SharedString::from(date),
        has_ocr: s.ocr_status == IndexingStatus::Completed
            && s.ocr_text.as_ref().is_some_and(|t| !t.trim().is_empty()),
        has_embedding: s.embedding_status == IndexingStatus::Completed,
        matched_text: SharedString::from(matched_text.unwrap_or("")),
        score: score_pct.clamp(0, 100),
    }
}

fn folder_to_item(f: &ManagedFolder, selected_folder_id: i32) -> FolderItem {
    let name = Path::new(&f.path)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .filter(|n| !n.is_empty())
        .unwrap_or_else(|| f.path.clone());
    FolderItem {
        id: f.id as i32,
        path: SharedString::from(f.path.as_str()),
        name: SharedString::from(name),
        file_count: f.file_count as i32,
        is_active: (f.id as i32) == selected_folder_id,
    }
}

fn model_to_item(m: &LocalModelInfo) -> ModelItem {
    let pct = if m.storage_bytes > 0 {
        ((m.downloaded_bytes as f64 / m.storage_bytes as f64) * 100.0).round() as i32
    } else if m.is_installed {
        100
    } else {
        0
    };

    let size_label = if m.is_downloading && m.storage_bytes > 0 {
        format!(
            "{} / {}",
            format_file_size(m.downloaded_bytes as i64),
            format_file_size(m.storage_bytes as i64)
        )
    } else {
        format_file_size(m.storage_bytes as i64)
    };

    ModelItem {
        id: SharedString::from(m.id.as_str()),
        name: SharedString::from(m.name.as_str()),
        category: SharedString::from(m.category.as_str()),
        description: SharedString::from(m.description.as_str()),
        license_info: SharedString::from(m.license_info.as_str()),
        size_label: SharedString::from(size_label),
        progress_pct: pct.clamp(0, 100),
        is_installed: m.is_installed,
        is_downloading: m.is_downloading,
        install_dir: SharedString::from(m.install_dir.as_str()),
        status_message: SharedString::from(m.status_message.as_str()),
    }
}

fn duplicates_to_ui(groups: &[DuplicateGroup]) -> Vec<DuplicateGroupItem> {
    groups
        .iter()
        .map(|g| {
            let items: Vec<DuplicateFileItem> = g
                .screenshots
                .iter()
                .map(|s| {
                    let (thumbnail, has_thumbnail) =
                        load_slint_image(s.thumbnail_path.as_deref().unwrap_or(""));
                    DuplicateFileItem {
                        id: s.id as i32,
                        file_name: SharedString::from(s.file_name.as_str()),
                        file_path: SharedString::from(s.file_path.as_str()),
                        size_text: SharedString::from(format_file_size(s.file_size)),
                        dimensions: SharedString::from(format_dimensions(s.width, s.height)),
                        thumbnail,
                        has_thumbnail,
                    }
                })
                .collect();

            DuplicateGroupItem {
                group_id: g.group_id as i32,
                similarity_label: SharedString::from(if g.is_exact_file_duplicate {
                    format!("100% Exact SHA-256 Match ({} files)", g.screenshots.len())
                } else {
                    format!(
                        "{:.0}% Visual Match ({} files)",
                        g.similarity * 100.0,
                        g.screenshots.len()
                    )
                }),
                is_exact: g.is_exact_file_duplicate,
                items: ModelRc::new(VecModel::from(items)),
            }
        })
        .collect()
}

fn build_search_query(win: &MainWindow, offset: usize) -> SearchQuery {
    let folder_id = {
        let id = win.get_selected_folder_id();
        if id < 0 {
            None
        } else {
            Some(id as i64)
        }
    };

    let format_filter = {
        let f = win.get_filter_format().to_string();
        if f == "all" || f.is_empty() {
            None
        } else {
            Some(f)
        }
    };

    let (min_width, min_height) = match win.get_filter_dim_preset().as_str() {
        "hd" => (Some(1280), Some(720)),
        "fhd" => (Some(1920), Some(1080)),
        "4k" => (Some(3840), Some(2160)),
        _ => (None, None),
    };

    let status_filter = match win.get_filter_status().as_str() {
        "completed" => Some(IndexingStatus::Completed),
        "failed" => Some(IndexingStatus::Failed),
        _ => None,
    };

    SearchQuery {
        text: win.get_search_text().to_string(),
        use_semantic: win.get_use_semantic(),
        use_fuzzy: win.get_use_fuzzy(),
        folder_id,
        format_filter,
        date_from: parse_date_start(win.get_filter_date_from().as_str()),
        date_to: parse_date_end(win.get_filter_date_to().as_str()),
        min_width,
        min_height,
        max_width: None,
        max_height: None,
        duplicates_only: win.get_filter_duplicates_only(),
        status_filter,
        sort_order: SortOrder::from_str(win.get_sort_order().as_str()),
        limit: PAGE_SIZE,
        offset,
    }
}

fn region_matches_query(region_text: &str, query_text: &str) -> bool {
    let q = query_text.trim().to_ascii_lowercase();
    if q.is_empty() {
        return false;
    }
    let hay = region_text.to_ascii_lowercase();
    if hay.contains(&q) {
        return true;
    }
    q.split(|c: char| !c.is_alphanumeric() && c != '@' && c != '_' && c != '-')
        .filter(|tok| tok.len() >= 2)
        .any(|tok| hay.contains(tok))
}

fn sync_config_to_window(win: &MainWindow, cfg: &AppConfig, ocr_label: &str, emb_ready: bool) {
    win.set_dark_mode(cfg.dark_mode);
    win.set_settings_ocr_backend(SharedString::from(cfg.ocr_backend.as_str()));
    win.set_settings_ocr_enabled(cfg.ocr_enabled);
    win.set_settings_emb_enabled(cfg.embedding_enabled);
    win.set_settings_watcher_enabled(cfg.file_watch_enabled);
    win.set_weight_exact_ocr((cfg.ranking_weights.exact_ocr_weight * 100.0).round() as i32);
    win.set_weight_fts((cfg.ranking_weights.fts_weight * 100.0).round() as i32);
    win.set_weight_fuzzy((cfg.ranking_weights.fuzzy_weight * 100.0).round() as i32);
    win.set_weight_semantic((cfg.ranking_weights.semantic_weight * 100.0).round() as i32);
    win.set_weight_filename((cfg.ranking_weights.filename_weight * 100.0).round() as i32);
    win.set_ocr_engine_label(SharedString::from(ocr_label));
    win.set_semantic_ready(emb_ready);
}

fn sync_progress_and_models(win: &MainWindow, svc: &AppService) {
    let p = svc.get_progress();
    win.set_total_screenshots(p.total_indexed as i32);
    win.set_total_discovered(p.total_discovered as i32);
    win.set_total_indexed(p.total_indexed as i32);
    win.set_completed_ocr(p.completed_ocr as i32);
    win.set_pending_ocr(p.pending_ocr as i32);
    win.set_completed_embedding(p.completed_embedding as i32);
    win.set_pending_embedding(p.pending_embedding as i32);
    win.set_pending_count((p.pending_ocr + p.pending_embedding) as i32);
    win.set_failed_count(p.failed as i32);
    win.set_is_indexing(p.is_running);
    win.set_is_paused(p.is_paused);
    win.set_indexing_stage(SharedString::from(p.current_stage.as_str()));
    win.set_current_indexing_file(SharedString::from(
        p.current_file.as_deref().unwrap_or(""),
    ));
    win.set_indexing_rate_text(SharedString::from(if p.rate_per_sec > 0.01 {
        format!("{:.1} img/s", p.rate_per_sec)
    } else {
        String::new()
    }));
    win.set_indexing_eta_text(SharedString::from(format_eta(p.estimated_remaining_secs)));
    win.set_ocr_engine_label(SharedString::from(svc.ocr_engine_label()));
    win.set_semantic_ready(svc.embeddings_available());

    let failed: Vec<FailedItem> = p
        .recent_errors
        .iter()
        .map(|(file_name, reason)| FailedItem {
            file_name: SharedString::from(file_name.as_str()),
            reason: SharedString::from(reason.as_str()),
        })
        .collect();
    win.set_failed_items(ModelRc::new(VecModel::from(failed)));

    let models: Vec<ModelItem> = svc.list_models().iter().map(model_to_item).collect();
    win.set_local_models(ModelRc::new(VecModel::from(models)));
}

fn sync_folders_to_window(win: &MainWindow, svc: &AppService) {
    let selected = win.get_selected_folder_id();
    if let Ok(folders) = svc.get_folders() {
        let items: Vec<FolderItem> = folders.iter().map(|f| folder_to_item(f, selected)).collect();
        win.set_folders(ModelRc::new(VecModel::from(items)));
    }
}

fn apply_search_results(
    win: &MainWindow,
    results: &[SearchResult],
    total_matches: usize,
    elapsed_ms: f64,
    append: bool,
) {
    let items: Vec<GridItem> = results
        .iter()
        .map(|r| {
            let pct = (r.combined_score * 100.0).round() as i32;
            screenshot_to_grid_item(&r.screenshot, r.matched_text.as_deref(), pct)
        })
        .collect();

    let model = win.get_screenshots();
    if let Some(vec_model) = model.as_any().downcast_ref::<VecModel<GridItem>>() {
        if append {
            for item in items {
                vec_model.push(item);
            }
        } else {
            vec_model.set_vec(items);
        }
    } else {
        win.set_screenshots(ModelRc::new(VecModel::from(items)));
    }

    let shown = win.get_screenshots().row_count();
    win.set_result_count(shown as i32);
    win.set_total_matches(total_matches as i32);
    win.set_can_load_more(shown < total_matches);
    win.set_search_latency_text(SharedString::from(format!("{:.1} ms", elapsed_ms)));
}

fn run_async_search(
    svc: &Arc<RwLock<AppService>>,
    win_weak: slint::Weak<MainWindow>,
    query: SearchQuery,
    append: bool,
    search_gen: &Arc<AtomicU64>,
) {
    let gen_id = search_gen.fetch_add(1, Ordering::SeqCst) + 1;
    let svc_clone = Arc::clone(svc);
    let gen_ref = Arc::clone(search_gen);

    std::thread::spawn(move || {
        let guard = match svc_clone.read() {
            Ok(g) => g,
            Err(e) => {
                error!("Search failed waiting for AppService read lock: {}", e);
                return;
            }
        };
        let resp = match guard.search(&query) {
            Ok(r) => r,
            Err(e) => {
                error!("Search query failed: {}", e);
                return;
            }
        };
        drop(guard);

        // Discard stale search responses caused by rapid typing
        if !append && gen_ref.load(Ordering::SeqCst) != gen_id {
            return;
        }

        let _ = slint::invoke_from_event_loop(move || {
            if let Some(win) = win_weak.upgrade() {
                if !append && gen_ref.load(Ordering::SeqCst) != gen_id {
                    return;
                }
                apply_search_results(&win, &resp.results, resp.total_matches, resp.elapsed_ms, append);
            }
        });
    });
}

fn open_preview_for_id(win: &MainWindow, svc: &AppService, screenshot_id: i64) {
    let Ok(Some(s)) = svc.get_screenshot(screenshot_id) else {
        return;
    };
    let regions = svc.get_ocr_regions(screenshot_id).unwrap_or_default();
    let query_text = win.get_search_text().to_string();

    let (full_image, _) = load_slint_image(&s.file_path);
    let w = (s.width.max(1)) as f32;
    let h = (s.height.max(1)) as f32;

    let boxes: Vec<HighlightBox> = regions
        .into_iter()
        .map(|r| {
            let x_norm = (r.x / w).clamp(0.0, 1.0);
            let y_norm = (r.y / h).clamp(0.0, 1.0);
            let w_norm = (r.width / w).clamp(0.0, 1.0 - x_norm);
            let h_norm = (r.height / h).clamp(0.0, 1.0 - y_norm);
            let is_match = region_matches_query(&r.text, &query_text);
            HighlightBox {
                text: SharedString::from(r.text),
                x_norm,
                y_norm,
                w_norm,
                h_norm,
                confidence: (r.confidence * 100.0).round() as i32,
                is_match,
            }
        })
        .collect();

    let ocr_text = s.ocr_text.clone().unwrap_or_default();
    let ocr_meta = match (s.ocr_engine.as_deref(), s.ocr_confidence) {
        (Some(eng), Some(conf)) => format!("{} • {:.0}% conf", eng, conf * 100.0),
        (Some(eng), None) => eng.to_string(),
        _ => format!("Status: {}", s.ocr_status),
    };
    let date = s
        .modified_at
        .or(s.created_at)
        .unwrap_or(s.indexed_at)
        .format("%Y-%m-%d %H:%M")
        .to_string();

    win.set_selected_id(s.id as i32);
    win.set_selected_name(SharedString::from(s.file_name.as_str()));
    win.set_selected_path(SharedString::from(s.file_path.as_str()));
    win.set_selected_format(SharedString::from(s.format.to_ascii_uppercase()));
    win.set_selected_dimensions(SharedString::from(format_dimensions(s.width, s.height)));
    win.set_selected_size(SharedString::from(format_file_size(s.file_size)));
    win.set_selected_ocr_text(SharedString::from(ocr_text));
    win.set_selected_ocr_meta(SharedString::from(ocr_meta));
    win.set_selected_date(SharedString::from(date));
    win.set_selected_image(full_image);
    win.set_preview_zoom(1.0);
    win.set_preview_fit(true);
    win.set_selected_region_idx(-1);
    win.set_highlight_boxes(ModelRc::new(VecModel::from(boxes)));
    win.set_show_preview(true);
}

fn spawn_indexing_worker(
    svc: Arc<RwLock<AppService>>,
    rx: mpsc::Receiver<IndexJob>,
    win_weak: slint::Weak<MainWindow>,
    search_gen: Arc<AtomicU64>,
) {
    std::thread::spawn(move || {
        while let Ok(job) = rx.recv() {
            // Drain consecutive ScanAll requests cleanly so we run latest once
            let mut next_job = job;
            while let Ok(queued) = rx.try_recv() {
                next_job = queued;
            }

            if let Ok(guard) = svc.read() {
                match next_job {
                    IndexJob::ScanAllAndProcess => {
                        if let Err(e) = guard.index_all_folders() {
                            error!("Folder scan error: {}", e);
                        }
                        if let Err(e) = guard.process_ai_queues(10_000) {
                            error!("AI queue processing error: {}", e);
                        }
                    }
                    IndexJob::ScanFolder { path, id } => {
                        if let Err(e) = guard.index_folder(&path, id) {
                            error!("Folder scan error for '{}': {}", path, e);
                        }
                        if let Err(e) = guard.process_ai_queues(10_000) {
                            error!("AI queue processing error: {}", e);
                        }
                    }
                    IndexJob::ProcessAiOnly => {
                        if let Err(e) = guard.process_ai_queues(10_000) {
                            error!("AI queue processing error: {}", e);
                        }
                    }
                    IndexJob::RetryFailed => {
                        if let Err(e) = guard.retry_failed_jobs() {
                            error!("Retry failed error: {}", e);
                        }
                        if let Err(e) = guard.process_ai_queues(10_000) {
                            error!("AI retry processing error: {}", e);
                        }
                    }
                    IndexJob::ReindexAllOcr => {
                        if let Err(e) = guard.reindex_all_ocr() {
                            error!("Reindex OCR error: {}", e);
                        }
                        if let Err(e) = guard.process_ai_queues(10_000) {
                            error!("AI reindex processing error: {}", e);
                        }
                    }
                }
            }

            let svc_ui = Arc::clone(&svc);
            let w_weak = win_weak.clone();
            let sg = Arc::clone(&search_gen);
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(win) = w_weak.upgrade() {
                    if let Ok(guard) = svc_ui.try_read() {
                        sync_folders_to_window(&win, &guard);
                        sync_progress_and_models(&win, &guard);
                    }
                    let q = build_search_query(&win, 0);
                    run_async_search(&svc_ui, w_weak, q, false, &sg);
                }
            });
        }
    });
}

fn spawn_watcher_listener(
    svc: Arc<RwLock<AppService>>,
    rx: mpsc::Receiver<WatchEvent>,
    idx_tx: mpsc::Sender<IndexJob>,
) {
    std::thread::spawn(move || {
        while let Ok(first) = rx.recv() {
            let mut batch = vec![first];
            std::thread::sleep(Duration::from_millis(350));
            while let Ok(ev) = rx.try_recv() {
                batch.push(ev);
            }

            let mut needs_ai = false;
            if let Ok(guard) = svc.read() {
                for ev in batch {
                    match guard.handle_watch_event(ev) {
                        Ok(true) => needs_ai = true,
                        Ok(false) => {}
                        Err(e) => warn!("Watch event handling failed: {}", e),
                    }
                }
                if needs_ai && !guard.is_indexing() {
                    let _ = idx_tx.send(IndexJob::ProcessAiOnly);
                }
            }
        }
    });
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let runtime = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(4)
            .enable_all()
            .build()?,
    );

    let data_dir = get_data_dir();
    info!("Initializing Screenshot Organizer at {:?}", data_dir);

    // Construct MainWindow first so Slint/winit initializes Windows OLE STA cleanly on the UI thread.
    let win = MainWindow::new()?;
    let win_weak = win.as_weak();
    win.set_screenshots(ModelRc::new(VecModel::<GridItem>::default()));

    let (watch_tx, watch_rx) = mpsc::channel::<WatchEvent>();
    let mut service = AppService::new(&data_dir)?;
    if let Err(e) = service.start_watcher(watch_tx) {
        warn!("Could not start folder file watcher: {}", e);
    }

    let initial_config = service.config();
    let initial_ocr_label = service.ocr_engine_label();
    let initial_emb_ready = service.embeddings_available();

    let service = Arc::new(RwLock::new(service));

    // Restore last window size, position, and maximized state
    {
        let ws = &initial_config.window_state;
        let w = ws.width.clamp(760.0, 3840.0);
        let h = ws.height.clamp(520.0, 2160.0);
        win.window().set_size(slint::LogicalSize::new(w, h));
        if let (Some(x), Some(y)) = (ws.x, ws.y) {
            if x >= -100 && y >= -100 && x < 7680 && y < 4320 {
                win.window().set_position(slint::PhysicalPosition::new(x, y));
            }
        }
        if ws.maximized {
            win.window().set_maximized(true);
        }
    }

    {
        let guard = service.read().map_err(|e| anyhow::anyhow!("{}", e))?;
        sync_config_to_window(&win, &initial_config, &initial_ocr_label, initial_emb_ready);
        sync_folders_to_window(&win, &guard);
        sync_progress_and_models(&win, &guard);
    }

    let search_gen = Arc::new(AtomicU64::new(0));
    let (idx_tx, idx_rx) = mpsc::channel::<IndexJob>();

    spawn_indexing_worker(
        Arc::clone(&service),
        idx_rx,
        win_weak.clone(),
        Arc::clone(&search_gen),
    );
    spawn_watcher_listener(Arc::clone(&service), watch_rx, idx_tx.clone());

    // Initial gallery populate off the first-paint thread
    {
        let q = build_search_query(&win, 0);
        run_async_search(&service, win_weak.clone(), q, false, &search_gen);
    }

    // Background startup check for any files missed offline and interrupted AI queue items
    let _ = idx_tx.send(IndexJob::ScanAllAndProcess);

    // Search callback (immediate on Enter/filter click)
    let search_debounce = std::rc::Rc::new(Timer::default());
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        let tm = std::rc::Rc::clone(&search_debounce);
        win.on_search_requested(move |text| {
            tm.stop();
            if let Some(w) = w_weak.upgrade() {
                w.set_search_text(text);
                let q = build_search_query(&w, 0);
                run_async_search(&svc, w_weak.clone(), q, false, &sg);
            }
        });
    }

    // Live incremental search while typing (160ms debounce)
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        let tm = std::rc::Rc::clone(&search_debounce);
        win.on_search_edited(move |text| {
            let svc_c = Arc::clone(&svc);
            let ww = w_weak.clone();
            let sg_c = Arc::clone(&sg);
            if let Some(w) = ww.upgrade() {
                w.set_search_text(text);
            }
            tm.start(TimerMode::SingleShot, Duration::from_millis(160), move || {
                if let Some(w) = ww.upgrade() {
                    let q = build_search_query(&w, 0);
                    run_async_search(&svc_c, ww.clone(), q, false, &sg_c);
                }
            });
        });
    }

    // Load more callback (paginated append)
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        win.on_load_more_requested(move || {
            if let Some(w) = w_weak.upgrade() {
                let offset = w.get_screenshots().row_count();
                let q = build_search_query(&w, offset);
                run_async_search(&svc, w_weak.clone(), q, true, &sg);
            }
        });
    }

    // Clear filters callback
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        win.on_clear_filters_requested(move || {
            if let Some(w) = w_weak.upgrade() {
                w.set_selected_folder_id(-1);
                w.set_filter_format(SharedString::from("all"));
                w.set_filter_dim_preset(SharedString::from("all"));
                w.set_filter_status(SharedString::from("all"));
                w.set_filter_duplicates_only(false);
                w.set_filter_date_from(SharedString::from(""));
                w.set_filter_date_to(SharedString::from(""));
                w.set_sort_order(SharedString::from("relevance"));
                if let Ok(guard) = svc.try_read() {
                    sync_folders_to_window(&w, &guard);
                }
                let q = build_search_query(&w, 0);
                run_async_search(&svc, w_weak.clone(), q, false, &sg);
            }
        });
    }

    // Select folder callback
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        win.on_select_folder_requested(move |folder_id| {
            if let Some(w) = w_weak.upgrade() {
                w.set_selected_folder_id(folder_id);
                if let Ok(guard) = svc.try_read() {
                    sync_folders_to_window(&w, &guard);
                }
                let q = build_search_query(&w, 0);
                run_async_search(&svc, w_weak.clone(), q, false, &sg);
            }
        });
    }

    // Add folder callback
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        let itx = idx_tx.clone();
        let rt = Arc::clone(&runtime);
        win.on_add_folder_requested(move || {
            let svc_c = Arc::clone(&svc);
            let ww = w_weak.clone();
            let sg_c = Arc::clone(&sg);
            let itx_c = itx.clone();

            rt.spawn(async move {
                let picked = rfd::AsyncFileDialog::new()
                    .set_title("Select Screenshot Folder")
                    .pick_folder()
                    .await;
                let Some(handle) = picked else {
                    return;
                };
                let folder_path = handle.path().to_string_lossy().to_string();

                let added = match svc_c.read() {
                    Ok(guard) => guard.add_folder(&folder_path),
                    Err(e) => {
                        error!("Lock error adding folder: {}", e);
                        return;
                    }
                };

                match added {
                    Ok(folder) => {
                        let _ = itx_c.send(IndexJob::ScanFolder {
                            path: folder.path.clone(),
                            id: folder.id,
                        });
                        let svc_ui = Arc::clone(&svc_c);
                        let _ = slint::invoke_from_event_loop(move || {
                            if let Some(w) = ww.upgrade() {
                                if let Ok(g) = svc_ui.try_read() {
                                    sync_folders_to_window(&w, &g);
                                }
                                let q = build_search_query(&w, 0);
                                run_async_search(&svc_ui, ww.clone(), q, false, &sg_c);
                            }
                        });
                    }
                    Err(e) => error!("Failed to add folder '{}': {}", folder_path, e),
                }
            });
        });
    }

    // Remove folder callback (never deletes user files)
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        win.on_remove_folder_requested(move |folder_id| {
            let removed = svc
                .read()
                .map_err(|e| anyhow::anyhow!("{}", e))
                .and_then(|g| g.remove_folder(folder_id as i64));
            if let Err(e) = removed {
                error!("Failed to remove folder {}: {}", folder_id, e);
                return;
            }
            if let Some(w) = w_weak.upgrade() {
                if w.get_selected_folder_id() == folder_id {
                    w.set_selected_folder_id(-1);
                }
                if let Ok(g) = svc.try_read() {
                    sync_folders_to_window(&w, &g);
                    sync_progress_and_models(&w, &g);
                }
                let q = build_search_query(&w, 0);
                run_async_search(&svc, w_weak.clone(), q, false, &sg);
            }
        });
    }

    // Refresh / Re-scan all folders
    {
        let itx = idx_tx.clone();
        win.on_refresh_requested(move || {
            let _ = itx.send(IndexJob::ScanAllAndProcess);
        });
    }

    // Screenshot selected -> Preview Modal
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_screenshot_selected(move |id| {
            if let Some(w) = w_weak.upgrade() {
                if let Ok(guard) = svc.read() {
                    open_preview_for_id(&w, &guard, id as i64);
                }
            }
        });
    }

    // Prev / Next stepping inside preview modal
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_preview_step_requested(move |delta| {
            let Some(w) = w_weak.upgrade() else {
                return;
            };
            let gm = w.get_screenshots();
            let count = gm.row_count();
            if count == 0 {
                return;
            }
            let current_id = w.get_selected_id();
            let mut idx = 0usize;
            for i in 0..count {
                if let Some(row) = gm.row_data(i) {
                    if row.id == current_id {
                        idx = i;
                        break;
                    }
                }
            }
            let next_idx = if delta < 0 {
                if idx == 0 {
                    count - 1
                } else {
                    idx - 1
                }
            } else {
                (idx + 1) % count
            };
            if let Some(row) = gm.row_data(next_idx) {
                if let Ok(guard) = svc.read() {
                    open_preview_for_id(&w, &guard, row.id as i64);
                }
            }
        });
    }

    // Open original file
    win.on_open_file_requested(move |path| {
        if let Err(e) = open::that(path.as_str()) {
            error!("Failed to open '{}': {}", path, e);
        }
    });

    // Reveal original file in Windows Explorer / OS file manager
    win.on_reveal_in_explorer(move |path| {
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            let trimmed = path.as_str().trim();
            let normalized = trimmed
                .strip_prefix(r"\\?\")
                .unwrap_or(trimmed)
                .replace('/', "\\");
            let target = Path::new(&normalized);
            if target.exists() {
                let res = std::process::Command::new("explorer.exe")
                    .raw_arg(format!("/select,\"{}\"", normalized))
                    .spawn();
                if res.is_err() {
                    if let Some(parent) = target.parent() {
                        let _ = open::that(parent);
                    }
                }
            } else if let Some(parent) = target.parent() {
                if parent.exists() {
                    let _ = open::that(parent);
                }
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Some(parent) = Path::new(path.as_str()).parent() {
                if let Err(e) = open::that(parent) {
                    error!("Failed to reveal folder '{}': {}", parent.display(), e);
                }
            }
        }
    });

    // Copy original path to clipboard with toast clear timer
    {
        let w_weak = win_weak.clone();
        win.on_copy_path_requested(move |path| {
            let ok = arboard::Clipboard::new()
                .and_then(|mut cb| cb.set_text(path.to_string()));
            if let Some(w) = w_weak.upgrade() {
                w.set_copy_feedback(SharedString::from(if ok.is_ok() {
                    "Copied!"
                } else {
                    "Copy failed"
                }));
                let ww = w.as_weak();
                Timer::single_shot(Duration::from_secs(2), move || {
                    if let Some(w2) = ww.upgrade() {
                        w2.set_copy_feedback(SharedString::from(""));
                    }
                });
            }
        });
    }

    // Indexing pause / resume
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_indexing_pause_toggled(move || {
            if let Ok(guard) = svc.try_read() {
                let p = guard.get_progress();
                if p.is_paused {
                    guard.resume_indexing();
                } else {
                    guard.pause_indexing();
                }
                if let Some(w) = w_weak.upgrade() {
                    sync_progress_and_models(&w, &guard);
                }
            }
        });
    }

    // Indexing stop
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_indexing_stop_requested(move || {
            if let Ok(guard) = svc.try_read() {
                guard.stop_indexing();
                if let Some(w) = w_weak.upgrade() {
                    sync_progress_and_models(&w, &guard);
                }
            }
        });
    }

    // Process AI queues on demand
    {
        let itx = idx_tx.clone();
        win.on_indexing_run_ai_requested(move || {
            let _ = itx.send(IndexJob::ProcessAiOnly);
        });
    }

    // Retry failed jobs
    {
        let itx = idx_tx.clone();
        win.on_indexing_retry_failed_requested(move || {
            let _ = itx.send(IndexJob::RetryFailed);
        });
    }

    // Re-run OCR across all screenshots cleanly (e.g. after installing RapidOCR)
    {
        let itx = idx_tx.clone();
        win.on_indexing_reindex_ocr_requested(move || {
            let _ = itx.send(IndexJob::ReindexAllOcr);
        });
    }

    // Scan duplicates
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_scan_duplicates_requested(move || {
            let svc_c = Arc::clone(&svc);
            let ww = w_weak.clone();
            std::thread::spawn(move || {
                let groups = match svc_c.read() {
                    Ok(g) => g.find_duplicates().unwrap_or_default(),
                    Err(e) => {
                        error!("Duplicate scan failed: {}", e);
                        return;
                    }
                };
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(w) = ww.upgrade() {
                        let ui_groups = duplicates_to_ui(&groups);
                        w.set_duplicate_groups(ModelRc::new(VecModel::from(ui_groups)));
                    }
                });
            });
        });
    }

    // Request duplicate deletion (opens modal confirmation — never deletes unconfirmed)
    {
        let w_weak = win_weak.clone();
        win.on_request_delete_duplicate(move |id, path| {
            if let Some(w) = w_weak.upgrade() {
                w.set_pending_delete_id(id);
                w.set_pending_delete_path(path);
                w.set_confirm_delete_visible(true);
            }
        });
    }

    // Confirm duplicate deletion (executes only after modal button click)
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        win.on_confirm_delete_duplicate(move || {
            let Some(w) = w_weak.upgrade() else {
                return;
            };
            let target_id = w.get_pending_delete_id();
            w.set_confirm_delete_visible(false);
            if target_id <= 0 {
                return;
            }
            if let Ok(guard) = svc.read() {
                if let Err(e) = guard.delete_screenshot_confirmed(target_id as i64, true) {
                    error!("Confirmed deletion failed for id {}: {}", target_id, e);
                }
                let groups = guard.find_duplicates().unwrap_or_default();
                let ui_groups = duplicates_to_ui(&groups);
                w.set_duplicate_groups(ModelRc::new(VecModel::from(ui_groups)));
                sync_folders_to_window(&w, &guard);
                sync_progress_and_models(&w, &guard);
            }
            let q = build_search_query(&w, 0);
            run_async_search(&svc, w_weak.clone(), q, false, &sg);
        });
    }

    // Download local model with explicit user click
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let itx = idx_tx.clone();
        let rt = Arc::clone(&runtime);
        win.on_download_model_requested(move |id_str| {
            let Some(model_id) = LocalModelId::from_str(id_str.as_str()) else {
                return;
            };
            let Ok(mm) = svc.read().map(|g| g.model_manager()) else {
                return;
            };
            let svc_c = Arc::clone(&svc);
            let ww = w_weak.clone();
            let itx_c = itx.clone();

            rt.spawn(async move {
                let dl_res = mm.download_model(model_id).await;
                if let Err(ref e) = dl_res {
                    error!("Model download failed for {}: {}", model_id.as_str(), e);
                } else {
                    info!("Model {} downloaded and ready offline", model_id.as_str());
                    if let Ok(mut guard) = svc_c.write() {
                        if model_id == LocalModelId::RapidOcrPpOcrV4En
                            || model_id == LocalModelId::RapidOcrPpOcrV6Small
                        {
                            let mut cfg = guard.config();
                            cfg.ocr_model_set = model_id.as_str().to_string();
                            let _ = guard.update_config(cfg);
                        } else {
                            let _ = guard.reload_ai_models();
                        }
                    }
                    let _ = itx_c.send(IndexJob::ProcessAiOnly);
                }

                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(w) = ww.upgrade() {
                        if let Ok(g) = svc_c.try_read() {
                            sync_progress_and_models(&w, &g);
                        }
                    }
                });
            });
        });
    }

    // Cancel model download
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_cancel_model_download_requested(move |id_str| {
            if let Some(model_id) = LocalModelId::from_str(id_str.as_str()) {
                if let Ok(g) = svc.try_read() {
                    g.model_manager().cancel_download(model_id);
                    if let Some(w) = w_weak.upgrade() {
                        sync_progress_and_models(&w, &g);
                    }
                }
            }
        });
    }

    // Delete local model
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_delete_model_requested(move |id_str| {
            let Some(model_id) = LocalModelId::from_str(id_str.as_str()) else {
                return;
            };
            let svc_c = Arc::clone(&svc);
            let ww = w_weak.clone();
            std::thread::spawn(move || {
                if let Ok(mut guard) = svc_c.write() {
                    if let Err(e) = guard.delete_local_model(model_id) {
                        error!("Failed to delete model {}: {}", model_id.as_str(), e);
                    }
                }
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(w) = ww.upgrade() {
                        if let Ok(g) = svc_c.try_read() {
                            sync_progress_and_models(&w, &g);
                        }
                    }
                });
            });
        });
    }

    // Save settings
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let sg = Arc::clone(&search_gen);
        win.on_save_settings_requested(move || {
            let Some(w) = w_weak.upgrade() else {
                return;
            };
            let new_backend = OcrBackend::from_str(w.get_settings_ocr_backend().as_str());
            let new_ocr_enabled = w.get_settings_ocr_enabled();
            let new_emb_enabled = w.get_settings_emb_enabled();
            let new_watcher_enabled = w.get_settings_watcher_enabled();
            let new_dark_mode = w.get_dark_mode();
            let new_weights = RankingWeights {
                exact_ocr_weight: (w.get_weight_exact_ocr() as f64 / 100.0).clamp(0.0, 2.0),
                fts_weight: (w.get_weight_fts() as f64 / 100.0).clamp(0.0, 2.0),
                fuzzy_weight: (w.get_weight_fuzzy() as f64 / 100.0).clamp(0.0, 2.0),
                semantic_weight: (w.get_weight_semantic() as f64 / 100.0).clamp(0.0, 2.0),
                filename_weight: (w.get_weight_filename() as f64 / 100.0).clamp(0.0, 2.0),
            };

            let svc_c = Arc::clone(&svc);
            let ww = w_weak.clone();
            let sg_c = Arc::clone(&sg);
            std::thread::spawn(move || {
                if let Ok(mut guard) = svc_c.write() {
                    let mut cfg = guard.config();
                    cfg.ocr_backend = new_backend;
                    cfg.ocr_enabled = new_ocr_enabled;
                    cfg.embedding_enabled = new_emb_enabled;
                    cfg.file_watch_enabled = new_watcher_enabled;
                    cfg.dark_mode = new_dark_mode;
                    cfg.ranking_weights = new_weights;
                    if let Err(e) = guard.update_config(cfg) {
                        error!("Failed saving config: {}", e);
                    }
                }
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(w2) = ww.upgrade() {
                        if let Ok(g) = svc_c.try_read() {
                            sync_progress_and_models(&w2, &g);
                        }
                        w2.set_settings_saved_toast(SharedString::from("Saved settings"));
                        let ww2 = w2.as_weak();
                        Timer::single_shot(Duration::from_secs(2), move || {
                            if let Some(w3) = ww2.upgrade() {
                                w3.set_settings_saved_toast(SharedString::from(""));
                            }
                        });
                        let q = build_search_query(&w2, 0);
                        run_async_search(&svc_c, ww.clone(), q, false, &sg_c);
                    }
                });
            });
        });
    }

    // Reset settings to defaults
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_reset_settings_requested(move || {
            let defaults = AppConfig::default();
            if let Some(w) = w_weak.upgrade() {
                sync_config_to_window(&w, &defaults, &w.get_ocr_engine_label(), w.get_semantic_ready());
                w.set_settings_saved_toast(SharedString::from("Defaults restored — click Save Settings to apply"));
            }
            let _ = &svc;
        });
    }

    // Theme toggle persists to config
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.on_theme_toggled(move || {
            let Some(w) = w_weak.upgrade() else {
                return;
            };
            let dark = !w.get_dark_mode();
            w.set_dark_mode(dark);
            let svc_c = Arc::clone(&svc);
            std::thread::spawn(move || {
                if let Ok(mut guard) = svc_c.write() {
                    let mut cfg = guard.config();
                    cfg.dark_mode = dark;
                    let _ = guard.update_config(cfg);
                }
            });
        });
    }

    // Periodic UI sync timer for live indexing & model download telemetry (300ms)
    let timer = Timer::default();
    let was_busy = Arc::new(AtomicBool::new(false));
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        let wb = Arc::clone(&was_busy);
        timer.start(TimerMode::Repeated, Duration::from_millis(300), move || {
            let Some(w) = w_weak.upgrade() else {
                return;
            };
            let Ok(guard) = svc.try_read() else {
                return;
            };
            let p = guard.get_progress();
            let downloading = guard.list_models().iter().any(|m| m.is_downloading);
            let busy = p.is_running || downloading;
            let prev = wb.swap(busy, Ordering::SeqCst);

            if busy || prev {
                sync_progress_and_models(&w, &guard);
                sync_folders_to_window(&w, &guard);
            }
        });
    }

    // Persist window size, position, and maximized state on close
    {
        let svc = Arc::clone(&service);
        let w_weak = win_weak.clone();
        win.window().on_close_requested(move || {
            if let Some(w) = w_weak.upgrade() {
                let win_ref = w.window();
                let maximized = win_ref.is_maximized();
                let scale = win_ref.scale_factor().max(1.0);
                let logical = win_ref.size().to_logical(scale);
                let pos = win_ref.position();

                if let Ok(mut guard) = svc.write() {
                    let mut cfg = guard.config();
                    cfg.window_state.maximized = maximized;
                    if !maximized && logical.width >= 760.0 && logical.height >= 520.0 {
                        cfg.window_state.width = logical.width;
                        cfg.window_state.height = logical.height;
                        cfg.window_state.x = Some(pos.x);
                        cfg.window_state.y = Some(pos.y);
                    }
                    if let Err(e) = guard.update_config(cfg) {
                        warn!("Failed saving window state on close: {}", e);
                    }
                }
            }
            slint::CloseRequestResponse::HideWindow
        });
    }

    win.run()?;
    Ok(())
}
