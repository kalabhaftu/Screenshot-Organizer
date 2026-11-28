// Screenshot Organizer - main entry point
pub mod db;
pub mod models;
pub mod processing;
pub mod indexing;
pub mod search;
pub mod ai;
pub mod services;
pub mod utils;

slint::include_modules!();

use anyhow::Result;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::thread;
use tracing::{error, info};

use services::AppService;
use models::SearchQuery;

fn main() -> Result<(), slint::PlatformError> {
    // Initialize logging
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::from_default_env()
                .add_directive("screenshot_organizer=info".parse().unwrap()),
        )
        .init();

    info!("Screenshot Organizer starting...");

    // Initialize application data directory
    let data_dir = utils::get_data_dir();
    info!("Data directory: {}", data_dir.display());

    // Initialize the application service
    let service = match AppService::new(&data_dir) {
        Ok(s) => Arc::new(Mutex::new(s)),
        Err(e) => {
            error!("Failed to initialize application: {}", e);
            eprintln!("Error: Failed to initialize application: {}", e);
            return Ok(());
        }
    };

    // Create the main window
    let ui = MainWindow::new()?;

    // Load initial data
    {
        let svc = service.lock().unwrap();
        let total = svc.get_total_count().unwrap_or(0);
        ui.set_total_screenshots(total as i32);

        // Load folders
        let folders = svc.get_folders().unwrap_or_default();
        let folder_items: Vec<FolderItem> = folders
            .iter()
            .map(|f| FolderItem {
                id: f.id as i32,
                path: f.path.clone().into(),
                file_count: f.file_count as i32,
                is_active: f.is_active,
            })
            .collect();
        let folder_model = slint::ModelRc::new(slint::VecModel::from(folder_items));
        ui.set_folders(folder_model);

        // Load initial screenshots
        let screenshots = svc.get_screenshots(None, 100, 0).unwrap_or_default();
        let items = screenshots_to_grid_items(&screenshots, &data_dir);
        let model = slint::ModelRc::new(slint::VecModel::from(items));
        ui.set_screenshots(model);
        ui.set_result_count(screenshots.len() as i32);

        // Update indexing progress
        let progress = svc.get_progress();
        ui.set_total_indexed(progress.total_indexed as i32);
        ui.set_pending_count((progress.pending_ocr + progress.pending_embedding) as i32);
        ui.set_failed_count(progress.failed as i32);
    }

    // Handle search
    let ui_weak = ui.as_weak();
    let svc_clone = Arc::clone(&service);
    let data_dir_clone = data_dir.clone();
    ui.on_search_requested(move |query_text| {
        let ui = ui_weak.unwrap();
        let query_str = query_text.to_string();

        let svc = svc_clone.lock().unwrap();

        let query = SearchQuery {
            text: query_str.clone(),
            use_semantic: true,
            limit: 200,
            ..Default::default()
        };

        match svc.search(&query) {
            Ok(results) => {
                let items: Vec<GridItem> = results
                    .iter()
                    .map(|r| {
                        let thumb = r.screenshot.thumbnail_path.clone().unwrap_or_default();
                        let matched = r.matched_text.clone().unwrap_or_default();

                        GridItem {
                            id: r.screenshot.id as i32,
                            file_name: r.screenshot.file_name.clone().into(),
                            file_path: r.screenshot.file_path.clone().into(),
                            thumbnail_path: thumb.into(),
                            width: r.screenshot.width as i32,
                            height: r.screenshot.height as i32,
                            format: r.screenshot.format.clone().into(),
                            date: r.screenshot.modified_at
                                .map(|d| d.format("%Y-%m-%d").to_string())
                                .unwrap_or_default()
                                .into(),
                            has_ocr: r.screenshot.ocr_status == models::IndexingStatus::Completed,
                            matched_text: matched.into(),
                            score: (r.combined_score * 100.0) as i32,
                        }
                    })
                    .collect();

                let count = items.len() as i32;
                let model = slint::ModelRc::new(slint::VecModel::from(items));
                ui.set_screenshots(model);
                ui.set_result_count(count);
            }
            Err(e) => {
                error!("Search failed: {}", e);
            }
        }
    });

    // Handle add folder
    let ui_weak = ui.as_weak();
    let svc_clone = Arc::clone(&service);
    let data_dir_clone2 = data_dir.clone();
    ui.on_add_folder_requested(move || {
        let ui = ui_weak.clone();
        let svc = Arc::clone(&svc_clone);
        let dd = data_dir_clone2.clone();

        // Use rfd for native folder picker
        thread::spawn(move || {
            if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                let path_str = folder.to_string_lossy().to_string();

                let svc_guard = svc.lock().unwrap();
                match svc_guard.add_folder(&path_str) {
                    Ok(managed_folder) => {
                        info!("Added folder: {}", path_str);

                        // Start indexing in background
                        let folder_path = path_str.clone();
                        let folder_id = managed_folder.id;
                        let svc2 = Arc::clone(&svc);
                        drop(svc_guard);

                        thread::spawn(move || {
                            let svc_guard = svc2.lock().unwrap();
                            match svc_guard.index_folder(&folder_path, folder_id) {
                                Ok(count) => info!("Indexed {} files from {}", count, folder_path),
                                Err(e) => error!("Indexing failed: {}", e),
                            }
                        });

                        // Update UI
                        let _ = ui.upgrade_in_event_loop(move |ui| {
                            // Reload folders and screenshots
                            let svc = svc.lock().unwrap();
                            let folders = svc.get_folders().unwrap_or_default();
                            let folder_items: Vec<FolderItem> = folders
                                .iter()
                                .map(|f| FolderItem {
                                    id: f.id as i32,
                                    path: f.path.clone().into(),
                                    file_count: f.file_count as i32,
                                    is_active: f.is_active,
                                })
                                .collect();
                            ui.set_folders(slint::ModelRc::new(slint::VecModel::from(folder_items)));

                            let total = svc.get_total_count().unwrap_or(0);
                            ui.set_total_screenshots(total as i32);
                        });
                    }
                    Err(e) => error!("Failed to add folder: {}", e),
                }
            }
        });
    });

    // Handle open file
    ui.on_open_file_requested(move |path| {
        let path_str = path.to_string();
        if let Err(e) = open::that(&path_str) {
            error!("Failed to open file: {}", e);
        }
    });

    // Handle reveal in file manager
    ui.on_reveal_in_explorer(move |path| {
        let path_str = path.to_string();
        let p = Path::new(&path_str);
        if let Some(parent) = p.parent() {
            if let Err(e) = open::that(parent) {
                error!("Failed to open folder: {}", e);
            }
        }
    });

    // Handle refresh
    let ui_weak = ui.as_weak();
    let svc_clone = Arc::clone(&service);
    let data_dir_clone3 = data_dir.clone();
    ui.on_refresh_requested(move || {
        let ui = ui_weak.clone();
        let svc = Arc::clone(&svc_clone);
        let dd = data_dir_clone3.clone();

        thread::spawn(move || {
            {
                let svc_guard = svc.lock().unwrap();
                let _ = svc_guard.index_all_folders();
            }

            let _ = ui.upgrade_in_event_loop(move |ui| {
                let svc_guard = svc.lock().unwrap();
                let total = svc_guard.get_total_count().unwrap_or(0);
                ui.set_total_screenshots(total as i32);

                let screenshots = svc_guard.get_screenshots(None, 100, 0).unwrap_or_default();
                let items = screenshots_to_grid_items(&screenshots, &dd);
                ui.set_screenshots(slint::ModelRc::new(slint::VecModel::from(items)));
                ui.set_result_count(screenshots.len() as i32);

                let progress = svc_guard.get_progress();
                ui.set_total_indexed(progress.total_indexed as i32);
                ui.set_pending_count((progress.pending_ocr + progress.pending_embedding) as i32);
                ui.set_failed_count(progress.failed as i32);
            });
        });
    });

    // Handle screenshot selection
    let ui_weak = ui.as_weak();
    let svc_clone = Arc::clone(&service);
    ui.on_screenshot_selected(move |id| {
        let ui = ui_weak.unwrap();
        let svc = svc_clone.lock().unwrap();

        if let Ok(Some(screenshot)) = svc.get_screenshot(id as i64) {
            ui.set_selected_id(id);
            ui.set_selected_name(screenshot.file_name.clone().into());
            ui.set_selected_path(screenshot.file_path.clone().into());
            ui.set_selected_format(screenshot.format.clone().into());
            ui.set_selected_dimensions(
                utils::format_dimensions(screenshot.width, screenshot.height).into(),
            );
            ui.set_selected_size(
                utils::format_file_size(screenshot.file_size).into(),
            );
            ui.set_selected_ocr_text(
                screenshot.ocr_text.clone().unwrap_or_default().into(),
            );
            ui.set_selected_date(
                screenshot.modified_at
                    .map(|d| d.format("%Y-%m-%d %H:%M").to_string())
                    .unwrap_or_else(|| "Unknown".to_string())
                    .into(),
            );

            // Load full image for preview
            let img_path = &screenshot.file_path;
            if let Ok(img) = slint::Image::load_from_path(Path::new(img_path)) {
                ui.set_selected_image(img);
            }

            ui.set_show_preview(true);
        }
    });

    // Run the event loop
    ui.run()
}

/// Convert screenshots to grid items for the UI
fn screenshots_to_grid_items(screenshots: &[models::Screenshot], data_dir: &Path) -> Vec<GridItem> {
    screenshots
        .iter()
        .map(|s| {
            GridItem {
                id: s.id as i32,
                file_name: s.file_name.clone().into(),
                file_path: s.file_path.clone().into(),
                thumbnail_path: s.thumbnail_path.clone().unwrap_or_default().into(),
                width: s.width as i32,
                height: s.height as i32,
                format: s.format.clone().into(),
                date: s.modified_at
                    .map(|d| d.format("%Y-%m-%d").to_string())
                    .unwrap_or_default()
                    .into(),
                has_ocr: s.ocr_status == models::IndexingStatus::Completed,
                matched_text: String::new().into(),
                score: 0,
            }
        })
        .collect()
}
