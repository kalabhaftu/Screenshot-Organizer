use chrono::Utc;
use image::{DynamicImage, ImageFormat, Rgb, RgbImage};
use screenshot_organizer::models::{
    IndexingStatus, OcrBackend, RankingWeights, Screenshot, SearchQuery, SortOrder,
};
use screenshot_organizer::processing::{FolderScanner, ImageHasher, WatchEvent};
use screenshot_organizer::services::AppService;
use std::path::Path;
use std::time::Instant;
use tempfile::TempDir;

/// Crisp 5x7 uppercase/lowercase/symbol pixel glyphs scaled for real OCR engines.
fn glyph_bits(ch: char) -> [u8; 7] {
    match ch {
        'A' | 'a' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' | 'b' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' | 'c' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' | 'd' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' | 'e' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' | 'f' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' | 'g' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' | 'h' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' | 'i' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'K' | 'k' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' | 'l' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' | 'm' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' | 'n' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' | 'o' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' | 'p' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'R' | 'r' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' | 's' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' | 't' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' | 'u' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' | 'v' => [0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b01010, 0b00100],
        'W' | 'w' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' | 'x' => [0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b01010, 0b10001],
        'Y' | 'y' => [0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '@' => [0b01110, 0b10001, 0b10111, 0b10101, 0b10111, 0b10000, 0b01110],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        _ => [0, 0, 0, 0, 0, 0, 0],
    }
}

fn render_text_screenshot(path: &Path, lines: &[&str], bg: [u8; 3], fg: [u8; 3], accent_seed: u8) {
    let scale = 6u32;
    let width = 960u32;
    let height = 540u32;
    let mut img = RgbImage::from_pixel(width, height, Rgb(bg));

    // Subtle colored sidebar/header bar so screenshots also differ perceptually
    for y in 0..36 {
        for x in 0..width {
            img.put_pixel(
                x,
                y,
                Rgb([
                    accent_seed,
                    accent_seed.wrapping_mul(3),
                    200u8.saturating_sub(accent_seed),
                ]),
            );
        }
    }

    for (line_idx, line) in lines.iter().enumerate() {
        let base_y = 84 + (line_idx as u32) * 76;
        let mut cursor_x = 64u32;
        for ch in line.chars() {
            if ch != ' ' {
                let rows = glyph_bits(ch);
                for (r_idx, bits) in rows.iter().enumerate() {
                    for c_idx in 0..5u32 {
                        if (bits >> (4 - c_idx)) & 1 == 1 {
                            for dy in 0..scale {
                                for dx in 0..scale {
                                    let px = cursor_x + c_idx * scale + dx;
                                    let py = base_y + (r_idx as u32) * scale + dy;
                                    if px < width && py < height {
                                        img.put_pixel(px, py, Rgb(fg));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            cursor_x += 7 * scale;
        }
    }

    let dyn_img = DynamicImage::ImageRgb8(img);
    let fmt = ImageFormat::from_path(path).unwrap_or(ImageFormat::Png);
    dyn_img.save_with_format(path, fmt).unwrap();
}

#[test]
fn test_incremental_indexing_originals_preserved_and_error_recovery() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let folder_a = tmp.path().join("folder_a");
    let folder_b = tmp.path().join("folder_b");
    std::fs::create_dir_all(&folder_a).unwrap();
    std::fs::create_dir_all(&folder_b).unwrap();

    let shot_cole = folder_a.join("shot_cole.png");
    let shot_cfg = folder_a.join("shot_cfg.jpg");
    let shot_corrupt = folder_a.join("corrupt.png");
    let shot_b = folder_b.join("shot_b.webp");

    render_text_screenshot(
        &shot_cole,
        &["COLE PROFILE", "HELLO WORLD"],
        [255, 255, 255],
        [15, 15, 15],
        40,
    );
    render_text_screenshot(
        &shot_cfg,
        &["SYSTEM CONFIGURATION", "ERROR REPORT"],
        [248, 250, 252],
        [20, 20, 30],
        120,
    );
    std::fs::write(&shot_corrupt, b"not a valid png payload").unwrap();
    render_text_screenshot(
        &shot_b,
        &["BULLISH CHART"],
        [250, 250, 250],
        [10, 10, 10],
        200,
    );

    let orig_sha_cole = ImageHasher::sha256_file(&shot_cole).unwrap();
    let orig_len_cole = std::fs::metadata(&shot_cole).unwrap().len();

    let service = AppService::new(&data_dir).unwrap();
    let fa = service.add_folder(folder_a.to_str().unwrap()).unwrap();

    let sum1 = service.index_folder(&fa.path, fa.id).unwrap();
    assert_eq!(sum1.discovered, 3);
    assert_eq!(sum1.added_or_updated, 3);

    // Originals remain untouched on disk
    assert_eq!(ImageHasher::sha256_file(&shot_cole).unwrap(), orig_sha_cole);
    assert_eq!(std::fs::metadata(&shot_cole).unwrap().len(), orig_len_cole);

    // Incremental re-scan skips all 3 unchanged files without re-inserting
    let sum2 = service.index_folder(&fa.path, fa.id).unwrap();
    assert_eq!(sum2.skipped_unchanged, 3);
    assert_eq!(sum2.added_or_updated, 0);

    // Add second folder cleanly
    let fb = service.add_folder(folder_b.to_str().unwrap()).unwrap();
    let sumb = service.index_folder(&fb.path, fb.id).unwrap();
    assert_eq!(sumb.discovered, 1);
    assert_eq!(sumb.added_or_updated, 1);
    assert!(service.get_total_count().unwrap() >= 3);

    // Remove second folder from library without deleting files on disk
    service.remove_folder(fb.id).unwrap();
    assert!(shot_b.exists());

    // Process AI queues + verify corrupt failure retryable without crashing pipeline
    let _ = service.process_ai_queues(50).unwrap();
    let progress = service.get_progress();
    assert!(!progress.is_running);

    let retried = service.retry_failed_jobs().unwrap();
    assert_eq!(retried, progress.failed);
}

#[test]
fn test_real_ocr_and_hybrid_search_pipeline() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let lib = tmp.path().join("screens");
    std::fs::create_dir_all(&lib).unwrap();

    let p1 = lib.join("img_01.png");
    let p2 = lib.join("img_02.png");
    let p3 = lib.join("img_03.png");

    render_text_screenshot(
        &p1,
        &["COLE @COLE_DEV"],
        [255, 255, 255],
        [0, 0, 0],
        30,
    );
    render_text_screenshot(
        &p2,
        &["TIKTOK PROFILE"],
        [255, 255, 255],
        [0, 0, 0],
        110,
    );
    render_text_screenshot(
        &p3,
        &["CONFIGURATION ERROR"],
        [255, 255, 255],
        [0, 0, 0],
        190,
    );

    let mut service = AppService::new(&data_dir).unwrap();
    let mut cfg = service.config();
    cfg.ocr_backend = OcrBackend::Auto;
    cfg.embedding_enabled = false;
    service.update_config(cfg).unwrap();

    let folder = service.add_folder(lib.to_str().unwrap()).unwrap();
    service.index_folder(&folder.path, folder.id).unwrap();
    let (ocr_count, _) = service.process_ai_queues(20).unwrap();

    if service.ocr_available() {
        assert_eq!(ocr_count, 3);
        let all = service.get_screenshots(Some(folder.id), 10, 0).unwrap();
        let any_text = all.iter().any(|s| {
            s.ocr_text
                .as_deref()
                .map(|t| !t.trim().is_empty())
                .unwrap_or(false)
        });
        assert!(any_text, "Expected real OCR engine to extract text from PNG screenshots");

        let hit_cole = service
            .search(&SearchQuery {
                text: "COLE".into(),
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert!(
            hit_cole
                .results
                .iter()
                .any(|r| r.screenshot.file_name == "img_01.png"),
            "Expected img_01.png in OCR results for 'COLE', got: {:?}",
            hit_cole
                .results
                .iter()
                .map(|r| (&r.screenshot.file_name, &r.screenshot.ocr_text))
                .collect::<Vec<_>>()
        );

        let hit_cfg = service
            .search(&SearchQuery {
                text: "CONFIGURATON".into(), // intentional typo
                use_fuzzy: true,
                limit: 10,
                ..Default::default()
            })
            .unwrap();
        assert!(
            hit_cfg
                .results
                .iter()
                .any(|r| r.screenshot.file_name == "img_03.png"),
            "Expected img_03.png via fuzzy typo tolerance for 'CONFIGURATON'"
        );
    }
}

#[test]
fn test_duplicate_clustering_and_confirmed_deletion() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let lib = tmp.path().join("dups");
    std::fs::create_dir_all(&lib).unwrap();

    let orig = lib.join("original.png");
    let exact_copy = lib.join("exact_copy.png");
    let unique = lib.join("unique.png");

    render_text_screenshot(&orig, &["EXACT COPY TARGET"], [255, 255, 255], [0, 0, 0], 55);
    std::fs::copy(&orig, &exact_copy).unwrap();
    render_text_screenshot(&unique, &["DIFFERENT IMAGE"], [20, 20, 30], [240, 240, 240], 210);

    let service = AppService::new(&data_dir).unwrap();
    let folder = service.add_folder(lib.to_str().unwrap()).unwrap();
    service.index_folder(&folder.path, folder.id).unwrap();

    let groups = service.find_duplicates().unwrap();
    assert_eq!(groups.len(), 1);
    assert!(groups[0].is_exact_file_duplicate);
    assert_eq!(groups[0].screenshots.len(), 2);

    let copy_record = groups[0]
        .screenshots
        .iter()
        .find(|s| s.file_name == "exact_copy.png")
        .unwrap();

    // Unconfirmed deletion must refuse and preserve both file & DB row
    assert!(service
        .delete_screenshot_confirmed(copy_record.id, false)
        .is_err());
    assert!(exact_copy.exists());
    assert!(service.get_screenshot(copy_record.id).unwrap().is_some());

    // Confirmed deletion deletes ONLY the selected copy, leaving original safe
    service
        .delete_screenshot_confirmed(copy_record.id, true)
        .unwrap();
    assert!(!exact_copy.exists());
    assert!(orig.exists());
    assert!(service.get_screenshot(copy_record.id).unwrap().is_none());
}

#[test]
fn test_file_watcher_upsert_and_remove_handling() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let lib = tmp.path().join("watched");
    std::fs::create_dir_all(&lib).unwrap();

    let service = AppService::new(&data_dir).unwrap();
    let _folder = service.add_folder(lib.to_str().unwrap()).unwrap();

    let live_shot = lib.join("new_capture.png");
    render_text_screenshot(&live_shot, &["LIVE CAPTURE"], [255, 255, 255], [0, 0, 0], 80);

    let changed = service
        .handle_watch_event(WatchEvent::Upsert(live_shot.clone()))
        .unwrap();
    assert!(changed);
    assert_eq!(service.get_total_count().unwrap(), 1);

    std::fs::remove_file(&live_shot).unwrap();
    service
        .handle_watch_event(WatchEvent::Remove(live_shot))
        .unwrap();
    assert_eq!(service.get_total_count().unwrap(), 0);
}

#[test]
fn test_scale_benchmark_5000_screenshots_search_and_batch_indexing() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let lib = tmp.path().join("bulk_200");
    std::fs::create_dir_all(&lib).unwrap();

    // 1. Measure real file scanning + thumbnail + perceptual hash indexing on 200 generated images
    let mut base_img = RgbImage::from_pixel(320, 180, Rgb([18, 22, 28]));
    for y in 40..120 {
        for x in 40..280 {
            base_img.put_pixel(x, y, Rgb([((x + y) % 255) as u8, 120, 210]));
        }
    }
    let dyn_base = DynamicImage::ImageRgb8(base_img);
    for i in 0..200u32 {
        let mut varied = dyn_base.to_rgb8();
        varied.put_pixel(i % 300, 10, Rgb([(i % 255) as u8, 255, 0]));
        DynamicImage::ImageRgb8(varied)
            .save_with_format(lib.join(format!("screen_{:04}.jpg", i)), ImageFormat::Jpeg)
            .unwrap();
    }

    let service = AppService::new(&data_dir).unwrap();
    let folder = service.add_folder(lib.to_str().unwrap()).unwrap();

    let idx_start = Instant::now();
    let summary = service.index_folder(&folder.path, folder.id).unwrap();
    let idx_ms = idx_start.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(summary.discovered, 200);
    assert_eq!(summary.added_or_updated, 200);
    assert_eq!(FolderScanner::scan_folder(&lib).unwrap().len(), 200);

    // 2. Populate DB + RAM vector cache to 5,000 screenshots total and benchmark search latency
    let repo = service.repository();
    let now = Utc::now();
    for i in 200..5000i64 {
        let text = match i % 5 {
            0 => format!("Configuration warning {} user @cole_{}", i, i % 50),
            1 => format!("TikTok profile video stats view count {}", i),
            2 => format!("Website dark mode dashboard metric {}", i),
            3 => format!("Chart showing bullish movement RSI {}", i),
            _ => format!("Blue sports car highway gallery item {}", i),
        };
        let ss = Screenshot {
            id: 0,
            file_path: format!("C:\\archive\\synthetic_{:04}.png", i),
            file_name: format!("synthetic_{:04}.png", i),
            folder_id: folder.id,
            file_size: 80_000 + i * 10,
            file_hash: format!("sha_{:060}", i),
            width: if i % 4 == 0 { 3840 } else { 1920 },
            height: if i % 4 == 0 { 2160 } else { 1080 },
            format: if i % 3 == 0 { "png" } else { "jpg" }.to_string(),
            created_at: Some(now),
            modified_at: Some(now),
            modified_epoch: Some(now.timestamp()),
            indexed_at: now,
            thumbnail_path: None,
            perceptual_hash: Some(format!("{:064x}", i as u128)),
            ocr_status: IndexingStatus::Completed,
            embedding_status: IndexingStatus::Completed,
            ocr_text: Some(text),
            ocr_confidence: Some(0.95),
            ocr_engine: Some("bench".to_string()),
            embedding_model: Some("clip".to_string()),
            last_error: None,
        };
        let row_id = repo.insert_screenshot(&ss).unwrap();
        let _ = row_id;
    }

    assert_eq!(service.get_total_count().unwrap(), 5000);

    // Measure hybrid search over 5,000 records
    let resp_exact = service
        .search(&SearchQuery {
            text: "bullish movement".into(),
            use_fuzzy: true,
            sort_order: SortOrder::Relevance,
            limit: 50,
            ..Default::default()
        })
        .unwrap();
    assert!(!resp_exact.results.is_empty());

    let resp_typo = service
        .search(&SearchQuery {
            text: "configuraton".into(),
            use_fuzzy: true,
            format_filter: Some("png".into()),
            min_width: Some(3840),
            limit: 50,
            ..Default::default()
        })
        .unwrap();
    assert!(!resp_typo.results.is_empty());

    // Ensure search weights remain configurable cleanly
    let _w = RankingWeights::default();
    println!(
        "BENCHMARK: 200-image real indexing={:.1}ms; 5000-doc phrase search={:.1}ms; 5000-doc fuzzy+filter search={:.1}ms",
        idx_ms, resp_exact.elapsed_ms, resp_typo.elapsed_ms
    );
    assert!(resp_exact.elapsed_ms < 500.0);
    assert!(resp_typo.elapsed_ms < 500.0);
}

fn mirror_tree(src: &Path, dst: &Path) {
    if !src.exists() {
        return;
    }
    std::fs::create_dir_all(dst).unwrap();
    for entry in std::fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            mirror_tree(&p, &target);
        } else if !target.exists() {
            if std::fs::hard_link(&p, &target).is_err() {
                std::fs::copy(&p, &target).unwrap();
            }
        }
    }
}

/// Live end-to-end verification of REAL RapidOCR ONNX + REAL CLIP ViT-B/32 ONNX models.
/// Downloads models into the user's app data model cache once, verifies offline visual
/// semantic search + RapidOCR + restart recovery inside an isolated TempDir.
/// Run explicitly with: `cargo test --test integration_tests -- --ignored --nocapture`
#[test]
#[ignore = "downloads real CLIP and RapidOCR ONNX models over HTTPS"]
fn test_real_local_clip_and_rapidocr_end_to_end() {
    use screenshot_organizer::ai::model_manager::ModelManager;
    use screenshot_organizer::models::LocalModelId;
    use screenshot_organizer::utils::get_data_dir;

    let app_models_dir = get_data_dir().join("models");
    let mm = ModelManager::new(&app_models_dir).unwrap();
    let rt = tokio::runtime::Runtime::new().unwrap();

    rt.block_on(async {
        if !mm.is_installed(LocalModelId::RapidOcrPpOcrV4En) {
            println!("Downloading RapidOCR PP-OCRv4 EN Mobile...");
            mm.download_model(LocalModelId::RapidOcrPpOcrV4En)
                .await
                .unwrap();
        }
        if !mm.is_installed(LocalModelId::ClipVitB32Quantized) {
            println!("Downloading CLIP ViT-B/32 Quantized ONNX...");
            mm.download_model(LocalModelId::ClipVitB32Quantized)
                .await
                .unwrap();
        }
    });

    assert!(mm.is_installed(LocalModelId::RapidOcrPpOcrV4En));
    assert!(mm.is_installed(LocalModelId::ClipVitB32Quantized));

    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let temp_models_dir = data_dir.join("models");
    mirror_tree(&app_models_dir, &temp_models_dir);

    let gallery = tmp.path().join("real_ai_screens");
    std::fs::create_dir_all(&gallery).unwrap();

    // 1. Visual scene: blue sports car on asphalt road under sky (ZERO text)
    let car_path = gallery.join("img_alpha_01.png");
    {
        let mut img = RgbImage::from_pixel(640, 360, Rgb([135, 195, 245]));
        // Road
        for y in 230..360 {
            for x in 0..640 {
                img.put_pixel(x, y, Rgb([45, 48, 54]));
            }
        }
        // Bright blue sports coupe body & cabin
        for y in 180..255 {
            for x in 140..500 {
                if y >= 200 || (x >= 210 && x <= 410) {
                    img.put_pixel(x, y, Rgb([20, 95, 235]));
                }
            }
        }
        // Dark windshield
        for y in 186..210 {
            for x in 235..390 {
                img.put_pixel(x, y, Rgb([30, 42, 60]));
            }
        }
        // Two wheels
        for &(cx, cy) in &[(220i32, 255i32), (420i32, 255i32)] {
            for y in (cy - 34)..=(cy + 34) {
                for x in (cx - 34)..=(cx + 34) {
                    let d2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
                    if d2 <= 34 * 34 {
                        let col = if d2 <= 16 * 16 {
                            Rgb([185, 190, 200])
                        } else {
                            Rgb([15, 15, 18])
                        };
                        img.put_pixel(x as u32, y as u32, col);
                    }
                }
            }
        }
        DynamicImage::ImageRgb8(img)
            .save_with_format(&car_path, ImageFormat::Png)
            .unwrap();
    }

    // 2. Visual scene: green candlestick financial chart trending upward (ZERO text)
    let chart_path = gallery.join("img_beta_02.png");
    {
        let mut img = RgbImage::from_pixel(640, 360, Rgb([14, 18, 26]));
        // Subtle grid lines
        for y in (60..320).step_by(50) {
            for x in 40..600 {
                img.put_pixel(x, y, Rgb([32, 38, 48]));
            }
        }
        // Rising green bars/candlesticks bottom-left -> top-right
        for step in 0..14u32 {
            let bx = 65 + step * 38;
            let top_y = 260u32.saturating_sub(step * 14);
            let bot_y = top_y + 38;
            for y in (top_y.saturating_sub(14))..=(bot_y + 10).min(340) {
                if bx + 10 < 640 {
                    img.put_pixel(bx + 10, y, Rgb([34, 210, 95]));
                }
            }
            for y in top_y..=bot_y.min(340) {
                for x in bx..(bx + 20).min(640) {
                    img.put_pixel(x, y, Rgb([34, 197, 94]));
                }
            }
        }
        DynamicImage::ImageRgb8(img)
            .save_with_format(&chart_path, ImageFormat::Png)
            .unwrap();
    }

    // 3. Dark interface screenshot + exact text OCR case
    let error_path = gallery.join("img_gamma_03.png");
    render_text_screenshot(
        &error_path,
        &["SYSTEM CONFIGURATION", "ERROR BY COLE"],
        [18, 18, 22],
        [240, 244, 248],
        200,
    );

    let mut service = AppService::new(&data_dir).unwrap();
    let mut cfg = service.config();
    cfg.ocr_backend = OcrBackend::RapidOcr;
    cfg.embedding_enabled = true;
    service.update_config(cfg).unwrap();

    assert!(service.embeddings_available(), "CLIP ONNX should be loaded and ready");
    assert!(service.ocr_engine_label().contains("RapidOCR"));

    let folder = service.add_folder(gallery.to_str().unwrap()).unwrap();
    service.index_folder(&folder.path, folder.id).unwrap();

    let ai_start = Instant::now();
    let (ocr_done, emb_done) = service.process_ai_queues(20).unwrap();
    println!(
        "LIVE AI INDEXING: RapidOCR={} imgs, CLIP={} imgs in {:.1}ms",
        ocr_done,
        emb_done,
        ai_start.elapsed().as_secs_f64() * 1000.0
    );
    assert_eq!(ocr_done, 3);
    assert_eq!(emb_done, 3);

    // Offline restart check: re-open fresh AppService -> warm cache -> incremental scan skips all
    drop(service);
    let service2 = AppService::new(&data_dir).unwrap();
    assert!(service2.embeddings_available());
    let rescan = service2.index_folder(&folder.path, folder.id).unwrap();
    assert_eq!(rescan.skipped_unchanged, 3);
    assert_eq!(rescan.added_or_updated, 0);

    // Visual-only semantic query: blue car (zero filename / OCR overlap)
    let r_car = service2
        .search(&SearchQuery {
            text: "blue sports car on road".into(),
            use_semantic: true,
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    println!(
        "CLIP QUERY 'blue sports car on road' ({:.1}ms): {:?}",
        r_car.elapsed_ms,
        r_car
            .results
            .iter()
            .map(|r| (&r.screenshot.file_name, r.semantic_score, r.combined_score))
            .collect::<Vec<_>>()
    );
    assert!(r_car.used_semantic);
    assert_eq!(r_car.results[0].screenshot.file_name, "img_alpha_01.png");

    // Visual-only semantic query: bullish stock chart
    let r_chart = service2
        .search(&SearchQuery {
            text: "green financial stock chart".into(),
            use_semantic: true,
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    println!(
        "CLIP QUERY 'green financial stock chart' ({:.1}ms): {:?}",
        r_chart.elapsed_ms,
        r_chart
            .results
            .iter()
            .map(|r| (&r.screenshot.file_name, r.semantic_score, r.combined_score))
            .collect::<Vec<_>>()
    );
    assert_eq!(r_chart.results[0].screenshot.file_name, "img_beta_02.png");

    // Exact OCR match "Cole" via RapidOCR must rank img_gamma_03.png #1
    let r_cole = service2
        .search(&SearchQuery {
            text: "COLE".into(),
            use_semantic: true,
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(r_cole.results[0].screenshot.file_name, "img_gamma_03.png");
}

// -------------------- Minimal Valid ONNX Protobuf Builder for Real ORT Tests --------------------

fn pb_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn pb_key(buf: &mut Vec<u8>, field: u32, wire: u8) {
    pb_varint(buf, ((field as u64) << 3) | (wire as u64));
}

fn pb_int(buf: &mut Vec<u8>, field: u32, v: i64) {
    pb_key(buf, field, 0);
    pb_varint(buf, v as u64);
}

fn pb_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    pb_key(buf, field, 2);
    pb_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn pb_str(buf: &mut Vec<u8>, field: u32, s: &str) {
    pb_bytes(buf, field, s.as_bytes());
}

fn onnx_value_info(name: &str, elem_type: i32, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for &d in dims {
        let mut dim = Vec::new();
        pb_int(&mut dim, 1, d);
        pb_bytes(&mut shape, 1, &dim);
    }
    let mut tensor_type = Vec::new();
    pb_int(&mut tensor_type, 1, elem_type as i64);
    pb_bytes(&mut tensor_type, 2, &shape);

    let mut type_proto = Vec::new();
    pb_bytes(&mut type_proto, 1, &tensor_type);

    let mut vi = Vec::new();
    pb_str(&mut vi, 1, name);
    pb_bytes(&mut vi, 2, &type_proto);
    vi
}

fn onnx_tensor_f32(name: &str, dims: &[i64], vals: &[f32]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_int(&mut t, 1, d);
    }
    pb_int(&mut t, 2, 1); // FLOAT
    pb_str(&mut t, 8, name);
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_bytes(&mut t, 9, &raw);
    t
}

fn onnx_tensor_i64(name: &str, dims: &[i64], vals: &[i64]) -> Vec<u8> {
    let mut t = Vec::new();
    for &d in dims {
        pb_int(&mut t, 1, d);
    }
    pb_int(&mut t, 2, 7); // INT64
    pb_str(&mut t, 8, name);
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    pb_bytes(&mut t, 9, &raw);
    t
}

fn onnx_attr_int(name: &str, v: i64) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    pb_int(&mut a, 3, v);
    pb_int(&mut a, 20, 2); // INT
    a
}

fn onnx_attr_ints(name: &str, vals: &[i64]) -> Vec<u8> {
    let mut a = Vec::new();
    pb_str(&mut a, 1, name);
    for &v in vals {
        pb_int(&mut a, 8, v);
    }
    pb_int(&mut a, 20, 7); // INTS
    a
}

fn onnx_node(op: &str, inputs: &[&str], outputs: &[&str], attrs: &[Vec<u8>]) -> Vec<u8> {
    let mut n = Vec::new();
    for &i in inputs {
        pb_str(&mut n, 1, i);
    }
    for &o in outputs {
        pb_str(&mut n, 2, o);
    }
    pb_str(&mut n, 3, op);
    pb_str(&mut n, 4, op);
    for a in attrs {
        pb_bytes(&mut n, 5, a);
    }
    n
}

fn onnx_model(graph_bytes: &[u8], opset: i64) -> Vec<u8> {
    let mut m = Vec::new();
    pb_int(&mut m, 1, 7); // ir_version = 7
    let mut op = Vec::new();
    pb_int(&mut op, 2, opset);
    pb_bytes(&mut m, 8, &op);
    pb_bytes(&mut m, 7, graph_bytes);
    m
}

fn build_test_clip_vision_onnx() -> Vec<u8> {
    // 3 -> 512 color projection: R->dim0, G->dim1, B->dim2
    let mut proj = vec![0.0f32; 3 * 512];
    proj[0] = 1.0;
    proj[512 + 1] = 1.0;
    proj[2 * 512 + 2] = 1.0;

    let n1 = onnx_node(
        "ReduceMean",
        &["pixel_values"],
        &["rgb_mean"],
        &[onnx_attr_ints("axes", &[2, 3]), onnx_attr_int("keepdims", 0)],
    );
    let n2 = onnx_node("MatMul", &["rgb_mean", "proj"], &["image_embeds"], &[]);

    let mut g = Vec::new();
    pb_bytes(&mut g, 1, &n1);
    pb_bytes(&mut g, 1, &n2);
    pb_str(&mut g, 2, "clip_vision_test");
    pb_bytes(&mut g, 5, &onnx_tensor_f32("proj", &[3, 512], &proj));
    pb_bytes(&mut g, 11, &onnx_value_info("pixel_values", 1, &[1, 3, 224, 224]));
    pb_bytes(&mut g, 12, &onnx_value_info("image_embeds", 1, &[1, 512]));
    onnx_model(&g, 12)
}

fn build_test_clip_text_onnx() -> Vec<u8> {
    // Vocab ID % 8 -> 8x512 lookup:
    // Row 1 ("blue"/"car") -> [0, 0, 2.0, ...], Row 2 ("green"/"chart") -> [0, 2.0, 0, ...], Row 3 ("red") -> [2.0, 0, 0, ...]
    let mut table = vec![0.0f32; 8 * 512];
    table[512 + 2] = 2.0; // id=1 -> B
    table[2 * 512 + 1] = 2.0; // id=2 -> G
    table[3 * 512] = 2.0; // id=3 -> R

    let n_mod = onnx_node("Mod", &["input_ids", "mod_div"], &["mod_ids"], &[]);
    let n_gather = onnx_node(
        "Gather",
        &["vocab_table", "mod_ids"],
        &["tok_vecs"],
        &[onnx_attr_int("axis", 0)],
    );
    let n_cast = onnx_node(
        "Cast",
        &["attention_mask"],
        &["mask_f"],
        &[onnx_attr_int("to", 1)],
    );
    let n_unsq = onnx_node(
        "Unsqueeze",
        &["mask_f"],
        &["mask_3d"],
        &[onnx_attr_ints("axes", &[2])],
    );
    let n_mul = onnx_node("Mul", &["tok_vecs", "mask_3d"], &["masked_vecs"], &[]);
    let n_sum = onnx_node(
        "ReduceSum",
        &["masked_vecs"],
        &["text_embeds"],
        &[onnx_attr_ints("axes", &[1]), onnx_attr_int("keepdims", 0)],
    );

    let mut g = Vec::new();
    for node in [n_mod, n_gather, n_cast, n_unsq, n_mul, n_sum] {
        pb_bytes(&mut g, 1, &node);
    }
    pb_str(&mut g, 2, "clip_text_test");
    pb_bytes(&mut g, 5, &onnx_tensor_i64("mod_div", &[1], &[8]));
    pb_bytes(&mut g, 5, &onnx_tensor_f32("vocab_table", &[8, 512], &table));
    pb_bytes(&mut g, 11, &onnx_value_info("input_ids", 7, &[1, 77]));
    pb_bytes(&mut g, 11, &onnx_value_info("attention_mask", 7, &[1, 77]));
    pb_bytes(&mut g, 12, &onnx_value_info("text_embeds", 1, &[1, 512]));
    onnx_model(&g, 12)
}

#[test]
fn test_onnx_clip_visual_search_and_hybrid_ranking_offline() {
    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    let clip_dir = data_dir.join("models").join("clip");
    let gallery = tmp.path().join("visual_shots");
    std::fs::create_dir_all(&clip_dir).unwrap();
    std::fs::create_dir_all(&gallery).unwrap();

    // Install real ONNX models + WordLevel tokenizer into CLIP dir
    std::fs::write(clip_dir.join("vision_model_quantized.onnx"), build_test_clip_vision_onnx()).unwrap();
    std::fs::write(clip_dir.join("text_model_quantized.onnx"), build_test_clip_text_onnx()).unwrap();
    std::fs::write(
        clip_dir.join("tokenizer.json"),
        r#"{"version":"1.0","model":{"type":"WordLevel","vocab":{"[UNK]":0,"blue":1,"car":1,"green":2,"chart":2,"red":3},"unk_token":"[UNK]"},"pre_tokenizer":{"type":"Whitespace"}}"#,
    )
    .unwrap();

    // Visually distinct PNGs with non-descriptive filenames
    let p_blue = gallery.join("shot_001.png");
    let p_green = gallery.join("shot_002.png");
    let p_red_cole = gallery.join("shot_003.png");
    DynamicImage::ImageRgb8(RgbImage::from_pixel(320, 240, Rgb([20, 70, 245])))
        .save_with_format(&p_blue, ImageFormat::Png)
        .unwrap();
    DynamicImage::ImageRgb8(RgbImage::from_pixel(320, 240, Rgb([25, 225, 65])))
        .save_with_format(&p_green, ImageFormat::Png)
        .unwrap();
    render_text_screenshot(&p_red_cole, &["COLE REPORT"], [255, 200, 200], [10, 10, 10], 240);

    let mut service = AppService::new(&data_dir).unwrap();
    let mut cfg = service.config();
    cfg.embedding_enabled = true;
    service.update_config(cfg).unwrap();
    service.reload_ai_models().unwrap();
    assert!(service.embeddings_available(), "Offline ONNX CLIP session failed to load");

    let folder = service.add_folder(gallery.to_str().unwrap()).unwrap();
    service.index_folder(&folder.path, folder.id).unwrap();
    let (_ocr_n, emb_n) = service.process_ai_queues(10).unwrap();
    assert_eq!(emb_n, 3);

    // Restart AppService -> load 512-dim embeddings from SQLite into RAM cache
    drop(service);
    let service2 = AppService::new(&data_dir).unwrap();
    assert!(service2.embeddings_available());

    let res_blue = service2
        .search(&SearchQuery {
            text: "blue car".into(),
            use_semantic: true,
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert!(res_blue.used_semantic);
    let summary_blue: Vec<_> = res_blue
        .results
        .iter()
        .map(|r| {
            (
                r.screenshot.file_name.as_str(),
                r.exact_ocr_score,
                r.fts_score,
                r.fuzzy_score,
                r.semantic_score,
                r.filename_score,
                r.combined_score,
                r.screenshot.ocr_text.as_deref(),
            )
        })
        .collect();
    assert_eq!(
        res_blue.results[0].screenshot.file_name, "shot_001.png",
        "Unexpected ranking for 'blue car': {:?}",
        summary_blue
    );
    assert!(res_blue.results[0].semantic_score > 0.8);

    let res_green = service2
        .search(&SearchQuery {
            text: "green chart".into(),
            use_semantic: true,
            limit: 5,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(res_green.results[0].screenshot.file_name, "shot_002.png");

    // Verify exact OCR match still outranks pure visual match when combining text + visual queries
    if service2.ocr_available() {
        let res_cole = service2
            .search(&SearchQuery {
                text: "COLE".into(),
                use_semantic: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(res_cole.results[0].screenshot.file_name, "shot_003.png");

        let res_hybrid = service2
            .search(&SearchQuery {
                text: "COLE blue".into(),
                use_semantic: true,
                limit: 5,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(res_hybrid.results[0].screenshot.file_name, "shot_003.png");
    }
}

#[test]
fn test_rapidocr_downloaded_ppocrv4_when_present() {
    use screenshot_organizer::utils::get_data_dir;

    let local_ocr = get_data_dir().join("models").join("ocr").join("ppocrv4-en-mobile");
    if !local_ocr.join("en_PP-OCRv4_rec_mobile.onnx").exists() {
        // Skip cleanly on offline machines without pre-downloaded RapidOCR models
        return;
    }

    let tmp = TempDir::new().unwrap();
    let data_dir = tmp.path().join("app_data");
    mirror_tree(&local_ocr, &data_dir.join("models").join("ocr").join("ppocrv4-en-mobile"));

    let lib = tmp.path().join("rapid_screens");
    std::fs::create_dir_all(&lib).unwrap();
    let shot = lib.join("rapid_case.png");
    render_text_screenshot(
        &shot,
        &["SYSTEM CONFIGURATION", "COLE TIKTOK"],
        [255, 255, 255],
        [0, 0, 0],
        40,
    );

    let mut service = AppService::new(&data_dir).unwrap();
    let mut cfg = service.config();
    cfg.ocr_backend = OcrBackend::RapidOcr;
    cfg.embedding_enabled = false;
    service.update_config(cfg).unwrap();
    assert!(service.ocr_engine_label().contains("RapidOCR"));

    let folder = service.add_folder(lib.to_str().unwrap()).unwrap();
    service.index_folder(&folder.path, folder.id).unwrap();
    let (ocr_n, _) = service.process_ai_queues(5).unwrap();
    assert_eq!(ocr_n, 1);

    let saved = service.get_screenshots(Some(folder.id), 5, 0).unwrap();
    let text = saved[0].ocr_text.as_deref().unwrap_or("");
    let regions = service.get_ocr_regions(saved[0].id).unwrap();
    println!("REAL RAPIDOCR OUTPUT: text={:?}, regions={}", text, regions.len());
    assert!(!text.trim().is_empty());
    assert!(!regions.is_empty());
}


