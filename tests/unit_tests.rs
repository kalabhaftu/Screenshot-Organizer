use chrono::{Duration as ChronoDuration, Utc};
use image::{DynamicImage, GenericImageView, ImageFormat, Rgba, RgbaImage};
use screenshot_organizer::ai::embeddings::EmbeddingEngine;
use screenshot_organizer::ai::model_manager::ModelManager;
use screenshot_organizer::db::Repository;
use screenshot_organizer::models::{
    IndexingStatus, LocalModelId, OcrRegion, RankingWeights, Screenshot, SearchQuery, SortOrder,
};
use screenshot_organizer::processing::{FolderScanner, ImageHasher, ThumbnailGenerator};
use screenshot_organizer::search::engine::{CandidateScores, SearchEngine};
use screenshot_organizer::utils::{
    format_dimensions, format_eta, format_file_size, parse_date_end, parse_date_start,
};
use std::sync::Arc;
use tempfile::TempDir;

fn sample_screenshot(folder_id: i64, name: &str, hash: &str) -> Screenshot {
    let now = Utc::now();
    Screenshot {
        id: 0,
        file_path: format!("C:\\screens\\{}", name),
        file_name: name.to_string(),
        folder_id,
        file_size: 120_000,
        file_hash: hash.to_string(),
        width: 1920,
        height: 1080,
        format: "png".to_string(),
        created_at: Some(now),
        modified_at: Some(now),
        modified_epoch: Some(now.timestamp()),
        indexed_at: now,
        thumbnail_path: None,
        perceptual_hash: None,
        ocr_status: IndexingStatus::Pending,
        embedding_status: IndexingStatus::Pending,
        ocr_text: None,
        ocr_confidence: None,
        ocr_engine: None,
        embedding_model: None,
        last_error: None,
    }
}

#[test]
fn test_sha256_and_perceptual_hash_similarity() {
    let tmp = TempDir::new().unwrap();
    let img_a_path = tmp.path().join("a.png");
    let img_b_path = tmp.path().join("b.jpg");
    let img_c_path = tmp.path().join("c.png");

    let mut img_a = RgbaImage::new(64, 64);
    for (x, y, px) in img_a.enumerate_pixels_mut() {
        let v = ((x * 4 + y * 2) % 255) as u8;
        *px = Rgba([v, v.saturating_add(20), 180, 255]);
    }
    DynamicImage::ImageRgba8(img_a.clone())
        .save_with_format(&img_a_path, ImageFormat::Png)
        .unwrap();

    // Slightly compressed/brightened version should remain visually similar
    let mut img_b = RgbaImage::new(64, 64);
    for (x, y, px) in img_b.enumerate_pixels_mut() {
        let p = img_a.get_pixel(x, y);
        *px = Rgba([
            p[0].saturating_add(3),
            p[1].saturating_add(3),
            p[2].saturating_sub(2),
            255,
        ]);
    }
    DynamicImage::ImageRgba8(img_b)
        .save_with_format(&img_b_path, ImageFormat::Jpeg)
        .unwrap();

    // Opposite gradient image should be distant
    let mut img_c = RgbaImage::new(64, 64);
    for (x, y, px) in img_c.enumerate_pixels_mut() {
        let v = 255u8.saturating_sub(((x * 4) % 255) as u8);
        let h = ((y * 7) % 255) as u8;
        *px = Rgba([h, v, 40, 255]);
    }
    DynamicImage::ImageRgba8(img_c)
        .save_with_format(&img_c_path, ImageFormat::Png)
        .unwrap();

    let sha1 = ImageHasher::sha256_file(&img_a_path).unwrap();
    let sha2 = ImageHasher::sha256_file(&img_a_path).unwrap();
    assert_eq!(sha1, sha2);
    assert_eq!(sha1.len(), 64);

    let ph_a = ImageHasher::perceptual_hash(&img_a_path).unwrap();
    let ph_b = ImageHasher::perceptual_hash(&img_b_path).unwrap();
    let ph_c = ImageHasher::perceptual_hash(&img_c_path).unwrap();
    assert_eq!(ph_a.len(), 64); // 256-bit hex hash

    assert_eq!(ImageHasher::hamming_distance(&ph_a, &ph_a).unwrap(), 0);
    assert!(ImageHasher::are_duplicates(&ph_a, &ph_b, 18).unwrap());
    assert!(
        ImageHasher::similarity(&ph_a, &ph_b).unwrap()
            > ImageHasher::similarity(&ph_a, &ph_c).unwrap()
    );
}

#[test]
fn test_supported_image_formats_scanning_and_thumbnails() {
    let tmp = TempDir::new().unwrap();
    let lib = tmp.path().join("library");
    let sub = lib.join("nested");
    let thumbs = tmp.path().join("thumbs");
    std::fs::create_dir_all(&sub).unwrap();

    let rgba = RgbaImage::from_fn(480, 270, |x, y| {
        if x < 100 && y < 100 {
            Rgba([20, 120, 240, 128]) // semi-transparent corner
        } else {
            Rgba([40, 50, 70, 255])
        }
    });
    let dyn_img = DynamicImage::ImageRgba8(rgba);

    let png_path = lib.join("ui.png");
    let jpg_path = lib.join("photo.jpeg");
    let webp_path = sub.join("card.webp");
    let bmp_path = sub.join("diagram.bmp");
    let tiff_path = sub.join("scan.tiff");
    let txt_path = lib.join("notes.txt");

    dyn_img.save_with_format(&png_path, ImageFormat::Png).unwrap();
    dyn_img
        .to_rgb8()
        .save_with_format(&jpg_path, ImageFormat::Jpeg)
        .unwrap();
    dyn_img.save_with_format(&webp_path, ImageFormat::WebP).unwrap();
    dyn_img.save_with_format(&bmp_path, ImageFormat::Bmp).unwrap();
    dyn_img.save_with_format(&tiff_path, ImageFormat::Tiff).unwrap();
    std::fs::write(&txt_path, b"not an image").unwrap();

    assert!(FolderScanner::is_supported_image(&png_path));
    assert!(FolderScanner::is_supported_image(&jpg_path));
    assert!(FolderScanner::is_supported_image(&webp_path));
    assert!(FolderScanner::is_supported_image(&bmp_path));
    assert!(FolderScanner::is_supported_image(&tiff_path));
    assert!(!FolderScanner::is_supported_image(&txt_path));

    assert_eq!(FolderScanner::detect_format(&jpg_path), "jpg");
    assert_eq!(FolderScanner::detect_format(&tiff_path), "tiff");

    let discovered = FolderScanner::scan_folder(&lib).unwrap();
    assert_eq!(discovered.len(), 5);

    for p in &discovered {
        let (w, h) = FolderScanner::get_image_dimensions(p).unwrap();
        assert_eq!((w, h), (480, 270));
    }

    let gen = ThumbnailGenerator::new(&thumbs, 200, 85).unwrap();
    let thumb_path = gen.generate(&png_path, "hash_png").unwrap();
    assert!(thumb_path.exists());
    let loaded_thumb = image::open(&thumb_path).unwrap();
    assert!(loaded_thumb.dimensions().0 <= 200);
    assert!(loaded_thumb.dimensions().1 <= 200);
}

#[test]
fn test_repository_fts5_crash_recovery_and_folder_removal() {
    let repo = Repository::open_in_memory().unwrap();
    let folder = repo.add_folder("C:\\screens").unwrap();

    let mut s1 = sample_screenshot(folder.id, "config_err.png", "h1");
    let mut s2 = sample_screenshot(folder.id, "crash_pending.png", "h2");
    s2.ocr_status = IndexingStatus::Processing;
    s2.embedding_status = IndexingStatus::Processing;

    let id1 = repo.insert_screenshot(&s1).unwrap();
    s1.id = id1;
    let id2 = repo.insert_screenshot(&s2).unwrap();

    // Crash recovery turns in-flight Processing rows back into Pending
    let recovered = repo.reset_interrupted_jobs().unwrap();
    assert!(recovered >= 1);
    let rec2 = repo.get_screenshot(id2).unwrap().unwrap();
    assert_eq!(rec2.ocr_status, IndexingStatus::Pending);
    assert_eq!(rec2.embedding_status, IndexingStatus::Pending);

    // Storing OCR updates FTS5 triggers automatically
    let regions = vec![OcrRegion {
        text: "configuration error Cole".to_string(),
        confidence: 0.96,
        x: 10.0,
        y: 20.0,
        width: 240.0,
        height: 28.0,
    }];
    repo.update_ocr_result_with_engine(
        id1,
        "System configuration error reported by Cole on @ops_account",
        0.96,
        "Windows.Media.Ocr",
        &regions,
    )
    .unwrap();

    let hits = repo.search_text("configuration", 10).unwrap();
    assert!(hits.iter().any(|(id, _)| *id == id1));

    let phrase_hits = repo.search_phrase("configuration error", 10).unwrap();
    assert!(phrase_hits.iter().any(|(id, _)| *id == id1));

    let fetched_regions = repo.get_ocr_regions(id1).unwrap();
    assert_eq!(fetched_regions.len(), 1);
    assert_eq!(fetched_regions[0].text, "configuration error Cole");

    // Removing folder clears DB records cleanly
    repo.remove_folder(folder.id).unwrap();
    assert_eq!(repo.get_total_count().unwrap(), 0);
}

#[test]
fn test_hybrid_search_ranking_fuzzy_filters_and_sorting() {
    let repo = Arc::new(Repository::open_in_memory().unwrap());
    let f1 = repo.add_folder("C:\\screens\\work").unwrap();
    let f2 = repo.add_folder("C:\\screens\\personal").unwrap();

    let now = Utc::now();

    let mut s_cole = sample_screenshot(f1.id, "chat_cole.png", "hash_cole");
    s_cole.file_size = 50_000;
    s_cole.width = 1920;
    s_cole.height = 1080;
    s_cole.format = "png".to_string();
    s_cole.modified_at = Some(now - ChronoDuration::days(1));
    s_cole.modified_epoch = Some((now - ChronoDuration::days(1)).timestamp());
    let id_cole = repo.insert_screenshot(&s_cole).unwrap();
    repo.update_ocr_result_with_engine(
        id_cole,
        "Direct message from Cole about deployment configuration",
        0.95,
        "test",
        &[],
    )
    .unwrap();

    let mut s_tiktok = sample_screenshot(f2.id, "alpha_social.jpg", "hash_tiktok");
    s_tiktok.file_size = 450_000;
    s_tiktok.width = 3840;
    s_tiktok.height = 2160;
    s_tiktok.format = "jpg".to_string();
    s_tiktok.modified_at = Some(now - ChronoDuration::days(5));
    s_tiktok.modified_epoch = Some((now - ChronoDuration::days(5)).timestamp());
    let id_tiktok = repo.insert_screenshot(&s_tiktok).unwrap();
    repo.update_ocr_result_with_engine(
        id_tiktok,
        "TikTok profile @blue_racer_99 bullish movement chart",
        0.92,
        "test",
        &[],
    )
    .unwrap();

    let s_fail = sample_screenshot(f2.id, "broken_capture.png", "hash_fail");
    let id_fail = repo.insert_screenshot(&s_fail).unwrap();
    repo.set_ocr_failed_with_reason(id_fail, "corrupt header")
        .unwrap();

    let engine = SearchEngine::new(Arc::clone(&repo), RankingWeights::default());

    // Exact OCR match vs weak semantic-only score check
    let w = RankingWeights::default();
    let exact_score = SearchEngine::combine_scores(
        &CandidateScores {
            exact_ocr: 1.0,
            fts: 0.9,
            fuzzy: 0.0,
            semantic: 0.0,
            filename: 0.0,
        },
        &w,
    );
    let weak_visual = SearchEngine::combine_scores(
        &CandidateScores {
            exact_ocr: 0.0,
            fts: 0.0,
            fuzzy: 0.0,
            semantic: 0.35,
            filename: 0.0,
        },
        &w,
    );
    assert!(exact_score > weak_visual * 2.0);

    // Exact query: Cole
    let r_cole = engine
        .search(
            &SearchQuery {
                text: "Cole".into(),
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r_cole.results.len(), 1);
    assert_eq!(r_cole.results[0].screenshot.id, id_cole);

    // Username query with @ symbol
    let r_user = engine
        .search(
            &SearchQuery {
                text: "@blue_racer_99".into(),
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r_user.results.len(), 1);
    assert_eq!(r_user.results[0].screenshot.id, id_tiktok);

    // Phrase query
    let r_phrase = engine
        .search(
            &SearchQuery {
                text: "bullish movement".into(),
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r_phrase.results[0].screenshot.id, id_tiktok);

    // Typo tolerance: "configuraton" -> "configuration"
    let r_fuzzy = engine
        .search(
            &SearchQuery {
                text: "configuraton".into(),
                use_fuzzy: true,
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert!(!r_fuzzy.results.is_empty());
    assert_eq!(r_fuzzy.results[0].screenshot.id, id_cole);

    // Combined filters: format + dimensions + folder + status + sort
    let r_4k_jpg = engine
        .search(
            &SearchQuery {
                text: String::new(),
                format_filter: Some("jpg".into()),
                min_width: Some(3840),
                min_height: Some(2160),
                folder_id: Some(f2.id),
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r_4k_jpg.results.len(), 1);
    assert_eq!(r_4k_jpg.results[0].screenshot.id, id_tiktok);

    let r_failed = engine
        .search(
            &SearchQuery {
                text: String::new(),
                status_filter: Some(IndexingStatus::Failed),
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r_failed.results.len(), 1);
    assert_eq!(r_failed.results[0].screenshot.id, id_fail);

    let r_largest = engine
        .search(
            &SearchQuery {
                text: String::new(),
                sort_order: SortOrder::Largest,
                limit: 20,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r_largest.results[0].screenshot.id, id_tiktok);
}

#[test]
fn test_embedding_math_and_clip_preprocessing() {
    let norm = EmbeddingEngine::l2_normalize(&[3.0, 4.0]);
    assert!((norm[0] - 0.6).abs() < 1e-5);
    assert!((norm[1] - 0.8).abs() < 1e-5);
    assert!((EmbeddingEngine::cosine_similarity(&norm, &norm) - 1.0).abs() < 1e-5);

    let img = DynamicImage::new_rgb8(640, 360);
    let tensor = EmbeddingEngine::preprocess_clip_image(&img);
    assert_eq!(tensor.shape(), &[1, 3, 224, 224]);
}

#[test]
fn test_model_manager_inventory_and_utils() {
    let tmp = TempDir::new().unwrap();
    let mm = ModelManager::new(tmp.path()).unwrap();
    let models = mm.list_models();
    assert_eq!(models.len(), 3);
    assert!(models.iter().all(|m| !m.is_installed));

    assert_eq!(
        LocalModelId::from_str("clip-vit-b32-quantized"),
        Some(LocalModelId::ClipVitB32Quantized)
    );

    assert_eq!(format_file_size(1536), "1.5 KB");
    assert_eq!(format_dimensions(1920, 1080), "1920 × 1080");
    assert_eq!(format_eta(Some(125.0)), "2m 5s");
    assert!(parse_date_start("2025-02-10").is_some());
    assert!(parse_date_end("2025-02-10").is_some());
}

#[test]
fn test_model_manager_http_range_resume_and_sha256_verification() {
    use sha2::{Digest, Sha256};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    let tmp = TempDir::new().unwrap();
    let dest = tmp.path().join("resumed_model.onnx");

    let payload: Vec<u8> = (0..16_384u32).map(|i| (i % 251) as u8).collect();
    let expected_sha = hex::encode(Sha256::digest(&payload));

    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let payload_srv = payload.clone();

        let srv = tokio::spawn(async move {
            // Request 1: send HTTP 200 with Content-Length = full length, then drop after 4096 bytes
            let (mut s1, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 1024];
            let _ = s1.read(&mut buf).await.unwrap();
            let hdr1 = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
                payload_srv.len()
            );
            s1.write_all(hdr1.as_bytes()).await.unwrap();
            s1.write_all(&payload_srv[..4096]).await.unwrap();
            s1.flush().await.unwrap();
            drop(s1);

            // Request 2: expect Range: bytes=4096- and send 206 Partial Content for remaining slice
            let (mut s2, _) = listener.accept().await.unwrap();
            let n = s2.read(&mut buf).await.unwrap();
            let req_txt = String::from_utf8_lossy(&buf[..n]);
            assert!(
                req_txt.to_ascii_lowercase().contains("range: bytes=4096-"),
                "Expected Range resume header, got:\n{}",
                req_txt
            );
            let rem = &payload_srv[4096..];
            let hdr2 = format!(
                "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 4096-{}/{}\r\nConnection: close\r\n\r\n",
                rem.len(),
                payload_srv.len() - 1,
                payload_srv.len()
            );
            s2.write_all(hdr2.as_bytes()).await.unwrap();
            s2.write_all(rem).await.unwrap();
            s2.flush().await.unwrap();
        });

        let url = format!("http://{}/model.onnx", addr);
        let bytes = ModelManager::download_url_resumable(&url, &dest, Some(&expected_sha))
            .await
            .unwrap();
        assert_eq!(bytes, payload.len() as u64);
        assert_eq!(std::fs::read(&dest).unwrap(), payload);
        srv.await.unwrap();
    });
}

