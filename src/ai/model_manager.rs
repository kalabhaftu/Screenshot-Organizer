//! Local AI Model Manager with explicit user-consent downloads, progress tracking,
//! integrity checks, and offline readiness status.

use anyhow::{bail, Context, Result};
use reqwest::{header, Client, StatusCode};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tracing::{info, warn};

use crate::models::{LocalModelId, LocalModelInfo};

/// Download specification for one asset file inside a model package.
#[derive(Debug, Clone)]
pub struct ModelAsset {
    pub filename: String,
    pub url: String,
    pub fallback_url: Option<String>,
    pub expected_bytes: u64,
    pub sha256: Option<String>,
}

/// Live download progress shared with the UI.
#[derive(Debug, Default)]
pub struct ActiveDownloadState {
    pub is_downloading: AtomicBool,
    pub cancel_requested: AtomicBool,
    pub downloaded_bytes: AtomicU64,
    pub total_bytes: AtomicU64,
    pub status_message: Mutex<String>,
}

impl ActiveDownloadState {
    pub fn snapshot(&self) -> (bool, u64, u64, String) {
        (
            self.is_downloading.load(Ordering::SeqCst),
            self.downloaded_bytes.load(Ordering::SeqCst),
            self.total_bytes.load(Ordering::SeqCst),
            self.status_message
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default(),
        )
    }
}

/// Manages local model packages under `<data_dir>/models/`.
pub struct ModelManager {
    models_root: PathBuf,
    states: Mutex<HashMap<String, Arc<ActiveDownloadState>>>,
}

impl ModelManager {
    pub fn new(models_root: &Path) -> Result<Self> {
        std::fs::create_dir_all(models_root)?;
        Ok(Self {
            models_root: models_root.to_path_buf(),
            states: Mutex::new(HashMap::new()),
        })
    }

    pub fn models_root(&self) -> &Path {
        &self.models_root
    }

    /// Directory where a RapidOCR model set is stored.
    pub fn ocr_model_dir(&self, model_set: &str) -> PathBuf {
        self.models_root.join("ocr").join(model_set)
    }

    /// Directory where CLIP ONNX models are stored.
    pub fn clip_model_dir(&self) -> PathBuf {
        self.models_root.join("clip")
    }

    /// Return the asset manifest for a supported local model ID.
    pub fn assets_for(id: LocalModelId) -> Vec<ModelAsset> {
        match id {
            LocalModelId::RapidOcrPpOcrV4En => {
                let spec = &rapidocr_core::model::PPOCRV4_EN_MOBILE;
                spec.assets()
                    .into_iter()
                    .map(|a| {
                        let fallback = match a.filename {
                            "en_PP-OCRv3_det_mobile.onnx" => Some("https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/en_PP-OCRv3_det_infer.onnx".to_string()),
                            "ch_ppocr_mobile_v2.0_cls_mobile.onnx" => Some("https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv1/ch_ppocr_mobile_v2.0_cls_infer.onnx".to_string()),
                            "en_PP-OCRv4_rec_mobile.onnx" => Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/rec.onnx".to_string()),
                            "en_dict.txt" => Some("https://huggingface.co/monkt/paddleocr-onnx/resolve/main/languages/english/dict.txt".to_string()),
                            _ => None,
                        };
                        let approx_bytes = match a.kind {
                            rapidocr_core::model::ModelAssetKind::Detection => 2_500_000,
                            rapidocr_core::model::ModelAssetKind::Classification => 600_000,
                            rapidocr_core::model::ModelAssetKind::Recognition => 8_000_000,
                            rapidocr_core::model::ModelAssetKind::Dictionary => 2_000,
                        };
                        ModelAsset {
                            filename: a.filename.to_string(),
                            url: a.url.to_string(),
                            fallback_url: fallback,
                            expected_bytes: approx_bytes,
                            sha256: a.sha256.map(|s| s.to_string()),
                        }
                    })
                    .collect()
            }
            LocalModelId::RapidOcrPpOcrV6Small => {
                let spec = &rapidocr_core::model::PPOCRV6_SMALL;
                spec.assets()
                    .into_iter()
                    .map(|a| {
                        let approx_bytes = match a.kind {
                            rapidocr_core::model::ModelAssetKind::Detection => 4_800_000,
                            rapidocr_core::model::ModelAssetKind::Classification => 600_000,
                            rapidocr_core::model::ModelAssetKind::Recognition => 14_000_000,
                            rapidocr_core::model::ModelAssetKind::Dictionary => 100_000,
                        };
                        ModelAsset {
                            filename: a.filename.to_string(),
                            url: a.url.to_string(),
                            fallback_url: None,
                            expected_bytes: approx_bytes,
                            sha256: a.sha256.map(|s| s.to_string()),
                        }
                    })
                    .collect()
            }
            LocalModelId::ClipVitB32Quantized => vec![
                ModelAsset {
                    filename: "vision_model_quantized.onnx".to_string(),
                    url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/vision_model_quantized.onnx".to_string(),
                    fallback_url: Some("https://www.modelscope.cn/api/v1/models/Xenova/clip-vit-base-patch32/repo?Revision=master&FilePath=onnx%2Fvision_model_quantized.onnx".to_string()),
                    expected_bytes: 89_117_001,
                    sha256: None,
                },
                ModelAsset {
                    filename: "text_model_quantized.onnx".to_string(),
                    url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/onnx/text_model_quantized.onnx".to_string(),
                    fallback_url: Some("https://www.modelscope.cn/api/v1/models/Xenova/clip-vit-base-patch32/repo?Revision=master&FilePath=onnx%2Ftext_model_quantized.onnx".to_string()),
                    expected_bytes: 64_504_507,
                    sha256: None,
                },
                ModelAsset {
                    filename: "tokenizer.json".to_string(),
                    url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/tokenizer.json".to_string(),
                    fallback_url: Some("https://www.modelscope.cn/api/v1/models/Xenova/clip-vit-base-patch32/repo?Revision=master&FilePath=tokenizer.json".to_string()),
                    expected_bytes: 2_224_119,
                    sha256: None,
                },
                ModelAsset {
                    filename: "config.json".to_string(),
                    url: "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/config.json".to_string(),
                    fallback_url: Some("https://www.modelscope.cn/api/v1/models/Xenova/clip-vit-base-patch32/repo?Revision=master&FilePath=config.json".to_string()),
                    expected_bytes: 4_524,
                    sha256: None,
                },
            ],
        }
    }

    pub fn install_dir_for(&self, id: LocalModelId) -> PathBuf {
        match id {
            LocalModelId::RapidOcrPpOcrV4En => self.ocr_model_dir("ppocrv4-en-mobile"),
            LocalModelId::RapidOcrPpOcrV6Small => self.ocr_model_dir("ppocrv6-small"),
            LocalModelId::ClipVitB32Quantized => self.clip_model_dir(),
        }
    }

    pub fn is_installed(&self, id: LocalModelId) -> bool {
        let dir = self.install_dir_for(id);
        Self::assets_for(id).iter().all(|a| {
            let p = dir.join(&a.filename);
            p.exists() && p.metadata().map(|m| m.len() > 0).unwrap_or(false)
        })
    }

    pub fn installed_bytes(&self, id: LocalModelId) -> u64 {
        let dir = self.install_dir_for(id);
        Self::assets_for(id)
            .iter()
            .filter_map(|a| dir.join(&a.filename).metadata().ok().map(|m| m.len()))
            .sum()
    }

    fn state_for(&self, id: LocalModelId) -> Arc<ActiveDownloadState> {
        let mut map = self.states.lock().unwrap_or_else(|p| p.into_inner());
        Arc::clone(
            map.entry(id.as_str().to_string())
                .or_insert_with(|| Arc::new(ActiveDownloadState::default())),
        )
    }

    /// List all local models with live installation and download progress status.
    pub fn list_models(&self) -> Vec<LocalModelInfo> {
        let specs = [
            (
                LocalModelId::RapidOcrPpOcrV4En,
                "PaddleOCR PP-OCRv4 (English & Symbols)",
                "OCR",
                "High-accuracy ONNX text detection, angle classification, and recognition with word-level confidence scores and bounding boxes.",
                "Apache-2.0 (PaddleOCR / RapidAI)",
            ),
            (
                LocalModelId::RapidOcrPpOcrV6Small,
                "PaddleOCR PP-OCRv6 Small (Multilingual)",
                "OCR",
                "Next-gen multilingual ONNX OCR model supporting English, numbers, symbols, and CJK scripts across dark/light UIs.",
                "Apache-2.0 (PaddleOCR / RapidAI)",
            ),
            (
                LocalModelId::ClipVitB32Quantized,
                "CLIP ViT-B/32 (Quantized ONNX)",
                "Visual Search",
                "Local dual-encoder vision + text neural network for semantic natural-language screenshot search (e.g. 'blue sports car', 'bullish chart', 'dark error dialog').",
                "MIT (OpenAI CLIP / HuggingFace Xenova ONNX)",
            ),
        ];

        specs
            .into_iter()
            .map(|(id, name, category, desc, license)| {
                let assets = Self::assets_for(id);
                let total_est: u64 = assets.iter().map(|a| a.expected_bytes).sum();
                let installed = self.is_installed(id);
                let on_disk = self.installed_bytes(id);
                let state = self.state_for(id);
                let (is_downloading, dl_bytes, dl_total, msg) = state.snapshot();

                let status_message = if is_downloading {
                    msg
                } else if installed {
                    "Installed locally (100% offline ready)".to_string()
                } else {
                    "Not downloaded — click Download to install locally".to_string()
                };

                LocalModelInfo {
                    id: id.as_str().to_string(),
                    name: name.to_string(),
                    category: category.to_string(),
                    description: desc.to_string(),
                    license_info: license.to_string(),
                    storage_bytes: if is_downloading && dl_total > 0 {
                        dl_total
                    } else if installed && on_disk > 0 {
                        on_disk
                    } else {
                        total_est
                    },
                    downloaded_bytes: if is_downloading {
                        dl_bytes
                    } else if installed {
                        on_disk
                    } else {
                        0
                    },
                    is_installed: installed,
                    is_downloading,
                    install_dir: self.install_dir_for(id).to_string_lossy().to_string(),
                    status_message,
                }
            })
            .collect()
    }

    /// Cancel an active download.
    pub fn cancel_download(&self, id: LocalModelId) {
        let state = self.state_for(id);
        state.cancel_requested.store(true, Ordering::SeqCst);
    }

    /// Delete locally installed model files to free disk space.
    pub fn delete_model(&self, id: LocalModelId) -> Result<()> {
        let dir = self.install_dir_for(id);
        if dir.exists() {
            std::fs::remove_dir_all(&dir)?;
        }
        info!("Removed local model files for {}", id.as_str());
        Ok(())
    }

    /// Download all files for `id` with explicit user consent. Runs asynchronously using Tokio + reqwest.
    pub async fn download_model(&self, id: LocalModelId) -> Result<()> {
        let state = self.state_for(id);
        if state.is_downloading.swap(true, Ordering::SeqCst) {
            bail!("Model {} is already downloading", id.as_str());
        }
        state.cancel_requested.store(false, Ordering::SeqCst);

        let result = self.download_model_inner(id, &state).await;
        state.is_downloading.store(false, Ordering::SeqCst);
        if let Err(ref e) = result {
            if let Ok(mut g) = state.status_message.lock() {
                *g = format!("Download failed: {}", e);
            }
        } else if let Ok(mut g) = state.status_message.lock() {
            *g = "Installed locally (100% offline ready)".to_string();
        }
        result
    }

    async fn download_model_inner(
        &self,
        id: LocalModelId,
        state: &Arc<ActiveDownloadState>,
    ) -> Result<()> {
        let dir = self.install_dir_for(id);
        tokio::fs::create_dir_all(&dir).await?;

        let assets = Self::assets_for(id);
        let total_expected: u64 = assets.iter().map(|a| a.expected_bytes).sum();
        state.total_bytes.store(total_expected, Ordering::SeqCst);
        state.downloaded_bytes.store(0, Ordering::SeqCst);

        let client = Self::build_client()?;

        let mut completed_prefix_bytes = 0u64;

        for asset in &assets {
            if state.cancel_requested.load(Ordering::SeqCst) {
                bail!("Download cancelled by user");
            }

            let target_path = dir.join(&asset.filename);
            if target_path.exists()
                && target_path.metadata().map(|m| m.len() > 0).unwrap_or(false)
            {
                if let Some(ref expected_sha) = asset.sha256 {
                    if verify_file_sha256(&target_path, expected_sha).is_ok() {
                        let len = target_path.metadata().map(|m| m.len()).unwrap_or(asset.expected_bytes);
                        completed_prefix_bytes += len;
                        state
                            .downloaded_bytes
                            .store(completed_prefix_bytes, Ordering::SeqCst);
                        continue;
                    }
                } else {
                    let len = target_path.metadata().map(|m| m.len()).unwrap_or(asset.expected_bytes);
                    completed_prefix_bytes += len;
                    state
                        .downloaded_bytes
                        .store(completed_prefix_bytes, Ordering::SeqCst);
                    continue;
                }
            }

            if let Ok(mut g) = state.status_message.lock() {
                *g = format!("Downloading {}...", asset.filename);
            }

            let mut downloaded = Self::download_single_asset(
                &client,
                &asset.url,
                &target_path,
                asset.sha256.as_deref(),
                completed_prefix_bytes,
                state,
            )
            .await;

            if downloaded.is_err() {
                if let Some(ref fb) = asset.fallback_url {
                    warn!(
                        "Primary download failed for {}, trying fallback URL",
                        asset.filename
                    );
                    downloaded = Self::download_single_asset(
                        &client,
                        fb,
                        &target_path,
                        None,
                        completed_prefix_bytes,
                        state,
                    )
                    .await;
                }
            }

            let asset_size = downloaded?;
            completed_prefix_bytes += asset_size;
            state
                .downloaded_bytes
                .store(completed_prefix_bytes, Ordering::SeqCst);
        }

        info!("Successfully installed local model: {}", id.as_str());
        Ok(())
    }

    fn build_client() -> Result<Client> {
        Ok(Client::builder()
            .user_agent("ScreenshotOrganizer/0.1 (local-first desktop app)")
            .dns_resolver(Arc::new(Ipv4PreferredDnsResolver))
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(25))
            .build()?)
    }

    /// Download a single asset URL to `target_path` with automatic HTTP `Range` resume and optional SHA-256 check.
    pub async fn download_url_resumable(
        url: &str,
        target_path: &Path,
        expected_sha256: Option<&str>,
    ) -> Result<u64> {
        if let Some(parent) = target_path.parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        let client = Self::build_client()?;
        let state = Arc::new(ActiveDownloadState::default());
        Self::download_single_asset(&client, url, target_path, expected_sha256, 0, &state).await
    }

    async fn download_single_asset(
        client: &Client,
        url: &str,
        target_path: &Path,
        expected_sha256: Option<&str>,
        prefix_bytes: u64,
        state: &Arc<ActiveDownloadState>,
    ) -> Result<u64> {
        let part_path = target_path.with_extension("part");
        let max_attempts = 12usize;

        for attempt in 1..=max_attempts {
            if state.cancel_requested.load(Ordering::SeqCst) {
                let _ = tokio::fs::remove_file(&part_path).await;
                bail!("Download cancelled by user");
            }

            let existing_len = tokio::fs::metadata(&part_path)
                .await
                .map(|m| m.len())
                .unwrap_or(0);

            let mut req = client.get(url);
            if existing_len > 0 {
                req = req.header(header::RANGE, format!("bytes={}-", existing_len));
            }

            let resp_res = match tokio::time::timeout(Duration::from_secs(25), req.send()).await {
                Ok(r) => r,
                Err(_) if attempt < max_attempts => {
                    warn!(
                        "Attempt {}/{} timed out requesting {}; retrying…",
                        attempt, max_attempts, url
                    );
                    tokio::time::sleep(Duration::from_secs((attempt.min(5)) as u64)).await;
                    continue;
                }
                Err(_) => bail!("Timed out requesting {}", url),
            };
            let mut resp = match resp_res {
                Ok(r) => r,
                Err(e) if attempt < max_attempts => {
                    warn!(
                        "Attempt {}/{} network error requesting {}: {}; retrying…",
                        attempt, max_attempts, url, e
                    );
                    tokio::time::sleep(Duration::from_secs((attempt.min(5)) as u64)).await;
                    continue;
                }
                Err(e) => return Err(e).with_context(|| format!("Failed to request {}", url)),
            };

            if resp.status() == StatusCode::RANGE_NOT_SATISFIABLE && existing_len > 0 {
                // Local .part size may already match or exceed server resource; reset .part cleanly.
                let _ = tokio::fs::remove_file(&part_path).await;
                continue;
            }

            if let Err(e) = resp.error_for_status_ref() {
                if attempt < max_attempts && resp.status().is_server_error() {
                    warn!(
                        "Attempt {}/{} HTTP {} for {}; retrying…",
                        attempt,
                        max_attempts,
                        resp.status(),
                        url
                    );
                    tokio::time::sleep(Duration::from_secs((attempt.min(5)) as u64)).await;
                    continue;
                }
                return Err(e).with_context(|| format!("HTTP error downloading {}", url));
            }

            let appending = resp.status() == StatusCode::PARTIAL_CONTENT && existing_len > 0;
            let (mut file, mut file_bytes) = if appending {
                let f = tokio::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(&part_path)
                    .await?;
                (f, existing_len)
            } else {
                let f = tokio::fs::File::create(&part_path).await?;
                (f, 0u64)
            };

            state
                .downloaded_bytes
                .store(prefix_bytes + file_bytes, Ordering::SeqCst);

            let mut stream_err: Option<anyhow::Error> = None;
            loop {
                if state.cancel_requested.load(Ordering::SeqCst) {
                    drop(file);
                    let _ = tokio::fs::remove_file(&part_path).await;
                    bail!("Download cancelled by user");
                }
                match tokio::time::timeout(Duration::from_secs(25), resp.chunk()).await {
                    Ok(Ok(Some(chunk))) => {
                        file.write_all(&chunk).await?;
                        file_bytes += chunk.len() as u64;
                        state
                            .downloaded_bytes
                            .store(prefix_bytes + file_bytes, Ordering::SeqCst);
                    }
                    Ok(Ok(None)) => break,
                    Ok(Err(e)) => {
                        stream_err = Some(e.into());
                        break;
                    }
                    Err(_) => {
                        stream_err = Some(anyhow::anyhow!("Chunk read timed out"));
                        break;
                    }
                }
            }

            file.flush().await?;
            drop(file);

            if let Some(e) = stream_err {
                if attempt < max_attempts {
                    warn!(
                        "Attempt {}/{} interrupted after {} bytes ({}): {}; resuming…",
                        attempt,
                        max_attempts,
                        file_bytes,
                        target_path.display(),
                        e
                    );
                    tokio::time::sleep(Duration::from_secs((attempt.min(5)) as u64)).await;
                    continue;
                }
                return Err(e).with_context(|| format!("Stream failed downloading {}", url));
            }

            if let Some(expected) = expected_sha256 {
                let part_clone = part_path.clone();
                let exp_owned = expected.to_string();
                let verified =
                    tokio::task::spawn_blocking(move || verify_file_sha256(&part_clone, &exp_owned))
                        .await?;
                if let Err(e) = verified {
                    let _ = tokio::fs::remove_file(&part_path).await;
                    if attempt < max_attempts {
                        warn!(
                            "SHA-256 verification failed for {}, restarting attempt {}: {}",
                            target_path.display(),
                            attempt,
                            e
                        );
                        continue;
                    }
                    return Err(e);
                }
            }

            if target_path.exists() {
                let _ = tokio::fs::remove_file(target_path).await;
            }
            tokio::fs::rename(&part_path, target_path).await?;
            return Ok(file_bytes);
        }

        bail!("Exhausted retries downloading {}", url)
    }
}

struct Ipv4PreferredDnsResolver;

impl reqwest::dns::Resolve for Ipv4PreferredDnsResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        let host = name.as_str().to_string();
        Box::pin(async move {
            let addrs: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
            let mut v4: Vec<SocketAddr> = addrs.iter().copied().filter(|a| a.is_ipv4()).collect();
            let v6: Vec<SocketAddr> = addrs.into_iter().filter(|a| a.is_ipv6()).collect();
            if v4.is_empty() {
                return Ok(Box::new(v6.into_iter()) as reqwest::dns::Addrs);
            }
            // Prefer IPv4 endpoints ahead of IPv6 so broken IPv6 routes do not stall downloads
            v4.extend(v6);
            Ok(Box::new(v4.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

fn verify_file_sha256(path: &Path, expected: &str) -> Result<()> {
    let bytes = std::fs::read(path)?;
    let actual = hex::encode(Sha256::digest(&bytes));
    if !actual.eq_ignore_ascii_case(expected) {
        bail!("SHA-256 mismatch");
    }
    Ok(())
}
