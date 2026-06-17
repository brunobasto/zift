//! CoreML / Apple Neural Engine embedding backend (MiniLM-L6, 384-d).
//!
//! Runs a real transformer on the ANE through a small Objective-C++ shim (see
//! `coreml_shim.mm`). Mean-pooling + L2 normalization are baked into the CoreML
//! graph, so the model emits final embeddings directly.
//!
//! Each chunk is split into <=128-token windows ([CLS] + <=126 content + [SEP]);
//! every window is embedded and the windows are length-weighted averaged back
//! into one embedding, so long chunks are covered in full (no truncation).
//! Windows route to the smallest fixed-shape model that fits.
//!
//! Provisioning: the tokenizer auto-downloads from HuggingFace; the (large)
//! compiled models are built once via `scripts/build-ane-models.sh`. The first
//! model load compiles the network for the Neural Engine (~60s, then cached on
//! disk by CoreML), so `zift setup --model minilm` pre-warms that compile and
//! every subsequent index runs warm.

use anyhow::{anyhow, Context, Result};
use std::collections::HashMap;
use std::ffi::CString;
use std::fs::File;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tokenizers::Tokenizer;

extern "C" {
    fn zift_cml_load(path: *const c_char) -> *mut c_void;
    fn zift_cml_embed(
        model: *mut c_void,
        ids: *const i32,
        mask: *const i32,
        batch: c_int,
        seq: c_int,
        out: *mut f32,
        dim: c_int,
    ) -> c_int;
    fn zift_cml_free(model: *mut c_void);
}

const DIM: usize = 384;
const BATCH: usize = 64;
/// Candidate window sequence-length buckets, ascending. Only the ones whose
/// compiled model is present on disk are loaded; a window routes to the smallest
/// bucket that fits.
///
/// Chunks are split into <=128-token windows and length-weighted averaged, so
/// content is embedded in full (lossless). A 64 bucket would speed up the short
/// tail once its conversion is reliable.
const CANDIDATE_BUCKETS: [usize; 2] = [64, 128];

/// BERT special-token ids (bert-base-uncased vocab, used by MiniLM-L6).
const CLS_ID: i32 = 101;
const SEP_ID: i32 = 102;

const TOKENIZER_FILE: &str = "minilm-l6-tokenizer.json";
const TOKENIZER_URL: &str =
    "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main/tokenizer.json";

/// Directory where provisioned models + tokenizer live.
pub fn models_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("zift/models")
}

fn download_to(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = dest.with_extension("download");
    let mut resp = reqwest::blocking::get(url)
        .with_context(|| format!("Failed to start download {url}"))?
        .error_for_status()
        .with_context(|| format!("Failed to download {url}"))?;
    let mut f = File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
    resp.copy_to(&mut f).with_context(|| format!("write {}", tmp.display()))?;
    f.flush()?;
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Ensure the tokenizer and at least one bucket model are present, downloading
/// the tokenizer if needed. The large compiled models can't be hosted/bundled
/// yet, so a missing model is a clear, actionable error.
pub fn provision() -> Result<()> {
    let dir = models_dir();
    std::fs::create_dir_all(&dir)?;

    let tok = dir.join(TOKENIZER_FILE);
    if !tok.exists() {
        eprintln!("Downloading MiniLM tokenizer...");
        download_to(TOKENIZER_URL, &tok)?;
    }

    let have_model = CANDIDATE_BUCKETS
        .iter()
        .any(|s| dir.join(format!("minilm_s{s}.mlmodelc")).exists());
    if !have_model {
        anyhow::bail!(
            "No CoreML ANE model found in {}.\n\
             Build it once (needs Python 3.11; ~2 min on a warm toolchain):\n    \
             bash scripts/build-ane-models.sh",
            dir.display()
        );
    }
    Ok(())
}

/// Owned CoreML model handle. MLModel predictions are thread-safe and the
/// handle lives for the process lifetime.
struct Model(*mut c_void);
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { zift_cml_free(self.0) }
    }
}

pub struct CoreMlEmbedder {
    tokenizer: Arc<Tokenizer>,
    models: Arc<HashMap<usize, Model>>,
    /// Loaded buckets, ascending.
    buckets: Arc<Vec<usize>>,
}

impl CoreMlEmbedder {
    pub fn new(_model_name: &str) -> Result<Self> {
        // Download the tokenizer / verify the model is built before loading.
        provision()?;

        let dir = models_dir();

        let tok_path = dir.join(TOKENIZER_FILE);
        let mut tokenizer = Tokenizer::from_file(&tok_path).map_err(|e| {
            anyhow!(
                "Failed to load tokenizer at {} ({e}). Build the ANE models first.",
                tok_path.display()
            )
        })?;
        // The tokenizer.json ships with fixed-length padding (and truncation)
        // enabled. We bucket + pad ourselves and derive the attention mask from the
        // real token count — so tokenizer-side padding would mask PAD tokens as real
        // and collapse every embedding toward the [PAD] vector. Disable both.
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|e| anyhow!("failed to disable tokenizer truncation: {e}"))?;

        // Loading each model compiles it for the Neural Engine on first use
        // (cached by CoreML afterwards) — this is the expensive one-time step.
        let mut models = HashMap::new();
        let mut buckets = Vec::new();
        for &seq in CANDIDATE_BUCKETS.iter() {
            let path = dir.join(format!("minilm_s{seq}.mlmodelc"));
            if !path.exists() {
                continue;
            }
            let cpath = CString::new(path.to_string_lossy().as_bytes())?;
            let handle = unsafe { zift_cml_load(cpath.as_ptr()) };
            if handle.is_null() {
                return Err(anyhow!("zift_cml_load failed for {}", path.display()));
            }
            models.insert(seq, Model(handle));
            buckets.push(seq);
        }

        if buckets.is_empty() {
            return Err(anyhow!(
                "No CoreML bucket models (minilm_s*.mlmodelc) found in {}",
                dir.display()
            ));
        }

        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            models: Arc::new(models),
            buckets: Arc::new(buckets),
        })
    }

    pub fn max_chars(&self) -> usize {
        1500
    }

    /// Run a tiny embed to force the ANE program compile + predict path through
    /// (CoreML caches the compiled program on disk, so this is the pre-warm).
    pub fn warm(&self) -> Result<()> {
        embed_blocking(
            &self.tokenizer,
            &self.models,
            &self.buckets,
            &["warm up the neural engine".to_string()],
        )
        .map(|_| ())
    }

    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }
        let tokenizer = self.tokenizer.clone();
        let models = self.models.clone();
        let buckets = self.buckets.clone();
        let texts = texts.to_vec();

        tokio::task::spawn_blocking(move || embed_blocking(&tokenizer, &models, &buckets, &texts))
            .await?
    }
}

fn bucket_for(len: usize, buckets: &[usize]) -> usize {
    for &b in buckets.iter() {
        if len <= b {
            return b;
        }
    }
    *buckets.last().unwrap()
}

struct Window {
    text_idx: usize,
    ids: Vec<i32>,
    weight: f32, // content token count (excludes CLS/SEP)
}

fn embed_blocking(
    tokenizer: &Tokenizer,
    models: &HashMap<usize, Model>,
    buckets: &[usize],
    texts: &[String],
) -> Result<Vec<Vec<f32>>> {
    // Tokenize without special tokens; we frame each window with [CLS]/[SEP] below.
    let encodings = tokenizer
        .encode_batch(texts.to_vec(), false)
        .map_err(|e| anyhow!("tokenization failed: {e}"))?;

    let max_seq = *buckets.last().unwrap();
    let content_per_window = max_seq.saturating_sub(2).max(1);

    // Split each chunk's content into <=content_per_window pieces; each becomes a
    // proper [CLS] ... [SEP] window. Nothing is truncated.
    let mut windows: Vec<Window> = Vec::new();
    for (ti, enc) in encodings.iter().enumerate() {
        let content = enc.get_ids();
        if content.is_empty() {
            windows.push(Window {
                text_idx: ti,
                ids: vec![CLS_ID, SEP_ID],
                weight: 1.0,
            });
            continue;
        }
        for piece in content.chunks(content_per_window) {
            let mut ids = Vec::with_capacity(piece.len() + 2);
            ids.push(CLS_ID);
            ids.extend(piece.iter().map(|&x| x as i32));
            ids.push(SEP_ID);
            windows.push(Window {
                text_idx: ti,
                ids,
                weight: piece.len() as f32,
            });
        }
    }

    // Embed every window, grouped by the bucket that fits it.
    let mut win_emb: Vec<Vec<f32>> = vec![Vec::new(); windows.len()];
    let mut by_bucket: HashMap<usize, Vec<usize>> = HashMap::new();
    for (wi, w) in windows.iter().enumerate() {
        by_bucket
            .entry(bucket_for(w.ids.len(), buckets))
            .or_default()
            .push(wi);
    }
    for (&seq, idxs) in by_bucket.iter() {
        let model = models
            .get(&seq)
            .ok_or_else(|| anyhow!("no CoreML model for bucket {seq}"))?;

        for batch_idx in idxs.chunks(BATCH) {
            let mut ids = vec![0i32; BATCH * seq];
            let mut mask = vec![0i32; BATCH * seq];
            for (row, &wi) in batch_idx.iter().enumerate() {
                let toks = &windows[wi].ids;
                let l = toks.len().min(seq);
                ids[row * seq..row * seq + l].copy_from_slice(&toks[..l]);
                for m in &mut mask[row * seq..row * seq + l] {
                    *m = 1;
                }
            }

            let mut emb = vec![0f32; BATCH * DIM];
            let rc = unsafe {
                zift_cml_embed(
                    model.0,
                    ids.as_ptr(),
                    mask.as_ptr(),
                    BATCH as c_int,
                    seq as c_int,
                    emb.as_mut_ptr(),
                    DIM as c_int,
                )
            };
            if rc != 0 {
                return Err(anyhow!("zift_cml_embed failed (rc={rc}, seq={seq})"));
            }

            for (row, &wi) in batch_idx.iter().enumerate() {
                win_emb[wi] = emb[row * DIM..row * DIM + DIM].to_vec();
            }
        }
    }

    // Length-weighted mean of each chunk's windows, then L2-normalize. For a
    // single-window (<=126 token) chunk this reduces to the window embedding,
    // identical to the non-windowed path.
    let mut out = vec![vec![0f32; DIM]; texts.len()];
    let mut wsum = vec![0f32; texts.len()];
    for (wi, w) in windows.iter().enumerate() {
        let e = &win_emb[wi];
        if e.len() != DIM {
            continue;
        }
        let acc = &mut out[w.text_idx];
        for d in 0..DIM {
            acc[d] += w.weight * e[d];
        }
        wsum[w.text_idx] += w.weight;
    }
    for (ti, v) in out.iter_mut().enumerate() {
        if wsum[ti] == 0.0 {
            continue; // empty chunk -> zero vector
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
    }

    Ok(out)
}
