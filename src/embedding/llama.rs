use anyhow::{Context, Result};
use llama_cpp_2::context::params::{LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{AddBos, LlamaModel};
use std::fs::{self, File};
use std::io::Write;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

fn get_backend() -> &'static LlamaBackend {
    BACKEND.get_or_init(|| {
        let mut backend = LlamaBackend::init().expect("Failed to init llama backend");
        backend.void_logs(); // Suppress verbose llama.cpp output
        backend
    })
}

pub struct LlamaEmbedder {
    model: Arc<LlamaModel>,
    model_name: String,
}

impl LlamaEmbedder {
    pub fn new(model_name: Option<&str>) -> Result<Self> {
        let backend = get_backend();

        let model_name = model_name.unwrap_or("nomic-embed-text").to_string();
        let model_path = Self::get_model_path(&model_name)?;

        let model_params = LlamaModelParams::default().with_n_gpu_layers(100); // Offload all to Metal

        let model = LlamaModel::load_from_file(backend, &model_path, &model_params)
            .context("Failed to load embedding model")?;

        Ok(Self {
            model: Arc::new(model),
            model_name,
        })
    }

    fn get_model_path(name: &str) -> Result<PathBuf> {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("zift/models");
        let (filename, url) = Self::model_spec(name);
        let path = cache_dir.join(filename);

        if !path.exists() {
            Self::download_model(&cache_dir, &path, filename, url)?;
        }

        Ok(path)
    }

    fn model_spec(name: &str) -> (&'static str, &'static str) {
        match name {
            "nomic-embed-text" | "nomic" => (
                "nomic-embed-text-v1.5.Q4_K_M.gguf",
                "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf?download=true",
            ),
            _ => (
                "nomic-embed-text-v1.5.Q4_K_M.gguf",
                "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q4_K_M.gguf?download=true",
            ),
        }
    }

    fn download_model(
        cache_dir: &PathBuf,
        path: &PathBuf,
        filename: &str,
        url: &str,
    ) -> Result<()> {
        fs::create_dir_all(cache_dir)?;

        let temp_path = path.with_extension("download");
        if temp_path.exists() {
            let _ = fs::remove_file(&temp_path);
        }

        eprintln!("Downloading embedding model {}...", filename);

        let mut response = reqwest::blocking::get(url)
            .with_context(|| format!("Failed to start download for {}", filename))?
            .error_for_status()
            .with_context(|| format!("Failed to download {}", filename))?;

        let mut file = File::create(&temp_path)
            .with_context(|| format!("Failed to create {}", temp_path.display()))?;
        response
            .copy_to(&mut file)
            .with_context(|| format!("Failed while downloading {}", filename))?;
        file.flush()?;

        fs::rename(&temp_path, path)
            .with_context(|| format!("Failed to finalize model at {}", path.display()))?;

        eprintln!("Saved model to {}", path.display());
        Ok(())
    }

    pub fn max_chars(&self) -> usize {
        1500 // conservative cap to stay under llama.cpp's 2048-token context for code-heavy chunks
    }

    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        if texts.is_empty() {
            return Ok(vec![]);
        }

        let model = self.model.clone();
        let model_name = self.model_name.clone();
        let texts: Vec<_> = texts
            .iter()
            .map(|t| {
                if model_name.contains("nomic") {
                    format!("search_document: {}", t)
                } else {
                    t.clone()
                }
            })
            .collect();

        tokio::task::spawn_blocking(move || {
            let backend = get_backend();
            let n_ctx = context_size(&model_name);
            let mut tokenized = Vec::with_capacity(texts.len());

            for text in texts {
                let tokens = model
                    .str_to_token(&text, AddBos::Always)
                    .context("Failed to tokenize text")?;

                if tokens.is_empty() {
                    anyhow::bail!(
                        "Tokenization produced an empty sequence for input starting with {:?}",
                        text.chars().take(80).collect::<String>()
                    );
                }

                tokenized.push(tokens);
            }

            let ctx_params = LlamaContextParams::default()
                .with_embeddings(true)
                .with_n_ctx(Some(NonZeroU32::new(n_ctx as u32).unwrap()))
                .with_n_batch(2048)
                .with_n_ubatch(2048)
                .with_n_seq_max(tokenized.len() as u32)
                .with_pooling_type(pooling_type(&model_name))
                .with_n_threads(default_threads())
                .with_n_threads_batch(default_threads_batch());

            let mut ctx = model
                .new_context(backend, ctx_params)
                .context("Failed to create llama context")?;

            let mut embeddings = Vec::with_capacity(tokenized.len());
            let mut start = 0;

            while start < tokenized.len() {
                let end = next_batch_end(&tokenized, start, n_ctx);
                let batch_embeddings = embed_batch(&mut ctx, &tokenized[start..end])?;
                embeddings.extend(batch_embeddings);
                start = end;
            }

            Ok(embeddings)
        })
        .await?
    }
}

fn context_size(model_name: &str) -> usize {
    match model_name {
        _ => 2048,
    }
}

fn pooling_type(model_name: &str) -> LlamaPoolingType {
    match model_name {
        _ => LlamaPoolingType::Mean,
    }
}

fn default_threads() -> i32 {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    cpus.min(8) as i32
}

fn default_threads_batch() -> i32 {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);
    cpus.min(10) as i32
}

fn next_batch_end(
    tokenized: &[Vec<llama_cpp_2::token::LlamaToken>],
    start: usize,
    n_ctx: usize,
) -> usize {
    let mut total_tokens = 0;
    let mut end = start;

    while end < tokenized.len() {
        let next = tokenized[end].len();
        if end > start && total_tokens + next > n_ctx {
            break;
        }
        total_tokens += next;
        end += 1;
    }

    end.max(start + 1)
}

fn embed_batch(
    ctx: &mut LlamaContext<'_>,
    tokenized: &[Vec<llama_cpp_2::token::LlamaToken>],
) -> Result<Vec<Vec<f32>>> {
    let total_tokens: usize = tokenized.iter().map(Vec::len).sum();
    let mut batch = LlamaBatch::new(total_tokens, tokenized.len() as i32);

    for (seq_id, tokens) in tokenized.iter().enumerate() {
        batch
            .add_sequence(tokens, seq_id as i32, false)
            .with_context(|| format!("Failed to add sequence {seq_id} to batch"))?;
    }

    ctx.encode(&mut batch).context("Failed to encode batch")?;

    tokenized
        .iter()
        .enumerate()
        .map(|(seq_id, _)| {
            ctx.embeddings_seq_ith(seq_id as i32)
                .with_context(|| format!("Failed to get embeddings for sequence {seq_id}"))
                .map(|embedding| embedding.to_vec())
        })
        .collect()
}
