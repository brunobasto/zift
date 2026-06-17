use anyhow::Result;
use indicatif::{ProgressBar, ProgressStyle};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::registry::ProjectRegistry;
use crate::Config;

/// Run the add command.
///
/// Behavior:
/// - Registers project in ~/.config/zift/projects.json
/// - If --sync: Always do blocking index
/// - Otherwise: Just register and print message
pub async fn run(path: &Path, force: bool, sync: bool, config: &Config) -> Result<()> {
    let path = crate::registry::resolve_project_path(path)?;

    // Register project
    let mut registry = ProjectRegistry::load()?;
    let is_new = registry.add(&path)?;

    if sync {
        return run_blocking_mode(&path, force, config).await;
    }

    if is_new {
        println!("Added {} to zift.", path.display());
    } else {
        println!("{} is already registered.", path.display());
    }

    println!("Run 'zift query' to index and search.");
    Ok(())
}

/// Prepared chunk with text ready for embedding
struct PreparedChunk {
    chunk: crate::store::Chunk,
    embed_text: String,
    embedding: Option<Vec<f32>>,
}

struct PreparedFile {
    relative_path: std::path::PathBuf,
    file_hash: String,
    chunks: Vec<PreparedChunk>,
}

/// Blocking mode: Index immediately with parallel file processing
async fn run_blocking_mode(path: &Path, force: bool, config: &Config) -> Result<()> {
    tracing::debug!("Indexing {}", path.display());

    let client = crate::embedding::EmbeddingClient::new(Some(&config.model))?;

    // Open/create store
    let mut store = crate::store::VectorStore::open(path)?;

    store.set_index_metadata(&config.model, config.embedding_dimension())?;

    if force {
        store.clear()?;
    }

    // Discover files
    let files = crate::watcher::discover_files(path)?;
    let total_files = files.len();

    if total_files == 0 {
        println!("No files to index.");
        return Ok(());
    }

    println!("Indexing {} files (model: {})", total_files, config.model);

    // Create progress bar
    let pb = ProgressBar::new(total_files as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template(
                "{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} ({eta})",
            )?
            .progress_chars("#>-"),
    );

    // Build chunker
    let chunker =
        crate::chunker::SmartChunker::with_config(config.chunk_max_lines, config.chunk_overlap)
            .with_max_chars(client.max_chars());

    let processed_count = AtomicUsize::new(0);

    // Phase 1: Parallel file reading and chunking
    // Collect file hashes we need to check (can't do DB access in parallel)
    let file_data: Vec<_> = files
        .iter()
        .filter_map(|file_path| {
            let relative_path = file_path.strip_prefix(path).unwrap_or(file_path);
            let file_hash = crate::store::compute_file_hash(file_path).ok()?;
            Some((file_path.clone(), relative_path.to_path_buf(), file_hash))
        })
        .collect();

    // Filter to files that need indexing (sequential DB check)
    let files_to_index: Vec<_> = file_data
        .into_iter()
        .filter(|(_, relative_path, file_hash)| {
            force
                || !store
                    .is_file_indexed(relative_path, file_hash)
                    .unwrap_or(false)
        })
        .map(|(file_path, relative_path, file_hash)| {
            let reusable_embeddings = store
                .get_file_chunk_embeddings(&relative_path)
                .unwrap_or_default();
            (file_path, relative_path, file_hash, reusable_embeddings)
        })
        .collect();

    // Parallel: Read files and create chunks
    let mut prepared_files: Vec<PreparedFile> = files_to_index
        .into_par_iter()
        .map(
            |(file_path, relative_path, file_hash, mut reusable_embeddings): (
                std::path::PathBuf,
                std::path::PathBuf,
                String,
                HashMap<String, Vec<Vec<f32>>>,
            )| {
                pb.inc(1);
                processed_count.fetch_add(1, Ordering::Relaxed);

                let content = match std::fs::read_to_string(file_path) {
                    Ok(c) => c,
                    Err(_) => {
                        return PreparedFile {
                            relative_path,
                            file_hash,
                            chunks: vec![],
                        }
                    }
                };

                let chunks = chunker
                    .chunk(&relative_path, &content)
                    .into_iter()
                    .flat_map(|chunk| chunk.split_for_embedding(client.max_chars()))
                    .map(|chunk| {
                        let embed_text = chunk.embedding_text();
                        let embedding = reusable_embeddings
                            .get_mut(&chunk.embedding_fingerprint())
                            .and_then(Vec::pop);

                        PreparedChunk {
                            chunk,
                            embed_text,
                            embedding,
                        }
                    })
                    .collect();

                PreparedFile {
                    relative_path,
                    file_hash,
                    chunks,
                }
            },
        )
        .collect();

    pb.finish_and_clear();

    let total_chunks: usize = prepared_files.iter().map(|file| file.chunks.len()).sum();
    if total_chunks == 0 {
        // Mark binary/empty files as indexed
        for file in &prepared_files {
            store.delete_file_chunks(&file.relative_path)?;
            store.mark_file_indexed(&file.relative_path, &file.file_hash)?;
        }
        println!("No text content to index.");
        return Ok(());
    }

    let total_to_embed: usize = prepared_files
        .iter()
        .map(|file| {
            file.chunks
                .iter()
                .filter(|chunk| chunk.embedding.is_none())
                .count()
        })
        .sum();
    let total_reused = total_chunks.saturating_sub(total_to_embed);

    // Build deduplication map: embed_text → list of (file_idx, chunk_idx)
    let mut embed_locations: std::collections::HashMap<String, Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for (file_idx, file) in prepared_files.iter().enumerate() {
        for (chunk_idx, chunk) in file.chunks.iter().enumerate() {
            if chunk.embedding.is_none() {
                embed_locations
                    .entry(chunk.embed_text.clone())
                    .or_default()
                    .push((file_idx, chunk_idx));
            }
        }
    }

    let unique_count = embed_locations.len();
    let dedup_saved = total_to_embed.saturating_sub(unique_count);

    println!(
        "Embedding {} chunks{} ({} unique{})...",
        total_to_embed,
        if total_reused > 0 {
            format!(", reusing {}", total_reused)
        } else {
            String::new()
        },
        unique_count,
        if dedup_saved > 0 {
            format!(", dedup saved {}", dedup_saved)
        } else {
            String::new()
        }
    );

    const BATCH_SIZE: usize = 256;
    let embed_pb = ProgressBar::new(unique_count as u64);
    embed_pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len}")?
            .progress_chars("#>-"),
    );

    let unique_texts: Vec<_> = embed_locations.keys().cloned().collect();
    for batch_texts in unique_texts.chunks(BATCH_SIZE) {
        let embeddings = client.embed(batch_texts).await?;
        for (text, embedding) in batch_texts.iter().zip(embeddings.into_iter()) {
            if let Some(locations) = embed_locations.get(text) {
                for &(file_idx, chunk_idx) in locations {
                    prepared_files[file_idx].chunks[chunk_idx].embedding = Some(embedding.clone());
                }
            }
        }
        embed_pb.inc(batch_texts.len() as u64);
    }

    embed_pb.finish_and_clear();

    store.begin()?;
    for file in &prepared_files {
        store.delete_file_chunks(&file.relative_path)?;

        for prepared in &file.chunks {
            if let Some(embedding) = &prepared.embedding {
                store.insert_chunk(&prepared.chunk, embedding)?;
            }
        }

        store.mark_file_indexed(&file.relative_path, &file.file_hash)?;
    }
    store.commit()?;

    let stats = store.stats()?;
    println!(
        "Indexed {} chunks from {} files",
        stats.total_chunks, stats.total_files
    );

    Ok(())
}
