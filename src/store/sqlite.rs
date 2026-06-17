use anyhow::{Context, Result};
use regex::Regex;
use rusqlite::functions::FunctionFlags;
use rusqlite::{params, Connection, OptionalExtension};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

use super::{Chunk, IndexStats, SearchResult};

pub struct VectorStore {
    conn: Connection,
}

impl VectorStore {
    pub fn open(root_path: &Path) -> Result<Self> {
        let db_path = root_path.join(".zift.db");
        let conn = Connection::open(&db_path).context("Failed to open/create index database")?;

        // Bulk-write friendly pragmas: WAL + relaxed fsync cut per-statement
        // commit cost dramatically during from-scratch indexing.
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL; PRAGMA temp_store=MEMORY;",
        )?;

        // Register regexp function
        conn.create_scalar_function(
            "regexp",
            2,
            FunctionFlags::SQLITE_UTF8 | FunctionFlags::SQLITE_DETERMINISTIC,
            move |ctx| {
                let pattern: String = ctx.get(0)?;
                let text: String = ctx.get(1)?;
                let re = Regex::new(&pattern)
                    .map_err(|e| rusqlite::Error::UserFunctionError(e.into()))?;
                Ok(re.is_match(&text))
            },
        )?;

        let store = Self { conn };

        store.init_schema()?;
        Ok(store)
    }

    fn init_schema(&self) -> Result<()> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS files (
                path TEXT PRIMARY KEY,
                hash TEXT NOT NULL,
                indexed_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                content TEXT NOT NULL,
                symbol_name TEXT,
                language TEXT,
                embedding BLOB NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file_path);

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                file_path,
                symbol_name,
                content_normalized,
                tokenize='unicode61'
            );
            "#,
        )?;

        // Set default metadata if not exists
        self.conn.execute(
            "INSERT OR IGNORE INTO metadata (key, value) VALUES ('model', 'nomic')",
            [],
        )?;
        self.conn.execute(
            "INSERT OR IGNORE INTO metadata (key, value) VALUES ('dimension', '768')",
            [],
        )?;

        Ok(())
    }

    pub fn has_index(&self) -> Result<bool> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;
        Ok(count > 0)
    }

    pub fn set_index_metadata(&self, model: &str, dimension: usize) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES ('model', ?1)",
            [model],
        )?;
        self.conn.execute(
            "INSERT OR REPLACE INTO metadata (key, value) VALUES ('dimension', ?1)",
            [dimension.to_string()],
        )?;
        Ok(())
    }

    /// Begin a write transaction (batches commits during bulk indexing).
    pub fn begin(&self) -> Result<()> {
        self.conn.execute_batch("BEGIN")?;
        Ok(())
    }

    /// Commit the current write transaction.
    pub fn commit(&self) -> Result<()> {
        self.conn.execute_batch("COMMIT")?;
        Ok(())
    }

    pub fn clear(&mut self) -> Result<()> {
        self.conn.execute("DELETE FROM chunks", [])?;
        self.conn.execute("DELETE FROM files", [])?;
        Ok(())
    }

    pub fn is_file_indexed(&self, path: &Path, hash: &str) -> Result<bool> {
        let path_str = path.to_string_lossy();
        let existing_hash: Option<String> = self
            .conn
            .query_row(
                "SELECT hash FROM files WHERE path = ?",
                [&path_str as &dyn rusqlite::ToSql],
                |row| row.get(0),
            )
            .optional()?;

        Ok(existing_hash.as_deref() == Some(hash))
    }

    pub fn mark_file_indexed(&self, path: &Path, hash: &str) -> Result<()> {
        let path_str = path.to_string_lossy();
        let now = chrono_lite_now();

        self.conn.execute(
            "INSERT OR REPLACE INTO files (path, hash, indexed_at) VALUES (?, ?, ?)",
            params![path_str, hash, now],
        )?;

        Ok(())
    }

    pub fn get_file_chunk_embeddings(&self, path: &Path) -> Result<HashMap<String, Vec<Vec<f32>>>> {
        let path_str = path.to_string_lossy();
        let mut stmt = self.conn.prepare(
            "SELECT content, symbol_name, language, embedding FROM chunks WHERE file_path = ?1",
        )?;

        let rows = stmt.query_map([&path_str as &dyn rusqlite::ToSql], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, Option<String>>(2)?,
                row.get::<_, Vec<u8>>(3)?,
            ))
        })?;

        let mut embeddings = HashMap::new();
        for row in rows {
            let (content, symbol_name, language, embedding_bytes) = row?;
            let chunk = Chunk {
                file_path: path_str.to_string(),
                start_line: 0,
                end_line: 0,
                content,
                symbol_name,
                language,
            };
            embeddings
                .entry(chunk.embedding_fingerprint())
                .or_insert_with(Vec::new)
                .push(bytes_to_embedding(&embedding_bytes));
        }

        Ok(embeddings)
    }

    pub fn delete_file_chunks(&self, path: &Path) -> Result<()> {
        let path_str = path.to_string_lossy();

        let mut stmt = self
            .conn
            .prepare("SELECT id FROM chunks WHERE file_path = ?1")?;
        let chunk_ids = stmt
            .query_map([&path_str as &dyn rusqlite::ToSql], |row| {
                row.get::<_, i64>(0)
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for chunk_id in chunk_ids {
            self.conn
                .execute("DELETE FROM chunks_fts WHERE rowid = ?1", [chunk_id])?;
        }

        self.conn
            .execute("DELETE FROM chunks WHERE file_path = ?1", [path_str])?;
        Ok(())
    }

    pub fn insert_chunk(&self, chunk: &Chunk, embedding: &[f32]) -> Result<()> {
        // Convert embedding to bytes
        let embedding_bytes = embedding_to_bytes(embedding);

        self.conn.execute(
            r#"
            INSERT INTO chunks (file_path, start_line, end_line, content, symbol_name, language, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            "#,
            params![
                chunk.file_path,
                chunk.start_line,
                chunk.end_line,
                chunk.content,
                chunk.symbol_name,
                chunk.language,
                embedding_bytes,
            ],
        )?;

        // After the main INSERT into chunks, get the rowid
        let chunk_id = self.conn.last_insert_rowid();

        // Insert into FTS with normalized content
        let normalized_content = normalize_for_fts(&chunk.content);
        let normalized_symbol = chunk
            .symbol_name
            .as_ref()
            .map(|s| normalize_for_fts(s))
            .unwrap_or_default();

        self.conn.execute(
            "INSERT INTO chunks_fts(rowid, file_path, symbol_name, content_normalized) VALUES (?1, ?2, ?3, ?4)",
            params![chunk_id, &chunk.file_path, normalized_symbol, normalized_content],
        )?;

        Ok(())
    }

    pub fn search(&self, query_embedding: &[f32], limit: usize) -> Result<Vec<SearchResult>> {
        // Load all chunks and compute cosine similarity
        // Note: For production, use sqlite-vec extension for efficient vector search
        // This is a simple brute-force implementation for now

        let mut stmt = self.conn.prepare(
            "SELECT file_path, start_line, end_line, content, symbol_name, embedding FROM chunks",
        )?;

        let mut results: Vec<(SearchResult, f32)> = Vec::new();

        let rows = stmt.query_map([], |row| {
            let file_path: String = row.get(0)?;
            let start_line: usize = row.get(1)?;
            let end_line: usize = row.get(2)?;
            let content: String = row.get(3)?;
            let symbol_name: Option<String> = row.get(4)?;
            let embedding_bytes: Vec<u8> = row.get(5)?;

            Ok((
                file_path,
                start_line,
                end_line,
                content,
                symbol_name,
                embedding_bytes,
            ))
        })?;

        for row in rows {
            let (file_path, start_line, end_line, content, symbol_name, embedding_bytes) = row?;
            let embedding = bytes_to_embedding(&embedding_bytes);
            let score = cosine_similarity(query_embedding, &embedding);

            results.push((
                SearchResult {
                    file_path,
                    start_line,
                    end_line,
                    score,
                    content,
                    symbol_name,
                },
                score,
            ));
        }

        // Sort by score descending
        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Take top N
        Ok(results.into_iter().take(limit).map(|(r, _)| r).collect())
    }

    /// Search using FTS5 full-text search (lexical)
    pub fn search_fts(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let normalized_query = normalize_for_fts(query);

        let mut stmt = self.conn.prepare(
            "SELECT c.id, c.file_path, c.start_line, c.end_line, c.content, c.symbol_name,
                    bm25(chunks_fts) as score
             FROM chunks_fts fts
             JOIN chunks c ON c.id = fts.rowid
             WHERE chunks_fts MATCH ?1
             ORDER BY score
             LIMIT ?2",
        )?;

        let results = stmt.query_map(params![normalized_query, limit as i64], |row| {
            Ok(SearchResult {
                file_path: row.get(1)?,
                start_line: row.get(2)?,
                end_line: row.get(3)?,
                content: row.get(4)?,
                symbol_name: row.get(5)?,
                score: row.get::<_, f64>(6)?.abs() as f32, // BM25 returns negative, lower is better
            })
        })?;

        results.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn search_exact(&self, query: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, file_path, start_line, end_line, content, symbol_name, 1.0 as score
             FROM chunks
             WHERE content LIKE ?1
             ORDER BY id ASC
             LIMIT ?2",
        )?;
        let results = stmt.query_map(params![format!("%{}%", query), limit as i64], |row| {
            Ok(SearchResult {
                file_path: row.get(1)?,
                start_line: row.get(2)?,
                end_line: row.get(3)?,
                content: row.get(4)?,
                symbol_name: row.get(5)?,
                score: row.get(6)?,
            })
        })?;
        results.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn search_regex(&self, pattern: &str, limit: usize) -> Result<Vec<SearchResult>> {
        let mut stmt = self.conn.prepare(
            "SELECT id, file_path, start_line, end_line, content, symbol_name, 1.0 as score
             FROM chunks
             WHERE content REGEXP ?1
             ORDER BY id ASC
             LIMIT ?2",
        )?;
        let results = stmt.query_map(params![pattern, limit as i64], |row| {
            Ok(SearchResult {
                file_path: row.get(1)?,
                start_line: row.get(2)?,
                end_line: row.get(3)?,
                content: row.get(4)?,
                symbol_name: row.get(5)?,
                score: row.get(6)?,
            })
        })?;
        results.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn stats(&self) -> Result<IndexStats> {
        let total_files: usize = self
            .conn
            .query_row("SELECT COUNT(*) FROM files", [], |row| row.get(0))?;

        let total_chunks: usize =
            self.conn
                .query_row("SELECT COUNT(*) FROM chunks", [], |row| row.get(0))?;

        let model_name: String = self
            .conn
            .query_row(
                "SELECT value FROM metadata WHERE key = 'model'",
                [],
                |row| row.get(0),
            )
            .unwrap_or_else(|_| "unknown".to_string());

        let dimension: usize = self
            .conn
            .query_row(
                "SELECT value FROM metadata WHERE key = 'dimension'",
                [],
                |row| {
                    let s: String = row.get(0)?;
                    Ok(s.parse().unwrap_or(768))
                },
            )
            .unwrap_or(768);

        let last_updated: String = self
            .conn
            .query_row("SELECT MAX(indexed_at) FROM files", [], |row| row.get(0))
            .unwrap_or_else(|_| "never".to_string());

        Ok(IndexStats {
            total_files,
            total_chunks,
            model_name,
            dimension,
            last_updated,
        })
    }

    pub fn get_stale_files(&self, root: &Path) -> Result<Vec<PathBuf>> {
        let all_files = crate::watcher::discover_files(root)?;
        let mut stale_files = Vec::new();

        for file_path in all_files {
            let relative_path = file_path.strip_prefix(root).unwrap_or(&file_path);
            let current_hash = crate::store::compute_file_hash(&file_path)?;

            if !self.is_file_indexed(relative_path, &current_hash)? {
                stale_files.push(file_path);
            }
        }

        Ok(stale_files)
    }
}

fn embedding_to_bytes(embedding: &[f32]) -> Vec<u8> {
    embedding.iter().flat_map(|f| f.to_le_bytes()).collect()
}

fn bytes_to_embedding(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() {
        return 0.0;
    }

    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot / (norm_a * norm_b)
}

fn chrono_lite_now() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let duration = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    format!("{}", duration.as_secs())
}

/// Normalize code for FTS indexing - splits identifiers into searchable tokens
/// "getUserById" → "get user by id getuserbyid"
/// "get_user_by_id" → "get user by id get_user_by_id"
fn normalize_for_fts(text: &str) -> String {
    let mut tokens = Vec::new();
    for word in text.split(|c: char| {
        c.is_whitespace()
            || c == '('
            || c == ')'
            || c == '{'
            || c == '}'
            || c == ';'
            || c == ','
            || c == ':'
    }) {
        if word.is_empty() {
            continue;
        }
        let lower = word.to_lowercase();
        tokens.push(lower.clone());

        // Split camelCase and PascalCase
        let mut parts = Vec::new();
        let mut current = String::new();
        for ch in word.chars() {
            if ch == '_' {
                if !current.is_empty() {
                    parts.push(current.to_lowercase());
                    current = String::new();
                }
            } else if ch.is_uppercase() && !current.is_empty() {
                parts.push(current.to_lowercase());
                current = String::new();
                current.push(ch);
            } else {
                current.push(ch);
            }
        }
        if !current.is_empty() {
            parts.push(current.to_lowercase());
        }

        tokens.extend(parts);
    }
    tokens.sort();
    tokens.dedup();
    tokens.join(" ")
}
