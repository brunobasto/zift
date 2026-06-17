mod chunker;
mod commands;
mod config;
mod embedding;
mod registry;
mod store;
mod watcher;

pub use config::Config;
pub use registry::ProjectRegistry;

use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, EnvFilter};

#[derive(Parser)]
#[command(name = "zift")]
#[command(about = "Semantic grep - find code using natural language", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Option<Commands>,

    /// Query string (shorthand for `zift "query" [path]`)
    #[arg(value_name = "QUERY")]
    query: Option<String>,

    /// Path to search in
    #[arg(value_name = "PATH")]
    path: Option<PathBuf>,

    /// Number of results to return
    #[arg(short = 'n', long)]
    limit: Option<usize>,

    /// Output format
    #[arg(short, long, default_value = "grep")]
    format: OutputFormat,

    /// Only search current directory and subdirectories
    #[arg(short, long)]
    local: bool,

    /// Exact string match
    #[arg(short, long)]
    exact: bool,

    /// Regex match
    #[arg(short, long)]
    regex: bool,

    /// Embedding model to use (overrides config)
    #[arg(short, long, global = true)]
    model: Option<String>,
}

#[derive(Subcommand)]
enum Commands {
    /// Search for code matching a query
    Query {
        /// The search query
        query: String,
        /// Path to search in
        #[arg(default_value = ".")]
        path: PathBuf,
        /// Number of results
        #[arg(short = 'n', long)]
        limit: Option<usize>,
        /// Output format
        #[arg(short, long, default_value = "grep")]
        format: OutputFormat,
        /// Only search current directory and subdirectories
        #[arg(short, long)]
        local: bool,
        /// Exact string match
        #[arg(short, long)]
        exact: bool,
        /// Regex match
        #[arg(short, long)]
        regex: bool,
    },
    /// Pre-index a project explicitly (optional)
    Add {
        /// Path to add
        #[arg(default_value = ".")]
        path: PathBuf,
        /// Force full reindex
        #[arg(short, long)]
        force: bool,
        /// Run synchronously (blocks until complete, doesn't require daemon)
        #[arg(long)]
        sync: bool,
    },
    /// Remove a project from the watch list (keeps embeddings)
    Remove {
        /// Path to remove
        #[arg(default_value = ".")]
        path: PathBuf,
    },
    /// Forget a project completely (removes from watch list AND deletes embeddings)
    Forget {
        /// Path to forget
        #[arg(default_value = ".")]
        path: PathBuf,
    },
    /// Show index status
    Status {
        /// Path to check
        #[arg(default_value = ".")]
        path: PathBuf,
    },
    /// One-time setup: provision + pre-warm the embedding model so the first
    /// index runs warm (compiles the Neural Engine program, then cached on disk).
    Setup,
    /// Manage configuration
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Show current configuration
    Show,
    /// Set a configuration value
    Set {
        /// Key to set (model, chunk_max_lines, chunk_overlap, default_limit)
        key: String,
        /// Value to set
        value: String,
        /// Save to global config instead of project config
        #[arg(long)]
        global: bool,
    },
    /// Initialize a project config file
    Init,
}

#[derive(Clone, Debug, Default, clap::ValueEnum)]
pub enum OutputFormat {
    #[default]
    Grep,
    Json,
    Vim,
}

#[tokio::main]
async fn main() -> Result<()> {
    // Initialize tracing
    tracing_subscriber::registry()
        .with(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn")))
        .with(tracing_subscriber::fmt::layer().with_target(false))
        .init();

    let cli = Cli::parse();

    // Load config with CLI overrides
    let config = Config::load(None)?.with_model(cli.model.clone());

    // Handle shorthand query syntax: `zift "query" [path]`
    if let Some(query) = cli.query {
        let path = cli.path.unwrap_or_else(|| PathBuf::from("."));
        let limit = cli.limit.unwrap_or(config.default_limit);
        return commands::query::run(
            &query,
            &path,
            limit,
            &cli.format,
            cli.local,
            cli.exact,
            cli.regex,
            &config,
        )
        .await;
    }

    // Handle subcommands
    match cli.command {
        Some(Commands::Query {
            query,
            path,
            limit,
            format,
            local,
            exact,
            regex,
        }) => {
            let limit = limit.unwrap_or(config.default_limit);
            commands::query::run(&query, &path, limit, &format, local, exact, regex, &config).await
        }
        Some(Commands::Add { path, force, sync }) => {
            commands::index::run(&path, force, sync, &config).await
        }
        Some(Commands::Remove { path }) => handle_remove_command(&path),
        Some(Commands::Forget { path }) => handle_forget_command(&path),
        Some(Commands::Status { path }) => commands::status::run(&path).await,
        Some(Commands::Setup) => {
            println!("Setting up embedding model '{}' (one-time)...", config.model);
            let client = crate::embedding::EmbeddingClient::new(Some(&config.model))?;
            client.warm()?;
            println!("\u{2713} Model ready \u{2014} the first index will run warm.");
            Ok(())
        }
        Some(Commands::Config { action }) => handle_config_command(action),
        None => {
            // No command and no query - show help
            use clap::CommandFactory;
            Cli::command().print_help()?;
            Ok(())
        }
    }
}

fn handle_config_command(action: ConfigAction) -> Result<()> {
    match action {
        ConfigAction::Show => {
            let config = Config::load(Some(&std::env::current_dir()?))?;
            println!("Current configuration:");
            println!("  model:           {}", config.model);
            println!("  chunk_max_lines: {}", config.chunk_max_lines);
            println!("  chunk_overlap:   {}", config.chunk_overlap);
            println!("  default_limit:   {}", config.default_limit);
            println!();
            println!("Config files:");
            if let Some(global) = Config::global_config_path() {
                let exists = if global.exists() {
                    "(exists)"
                } else {
                    "(not found)"
                };
                println!("  Global:  {} {}", global.display(), exists);
            }
            let project = Config::project_config_path(&std::env::current_dir()?);
            let exists = if project.exists() {
                "(exists)"
            } else {
                "(not found)"
            };
            println!("  Project: {} {}", project.display(), exists);
            Ok(())
        }
        ConfigAction::Set { key, value, global } => {
            let path = if global {
                Config::global_config_path()
                    .ok_or_else(|| anyhow::anyhow!("Could not determine global config path"))?
            } else {
                Config::project_config_path(&std::env::current_dir()?)
            };

            // Load existing or create new
            let mut config = if path.exists() {
                let content = std::fs::read_to_string(&path)?;
                serde_json::from_str(&content)?
            } else {
                Config::default()
            };

            // Update the value
            match key.as_str() {
                "model" => config.model = value.clone(),
                "chunk_max_lines" => config.chunk_max_lines = value.parse()?,
                "chunk_overlap" => config.chunk_overlap = value.parse()?,
                "default_limit" => config.default_limit = value.parse()?,
                _ => anyhow::bail!("Unknown config key: {}. Valid keys: model, chunk_max_lines, chunk_overlap, default_limit", key),
            }

            config.save(&path)?;
            println!("Saved {} = {} to {}", key, value, path.display());
            Ok(())
        }
        ConfigAction::Init => {
            let path = Config::project_config_path(&std::env::current_dir()?);
            if path.exists() {
                println!("Config file already exists: {}", path.display());
            } else {
                Config::default().save(&path)?;
                println!("Created project config: {}", path.display());
            }
            Ok(())
        }
    }
}

fn handle_remove_command(path: &std::path::Path) -> Result<()> {
    let mut registry = ProjectRegistry::load()?;
    if registry.remove(path)? {
        println!("Removed {} from watch list.", path.display());
        println!("Embeddings preserved. Use 'zift forget' to delete them.");
    } else {
        println!("Project not found in watch list: {}", path.display());
    }
    Ok(())
}

fn handle_forget_command(path: &std::path::Path) -> Result<()> {
    // Remove from registry
    let mut registry = ProjectRegistry::load()?;
    let was_registered = registry.remove(path)?;

    // Delete the database file
    let db_path = path.join(".zift.db");
    let db_existed = db_path.exists();
    if db_existed {
        std::fs::remove_file(&db_path)?;
    }

    if was_registered || db_existed {
        println!("Forgot {} completely.", path.display());
        if was_registered {
            println!("  - Removed from watch list");
        }
        if db_existed {
            println!("  - Deleted embeddings database");
        }
    } else {
        println!("Nothing to forget for: {}", path.display());
    }
    Ok(())
}
