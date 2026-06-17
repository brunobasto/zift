mod coreml;
mod llama;

use anyhow::Result;

/// Embedding backend dispatch.
///
/// - `Llama`: llama.cpp + Metal (GPU), e.g. `nomic` / `jina`.
/// - `CoreMl`: CoreML on the Apple Neural Engine (`minilm`).
pub enum EmbeddingClient {
    Llama(llama::LlamaEmbedder),
    CoreMl(coreml::CoreMlEmbedder),
}

impl EmbeddingClient {
    pub fn new(model_name: Option<&str>) -> Result<Self> {
        let name = model_name.unwrap_or("nomic");
        match name {
            "minilm" | "minilm-ane" => Ok(Self::CoreMl(coreml::CoreMlEmbedder::new(name)?)),
            other => Ok(Self::Llama(llama::LlamaEmbedder::new(Some(other))?)),
        }
    }

    pub fn max_chars(&self) -> usize {
        match self {
            Self::Llama(c) => c.max_chars(),
            Self::CoreMl(c) => c.max_chars(),
        }
    }

    pub async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Llama(c) => c.embed(texts).await,
            Self::CoreMl(c) => c.embed(texts).await,
        }
    }

    /// One-time pre-warm: compiles the ANE program (cached afterwards). No-op
    /// for the llama.cpp/GPU backend.
    pub fn warm(&self) -> Result<()> {
        match self {
            Self::CoreMl(c) => c.warm(),
            Self::Llama(_) => Ok(()),
        }
    }
}
