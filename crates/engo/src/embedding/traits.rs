use std::fmt;

use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};

use super::error::{EmbeddingError, EmbeddingResult};

/// Broad category for an embedding backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum EmbedderKind {
    /// Local model inference, typically ONNX.
    Local,
    /// Remote API-backed embeddings.
    Api,
}

impl fmt::Display for EmbedderKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local => f.write_str("local"),
            Self::Api => f.write_str("api"),
        }
    }
}

/// Asynchronous text embedding backend.
///
/// Implementors convert text inputs into fixed-size `f32` vectors.
///
/// `embed_batch` is the primary operation because most embedding providers
/// support batching more efficiently than repeated single-text calls.
///
/// `embed` is provided as a convenience wrapper around `embed_batch`.
pub trait Embedder: Send + Sync {
    /// Embed multiple texts.
    ///
    /// The returned vector must have the same length and order as `texts`.
    /// Each embedding must have exactly `self.dimension()` elements.
    ///
    /// # Errors
    ///
    /// Returns `EmbeddingError` when validation, provider calls, model
    /// inference, or output dimension checks fail.
    fn embed_batch<'a>(&'a self, texts: &'a [String]) -> BoxFuture<'a, EmbeddingResult<Vec<Vec<f32>>>>;

    /// Embed a single text.
    ///
    /// This default implementation delegates to `embed_batch`.
    fn embed<'a>(&'a self, text: &'a str) -> BoxFuture<'a, EmbeddingResult<Vec<f32>>> {
        Box::pin(async move {
            let texts = vec![text.to_owned()];
            let mut vectors = self.embed_batch(&texts).await?;

            vectors
                .pop()
                .ok_or_else(|| EmbeddingError::Provider("empty batch response".to_owned()))
        })
    }

    /// Embedder kind.
    fn kind(&self) -> EmbedderKind;

    /// Human-readable model name.
    fn model_name(&self) -> &str;

    /// Embedding vector dimension.
    fn dimension(&self) -> usize;
}
