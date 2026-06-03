//! Embedding model traits and vector helpers.

mod error;
#[cfg(feature = "fastembed")]
mod fastembed;
mod manager;
#[cfg(feature = "openai")]
mod openai;
mod traits;

pub use error::{EmbeddingError, EmbeddingResult};
#[cfg(feature = "fastembed")]
pub use fastembed::{FastEmbedBuilder, FastEmbedConfig, FastEmbedEmbedder};
pub(crate) use manager::EmbeddingManager;
#[cfg(feature = "openai")]
pub use openai::{OpenAIEmbedder, OpenAIEmbeddingBuilder, OpenAIEmbeddingConfig};
pub use traits::{Embedder, EmbedderKind};
