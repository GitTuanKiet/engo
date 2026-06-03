//! Reranking model traits and progressive-search helpers.

mod error;
mod manager;
mod traits;
mod types;

pub use error::{RerankError, RerankResult};
pub(crate) use manager::RerankerManager;
pub use traits::{Reranker, RerankerKind};
pub use types::{RerankDocument, RerankScore};
