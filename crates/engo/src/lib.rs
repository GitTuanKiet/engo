//! Embedded hybrid retrieval engine for vector, lexical, and metadata search.

#![allow(
    clippy::cast_precision_loss,
    clippy::derive_partial_eq_without_eq,
    clippy::derivable_impls,
    clippy::manual_clamp,
    clippy::missing_const_for_fn,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::option_if_let_else,
    clippy::redundant_clone,
    clippy::return_self_not_must_use,
    clippy::significant_drop_tightening,
    clippy::struct_excessive_bools,
    clippy::too_many_lines,
    clippy::unnecessary_map_or,
    clippy::unused_self,
    clippy::use_self,
    clippy::match_same_arms
)]

pub mod collection;
pub mod config;
pub mod embedding;
pub mod engine;
pub mod error;
pub mod lexical;
mod metadata;
pub mod rerank;
pub mod search;
pub mod store;
pub mod vector;

pub use collection::{
    CatalogRecord, CollectionConfig, CollectionError, CollectionManifest, IndexedFieldConfig, InputChunk,
    MetadataFieldKind, PutDocumentRequest, VectorShardManifest, VectorShardState, WriteAck, WriteAckLevel,
};
pub use config::EngoConfig;
pub use engine::EngoEngine;
pub use error::{Result, EngoError};
pub use lexical::{LexicalError, LexicalResult};
pub use vector::{VectorError, VectorResult};
pub use rerank::{RerankDocument, RerankError, RerankResult, RerankScore, Reranker, RerankerKind};
pub use search::{
    CollapseMode, HybridSearchRequest, HybridSearchResponse, MetadataFilter, ScoreBreakdown, SearchError,
    SearchFilters, SearchMode, SearchResult, SearchResultHit, SearchWarning,
};
pub use store::{CollectionId, DocumentId, OpId, Revision, StoredDocument, VectorShardId};

/// Package version compiled into the crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn exposes_package_version() {
        assert_eq!(VERSION, "0.1.0");
    }
}
