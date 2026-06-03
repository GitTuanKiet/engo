//! Snapshot-based search, RRF fusion, filtering, and collapse.

mod error;
mod filter;
mod snapshot;
mod types;

pub use error::{SearchError, SearchResult};
pub use snapshot::SearchSnapshot;
pub use types::{
    CollapseMode, HybridSearchRequest, HybridSearchResponse, MetadataFilter, ScoreBreakdown, SearchFilters, SearchMode,
    SearchResultHit, SearchWarning,
};
