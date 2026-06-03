//! Public search request, filter, and response types.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::store::{CollectionId, DocumentId, Revision};

/// Hybrid search request.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HybridSearchRequest {
    /// Target collection.
    pub collection: CollectionId,
    /// Dense query vector for vector-capable modes.
    pub vector: Option<Vec<f32>>,
    /// Lexical query string for lexical-capable modes.
    pub text: Option<String>,
    /// Maximum final hits.
    pub limit: usize,
    /// Optional candidate count before validation/fusion.
    pub candidate_limit: Option<usize>,
    /// Search orchestration mode.
    pub mode: SearchMode,
    /// Filters evaluated from declared metadata and built-in fields.
    pub filters: SearchFilters,
    /// Collapse hits by document.
    pub collapse: CollapseMode,
    /// Include score explanations.
    pub explain: bool,
}

impl HybridSearchRequest {
    /// Build a parallel RRF request.
    pub fn parallel_rrf(collection: CollectionId, vector: Vec<f32>, text: impl Into<String>, limit: usize) -> Self {
        Self {
            collection,
            vector: Some(vector),
            text: Some(text.into()),
            limit,
            candidate_limit: None,
            mode: SearchMode::ParallelRrf,
            filters: SearchFilters::default(),
            collapse: CollapseMode::None,
            explain: false,
        }
    }
}

/// Supported retrieval modes.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum SearchMode {
    /// Dense vector search only.
    Vector,
    /// Tantivy BM25/text search only.
    Lexical,
    /// Run lexical and vector retrieval in parallel and fuse by RRF.
    #[default]
    ParallelRrf,
    /// Use lexical candidates as the vector allowlist.
    LexicalCandidateVectorRerank,
    /// Retrieve vector candidates and fuse with lexical ranking.
    VectorCandidateLexicalFusion,
    /// Progressive retrieval; currently starts with parallel RRF and overfetches.
    Progressive,
}

/// Search filters.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct SearchFilters {
    /// Filter clauses combined with AND.
    pub clauses: Vec<MetadataFilter>,
}

impl SearchFilters {
    /// True if no clauses are present.
    pub fn is_empty(&self) -> bool {
        self.clauses.is_empty()
    }
}

/// Single metadata/built-in filter clause.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MetadataFilter {
    /// Field equals value.
    Eq {
        /// Field name or metadata path.
        field: String,
        /// Expected value.
        value: Value,
    },
    /// Field is one of values.
    In {
        /// Field name or metadata path.
        field: String,
        /// Accepted values.
        values: Vec<Value>,
    },
    /// Numeric/string range.
    Range {
        /// Field name or metadata path.
        field: String,
        /// Inclusive lower bound.
        gte: Option<Value>,
        /// Inclusive upper bound.
        lte: Option<Value>,
    },
    /// All nested clauses must match.
    And {
        /// Nested clauses.
        clauses: Vec<MetadataFilter>,
    },
    /// At least one nested clause must match.
    Or {
        /// Nested clauses.
        clauses: Vec<MetadataFilter>,
    },
    /// Nested clause must not match.
    Not {
        /// Nested clause.
        clause: Box<MetadataFilter>,
    },
}

/// Collapse behavior.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub enum CollapseMode {
    /// Return chunk-level hits.
    #[default]
    None,
    /// Keep the best chunk per document.
    ByDocument,
}

/// Search response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HybridSearchResponse {
    /// Collection revision searched.
    pub revision: Revision,
    /// Final hits.
    pub hits: Vec<SearchResultHit>,
    /// Non-fatal warnings.
    pub warnings: Vec<SearchWarning>,
}

/// Final hydrated search hit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SearchResultHit {
    /// Matched document/row ID.
    pub id: DocumentId,
    /// Caller-provided document ID.
    pub doc_id: String,
    /// Final fusion score.
    pub score: f32,
    /// Component scores and ranks.
    pub breakdown: ScoreBreakdown,
    /// Chunk text payload.
    pub text: String,
    /// Merged document/chunk metadata.
    pub metadata: Value,
    /// Optional source path.
    pub source_path: Option<String>,
}

/// Component score details.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ScoreBreakdown {
    /// Final rank-fusion score.
    pub fusion_score: f32,
    /// Raw vector similarity if present.
    pub vector_score: Option<f32>,
    /// Raw lexical/BM25 score if present.
    pub lexical_score: Option<f32>,
    /// One-based vector rank if present.
    pub vector_rank: Option<usize>,
    /// One-based lexical rank if present.
    pub lexical_rank: Option<usize>,
}

/// Warning emitted for non-fatal search issues.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SearchWarning {
    /// Machine-readable warning code.
    pub code: String,
    /// Human-readable warning message.
    pub message: String,
}
