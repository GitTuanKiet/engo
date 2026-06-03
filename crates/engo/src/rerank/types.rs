//! Public reranker candidate and score payloads.

use serde::{Deserialize, Serialize};

use crate::store::DocumentId;

/// Candidate document payload sent to a reranker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RerankDocument {
    /// Document row being scored.
    pub id: DocumentId,
    /// Caller-provided document ID.
    pub doc_id: String,
    /// Text body used by cross-encoder style rerankers.
    pub text: String,
}

/// Reranker score for a candidate chunk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RerankScore {
    /// Scored document row.
    pub id: DocumentId,
    /// Relevance score, typically normalized to `[0.0, 1.0]`.
    pub score: f32,
    /// One-based candidate rank before reranking.
    pub original_rank: usize,
    /// Optional raw model logit.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_logit: Option<f32>,
}
