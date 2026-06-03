//! Lexical index public types.

use tantivy::Score;

use crate::store::DocumentId;

/// Lexical search hit.
#[derive(Clone, Debug, PartialEq)]
pub struct LexicalHit {
    /// Matched document/row ID.
    pub id: DocumentId,
    /// BM25 score.
    pub score: Score,
    /// One-based rank.
    pub rank: usize,
}
