use std::fmt;

use futures::future::BoxFuture;
use serde::{Deserialize, Serialize};

use super::error::{RerankError, RerankResult};
use super::types::{RerankDocument, RerankScore};

/// Broad category for a reranking backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RerankerKind {
    /// Local model inference, typically ONNX.
    Local,
    /// Remote API-backed reranking.
    Api,
}

impl fmt::Display for RerankerKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Local => f.write_str("local"),
            Self::Api => f.write_str("api"),
        }
    }
}

/// Asynchronous query-document reranking backend.
///
/// Implementors score candidate documents against a query, usually with a
/// cross-encoder style model. Returned scores must refer to the input
/// `RerankDocument` document row IDs and should be finite normalized relevance values.
pub trait Reranker: Send + Sync {
    /// Score candidate documents against a query.
    ///
    /// The returned scores should cover the same candidate set as `documents`.
    ///
    /// # Errors
    ///
    /// Returns `RerankError` when validation, provider calls, model inference,
    /// or output score checks fail.
    fn rerank<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> BoxFuture<'a, RerankResult<Vec<RerankScore>>>;

    /// Score candidates and return them in deterministic best-first order.
    fn rerank_sorted<'a>(
        &'a self,
        query: &'a str,
        documents: &'a [RerankDocument],
    ) -> BoxFuture<'a, RerankResult<Vec<RerankScore>>> {
        Box::pin(async move {
            validate_rerank_inputs(query, documents)?;
            let mut scores = self.rerank(query, documents).await?;
            validate_rerank_scores(documents, &scores)?;
            sort_rerank_scores(&mut scores);
            Ok(scores)
        })
    }

    /// Reranker kind.
    fn kind(&self) -> RerankerKind;

    /// Human-readable model name.
    fn model_name(&self) -> &str;

    /// Maximum supported query+document token length.
    fn max_length(&self) -> usize {
        512
    }
}

fn validate_rerank_inputs(query: &str, documents: &[RerankDocument]) -> RerankResult<()> {
    if query.trim().is_empty() {
        return Err(RerankError::InvalidInput("reranker received blank query".to_owned()));
    }

    if documents.is_empty() {
        return Err(RerankError::EmptyInput);
    }

    if documents.iter().any(|document| document.text.trim().is_empty()) {
        return Err(RerankError::InvalidInput(
            "reranker received blank document text".to_owned(),
        ));
    }

    Ok(())
}

fn validate_rerank_scores(documents: &[RerankDocument], scores: &[RerankScore]) -> RerankResult<()> {
    if scores.len() != documents.len() {
        return Err(RerankError::BatchLengthMismatch {
            expected: documents.len(),
            actual: scores.len(),
        });
    }

    for score in scores {
        if !score.score.is_finite() {
            return Err(RerankError::InvalidScore {
                id: score.id,
                score: score.score,
            });
        }
    }

    Ok(())
}

fn sort_rerank_scores(scores: &mut [RerankScore]) {
    scores.sort_by(|lhs, rhs| {
        rhs.score
            .total_cmp(&lhs.score)
            .then_with(|| lhs.original_rank.cmp(&rhs.original_rank))
            .then_with(|| lhs.id.cmp(&rhs.id))
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::DocumentId;

    struct FixedReranker {
        scores: Vec<RerankScore>,
    }

    impl Reranker for FixedReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            _documents: &'a [RerankDocument],
        ) -> BoxFuture<'a, RerankResult<Vec<RerankScore>>> {
            Box::pin(async move { Ok(self.scores.clone()) })
        }

        fn kind(&self) -> RerankerKind {
            RerankerKind::Local
        }

        fn model_name(&self) -> &str {
            "fixed"
        }
    }

    fn document(id: u64, text: &str) -> RerankDocument {
        RerankDocument {
            id: DocumentId(id),
            doc_id: format!("doc-{id}"),
            text: text.to_owned(),
        }
    }

    #[test]
    fn rerank_scores_sort_by_score_then_original_rank() {
        let mut scores = vec![
            RerankScore {
                id: DocumentId(2),
                score: 0.9,
                original_rank: 2,
                raw_logit: None,
            },
            RerankScore {
                id: DocumentId(1),
                score: 0.9,
                original_rank: 1,
                raw_logit: None,
            },
        ];

        sort_rerank_scores(&mut scores);

        assert_eq!(scores[0].id, DocumentId(1));
    }

    #[test]
    fn rerank_sorted_validates_and_orders_scores() {
        let reranker = FixedReranker {
            scores: vec![
                RerankScore {
                    id: DocumentId(1),
                    score: 0.2,
                    original_rank: 1,
                    raw_logit: None,
                },
                RerankScore {
                    id: DocumentId(2),
                    score: 0.8,
                    original_rank: 2,
                    raw_logit: None,
                },
            ],
        };

        let scores =
            futures::executor::block_on(reranker.rerank_sorted("query", &[document(1, "one"), document(2, "two")]))
                .expect("rerank should succeed");

        assert_eq!(scores[0].id, DocumentId(2));
    }

    #[test]
    fn rerank_sorted_rejects_batch_length_mismatch() {
        let reranker = FixedReranker {
            scores: vec![RerankScore {
                id: DocumentId(1),
                score: 0.2,
                original_rank: 1,
                raw_logit: None,
            }],
        };

        let error =
            futures::executor::block_on(reranker.rerank_sorted("query", &[document(1, "one"), document(2, "two")]))
                .expect_err("missing score should be invalid");

        assert!(matches!(
            error,
            RerankError::BatchLengthMismatch { expected: 2, actual: 1 }
        ));
    }
}
