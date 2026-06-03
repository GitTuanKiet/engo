//! Immutable search snapshots and rank fusion.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::error::{SearchError, SearchResult as Result};
use super::filter::matches_filters;
use super::types::{
    CollapseMode, HybridSearchRequest, HybridSearchResponse, ScoreBreakdown, SearchMode, SearchResultHit, SearchWarning,
};
use crate::collection::CollectionManifest;
use crate::lexical::{LexicalHit, LexicalSnapshot};
use crate::store::{CollectionId, DocumentId, DocumentStore, Revision};
use crate::vector::{PublishedVectorShard, VectorHit};

const DEFAULT_RRF_K: f32 = 60.0;

/// Immutable read view published after a commit.
#[derive(Clone)]
pub struct SearchSnapshot {
    /// Collection ID.
    pub collection_id: CollectionId,
    /// Snapshot revision.
    pub revision: Revision,
    /// Pinned Tantivy searcher.
    pub lexical: LexicalSnapshot,
    /// Published immutable vector shards.
    pub vector_shards: Vec<PublishedVectorShard>,
    /// Source-of-truth store.
    pub store: Arc<DocumentStore>,
    /// Manifest used to construct this snapshot.
    pub manifest: Arc<CollectionManifest>,
}

impl SearchSnapshot {
    /// Execute a search against this immutable snapshot.
    pub fn search(&self, request: &HybridSearchRequest) -> Result<HybridSearchResponse> {
        if request.collection != self.collection_id {
            return Err(SearchError::invalid("request collection does not match snapshot"));
        }
        let limit = request.limit;
        if limit == 0 {
            return Ok(HybridSearchResponse {
                revision: self.revision,
                hits: Vec::new(),
                warnings: Vec::new(),
            });
        }
        let candidate_limit = request
            .candidate_limit
            .unwrap_or_else(|| limit.saturating_mul(self.manifest.config.candidate_overfetch.max(1)))
            .max(limit);

        let (lexical_hits, vector_hits) = match request.mode {
            SearchMode::Lexical => (self.lexical_hits(request, candidate_limit)?, Vec::new()),
            SearchMode::Vector => (Vec::new(), self.vector_hits(request, candidate_limit, None)?),
            SearchMode::ParallelRrf | SearchMode::Progressive => (
                self.lexical_hits(request, candidate_limit)?,
                self.vector_hits(request, candidate_limit, None)?,
            ),
            SearchMode::LexicalCandidateVectorRerank => {
                let lexical = self.lexical_hits(request, candidate_limit)?;
                let allowlist = lexical.iter().map(|hit| hit.id).collect::<Vec<_>>();
                let vector = self.vector_hits(request, limit, Some(&allowlist))?;
                (lexical, vector)
            }
            SearchMode::VectorCandidateLexicalFusion => (
                self.lexical_hits(request, candidate_limit)?,
                self.vector_hits(request, candidate_limit, None)?,
            ),
        };

        let fused = fuse(&lexical_hits, &vector_hits, request.mode);
        let mut warnings = Vec::new();
        let mut hydrated = Vec::new();
        let mut seen_docs = HashSet::new();

        for candidate in fused {
            let Some(record) = self.store.get_document_at(candidate.id, self.revision)? else {
                if request.explain {
                    warnings.push(SearchWarning {
                        code: "stale_candidate".to_owned(),
                        message: format!(
                            "document row {} was present in retrieval index but not visible",
                            candidate.id.0
                        ),
                    });
                }
                continue;
            };
            if !matches_filters(&record, &request.filters.clauses) {
                continue;
            }
            if request.collapse == CollapseMode::ByDocument && !seen_docs.insert(record.document_id()) {
                continue;
            }
            hydrated.push(SearchResultHit {
                id: record.document_id(),
                doc_id: record.doc_id.clone(),
                score: candidate.score,
                breakdown: ScoreBreakdown {
                    fusion_score: candidate.score,
                    vector_score: candidate.vector_score,
                    lexical_score: candidate.lexical_score,
                    vector_rank: candidate.vector_rank,
                    lexical_rank: candidate.lexical_rank,
                },
                text: record.text.clone(),
                metadata: record.metadata.clone().into(),
                source_path: record.source_path.clone(),
            });
            if hydrated.len() >= limit {
                break;
            }
        }

        Ok(HybridSearchResponse {
            revision: self.revision,
            hits: hydrated,
            warnings,
        })
    }

    fn lexical_hits(&self, request: &HybridSearchRequest, limit: usize) -> Result<Vec<LexicalHit>> {
        let Some(text) = request.text.as_deref() else {
            return Ok(Vec::new());
        };
        Ok(self.lexical.search(text, limit)?)
    }

    fn vector_hits(
        &self,
        request: &HybridSearchRequest,
        limit: usize,
        allowlist: Option<&[DocumentId]>,
    ) -> Result<Vec<VectorHit>> {
        let Some(vector) = request.vector.as_deref() else {
            return Ok(Vec::new());
        };
        if vector.len() != self.manifest.config.dim {
            return Err(SearchError::invalid(format!(
                "query vector dimension mismatch: expected {}, got {}",
                self.manifest.config.dim,
                vector.len()
            )));
        }
        let mut out = Vec::new();
        for shard in &self.vector_shards {
            let mut hits = if let Some(allowlist) = allowlist {
                shard.search_with_allowlist(vector, limit, allowlist)
            } else {
                shard.search(vector, limit)
            };
            out.append(&mut hits);
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.doc_id.cmp(&b.doc_id)));
        out.truncate(limit);
        for (idx, hit) in out.iter_mut().enumerate() {
            hit.rank = idx + 1;
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
struct FusedCandidate {
    id: DocumentId,
    score: f32,
    vector_score: Option<f32>,
    lexical_score: Option<f32>,
    vector_rank: Option<usize>,
    lexical_rank: Option<usize>,
}

fn fuse(lexical: &[LexicalHit], vector: &[VectorHit], mode: SearchMode) -> Vec<FusedCandidate> {
    let mut by_chunk: HashMap<DocumentId, FusedCandidate> = HashMap::new();
    let lexical_weight = if mode == SearchMode::Vector { 0.0 } else { 1.0 };
    let vector_weight = if mode == SearchMode::Lexical { 0.0 } else { 1.0 };

    for hit in lexical {
        let score = lexical_weight / (DEFAULT_RRF_K + hit.rank as f32);
        let entry = by_chunk.entry(hit.id).or_insert(FusedCandidate {
            id: hit.id,
            score: 0.0,
            vector_score: None,
            lexical_score: None,
            vector_rank: None,
            lexical_rank: None,
        });
        entry.score += score;
        entry.lexical_score = Some(hit.score);
        entry.lexical_rank = Some(hit.rank);
    }

    for hit in vector {
        let score = vector_weight / (DEFAULT_RRF_K + hit.rank as f32);
        let entry = by_chunk.entry(hit.doc_id).or_insert(FusedCandidate {
            id: hit.doc_id,
            score: 0.0,
            vector_score: None,
            lexical_score: None,
            vector_rank: None,
            lexical_rank: None,
        });
        entry.score += score;
        entry.vector_score = Some(hit.score);
        entry.vector_rank = Some(hit.rank);
    }

    let mut candidates = by_chunk.into_values().collect::<Vec<_>>();
    candidates.sort_by(compare_fused);
    candidates
}

fn compare_fused(a: &FusedCandidate, b: &FusedCandidate) -> Ordering {
    b.score
        .total_cmp(&a.score)
        .then_with(|| dual_match(b).cmp(&dual_match(a)))
        .then_with(|| rank_or_max(a.lexical_rank).cmp(&rank_or_max(b.lexical_rank)))
        .then_with(|| rank_or_max(a.vector_rank).cmp(&rank_or_max(b.vector_rank)))
        .then_with(|| a.id.cmp(&b.id))
}

fn dual_match(candidate: &FusedCandidate) -> bool {
    candidate.lexical_rank.is_some() && candidate.vector_rank.is_some()
}

fn rank_or_max(rank: Option<usize>) -> usize {
    rank.unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rrf_prefers_best_rank_then_document_id() {
        let lexical = vec![LexicalHit {
            id: DocumentId(2),
            score: 3.0,
            rank: 1,
        }];
        let vector = vec![VectorHit {
            doc_id: DocumentId(1),
            score: 0.9,
            rank: 1,
        }];
        let fused = fuse(&lexical, &vector, SearchMode::ParallelRrf);
        assert_eq!(fused[0].id, DocumentId(2));
        assert_eq!(fused[1].id, DocumentId(1));
    }
}
