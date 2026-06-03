use std::sync::{Arc, RwLock};

use tokio::runtime::Runtime;

use super::error::{EmbeddingError, EmbeddingResult};
use super::traits::Embedder;
use crate::collection::PutDocumentRequest;

/// Per-collection embedder registration and vector hydration.
pub(crate) struct EmbeddingManager {
    embedder: RwLock<Option<Arc<dyn Embedder>>>,
}

impl EmbeddingManager {
    pub(crate) const fn new() -> Self {
        Self {
            embedder: RwLock::new(None),
        }
    }

    pub(crate) fn set_embedder(&self, embedder: Arc<dyn Embedder>, expected_dim: usize) -> EmbeddingResult<()> {
        validate_embedder_dimension(&embedder, expected_dim)?;
        *self.embedder.write().map_err(lock_error)? = Some(embedder);
        Ok(())
    }

    pub(crate) fn clear_embedder(&self) -> EmbeddingResult<()> {
        *self.embedder.write().map_err(lock_error)? = None;
        Ok(())
    }

    pub(crate) fn embed_missing_vectors(
        &self,
        request: &mut PutDocumentRequest,
        expected_dim: usize,
        runtime: &Runtime,
    ) -> EmbeddingResult<()> {
        let missing = request
            .chunks
            .iter()
            .enumerate()
            .filter_map(|(idx, chunk)| chunk.vector.is_empty().then_some(idx))
            .collect::<Vec<_>>();

        if missing.is_empty() {
            return Ok(());
        }

        let embedder = self.get_embedder(expected_dim)?;
        let texts = missing
            .iter()
            .map(|idx| request.chunks[*idx].text.clone())
            .collect::<Vec<_>>();
        let vectors = runtime
            .block_on(embedder.embed_batch(&texts))?;

        if vectors.len() != missing.len() {
            return Err(EmbeddingError::invalid(format!(
                "embedder returned {} vectors for {} chunks",
                vectors.len(),
                missing.len()
            )));
        }

        for (idx, vector) in missing.into_iter().zip(vectors) {
            if vector.len() != expected_dim {
                return Err(EmbeddingError::invalid(format!(
                    "embedded chunk {idx} vector dimension mismatch: expected {}, got {}",
                    expected_dim,
                    vector.len()
                )));
            }
            request.chunks[idx].vector = vector;
        }

        Ok(())
    }

    fn get_embedder(&self, expected_dim: usize) -> EmbeddingResult<Arc<dyn Embedder>> {
        let embedder = self.embedder.read().map_err(lock_error)?.clone().ok_or_else(|| {
            EmbeddingError::invalid("chunk vectors are missing and no embedder is registered for this collection")
        })?;

        validate_embedder_dimension(&embedder, expected_dim)?;
        Ok(embedder)
    }
}

impl Default for EmbeddingManager {
    fn default() -> Self {
        Self::new()
    }
}

fn validate_embedder_dimension(embedder: &Arc<dyn Embedder>, expected_dim: usize) -> EmbeddingResult<()> {
    let actual = embedder.dimension();
    if actual != expected_dim {
        return Err(EmbeddingError::invalid(format!(
            "embedder dimension mismatch: collection expects {expected_dim}, embedder produces {actual}"
        )));
    }
    Ok(())
}

fn lock_error<T>(_err: T) -> EmbeddingError {
    EmbeddingError::Recovery("embedding manager lock poisoned".to_owned())
}
