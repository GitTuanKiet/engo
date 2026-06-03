use std::sync::{Arc, RwLock};

use super::error::{RerankError, RerankResult};
use super::traits::Reranker;

/// Per-collection reranker registration.
pub(crate) struct RerankerManager {
    reranker: RwLock<Option<Arc<dyn Reranker>>>,
}

impl RerankerManager {
    pub(crate) const fn new() -> Self {
        Self {
            reranker: RwLock::new(None),
        }
    }

    pub(crate) fn set_reranker(&self, reranker: Arc<dyn Reranker>) -> RerankResult<()> {
        validate_reranker(&reranker)?;
        *self.reranker.write().map_err(lock_error)? = Some(reranker);
        Ok(())
    }

    pub(crate) fn clear_reranker(&self) -> RerankResult<()> {
        *self.reranker.write().map_err(lock_error)? = None;
        Ok(())
    }
}

impl Default for RerankerManager {
    fn default() -> Self {
        Self::new()
    }
}

fn validate_reranker(reranker: &Arc<dyn Reranker>) -> RerankResult<()> {
    if reranker.model_name().trim().is_empty() {
        return Err(RerankError::invalid("reranker model name must not be empty"));
    }

    if reranker.max_length() == 0 {
        return Err(RerankError::invalid("reranker max length must be positive"));
    }

    Ok(())
}

fn lock_error<T>(_err: T) -> RerankError {
    RerankError::Recovery("reranker manager lock poisoned".to_owned())
}

#[cfg(test)]
mod tests {
    use futures::future::BoxFuture;

    use super::*;
    use crate::rerank::{RerankDocument, RerankScore};

    struct EmptyModelNameReranker;

    impl Reranker for EmptyModelNameReranker {
        fn rerank<'a>(
            &'a self,
            _query: &'a str,
            _documents: &'a [RerankDocument],
        ) -> BoxFuture<'a, crate::rerank::RerankResult<Vec<RerankScore>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn kind(&self) -> crate::rerank::RerankerKind {
            crate::rerank::RerankerKind::Local
        }

        fn model_name(&self) -> &str {
            ""
        }

        fn max_length(&self) -> usize {
            512
        }
    }

    #[test]
    fn rejects_blank_model_name() {
        let manager = RerankerManager::new();
        let error = manager
            .set_reranker(Arc::new(EmptyModelNameReranker))
            .expect_err("blank reranker model should be invalid");

        assert!(error.to_string().contains("model name"));
    }
}
