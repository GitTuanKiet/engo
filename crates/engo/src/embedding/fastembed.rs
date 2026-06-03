use std::{
    fmt,
    path::PathBuf,
    sync::{Arc, Mutex},
};

use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
use futures::future::BoxFuture;

use super::{Embedder, EmbedderKind, EmbeddingError, EmbeddingResult};

pub const DEFAULT_FASTEMBED_MODEL: EmbeddingModel = EmbeddingModel::AllMiniLML6V2;
pub const DEFAULT_FASTEMBED_DIMENSION: usize = 384;

#[derive(Debug, Clone)]
pub struct FastEmbedConfig {
    pub model: EmbeddingModel,
    pub dimension: usize,
    pub cache_dir: Option<PathBuf>,
    pub show_download_progress: bool,
    pub max_length: Option<usize>,
    pub intra_threads: Option<usize>,
    pub batch_size: Option<usize>,
    pub normalize: bool,
}

impl Default for FastEmbedConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_FASTEMBED_MODEL,
            dimension: DEFAULT_FASTEMBED_DIMENSION,
            cache_dir: None,
            show_download_progress: false,
            max_length: None,
            intra_threads: None,
            batch_size: None,
            normalize: true,
        }
    }
}

pub struct FastEmbedEmbedder {
    inner: Arc<Mutex<TextEmbedding>>,
    model: EmbeddingModel,
    model_name: String,
    dimension: usize,
    batch_size: Option<usize>,
    normalize: bool,
}

fn normalize_in_place(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|x| x * x).sum();
    if norm_sq.is_finite() && norm_sq > f32::EPSILON {
        let inv_norm = 1.0 / norm_sq.sqrt();
        for x in vec {
            *x *= inv_norm;
        }
    } else {
        vec.fill(0.0);
    }
}

impl FastEmbedEmbedder {
    pub fn new() -> EmbeddingResult<Self> {
        Self::from_config(FastEmbedConfig::default())
    }

    pub fn from_config(config: FastEmbedConfig) -> EmbeddingResult<Self> {
        if config.dimension == 0 {
            return Err(EmbeddingError::InvalidDimension { expected: 1, actual: 0 });
        }

        let model_name = format!("{:?}", config.model);

        let mut options =
            InitOptions::new(config.model.clone()).with_show_download_progress(config.show_download_progress);

        if let Some(cache_dir) = config.cache_dir {
            options = options.with_cache_dir(cache_dir);
        }

        if let Some(max_length) = config.max_length {
            options = options.with_max_length(max_length);
        }

        if let Some(intra_threads) = config.intra_threads {
            options = options.with_intra_threads(intra_threads);
        }

        let mut embedding_model = TextEmbedding::try_new(options)
            .map_err(|e| EmbeddingError::Provider(format!("fastembed init failed: {e}")))?;

        let probe = embedding_model
            .embed(vec!["dimension probe"], config.batch_size)
            .map_err(|e| EmbeddingError::Provider(format!("fastembed probe failed: {e}")))?;

        let actual = probe.first().map_or(0, Vec::len);

        if actual != config.dimension {
            return Err(EmbeddingError::InvalidDimension {
                expected: config.dimension,
                actual,
            });
        }

        Ok(Self {
            inner: Arc::new(Mutex::new(embedding_model)),
            model: config.model,
            model_name,
            dimension: config.dimension,
            batch_size: config.batch_size,
            normalize: config.normalize,
        })
    }

    pub fn builder() -> FastEmbedBuilder {
        FastEmbedBuilder::default()
    }

    pub fn model(&self) -> &EmbeddingModel {
        &self.model
    }

    pub fn batch_size(&self) -> Option<usize> {
        self.batch_size
    }

    pub fn normalize(&self) -> bool {
        self.normalize
    }

    fn validate_and_postprocess(&self, vector: &mut Vec<f32>) -> EmbeddingResult<()> {
        if vector.len() != self.dimension {
            return Err(EmbeddingError::InvalidDimension {
                expected: self.dimension,
                actual: vector.len(),
            });
        }

        if self.normalize {
            normalize_in_place(vector);
        }

        Ok(())
    }
}

impl Embedder for FastEmbedEmbedder {
    fn embed_batch<'a>(&'a self, texts: &'a [String]) -> BoxFuture<'a, EmbeddingResult<Vec<Vec<f32>>>> {
        Box::pin(async move {
            if texts.is_empty() {
                return Err(EmbeddingError::EmptyInput);
            }

            if texts.iter().any(|text| text.trim().is_empty()) {
                return Err(EmbeddingError::InvalidInput("fastembed received blank text".to_owned()));
            }

            let inputs = texts.iter().map(String::as_str).collect::<Vec<_>>();

            let mut model = self
                .inner
                .lock()
                .map_err(|_| EmbeddingError::Provider("fastembed mutex poisoned".to_owned()))?;

            let mut embeddings = model
                .embed(inputs, self.batch_size)
                .map_err(|e| EmbeddingError::Provider(format!("fastembed inference failed: {e}")))?;

            if embeddings.len() != texts.len() {
                return Err(EmbeddingError::BatchLengthMismatch {
                    expected: texts.len(),
                    actual: embeddings.len(),
                });
            }

            for embedding in &mut embeddings {
                self.validate_and_postprocess(embedding)?;
            }

            Ok(embeddings)
        })
    }

    fn kind(&self) -> EmbedderKind {
        EmbedderKind::Local
    }

    fn model_name(&self) -> &str {
        &self.model_name
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

#[derive(Debug, Default, Clone)]
pub struct FastEmbedBuilder {
    config: FastEmbedConfig,
}

impl FastEmbedBuilder {
    pub fn model(mut self, model: EmbeddingModel) -> Self {
        self.config.model = model;
        self
    }

    pub fn dimension(mut self, dimension: usize) -> Self {
        self.config.dimension = dimension;
        self
    }

    pub fn cache_dir(mut self, cache_dir: impl Into<PathBuf>) -> Self {
        self.config.cache_dir = Some(cache_dir.into());
        self
    }

    pub fn show_download_progress(mut self, show: bool) -> Self {
        self.config.show_download_progress = show;
        self
    }

    pub fn max_length(mut self, max_length: usize) -> Self {
        self.config.max_length = Some(max_length);
        self
    }

    pub fn intra_threads(mut self, intra_threads: usize) -> Self {
        self.config.intra_threads = Some(intra_threads);
        self
    }

    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.config.batch_size = Some(batch_size);
        self
    }

    pub fn normalize(mut self, normalize: bool) -> Self {
        self.config.normalize = normalize;
        self
    }

    pub fn build(self) -> EmbeddingResult<FastEmbedEmbedder> {
        FastEmbedEmbedder::from_config(self.config)
    }
}

impl fmt::Debug for FastEmbedEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FastEmbedEmbedder")
            .field("model", &self.model)
            .field("model_name", &self.model_name)
            .field("dimension", &self.dimension)
            .field("batch_size", &self.batch_size)
            .field("normalize", &self.normalize)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let config = FastEmbedConfig::default();

        assert_eq!(config.model, EmbeddingModel::AllMiniLML6V2);
        assert_eq!(config.dimension, 384);
        assert!(config.normalize);
    }

    #[test]
    fn normalization_handles_zero_vector() {
        let mut vector = vec![0.0, 0.0, 0.0];

        normalize_in_place(&mut vector);

        assert_eq!(vector, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn normalization_scales_non_zero_vector() {
        let mut vector = vec![3.0, 4.0];

        normalize_in_place(&mut vector);

        assert!((vector[0] - 0.6).abs() < 1e-6);
        assert!((vector[1] - 0.8).abs() < 1e-6);
    }
}
