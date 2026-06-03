use async_openai::{
    Client,
    config::OpenAIConfig,
    types::{CreateEmbeddingRequestArgs, EmbeddingInput},
};
use futures::future::BoxFuture;

use super::{Embedder, EmbedderKind, EmbeddingError, EmbeddingResult};

pub const DEFAULT_OPENAI_EMBEDDING_MODEL: &str = "text-embedding-3-small";
pub const DEFAULT_OPENAI_EMBEDDING_DIMENSION: usize = 1536;

#[derive(Debug, Clone)]
pub struct OpenAIEmbeddingConfig {
    pub api_key: Option<String>,
    pub model: String,
    pub dimension: usize,
    pub user: Option<String>,
    pub normalize: bool,
}

impl Default for OpenAIEmbeddingConfig {
    fn default() -> Self {
        Self {
            api_key: None,
            model: DEFAULT_OPENAI_EMBEDDING_MODEL.to_owned(),
            dimension: DEFAULT_OPENAI_EMBEDDING_DIMENSION,
            user: None,
            normalize: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OpenAIEmbedder {
    client: Client<OpenAIConfig>,
    model: String,
    dimension: usize,
    user: Option<String>,
    normalize: bool,
}

/// L2-normalize a vector in place.
fn l2_normalize(v: &mut [f32]) {
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

impl OpenAIEmbedder {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::from_config(OpenAIEmbeddingConfig {
            api_key: Some(api_key.into()),
            ..Default::default()
        })
    }

    pub fn from_env() -> Self {
        Self::from_config(OpenAIEmbeddingConfig::default())
    }

    pub fn from_config(config: OpenAIEmbeddingConfig) -> Self {
        let openai_config = match config.api_key {
            Some(api_key) => OpenAIConfig::new().with_api_key(api_key),
            None => OpenAIConfig::new(),
        };

        Self {
            client: Client::with_config(openai_config),
            model: config.model,
            dimension: config.dimension,
            user: config.user,
            normalize: config.normalize,
        }
    }

    pub fn builder() -> OpenAIEmbeddingBuilder {
        OpenAIEmbeddingBuilder::default()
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
            l2_normalize(vector);
        }

        Ok(())
    }
}

impl Embedder for OpenAIEmbedder {
    fn embed_batch<'a>(&'a self, texts: &'a [String]) -> BoxFuture<'a, EmbeddingResult<Vec<Vec<f32>>>> {
        Box::pin(async move {
            if texts.is_empty() {
                return Err(EmbeddingError::EmptyInput);
            }

            if texts.iter().any(|text| text.trim().is_empty()) {
                return Err(EmbeddingError::InvalidInput(
                    "openai embedder received blank text".to_owned(),
                ));
            }

            let input = EmbeddingInput::StringArray(texts.to_vec());

            let mut request = CreateEmbeddingRequestArgs::default()
                .model(self.model.clone())
                .input(input);

            if let Some(user) = &self.user {
                request = request.user(user.clone());
            }

            let request = request
                .build()
                .map_err(|e| EmbeddingError::Provider(format!("openai request build failed: {e}")))?;

            let response = self
                .client
                .embeddings()
                .create(request)
                .await
                .map_err(|e| EmbeddingError::Provider(format!("openai embedding failed: {e}")))?;

            if response.data.len() != texts.len() {
                return Err(EmbeddingError::BatchLengthMismatch {
                    expected: texts.len(),
                    actual: response.data.len(),
                });
            }

            let mut embeddings = vec![Vec::new(); texts.len()];

            for item in response.data {
                let index = item.index as usize;

                if index >= embeddings.len() {
                    return Err(EmbeddingError::Provider(format!(
                        "openai returned out-of-range embedding index {index}"
                    )));
                }

                embeddings[index] = item.embedding;
            }

            for embedding in &mut embeddings {
                self.validate_and_postprocess(embedding)?;
            }

            Ok(embeddings)
        })
    }

    fn kind(&self) -> EmbedderKind {
        EmbedderKind::Api
    }

    fn model_name(&self) -> &str {
        &self.model
    }

    fn dimension(&self) -> usize {
        self.dimension
    }
}

#[derive(Debug, Default, Clone)]
pub struct OpenAIEmbeddingBuilder {
    config: OpenAIEmbeddingConfig,
}

impl OpenAIEmbeddingBuilder {
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.config.api_key = Some(api_key.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.config.model = model.into();
        self
    }

    pub fn dimension(mut self, dimension: usize) -> Self {
        self.config.dimension = dimension;
        self
    }

    pub fn user(mut self, user: impl Into<String>) -> Self {
        self.config.user = Some(user.into());
        self
    }

    pub fn normalize(mut self, normalize: bool) -> Self {
        self.config.normalize = normalize;
        self
    }

    pub fn build(self) -> OpenAIEmbedder {
        OpenAIEmbedder::from_config(self.config)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        let config = OpenAIEmbeddingConfig::default();

        assert_eq!(config.model, "text-embedding-3-small");
        assert_eq!(config.dimension, 1536);
        assert!(config.normalize);
    }

    #[test]
    fn normalization_handles_zero_vector() {
        let mut vector = vec![0.0, 0.0, 0.0];

        l2_normalize(&mut vector);

        assert_eq!(vector, vec![0.0, 0.0, 0.0]);
    }

    #[test]
    fn normalization_scales_non_zero_vector() {
        let mut vector = vec![3.0, 4.0];

        l2_normalize(&mut vector);

        assert!((vector[0] - 0.6).abs() < 1e-6);
        assert!((vector[1] - 0.8).abs() < 1e-6);
    }
}
