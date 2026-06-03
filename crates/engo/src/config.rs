//! Engine and collection configuration.

pub use crate::collection::{CollectionConfig, IndexedFieldConfig, MetadataFieldKind};

/// Engine-level configuration.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EngoConfig {
    /// Default collection config used by compatibility helpers and examples.
    pub default_collection: CollectionConfig,
}

impl EngoConfig {
    /// Create a config with a default collection dimension.
    pub fn new(dim: usize) -> Self {
        Self {
            default_collection: CollectionConfig::new("default", dim),
        }
    }
}

impl Default for EngoConfig {
    fn default() -> Self {
        Self {
            default_collection: CollectionConfig::default(),
        }
    }
}
