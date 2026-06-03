//! Collection catalog, manifest, and lifecycle records.

pub mod catalog;
pub mod error;
pub mod manager;
pub mod manifest;
mod types;

pub use catalog::{CatalogRecord, CollectionCatalog};
pub use error::{CollectionError, CollectionResult};
pub use manager::{Collection, CollectionManager};
pub use manifest::{CollectionManifest, VectorShardManifest, VectorShardState};
pub use types::{
    CollectionConfig, IndexedFieldConfig, InputChunk, MetadataFieldKind, PutDocumentRequest, WriteAck, WriteAckLevel,
};
