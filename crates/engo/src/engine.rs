//! Public engine orchestration.

use std::path::Path;
use std::sync::Arc;

use crate::collection::{CatalogRecord, CollectionConfig, CollectionManager, PutDocumentRequest, WriteAck};
use crate::embedding::Embedder;
use crate::error::Result;
use crate::rerank::Reranker;
use crate::search::{HybridSearchRequest, HybridSearchResponse, SearchSnapshot};
use crate::store::StoredDocument;
use crate::store::{CollectionId, Revision};

/// Embedded hybrid retrieval engine.
pub struct EngoEngine {
    manager: CollectionManager,
}

impl EngoEngine {
    /// Open an engine root and recover all cataloged collections.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let manager = CollectionManager::open(path)?;
        Ok(Self { manager })
    }

    /// Create a new collection and publish an empty snapshot.
    pub fn create_collection(&self, config: CollectionConfig) -> Result<CollectionId> {
        Ok(self.manager.create_collection(config)?)
    }

    /// Mark a collection as dropped and remove it from the searchable snapshot map.
    pub fn drop_collection(&self, collection_id: CollectionId) -> Result<()> {
        Ok(self.manager.drop_collection(collection_id)?)
    }

    /// List active collections from the catalog.
    pub fn list_collections(&self) -> Result<Vec<CatalogRecord>> {
        Ok(self.manager.list_collections()?)
    }

    /// Resolve an active collection by name.
    pub fn collection_by_name(&self, name: &str) -> Result<Option<CatalogRecord>> {
        Ok(self.manager.collection_by_name(name)?)
    }

    /// Put or replace a document.
    pub fn put_document(&self, request: PutDocumentRequest) -> Result<WriteAck> {
        let collection = self.manager.get_collection(request.collection)?;
        let ack = collection.put_document(request, &self.manager.maintenance_runtime, &self.manager.snapshots)?;
        self.manager.schedule_maintenance(collection);
        Ok(ack)
    }

    /// Delete a document by external ID.
    pub fn delete_document(&self, collection: CollectionId, external_id: &str) -> Result<WriteAck> {
        let collection = self.manager.get_collection(collection)?;
        let ack = collection.delete_document(external_id, &self.manager.snapshots)?;
        self.manager.schedule_maintenance(collection);
        Ok(ack)
    }

    /// Rebuild retrieval indexes from the source-of-truth store and publish a fresh snapshot.
    pub fn checkpoint(&self, collection_id: CollectionId) -> Result<Revision> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.checkpoint(&self.manager.snapshots)?)
    }

    /// Run vector compaction maintenance synchronously if tombstone pressure is high.
    pub fn run_maintenance(&self, collection_id: CollectionId) -> Result<bool> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.run_maintenance(&self.manager.snapshots)?)
    }

    /// Physically prune tombstoned store records older than a caller-provided retention revision.
    pub fn garbage_collect(&self, collection_id: CollectionId, min_retention_revision: Revision) -> Result<usize> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.garbage_collect(min_retention_revision, &self.manager.snapshots)?)
    }

    /// Return the latest published immutable snapshot for a collection.
    pub fn snapshot(&self, collection_id: CollectionId) -> Result<Arc<SearchSnapshot>> {
        Ok(self.manager.snapshot(collection_id)?)
    }

    /// Search a collection using the latest published snapshot.
    pub fn search(&self, request: HybridSearchRequest) -> Result<HybridSearchResponse> {
        Ok(self.manager.search(request)?)
    }

    /// Register an embedder used to fill missing chunk vectors on writes.
    pub fn set_embedder(&self, collection_id: CollectionId, embedder: Arc<dyn Embedder>) -> Result<()> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.set_embedder(embedder)?)
    }

    /// Remove any embedder registered for a collection.
    pub fn clear_embedder(&self, collection_id: CollectionId) -> Result<()> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.clear_embedder()?)
    }

    /// Register a reranker for future progressive refinement in a collection.
    pub fn set_reranker(&self, collection_id: CollectionId, reranker: Arc<dyn Reranker>) -> Result<()> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.set_reranker(reranker)?)
    }

    /// Remove any reranker registered for a collection.
    pub fn clear_reranker(&self, collection_id: CollectionId) -> Result<()> {
        let collection = self.manager.get_collection(collection_id)?;
        Ok(collection.clear_reranker()?)
    }

    /// Get a live document by external ID.
    pub fn get_document(&self, collection: CollectionId, external_id: &str) -> Result<Vec<StoredDocument>> {
        let collection = self.manager.get_collection(collection)?;
        Ok(collection.get_document(external_id)?)
    }

    /// Engine root path.
    pub fn path(&self) -> &Path {
        self.manager.path()
    }
}
