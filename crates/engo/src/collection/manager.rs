//! Collection management and lifecycle logic.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use tokio::runtime::Runtime;

use crate::collection::manifest::{CollectionManifest, read_json, write_json_atomic};
use crate::collection::{
    CatalogRecord, CollectionCatalog, CollectionConfig, PutDocumentRequest, WriteAck, WriteAckLevel,
};
use crate::embedding::{Embedder, EmbeddingManager};
use crate::lexical::LexicalIndex;
use crate::rerank::{Reranker, RerankerManager};
use crate::search::{HybridSearchRequest, HybridSearchResponse, SearchSnapshot};
use crate::store::{CollectionId, DocumentStore, OpId, OplogState, Revision, StoredDocument, now_ms};
use crate::vector::{PublishedVectorShard, VectorIndex};

use super::error::{CollectionError, CollectionResult as Result};

const TOMBSTONE_COMPACTION_THRESHOLD: f64 = 0.30;
const MAX_SEALED_SHARDS_BEFORE_COMPACTION: usize = 32;

/// A single active vector/lexical search collection.
pub struct Collection {
    /// Collection ID.
    pub id: CollectionId,
    /// Absolute path to collection directory.
    pub dir: PathBuf,
    /// Document store.
    pub store: Arc<DocumentStore>,
    /// Lexical index.
    pub lexical: LexicalIndex,
    /// Vector index.
    pub vector: VectorIndex,
    /// Embedding manager.
    pub(crate) embedding: EmbeddingManager,
    /// Rerank manager.
    pub(crate) rerank: RerankerManager,
    /// Collection manifest.
    pub manifest: Mutex<CollectionManifest>,
    /// Write serialization lock.
    pub write_lock: Mutex<()>,
    /// True when compaction is scheduled.
    pub maintenance_running: AtomicBool,
}

impl Collection {
    /// Open or create a collection.
    pub fn open(id: CollectionId, dir: PathBuf, manifest: CollectionManifest) -> Result<Self> {
        fs::create_dir_all(&dir)?;
        fs::create_dir_all(dir.join("tmp"))?;
        fs::create_dir_all(dir.join("snapshots"))?;
        let store = Arc::new(DocumentStore::open(dir.join("store.heed"))?);
        let lexical = LexicalIndex::create_fresh(dir.join("lexical"), &manifest.config)?;
        let vector = VectorIndex::create_fresh(&dir, manifest.config.dim, manifest.config.bit_width)?;
        let collection = Self {
            id,
            dir,
            store,
            lexical,
            vector,
            embedding: EmbeddingManager::new(),
            rerank: RerankerManager::new(),
            manifest: Mutex::new(manifest),
            write_lock: Mutex::new(()),
            maintenance_running: AtomicBool::new(false),
        };
        collection.rebuild_indexes()?;
        Ok(collection)
    }

    /// Recover index states from write-ahead-log.
    pub fn recover(&self, snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>) -> Result<()> {
        self.rebuild_indexes()?;
        for op in self.store.pending_ops()? {
            self.complete_recovered_op(op.op_id, op.state, snapshots)?;
        }
        Ok(())
    }

    fn complete_recovered_op(
        &self,
        op_id: OpId,
        state: OplogState,
        snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>,
    ) -> Result<()> {
        if matches!(state, OplogState::Pending) {
            self.store.set_op_state(op_id, OplogState::RolledBack, now_ms())?;
            return Ok(());
        }
        for target in [
            OplogState::LexicalCommitted,
            OplogState::VectorPersisted,
            OplogState::ManifestPublished,
            OplogState::SnapshotPublished,
            OplogState::Committed,
        ] {
            if oplog_state_rank(state) < oplog_state_rank(target) {
                if target == OplogState::SnapshotPublished {
                    self.publish_snapshot(snapshots)?;
                }
                self.store.set_op_state(op_id, target, now_ms())?;
            }
        }
        Ok(())
    }

    /// Ingest a document, indexing chunks in lexical and vector engines.
    pub fn put_document(
        &self,
        mut request: PutDocumentRequest,
        maintenance_runtime: &Runtime,
        snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>,
    ) -> Result<WriteAck> {
        self.embed_missing_vectors(&mut request, maintenance_runtime)?;
        let max_active_chunks = {
            let manifest = self.manifest.lock().map_err(lock_error)?;
            validate_vectors(&request, manifest.config.dim)?;
            manifest.config.max_active_chunks
        };
        let _guard = self.write_lock.lock().map_err(lock_error)?;
        let now = now_ms();

        let put = self.store.put_document(self.id, &request, now)?;
        self.store.set_op_state(put.op.op_id, OplogState::LexicalIndexed, now)?;
        self.lexical.apply_chunks(&put.old_chunks, &put.chunks)?;
        self.store
            .set_op_state(put.op.op_id, OplogState::LexicalCommitted, now)?;
        self.store.set_op_state(put.op.op_id, OplogState::VectorIndexed, now)?;

        let published = self.vector.apply_put(
            &put.old_chunks,
            &put.chunks,
            put.op.target_revision,
            now,
            max_active_chunks,
        )?;
        self.store
            .set_op_state(put.op.op_id, OplogState::VectorPersisted, now)?;
        self.update_manifest(put.op.target_revision, &published)?;
        self.store
            .set_op_state(put.op.op_id, OplogState::ManifestPublished, now)?;
        self.publish_snapshot(snapshots)?;
        self.store
            .set_op_state(put.op.op_id, OplogState::SnapshotPublished, now)?;
        self.store.set_op_state(put.op.op_id, OplogState::Committed, now)?;

        Ok(WriteAck {
            op_id: put.op.op_id,
            revision: put.op.target_revision,
            level: WriteAckLevel::Searchable,
        })
    }

    /// Delete a document by external ID.
    pub fn delete_document(
        &self,
        external_id: &str,
        snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>,
    ) -> Result<WriteAck> {
        let _guard = self.write_lock.lock().map_err(lock_error)?;
        let now = now_ms();
        let deleted = self.store.delete_document(self.id, external_id, now)?;
        self.store
            .set_op_state(deleted.op.op_id, OplogState::LexicalIndexed, now)?;
        self.lexical.delete_chunks(&deleted.chunks)?;
        self.store
            .set_op_state(deleted.op.op_id, OplogState::LexicalCommitted, now)?;
        self.store
            .set_op_state(deleted.op.op_id, OplogState::VectorIndexed, now)?;

        let published = self
            .vector
            .apply_delete(&deleted.chunks, deleted.op.target_revision, now)?;
        self.store
            .set_op_state(deleted.op.op_id, OplogState::VectorPersisted, now)?;
        self.update_manifest(deleted.op.target_revision, &published)?;
        self.store
            .set_op_state(deleted.op.op_id, OplogState::ManifestPublished, now)?;
        self.publish_snapshot(snapshots)?;
        self.store
            .set_op_state(deleted.op.op_id, OplogState::SnapshotPublished, now)?;
        self.store.set_op_state(deleted.op.op_id, OplogState::Committed, now)?;

        Ok(WriteAck {
            op_id: deleted.op.op_id,
            revision: deleted.op.target_revision,
            level: WriteAckLevel::Searchable,
        })
    }

    /// Rebuild all search indexes and publish snapshot.
    pub fn checkpoint(&self, snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>) -> Result<Revision> {
        let _guard = self.write_lock.lock().map_err(lock_error)?;
        self.rebuild_indexes()?;
        self.publish_snapshot(snapshots)?;
        Ok(self.manifest.lock().map_err(lock_error)?.revision)
    }

    /// Perform vector index compaction if tombstone pressure is high.
    pub fn run_maintenance(&self, snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>) -> Result<bool> {
        if !self.needs_compaction()? {
            return Ok(false);
        }

        let _guard = self.write_lock.lock().map_err(lock_error)?;
        if !self.needs_compaction()? {
            return Ok(false);
        }

        let live = self.store.live_chunks()?;
        let revision = self.store.current_revision()?;
        let max_active_chunks = self.manifest.lock().map_err(lock_error)?.config.max_active_chunks;
        let published = self
            .vector
            .rebuild_shards(&live, revision, now_ms(), max_active_chunks)?;
        self.update_manifest(revision, &published)?;
        self.publish_snapshot(snapshots)?;
        Ok(true)
    }

    /// Physically remove tombstones.
    pub fn garbage_collect(
        &self,
        min_retention_revision: Revision,
        snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>,
    ) -> Result<usize> {
        let _guard = self.write_lock.lock().map_err(lock_error)?;
        let removed = self.store.prune_tombstones_before(min_retention_revision)?;
        self.rebuild_indexes()?;
        self.publish_snapshot(snapshots)?;
        Ok(removed)
    }

    /// Rebuild search indexes from document store.
    pub fn rebuild_indexes(&self) -> Result<()> {
        let live = self.store.live_chunks()?;
        self.lexical.rebuild(&live)?;
        let revision = self.store.current_revision()?;
        let max_active_chunks = self.manifest.lock().map_err(lock_error)?.config.max_active_chunks;
        let published = self
            .vector
            .rebuild_shards(&live, revision, now_ms(), max_active_chunks)?;
        self.update_manifest(revision, &published)?;
        Ok(())
    }

    /// Returns true if the collection requires compaction.
    pub fn needs_compaction(&self) -> Result<bool> {
        let stats = self.store.chunk_visibility_stats()?;
        if stats.tombstone_ratio() > TOMBSTONE_COMPACTION_THRESHOLD {
            return Ok(true);
        }
        Ok(self.vector.sealed_shard_count()? > MAX_SEALED_SHARDS_BEFORE_COMPACTION)
    }

    /// Set search-time or write-time embedder.
    pub fn set_embedder(&self, embedder: Arc<dyn Embedder>) -> Result<()> {
        let dim = self.manifest.lock().map_err(lock_error)?.config.dim;
        self.embedding.set_embedder(embedder, dim)?;
        Ok(())
    }

    /// Clear collection embedder.
    pub fn clear_embedder(&self) -> Result<()> {
        self.embedding.clear_embedder()?;
        Ok(())
    }

    /// Set collection reranker.
    pub fn set_reranker(&self, reranker: Arc<dyn Reranker>) -> Result<()> {
        self.rerank.set_reranker(reranker)?;
        Ok(())
    }

    /// Clear collection reranker.
    pub fn clear_reranker(&self) -> Result<()> {
        self.rerank.clear_reranker()?;
        Ok(())
    }

    /// Retrieve stored document records by external ID.
    pub fn get_document(&self, external_id: &str) -> Result<Vec<StoredDocument>> {
        Ok(self.store.get_document_by_external_id(external_id)?)
    }

    fn embed_missing_vectors(&self, request: &mut PutDocumentRequest, maintenance_runtime: &Runtime) -> Result<()> {
        let dim = self.manifest.lock().map_err(lock_error)?.config.dim;
        self.embedding
            .embed_missing_vectors(request, dim, maintenance_runtime)?;
        Ok(())
    }

    fn update_manifest(&self, revision: Revision, shards: &[PublishedVectorShard]) -> Result<()> {
        let now = now_ms();
        let mut manifest = self.manifest.lock().map_err(lock_error)?;
        let previous_shards = manifest.published_shards.clone();
        manifest.revision = revision;
        manifest.updated_at_ms = now;
        manifest.published_shards = shards.iter().map(|shard| shard.manifest.shard_id).collect();
        manifest.active_shard = self.vector.active_shard_id()?;
        for shard_id in previous_shards {
            if !manifest.published_shards.contains(&shard_id) && !manifest.retired_shards.contains(&shard_id) {
                manifest.retired_shards.push(shard_id);
            }
        }
        write_json_atomic(&manifest_path(&self.dir), &*manifest)?;
        Ok(())
    }

    /// Publish a fresh immutable search snapshot.
    pub fn publish_snapshot(&self, snapshots: &Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>) -> Result<()> {
        let manifest = Arc::new(self.manifest.lock().map_err(lock_error)?.clone());
        let published = self.vector.published_shards()?;
        let snapshot = Arc::new(SearchSnapshot {
            collection_id: self.id,
            revision: manifest.revision,
            lexical: self.lexical.snapshot(),
            vector_shards: published,
            store: self.store.clone(),
            manifest,
        });
        snapshots.write().map_err(lock_error)?.insert(self.id, snapshot);
        Ok(())
    }
}

/// Collection manager managing the multi-collection lifecycle.
pub struct CollectionManager {
    root: PathBuf,
    catalog: CollectionCatalog,
    collections: RwLock<HashMap<CollectionId, Arc<Collection>>>,
    /// Search snapshots map.
    pub snapshots: Arc<RwLock<HashMap<CollectionId, Arc<SearchSnapshot>>>>,
    /// Maintenance runtime.
    pub maintenance_runtime: Runtime,
    maintenance_handles: Mutex<Vec<tokio::task::JoinHandle<()>>>,
}

impl CollectionManager {
    /// Open the collections catalog and load existing collections.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let root = path.as_ref().to_path_buf();
        fs::create_dir_all(root.join("collections"))?;
        let catalog = CollectionCatalog::open(root.join("catalog.heed"))?;
        let manager = Self {
            root,
            catalog,
            collections: RwLock::new(HashMap::new()),
            snapshots: Arc::new(RwLock::new(HashMap::new())),
            maintenance_runtime: tokio::runtime::Builder::new_multi_thread().worker_threads(1).build()?,
            maintenance_handles: Mutex::new(Vec::new()),
        };
        manager.load_collections()?;
        Ok(manager)
    }

    /// Create a new collection and publish its initial snapshot.
    pub fn create_collection(&self, mut config: CollectionConfig) -> Result<CollectionId> {
        if config.name.trim().is_empty() {
            return Err(CollectionError::invalid("collection name must not be empty"));
        }
        if config.dim == 0 {
            return Err(CollectionError::invalid("collection vector dimension must be positive"));
        }
        if config.dim % 8 != 0 {
            return Err(CollectionError::invalid(
                "turbovec requires vector dimension to be a multiple of 8",
            ));
        }
        config.candidate_overfetch = config.candidate_overfetch.max(1);

        let record = self.catalog.insert(&config.name)?;
        let dir = self.root.join(&record.path);
        fs::create_dir_all(dir.join("tmp"))?;
        fs::create_dir_all(dir.join("snapshots"))?;
        let manifest = CollectionManifest::initial(record.id, config.clone(), now_ms());
        write_json_atomic(&manifest_path(&dir), &manifest)?;
        let collection = Arc::new(Collection::open(record.id, dir, manifest)?);
        self.collections
            .write()
            .map_err(lock_error)?
            .insert(record.id, collection.clone());
        collection.publish_snapshot(&self.snapshots)?;
        Ok(record.id)
    }

    /// Drop a collection.
    pub fn drop_collection(&self, collection_id: CollectionId) -> Result<()> {
        self.catalog.mark_dropped(collection_id)?;
        self.collections.write().map_err(lock_error)?.remove(&collection_id);
        self.snapshots.write().map_err(lock_error)?.remove(&collection_id);
        Ok(())
    }

    /// List cataloged active collections.
    pub fn list_collections(&self) -> Result<Vec<CatalogRecord>> {
        Ok(self.catalog.list()?)
    }

    /// Resolve collection record by name.
    pub fn collection_by_name(&self, name: &str) -> Result<Option<CatalogRecord>> {
        Ok(self.catalog.get_by_name(name)?)
    }

    /// Retrieve active collection handle.
    pub fn get_collection(&self, id: CollectionId) -> Result<Arc<Collection>> {
        self.collections
            .read()
            .map_err(lock_error)?
            .get(&id)
            .cloned()
            .ok_or_else(|| CollectionError::not_found(format!("collection {}", id.0)))
    }

    /// Retrieve latest published search snapshot.
    pub fn snapshot(&self, collection_id: CollectionId) -> Result<Arc<SearchSnapshot>> {
        self.snapshots
            .read()
            .map_err(lock_error)?
            .get(&collection_id)
            .cloned()
            .ok_or_else(|| CollectionError::not_found(format!("collection {}", collection_id.0)))
    }

    /// Query the collection.
    pub fn search(&self, request: HybridSearchRequest) -> Result<HybridSearchResponse> {
        let snapshot = self.snapshot(request.collection)?;
        Ok(snapshot.search(&request)?)
    }

    /// Return the root engine directory.
    pub fn path(&self) -> &Path {
        &self.root
    }

    /// Schedule background compaction task.
    pub fn schedule_maintenance(&self, collection: Arc<Collection>) {
        if !collection.needs_compaction().unwrap_or(false) {
            return;
        }
        if collection.maintenance_running.swap(true, Ordering::AcqRel) {
            return;
        }
        let snapshots = self.snapshots.clone();
        let handle = self.maintenance_runtime.spawn_blocking(move || {
            let _ = collection.run_maintenance(&snapshots);
            collection.maintenance_running.store(false, Ordering::Release);
        });
        if let Ok(mut handles) = self.maintenance_handles.lock() {
            handles.push(handle);
        }
    }

    fn load_collections(&self) -> Result<()> {
        for record in self.catalog.list()? {
            let dir = self.root.join(&record.path);
            let manifest_file = manifest_path(&dir);
            if !manifest_file.exists() {
                return Err(CollectionError::InconsistentStore {
                    path: manifest_file,
                    reason: "missing collection manifest".to_owned(),
                });
            }
            let manifest: CollectionManifest = read_json(&manifest_file)?;
            let collection = Arc::new(Collection::open(record.id, dir, manifest)?);
            collection.recover(&self.snapshots)?;
            self.collections
                .write()
                .map_err(lock_error)?
                .insert(record.id, collection.clone());
            collection.publish_snapshot(&self.snapshots)?;
        }
        Ok(())
    }
}

impl Drop for CollectionManager {
    fn drop(&mut self) {
        let Ok(mut handles) = self.maintenance_handles.lock() else {
            return;
        };
        let tasks = handles.drain(..).collect::<Vec<_>>();
        drop(handles);
        self.maintenance_runtime.block_on(async {
            for handle in tasks {
                let _ = handle.await;
            }
        });
    }
}

fn lock_error<T>(_err: T) -> CollectionError {
    CollectionError::Recovery("collection lock poisoned".to_owned())
}

fn manifest_path(dir: &Path) -> PathBuf {
    dir.join("manifest.json")
}

fn validate_vectors(request: &PutDocumentRequest, dim: usize) -> Result<()> {
    for (idx, chunk) in request.chunks.iter().enumerate() {
        if chunk.vector.len() != dim {
            return Err(CollectionError::invalid(format!(
                "chunk {idx} vector dimension mismatch: expected {}, got {}",
                dim,
                chunk.vector.len()
            )));
        }
    }
    Ok(())
}

fn oplog_state_rank(state: OplogState) -> u8 {
    match state {
        OplogState::Pending => 0,
        OplogState::PayloadWritten => 1,
        OplogState::LexicalIndexed => 2,
        OplogState::VectorIndexed => 3,
        OplogState::LexicalCommitted => 4,
        OplogState::VectorPersisted => 5,
        OplogState::ManifestPublished => 6,
        OplogState::SnapshotPublished => 7,
        OplogState::Committed | OplogState::RolledBack => 8,
    }
}
