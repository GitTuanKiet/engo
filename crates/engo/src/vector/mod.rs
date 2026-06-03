//! turbovec vector index with sealed shards and a searchable mutable segment.

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use turbovec::IdMapIndex;

use crate::collection::manifest::{VectorShardManifest, VectorShardState};
use crate::store::{DocumentId, DocumentRecord, Revision, VectorShardId};

mod error;
pub use error::{VectorError, VectorResult};

/// Vector search hit.
#[derive(Clone, Debug, PartialEq)]
pub struct VectorHit {
    /// Matched document/row ID.
    pub doc_id: DocumentId,
    /// Vector score from turbovec.
    pub score: f32,
    /// One-based rank.
    pub rank: usize,
}

/// Immutable vector shard reader published into search snapshots.
#[derive(Clone)]
pub struct PublishedVectorShard {
    /// Shard manifest.
    pub manifest: VectorShardManifest,
    reader: Arc<IdMapIndex>,
}

/// Vector index for a collection.
pub struct VectorIndex {
    collection_dir: PathBuf,
    dim: usize,
    bit_width: usize,
    state: RwLock<VectorIndexState>,
}

#[derive(Clone)]
struct MutableVectorSegment {
    shard_id: VectorShardId,
    chunks: Vec<MutableVectorChunk>,
}

#[derive(Clone)]
struct MutableVectorChunk {
    /// Indexed document/row ID.
    doc_id: DocumentId,
    vector: Vec<f32>,
}

struct VectorIndexState {
    sealed: Vec<PublishedVectorShard>,
    active: MutableVectorSegment,
    current_readers: Vec<PublishedVectorShard>,
    next_shard_id: u32,
}

impl VectorIndex {
    /// Create a vector index rooted at a collection directory.
    pub fn create_fresh(collection_dir: impl AsRef<Path>, dim: usize, bit_width: usize) -> VectorResult<Self> {
        let collection_dir = collection_dir.as_ref().to_path_buf();
        fs::create_dir_all(collection_dir.join("vector/shards"))?;
        Ok(Self {
            collection_dir,
            dim,
            bit_width,
            state: RwLock::new(VectorIndexState::new()),
        })
    }

    /// Rebuild shard state from source-of-truth chunks.
    pub fn rebuild_shards(
        &self,
        chunks: &[DocumentRecord],
        revision: Revision,
        now_ms: u64,
        max_vectors_per_shard: usize,
    ) -> VectorResult<Vec<PublishedVectorShard>> {
        let max_vectors_per_shard = max_vectors_per_shard.max(1);
        let mut sealed = Vec::new();
        let mut active = MutableVectorSegment {
            shard_id: VectorShardId(1),
            chunks: Vec::new(),
        };
        let mut next_shard_id = 1_u32;

        for chunk_group in chunks.chunks(max_vectors_per_shard) {
            let shard_id = VectorShardId(next_shard_id);
            advance_shard_id(&mut next_shard_id)?;
            if chunk_group.len() == max_vectors_per_shard {
                let mut index = IdMapIndex::new(self.dim, self.bit_width)?;
                add_chunks_to_index(&mut index, self.dim, chunk_group)?;
                sealed.push(self.publish_index(shard_id, &index, revision, now_ms)?);
            } else {
                active = MutableVectorSegment {
                    shard_id,
                    chunks: chunk_group.iter().map(MutableVectorChunk::from).collect(),
                };
            }
        }

        if chunks.is_empty() || chunks.len() % max_vectors_per_shard == 0 {
            active = MutableVectorSegment {
                shard_id: VectorShardId(next_shard_id),
                chunks: Vec::new(),
            };
            advance_shard_id(&mut next_shard_id)?;
        }

        let current_readers = self.current_readers(&sealed, &active, revision, now_ms)?;
        let mut state = self.state.write().map_err(lock_error)?;
        *state = VectorIndexState {
            sealed,
            active,
            current_readers,
            next_shard_id,
        };
        Ok(state.current_readers.clone())
    }

    /// Append new vectors to the active segment and remove replaced active vectors.
    pub fn apply_put(
        &self,
        old_chunks: &[DocumentRecord],
        new_chunks: &[DocumentRecord],
        revision: Revision,
        now_ms: u64,
        max_active_chunks: usize,
    ) -> VectorResult<Vec<PublishedVectorShard>> {
        let max_active_chunks = max_active_chunks.max(1);
        let mut state = self.state.write().map_err(lock_error)?;
        remove_from_active(&mut state.active, old_chunks.iter().map(DocumentRecord::document_id));

        for chunk in new_chunks {
            validate_chunk_vector(self.dim, chunk)?;
            state.active.chunks.push(MutableVectorChunk::from(chunk));
            if state.active.chunks.len() >= max_active_chunks {
                self.seal_active_locked(&mut state, revision, now_ms)?;
            }
        }

        state.current_readers = self.current_readers(&state.sealed, &state.active, revision, now_ms)?;
        Ok(state.current_readers.clone())
    }

    /// Remove deleted rows from the active mutable segment.
    pub fn apply_delete(
        &self,
        deleted_chunks: &[DocumentRecord],
        revision: Revision,
        now_ms: u64,
    ) -> VectorResult<Vec<PublishedVectorShard>> {
        let mut state = self.state.write().map_err(lock_error)?;
        remove_from_active(
            &mut state.active,
            deleted_chunks.iter().map(DocumentRecord::document_id),
        );
        state.current_readers = self.current_readers(&state.sealed, &state.active, revision, now_ms)?;
        Ok(state.current_readers.clone())
    }

    /// Return the current immutable shard readers.
    pub fn published_shards(&self) -> VectorResult<Vec<PublishedVectorShard>> {
        Ok(self.state.read().map_err(lock_error)?.current_readers.clone())
    }

    /// Return the current active mutable shard ID.
    pub fn active_shard_id(&self) -> VectorResult<VectorShardId> {
        Ok(self.state.read().map_err(lock_error)?.active.shard_id)
    }

    /// Number of sealed disk shards currently retained by this index.
    pub fn sealed_shard_count(&self) -> VectorResult<usize> {
        Ok(self.state.read().map_err(lock_error)?.sealed.len())
    }

    fn publish_index(
        &self,
        shard_id: VectorShardId,
        index: &IdMapIndex,
        revision: Revision,
        now_ms: u64,
    ) -> VectorResult<PublishedVectorShard> {
        let shard_dir = self.collection_dir.join(format!("vector/shards/{}", shard_id.0));
        fs::create_dir_all(&shard_dir)?;
        let index_path = shard_dir.join("index.tvim");
        let vector_count = index.len();
        write_index_atomic(index, &index_path)?;
        let loaded = IdMapIndex::load(&index_path)?;
        loaded.prepare();
        let manifest = VectorShardManifest {
            shard_id,
            state: VectorShardState::Published,
            revision,
            index_path: PathBuf::from(format!("vector/shards/{}/index.tvim", shard_id.0)),
            vector_count,
            updated_at_ms: now_ms,
        };
        crate::collection::manifest::write_json_atomic(&shard_dir.join("shard_manifest.json"), &manifest)
            .map_err(|e| VectorError::recovery(e.to_string()))?;
        Ok(PublishedVectorShard {
            manifest,
            reader: Arc::new(loaded),
        })
    }

    fn current_readers(
        &self,
        sealed: &[PublishedVectorShard],
        active: &MutableVectorSegment,
        revision: Revision,
        now_ms: u64,
    ) -> VectorResult<Vec<PublishedVectorShard>> {
        let mut current = sealed.to_vec();
        if !active.chunks.is_empty() || current.is_empty() {
            current.push(self.build_active_reader(active, revision, now_ms)?);
        }
        Ok(current)
    }

    fn build_active_reader(
        &self,
        active: &MutableVectorSegment,
        revision: Revision,
        now_ms: u64,
    ) -> VectorResult<PublishedVectorShard> {
        let mut index = IdMapIndex::new(self.dim, self.bit_width)?;
        add_mutable_chunks_to_index(&mut index, self.dim, &active.chunks)?;
        index.prepare();
        Ok(PublishedVectorShard {
            manifest: VectorShardManifest {
                shard_id: active.shard_id,
                state: VectorShardState::Building,
                revision,
                index_path: PathBuf::from(format!("vector/shards/{}/active-ram", active.shard_id.0)),
                vector_count: index.len(),
                updated_at_ms: now_ms,
            },
            reader: Arc::new(index),
        })
    }

    fn seal_active_locked(&self, state: &mut VectorIndexState, revision: Revision, now_ms: u64) -> VectorResult<()> {
        if state.active.chunks.is_empty() {
            return Ok(());
        }
        let mut index = IdMapIndex::new(self.dim, self.bit_width)?;
        add_mutable_chunks_to_index(&mut index, self.dim, &state.active.chunks)?;
        state
            .sealed
            .push(self.publish_index(state.active.shard_id, &index, revision, now_ms)?);
        state.active = MutableVectorSegment {
            shard_id: VectorShardId(state.next_shard_id),
            chunks: Vec::new(),
        };
        advance_shard_id(&mut state.next_shard_id)?;
        Ok(())
    }
}

impl VectorIndexState {
    fn new() -> Self {
        Self {
            sealed: Vec::new(),
            active: MutableVectorSegment {
                shard_id: VectorShardId(1),
                chunks: Vec::new(),
            },
            current_readers: Vec::new(),
            next_shard_id: 2,
        }
    }
}

impl From<&DocumentRecord> for MutableVectorChunk {
    fn from(chunk: &DocumentRecord) -> Self {
        Self {
            doc_id: chunk.document_id(),
            vector: chunk.vector.clone(),
        }
    }
}

impl PublishedVectorShard {
    /// Search this shard.
    pub fn search(&self, query_vector: &[f32], limit: usize) -> Vec<VectorHit> {
        if limit == 0 || self.reader.is_empty() {
            return Vec::new();
        }
        let (scores, ids) = self.reader.search(query_vector, limit);
        ids.into_iter()
            .zip(scores)
            .enumerate()
            .map(|(idx, (id, score))| VectorHit {
                doc_id: DocumentId(id),
                score,
                rank: idx + 1,
            })
            .collect()
    }

    /// Search with a document/row allowlist. Empty and unknown IDs are normalized to empty results.
    pub fn search_with_allowlist(
        &self,
        query_vector: &[f32],
        limit: usize,
        allowlist: &[DocumentId],
    ) -> Vec<VectorHit> {
        if limit == 0 || self.reader.is_empty() || allowlist.is_empty() {
            return Vec::new();
        }
        let filtered = allowlist
            .iter()
            .map(|id| id.0)
            .filter(|id| self.reader.contains(*id))
            .collect::<Vec<_>>();
        if filtered.is_empty() {
            return Vec::new();
        }
        let (scores, ids) = self.reader.search_with_allowlist(query_vector, limit, Some(&filtered));
        ids.into_iter()
            .zip(scores)
            .enumerate()
            .map(|(idx, (id, score))| VectorHit {
                doc_id: DocumentId(id),
                score,
                rank: idx + 1,
            })
            .collect()
    }
}

fn add_chunks_to_index(index: &mut IdMapIndex, dim: usize, chunks: &[DocumentRecord]) -> VectorResult<()> {
    if chunks.is_empty() {
        return Ok(());
    }
    let mut vectors = Vec::with_capacity(chunks.len() * dim);
    let mut ids = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        validate_chunk_vector(dim, chunk)?;
        vectors.extend_from_slice(&chunk.vector);
        ids.push(chunk.id);
    }
    index.add_with_ids_2d(&vectors, dim, &ids)?;
    Ok(())
}

fn add_mutable_chunks_to_index(index: &mut IdMapIndex, dim: usize, chunks: &[MutableVectorChunk]) -> VectorResult<()> {
    if chunks.is_empty() {
        return Ok(());
    }
    let mut vectors = Vec::with_capacity(chunks.len() * dim);
    let mut ids = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if chunk.vector.len() != dim {
            return Err(VectorError::invalid(format!(
                "chunk {} vector dimension mismatch: expected {}, got {}",
                chunk.doc_id.0,
                dim,
                chunk.vector.len()
            )));
        }
        vectors.extend_from_slice(&chunk.vector);
        ids.push(chunk.doc_id.0);
    }
    index.add_with_ids_2d(&vectors, dim, &ids)?;
    Ok(())
}

fn remove_from_active(active: &mut MutableVectorSegment, ids: impl Iterator<Item = DocumentId>) {
    for doc_id in ids {
        active.chunks.retain(|chunk| chunk.doc_id != doc_id);
    }
}

fn validate_chunk_vector(dim: usize, chunk: &DocumentRecord) -> VectorResult<()> {
    if chunk.vector.len() != dim {
        return Err(VectorError::invalid(format!(
            "chunk {} vector dimension mismatch: expected {}, got {}",
            chunk.id,
            dim,
            chunk.vector.len()
        )));
    }
    Ok(())
}

fn advance_shard_id(next_shard_id: &mut u32) -> VectorResult<()> {
    *next_shard_id = next_shard_id
        .checked_add(1)
        .ok_or_else(|| VectorError::invalid("vector shard id space exhausted"))?;
    Ok(())
}

fn write_index_atomic(index: &IdMapIndex, path: &Path) -> VectorResult<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tvim.tmp");
    index.write(&tmp)?;
    {
        let file = File::open(&tmp)?;
        file.sync_all()?;
    }
    fs::rename(&tmp, path)?;
    if let Some(parent) = path.parent() {
        if let Ok(dir) = File::open(parent) {
            let _ = dir.sync_all();
        }
    }
    Ok(())
}

fn lock_error<T>(_err: T) -> VectorError {
    VectorError::recovery("vector shard lock poisoned")
}
