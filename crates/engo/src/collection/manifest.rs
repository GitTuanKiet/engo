//! Durable collection and vector-shard manifests.

use std::fs::{self, File};
use std::io::Write as _;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::collection::CollectionConfig;
use crate::collection::error::CollectionResult as Result;
use crate::store::{CollectionId, Revision, VectorShardId};

/// Manifest describing one collection revision and its published resources.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollectionManifest {
    /// Manifest schema version.
    pub version: u32,
    /// Collection ID.
    pub collection_id: CollectionId,
    /// Collection name.
    pub name: String,
    /// Current visible collection revision.
    pub revision: Revision,
    /// User configuration.
    pub config: CollectionConfig,
    /// Published vector shard IDs.
    pub published_shards: Vec<VectorShardId>,
    /// Active shard ID.
    pub active_shard: VectorShardId,
    /// Retired shard IDs retained for old snapshots.
    pub retired_shards: Vec<VectorShardId>,
    /// Created timestamp in milliseconds since epoch.
    pub created_at_ms: u64,
    /// Updated timestamp in milliseconds since epoch.
    pub updated_at_ms: u64,
}

impl CollectionManifest {
    /// Build an initial manifest.
    pub fn initial(collection_id: CollectionId, config: CollectionConfig, now_ms: u64) -> Self {
        Self {
            version: 1,
            collection_id,
            name: config.name.clone(),
            revision: Revision(0),
            config,
            published_shards: vec![VectorShardId(1)],
            active_shard: VectorShardId(1),
            retired_shards: Vec::new(),
            created_at_ms: now_ms,
            updated_at_ms: now_ms,
        }
    }

    /// Return this manifest with a newer revision.
    pub fn with_revision(mut self, revision: Revision, now_ms: u64) -> Self {
        self.revision = revision;
        self.updated_at_ms = now_ms;
        self
    }
}

/// Vector shard state.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum VectorShardState {
    /// Mutable shard under construction.
    Building,
    /// Immutable shard published to search snapshots.
    Published,
    /// Shard is being compacted into another shard.
    Compacting,
    /// Shard is no longer in the current manifest but may be retained.
    Retired,
}

/// Durable manifest for one vector shard.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VectorShardManifest {
    /// Shard ID.
    pub shard_id: VectorShardId,
    /// Shard state.
    pub state: VectorShardState,
    /// Collection revision this shard was last published for.
    pub revision: Revision,
    /// Relative index path from the collection directory.
    pub index_path: PathBuf,
    /// Number of vectors in the shard.
    pub vector_count: usize,
    /// Updated timestamp in milliseconds since epoch.
    pub updated_at_ms: u64,
}

impl VectorShardManifest {
    /// Create a new published shard manifest.
    pub fn published(shard_id: VectorShardId, revision: Revision, vector_count: usize, now_ms: u64) -> Self {
        Self {
            shard_id,
            state: VectorShardState::Published,
            revision,
            index_path: PathBuf::from(format!("vector/shards/{}/index.tvim", shard_id.0)),
            vector_count,
            updated_at_ms: now_ms,
        }
    }
}

/// Read a JSON manifest.
pub fn read_json<T>(path: &Path) -> Result<T>
where
    T: for<'de> Deserialize<'de>,
{
    let bytes = fs::read(path)?;
    Ok(serde_json::from_slice(&bytes)?)
}

/// Atomically write a JSON file using same-directory rename and parent fsync.
pub fn write_json_atomic<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("tmp");
    let bytes = serde_json::to_vec_pretty(value)?;
    {
        let mut file = File::create(&tmp)?;
        file.write_all(&bytes)?;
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
