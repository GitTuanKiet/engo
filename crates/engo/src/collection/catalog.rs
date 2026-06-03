//! Collection catalog persisted in a JSON file with lock-file process synchronization.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::collection::error::{CollectionError, CollectionResult};
use crate::store::CollectionId;

/// Catalog record for one collection.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CatalogRecord {
    /// Collection ID.
    pub id: CollectionId,
    /// Collection name.
    pub name: String,
    /// Relative collection directory.
    pub path: PathBuf,
    /// True when dropped and hidden from search.
    pub dropped: bool,
}

#[derive(Serialize, Deserialize, Default, Clone)]
struct CatalogData {
    next_collection_id: u32,
    records: Vec<CatalogRecord>,
}

/// Collection catalog.
pub struct CollectionCatalog {
    path: PathBuf,
    _lock_file: File,
    data: Mutex<CatalogData>,
}

impl CollectionCatalog {
    /// Open or create a catalog at `path`.
    pub fn open(path: PathBuf) -> CollectionResult<Self> {
        fs::create_dir_all(&path)?;

        let lock_path = path.join("catalog.lock");
        let lock_file = File::create(&lock_path)?;
        lock_file_inner(&lock_file).map_err(|e| CollectionError::conflict(format!("failed to lock catalog: {e}")))?;

        let json_path = path.join("catalog.json");
        let data = if json_path.exists() {
            let mut file = File::open(&json_path)?;
            let mut content = String::new();
            file.read_to_string(&mut content)?;
            serde_json::from_str(&content)?
        } else {
            CatalogData {
                next_collection_id: 1,
                records: Vec::new(),
            }
        };

        Ok(Self {
            path,
            _lock_file: lock_file,
            data: Mutex::new(data),
        })
    }

    /// List non-dropped collections.
    pub fn list(&self) -> CollectionResult<Vec<CatalogRecord>> {
        let data = self.data.lock().unwrap();
        let out = data.records.iter().filter(|r| !r.dropped).cloned().collect();
        Ok(out)
    }

    /// Get a record by ID.
    pub fn get(&self, id: CollectionId) -> CollectionResult<Option<CatalogRecord>> {
        let data = self.data.lock().unwrap();
        let record = data.records.iter().find(|r| r.id == id).cloned();
        Ok(record)
    }

    /// Get a record by name.
    pub fn get_by_name(&self, name: &str) -> CollectionResult<Option<CatalogRecord>> {
        let data = self.data.lock().unwrap();
        let record = data.records.iter().find(|r| r.name == name && !r.dropped).cloned();
        Ok(record)
    }

    /// Insert a collection record and allocate an ID.
    pub fn insert(&self, name: &str) -> CollectionResult<CatalogRecord> {
        let mut data = self.data.lock().unwrap();
        if data.records.iter().any(|r| r.name == name && !r.dropped) {
            return Err(CollectionError::conflict(format!("collection already exists: {name}")));
        }
        let id = data.next_collection_id;
        data.next_collection_id = data
            .next_collection_id
            .checked_add(1)
            .ok_or_else(|| CollectionError::conflict("collection id space exhausted"))?;

        let path = if name == "default" {
            PathBuf::new()
        } else {
            PathBuf::from(format!("collections/{id}"))
        };

        let record = CatalogRecord {
            id: CollectionId(id),
            name: name.to_owned(),
            path,
            dropped: false,
        };

        data.records.push(record.clone());
        self.save(&data)?;

        Ok(record)
    }

    /// Mark a collection as dropped.
    pub fn mark_dropped(&self, id: CollectionId) -> CollectionResult<()> {
        let mut data = self.data.lock().unwrap();
        let Some(idx) = data.records.iter().position(|r| r.id == id) else {
            return Err(CollectionError::not_found(format!("collection {}", id.0)));
        };
        data.records[idx].dropped = true;
        self.save(&data)?;
        Ok(())
    }

    fn save(&self, data: &CatalogData) -> CollectionResult<()> {
        let json_path = self.path.join("catalog.json");
        let tmp_path = self.path.join("catalog.json.tmp");
        let bytes = serde_json::to_vec_pretty(data)?;
        {
            let mut file = File::create(&tmp_path)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&tmp_path, &json_path)?;
        Ok(())
    }
}

#[cfg(target_family = "unix")]
fn lock_file_inner(file: &File) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    let fd = file.as_raw_fd();
    let res = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
    if res != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(target_family = "unix"))]
fn lock_file_inner(_file: &File) -> std::io::Result<()> {
    Ok(())
}
