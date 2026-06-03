//! Shared JSON metadata helpers.

use serde_json::Value;

/// Resolve a dot-separated metadata path.
pub(crate) fn get_path<'a>(value: &'a Value, path: &str) -> Option<&'a Value> {
    let mut current = value;
    for part in path.strip_prefix("metadata.").unwrap_or(path).split('.') {
        match current {
            Value::Object(map) => current = map.get(part)?,
            _ => return None,
        }
    }
    Some(current)
}
