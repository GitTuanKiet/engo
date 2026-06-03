//! Metadata and built-in field filtering.

use std::cmp::Ordering;

use serde_json::Value;

use super::types::MetadataFilter;
use crate::metadata::get_path;
use crate::store::DocumentRecord;

pub(crate) fn matches_filters(record: &DocumentRecord, filters: &[MetadataFilter]) -> bool {
    filters.iter().all(|filter| matches_filter(record, filter))
}

fn matches_filter(record: &DocumentRecord, filter: &MetadataFilter) -> bool {
    match filter {
        MetadataFilter::Eq { field, value } => {
            value_for_field(record, field).is_some_and(|actual| value_eq(actual, value))
        }
        MetadataFilter::In { field, values } => value_for_field(record, field)
            .is_some_and(|actual| values.iter().any(|expected| value_eq(actual.clone(), expected))),
        MetadataFilter::Range { field, gte, lte } => value_for_field(record, field).is_some_and(|actual| {
            gte.as_ref().map_or(true, |min| {
                value_cmp(actual.clone(), min).is_some_and(|ord| ord != Ordering::Less)
            }) && lte.as_ref().map_or(true, |max| {
                value_cmp(actual, max).is_some_and(|ord| ord != Ordering::Greater)
            })
        }),
        MetadataFilter::And { clauses } => clauses.iter().all(|clause| matches_filter(record, clause)),
        MetadataFilter::Or { clauses } => clauses.iter().any(|clause| matches_filter(record, clause)),
        MetadataFilter::Not { clause } => !matches_filter(record, clause),
    }
}

fn value_for_field(record: &DocumentRecord, field: &str) -> Option<Value> {
    match field {
        "id" => Some(Value::Number(record.id.into())),
        "doc_id" => Some(Value::String(record.doc_id.clone())),
        "chunk_no" => Some(Value::Number(u64::from(record.chunk_no).into())),
        "source_path" => record.source_path.clone().map(Value::String),
        _ => {
            let metadata = Value::from(record.metadata.clone());
            get_path(&metadata, field).cloned()
        }
    }
}

fn value_eq(actual: Value, expected: &Value) -> bool {
    match (&actual, expected) {
        (Value::Number(a), Value::Number(b)) => a.as_f64() == b.as_f64(),
        _ => &actual == expected,
    }
}

fn value_cmp(actual: Value, expected: &Value) -> Option<Ordering> {
    match (&actual, expected) {
        (Value::Number(a), Value::Number(b)) => a.as_f64()?.partial_cmp(&b.as_f64()?),
        (Value::String(a), Value::String(b)) => Some(a.cmp(b)),
        _ => None,
    }
}
