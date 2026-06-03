//! Tantivy-backed lexical index implementation.

use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tantivy::collector::TopDocs;
use tantivy::query::{QueryParser, TermQuery};
use tantivy::schema::{
    FAST, Field, INDEXED, IndexRecordOption, STORED, STRING, Schema, TEXT, TantivyDocument, Term, Value as TantivyValue,
};
use tantivy::{Index, IndexReader, IndexWriter, ReloadPolicy, Searcher};

use super::error::{LexicalError, LexicalResult as Result};
use super::types::LexicalHit;
use crate::collection::{CollectionConfig, MetadataFieldKind};
use crate::metadata::get_path;
use crate::store::DocumentId;
use crate::store::DocumentRecord;

#[derive(Clone)]
struct LexicalFields {
    id: Field,
    doc_id: Field,
    title: Field,
    body: Field,
    source_path: Field,
    updated_at_ms: Field,
    metadata: BTreeMap<String, MetadataField>,
}

#[derive(Clone)]
struct MetadataField {
    path: String,
    field: Field,
    kind: MetadataFieldKind,
}

/// Collection-level Tantivy index.
pub struct LexicalIndex {
    path: PathBuf,
    index: Index,
    reader: IndexReader,
    writer: Mutex<IndexWriter>,
    fields: LexicalFields,
}

impl LexicalIndex {
    /// Create a fresh index by removing any existing Tantivy directory.
    pub fn create_fresh(path: impl AsRef<Path>, config: &CollectionConfig) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if path.exists() {
            fs::remove_dir_all(&path)?;
        }
        fs::create_dir_all(&path)?;
        let (schema, fields) = build_schema(config);
        let index = Index::create_in_dir(&path, schema)?;
        let reader = index.reader_builder().reload_policy(ReloadPolicy::Manual).try_into()?;
        let writer = index.writer(64 * 1024 * 1024)?;
        Ok(Self {
            path,
            index,
            reader,
            writer: Mutex::new(writer),
            fields,
        })
    }

    /// Index path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Rebuild the index from source-of-truth chunks.
    pub fn rebuild(&self, docs: &[DocumentRecord]) -> Result<()> {
        let mut writer = self.writer.lock().map_err(lock_error)?;
        writer.delete_all_documents()?;
        for doc in docs {
            writer.add_document(self.to_tantivy_document(doc)?)?;
        }
        writer.commit()?;
        self.reader.reload()?;
        Ok(())
    }

    /// Apply put/update chunk changes and commit.
    pub fn apply_chunks(&self, old_docs: &[DocumentRecord], new_docs: &[DocumentRecord]) -> Result<()> {
        let mut writer = self.writer.lock().map_err(lock_error)?;
        for doc in old_docs {
            writer.delete_term(Term::from_field_u64(self.fields.id, doc.id));
        }
        for doc in new_docs {
            writer.delete_term(Term::from_field_u64(self.fields.id, doc.id));
            writer.add_document(self.to_tantivy_document(doc)?)?;
        }
        writer.commit()?;
        self.reader.reload()?;
        Ok(())
    }

    /// Apply deletes and commit.
    pub fn delete_chunks(&self, docs: &[DocumentRecord]) -> Result<()> {
        let mut writer = self.writer.lock().map_err(lock_error)?;
        for doc in docs {
            writer.delete_term(Term::from_field_u64(self.fields.id, doc.id));
        }
        writer.commit()?;
        self.reader.reload()?;
        Ok(())
    }

    /// Return a pinned searcher for the current manually reloaded generation.
    pub fn snapshot(&self) -> LexicalSnapshot {
        LexicalSnapshot {
            searcher: self.reader.searcher(),
            index: self.index.clone(),
            fields: Arc::new(self.fields.clone()),
        }
    }

    fn to_tantivy_document(&self, record: &DocumentRecord) -> Result<TantivyDocument> {
        let mut output = TantivyDocument::default();
        output.add_u64(self.fields.id, record.id);
        output.add_text(self.fields.doc_id, &record.doc_id);
        if let Some(title) = &record.title {
            output.add_text(self.fields.title, title);
        }
        output.add_text(self.fields.body, &record.text);
        if let Some(path) = &record.source_path {
            output.add_text(self.fields.source_path, path);
        }
        output.add_u64(self.fields.updated_at_ms, record.updated_at_ms);

        let metadata = Value::from(record.metadata.clone());
        for field in self.fields.metadata.values() {
            let Some(value) = get_path(&metadata, &field.path) else {
                continue;
            };
            add_metadata_value(&mut output, field, value)?;
        }
        Ok(output)
    }
}

/// Pinned lexical searcher embedded in a Engo search snapshot.
#[derive(Clone)]
pub struct LexicalSnapshot {
    searcher: Searcher,
    index: Index,
    fields: Arc<LexicalFields>,
}

impl LexicalSnapshot {
    /// Search text over title/body.
    pub fn search(&self, text: &str, limit: usize) -> Result<Vec<LexicalHit>> {
        if text.trim().is_empty() || limit == 0 {
            return Ok(Vec::new());
        }
        let parser = QueryParser::for_index(&self.index, vec![self.fields.title, self.fields.body]);
        let query = parser.parse_query(text)?;
        let top_docs = self
            .searcher
            .search(&query, &TopDocs::with_limit(limit).order_by_score())?;
        self.hits_from_docs(top_docs)
    }

    /// Search for exact document/row IDs. Used for tests and recovery checks.
    pub fn get_chunk(&self, id: DocumentId) -> Result<Option<DocumentId>> {
        let query = TermQuery::new(
            Term::from_field_u64(self.fields.id, id.0),
            IndexRecordOption::Basic,
        );
        let docs = self.searcher.search(&query, &TopDocs::with_limit(1).order_by_score())?;
        Ok(self.hits_from_docs(docs)?.first().map(|hit| hit.id))
    }

    fn hits_from_docs(&self, top_docs: Vec<(tantivy::Score, tantivy::DocAddress)>) -> Result<Vec<LexicalHit>> {
        let mut hits = Vec::with_capacity(top_docs.len());
        for (idx, (score, address)) in top_docs.into_iter().enumerate() {
            let stored = self.searcher.doc::<TantivyDocument>(address)?;
            let id = extract_u64(&stored, self.fields.id)
                .ok_or_else(|| LexicalError::recovery("lexical hit missing id"))?;
            hits.push(LexicalHit {
                id: DocumentId(id),
                score,
                rank: idx + 1,
            });
        }
        Ok(hits)
    }
}

fn build_schema(config: &CollectionConfig) -> (Schema, LexicalFields) {
    let mut builder = Schema::builder();
    let id = builder.add_u64_field("id", INDEXED | STORED | FAST);
    let doc_id = builder.add_text_field("doc_id", STRING | STORED);
    let title = builder.add_text_field("title", TEXT | STORED);
    let body = builder.add_text_field("body", TEXT | STORED);
    let source_path = builder.add_text_field("source_path", STRING | STORED);
    let updated_at_ms = builder.add_u64_field("updated_at_ms", INDEXED | STORED | FAST);

    let mut metadata = BTreeMap::new();
    for cfg in &config.indexed_fields {
        let field_name = format!("metadata_{}", sanitize_field_name(&cfg.name));
        let field = match cfg.kind {
            MetadataFieldKind::String | MetadataFieldKind::Facet => {
                builder.add_text_field(&field_name, STRING | STORED)
            }
            MetadataFieldKind::I64 => builder.add_i64_field(&field_name, INDEXED | STORED | FAST),
            MetadataFieldKind::U64 => builder.add_u64_field(&field_name, INDEXED | STORED | FAST),
            MetadataFieldKind::F64 => builder.add_f64_field(&field_name, INDEXED | STORED | FAST),
            MetadataFieldKind::Bool => builder.add_bool_field(&field_name, INDEXED | STORED | FAST),
        };
        metadata.insert(
            cfg.name.clone(),
            MetadataField {
                path: cfg.path.clone(),
                field,
                kind: cfg.kind,
            },
        );
    }

    let schema = builder.build();
    (
        schema,
        LexicalFields {
            id,
            doc_id,
            title,
            body,
            source_path,
            updated_at_ms,
            metadata,
        },
    )
}

fn sanitize_field_name(name: &str) -> String {
    name.chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

fn add_metadata_value(output: &mut TantivyDocument, field: &MetadataField, value: &Value) -> Result<()> {
    match value {
        Value::Null => Ok(()),
        Value::Array(values) => {
            for value in values {
                add_metadata_value(output, field, value)?;
            }
            Ok(())
        }
        Value::String(value) if matches!(field.kind, MetadataFieldKind::String | MetadataFieldKind::Facet) => {
            output.add_text(field.field, value);
            Ok(())
        }
        Value::Bool(value) if field.kind == MetadataFieldKind::Bool => {
            output.add_bool(field.field, *value);
            Ok(())
        }
        Value::Number(value) => match field.kind {
            MetadataFieldKind::I64 => value
                .as_i64()
                .map(|parsed| output.add_i64(field.field, parsed))
                .ok_or_else(|| LexicalError::invalid(format!("metadata {} is not i64", field.path))),
            MetadataFieldKind::U64 => value
                .as_u64()
                .map(|parsed| output.add_u64(field.field, parsed))
                .ok_or_else(|| LexicalError::invalid(format!("metadata {} is not u64", field.path))),
            MetadataFieldKind::F64 => value
                .as_f64()
                .filter(|parsed| parsed.is_finite())
                .map(|parsed| output.add_f64(field.field, parsed))
                .ok_or_else(|| LexicalError::invalid(format!("metadata {} is not finite f64", field.path))),
            _ => Err(LexicalError::invalid(format!(
                "metadata {} has incompatible numeric value",
                field.path
            ))),
        },
        _ => Err(LexicalError::invalid(format!(
            "metadata {} has incompatible value for {:?}",
            field.path, field.kind
        ))),
    }
}

fn extract_u64(document: &TantivyDocument, field: Field) -> Option<u64> {
    document.get_first(field).and_then(|value| value.as_u64())
}

fn lock_error<T>(_err: T) -> LexicalError {
    LexicalError::recovery("lexical writer lock poisoned")
}
