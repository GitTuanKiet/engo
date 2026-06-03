//! Python bindings for engo.

#![allow(
    clippy::cast_possible_truncation,
    clippy::missing_const_for_fn,
    clippy::must_use_candidate,
    clippy::needless_pass_by_value,
    clippy::option_if_let_else,
    clippy::too_many_arguments,
    clippy::unnecessary_wraps,
    deprecated,
    unsafe_op_in_unsafe_fn
)]

use std::cell::{Ref, RefCell};
use std::collections::BTreeMap;

use pyo3::{
    exceptions::{PyKeyError, PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyModule, PyString, PyTuple, PyType},
};
use serde_json::{Map, Number, Value};
use engo::{
    CollectionConfig, CollectionId, HybridSearchRequest, IndexedFieldConfig, InputChunk, MetadataFieldKind,
    MetadataFilter, PutDocumentRequest, SearchFilters, SearchMode, EngoEngine, WriteAckLevel,
};

#[pyclass(name = "EngoEngine", unsendable)]
struct PyEngoEngine {
    inner: RefCell<EngoEngine>,
    collection: CollectionId,
}

#[pymethods]
impl PyEngoEngine {
    #[classmethod]
    #[pyo3(signature = (path, *, dim = 1536, bit_width = 4, indexed_fields = None, name = "default"))]
    fn create(
        _cls: &Bound<'_, PyType>,
        path: String,
        dim: usize,
        bit_width: usize,
        indexed_fields: Option<&Bound<'_, PyAny>>,
        name: &str,
    ) -> PyResult<Self> {
        let engine = EngoEngine::open(path).map_err(py_engine_error)?;
        let mut config = CollectionConfig::new(name, dim);
        config.bit_width = bit_width;
        if let Some(fields) = indexed_fields {
            config.indexed_fields = parse_indexed_fields(fields)?;
        }
        let collection = engine.create_collection(config).map_err(py_engine_error)?;
        Ok(Self {
            inner: RefCell::new(engine),
            collection,
        })
    }

    #[classmethod]
    #[pyo3(signature = (path, *, collection_id = 1))]
    fn open(_cls: &Bound<'_, PyType>, path: String, collection_id: u64) -> PyResult<Self> {
        let engine = EngoEngine::open(path).map_err(py_engine_error)?;
        Ok(Self {
            inner: RefCell::new(engine),
            collection: collection_id_from_u64(collection_id)?,
        })
    }

    fn add_chunks(
        &self,
        _docs: &Bound<'_, PyAny>,
        chunks: &Bound<'_, PyAny>,
        embeddings: Vec<Vec<f32>>,
    ) -> PyResult<Vec<u64>> {
        let chunks = parse_chunks(chunks, embeddings)?;
        let mut grouped: BTreeMap<String, Vec<InputChunk>> = BTreeMap::new();
        for (external_id, chunk) in chunks {
            grouped.entry(external_id).or_default().push(chunk);
        }
        let mut ids = Vec::new();
        for (external_id, chunks) in grouped {
            let request = PutDocumentRequest {
                collection: self.collection,
                external_id,
                title: None,
                metadata: Value::Object(Map::new()),
                chunks,
                expected_revision: None,
                ack: WriteAckLevel::Searchable,
            };
            let ack = self.engine()?.put_document(request).map_err(py_engine_error)?;
            ids.push(ack.revision.0);
        }
        Ok(ids)
    }

    #[pyo3(signature = (query_vector, k, filter = None))]
    fn vector_search(
        &self,
        py: Python<'_>,
        query_vector: Vec<f32>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let request = HybridSearchRequest {
            collection: self.collection,
            vector: Some(query_vector),
            text: None,
            limit: k,
            candidate_limit: None,
            mode: SearchMode::Vector,
            filters: parse_optional_filter(filter)?,
            collapse: engo::CollapseMode::None,
            explain: false,
        };
        let response = self.engine()?.search(request).map_err(py_engine_error)?;
        search_response_to_py(py, &response)
    }

    #[pyo3(signature = (query, k, filter = None))]
    fn lexical_search(
        &self,
        py: Python<'_>,
        query: String,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let request = HybridSearchRequest {
            collection: self.collection,
            vector: None,
            text: Some(query),
            limit: k,
            candidate_limit: None,
            mode: SearchMode::Lexical,
            filters: parse_optional_filter(filter)?,
            collapse: engo::CollapseMode::None,
            explain: false,
        };
        let response = self.engine()?.search(request).map_err(py_engine_error)?;
        search_response_to_py(py, &response)
    }

    #[pyo3(signature = (query, k, filter = None))]
    fn keyword_search(
        &self,
        py: Python<'_>,
        query: String,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.lexical_search(py, query, k, filter)
    }

    #[pyo3(signature = (*, vector = None, text = None, k = 10, filter = None, mode = None, candidate_k = None))]
    fn hybrid_search(
        &self,
        py: Python<'_>,
        vector: Option<Vec<f32>>,
        text: Option<String>,
        k: usize,
        filter: Option<&Bound<'_, PyAny>>,
        mode: Option<&str>,
        candidate_k: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let request = HybridSearchRequest {
            collection: self.collection,
            vector,
            text,
            limit: k,
            candidate_limit: candidate_k,
            mode: parse_mode(mode)?,
            filters: parse_optional_filter(filter)?,
            collapse: engo::CollapseMode::None,
            explain: false,
        };
        let response = self.engine()?.search(request).map_err(py_engine_error)?;
        search_response_to_py(py, &response)
    }

    fn delete_document(&self, external_id: String) -> PyResult<()> {
        self.engine()?
            .delete_document(self.collection, &external_id)
            .map(|_| ())
            .map_err(py_engine_error)
    }

    #[pyo3(signature = (collection_id = None))]
    fn checkpoint(&self, collection_id: Option<u64>) -> PyResult<u64> {
        let collection_id = match collection_id {
            Some(collection_id) => collection_id_from_u64(collection_id)?,
            None => self.collection,
        };
        self.engine()?
            .checkpoint(collection_id)
            .map(|revision| revision.0)
            .map_err(py_engine_error)
    }

    fn list_collections(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let list = PyList::empty(py);
        for record in self.engine()?.list_collections().map_err(py_engine_error)? {
            let dict = PyDict::new(py);
            dict.set_item("id", record.id.0)?;
            dict.set_item("name", record.name)?;
            dict.set_item("path", record.path.display().to_string())?;
            list.append(dict)?;
        }
        Ok(list.into_any().unbind())
    }

    fn collection_by_name(&self, name: String) -> PyResult<Option<u64>> {
        self.engine()?
            .collection_by_name(&name)
            .map(|record| record.map(|record| u64::from(record.id.0)))
            .map_err(py_engine_error)
    }

    fn drop_collection(&self, collection_id: u64) -> PyResult<()> {
        self.engine()?
            .drop_collection(collection_id_from_u64(collection_id)?)
            .map_err(py_engine_error)
    }

    #[getter]
    fn path(&self) -> PyResult<String> {
        Ok(self.engine()?.path().display().to_string())
    }

    fn __repr__(&self) -> PyResult<String> {
        Ok(format!(
            "EngoEngine(path='{}', collection_id={})",
            self.path()?,
            self.collection.0
        ))
    }
}

impl PyEngoEngine {
    fn engine(&self) -> PyResult<Ref<'_, EngoEngine>> {
        self.inner
            .try_borrow()
            .map_err(|_| PyRuntimeError::new_err("EngoEngine is already borrowed"))
    }
}

fn py_engine_error(error: engo::EngoError) -> PyErr {
    let (is_value_error, is_key_error, message) = find_error_kind(&error);
    if is_value_error {
        PyValueError::new_err(message)
    } else if is_key_error {
        PyKeyError::new_err(message)
    } else {
        PyRuntimeError::new_err(error.to_string())
    }
}

fn find_error_kind(error: &engo::EngoError) -> (bool, bool, String) {
    use engo::EngoError;
    use engo::collection::CollectionError;

    match error {
        EngoError::Collection(e) => match e {
            CollectionError::InvalidInput(msg) => (true, false, msg.clone()),
            CollectionError::Conflict(msg) => (true, false, msg.clone()),
            CollectionError::NotFound(msg) => (false, true, msg.clone()),
            CollectionError::Store(se) => find_store_error_kind(se),
            CollectionError::Lexical(le) => find_lexical_error_kind(le),
            CollectionError::Vector(ve) => find_vector_error_kind(ve),
            CollectionError::Embedding(ee) => find_embedding_error_kind(ee),
            CollectionError::Rerank(re) => find_rerank_error_kind(re),
            _ => (false, false, String::new()),
        },
        EngoError::Store(se) => find_store_error_kind(se),
        EngoError::Lexical(le) => find_lexical_error_kind(le),
        EngoError::Vector(ve) => find_vector_error_kind(ve),
        EngoError::Embedding(ee) => find_embedding_error_kind(ee),
        EngoError::Rerank(re) => find_rerank_error_kind(re),
        _ => (false, false, String::new()),
    }
}

fn find_store_error_kind(e: &engo::store::StoreError) -> (bool, bool, String) {
    use engo::store::StoreError;
    match e {
        StoreError::InvalidInput(msg) => (true, false, msg.clone()),
        StoreError::Conflict(msg) => (true, false, msg.clone()),
        StoreError::NotFound(msg) => (false, true, msg.clone()),
        _ => (false, false, String::new()),
    }
}

fn find_lexical_error_kind(e: &engo::lexical::LexicalError) -> (bool, bool, String) {
    use engo::lexical::LexicalError;
    match e {
        LexicalError::InvalidInput(msg) => (true, false, msg.clone()),
        _ => (false, false, String::new()),
    }
}

fn find_vector_error_kind(e: &engo::vector::VectorError) -> (bool, bool, String) {
    use engo::vector::VectorError;
    match e {
        VectorError::InvalidInput(msg) => (true, false, msg.clone()),
        _ => (false, false, String::new()),
    }
}

fn find_embedding_error_kind(e: &engo::embedding::EmbeddingError) -> (bool, bool, String) {
    use engo::embedding::EmbeddingError;
    match e {
        EmbeddingError::InvalidInput(msg) => (true, false, msg.clone()),
        _ => (false, false, String::new()),
    }
}

fn find_rerank_error_kind(e: &engo::rerank::RerankError) -> (bool, bool, String) {
    use engo::rerank::RerankError;
    match e {
        RerankError::InvalidInput(msg) => (true, false, msg.clone()),
        _ => (false, false, String::new()),
    }
}

fn collection_id_from_u64(value: u64) -> PyResult<CollectionId> {
    u32::try_from(value)
        .map(CollectionId)
        .map_err(|_| PyValueError::new_err(format!("collection_id {value} exceeds u32")))
}

fn parse_chunks(obj: &Bound<'_, PyAny>, embeddings: Vec<Vec<f32>>) -> PyResult<Vec<(String, InputChunk)>> {
    let values = py_sequence(obj, "chunks")?;
    if values.len() != embeddings.len() {
        return Err(PyValueError::new_err("chunks and embeddings length mismatch"));
    }
    values
        .into_iter()
        .zip(embeddings)
        .enumerate()
        .map(|(idx, (obj, vector))| parse_chunk(&obj, idx, vector))
        .collect()
}

fn parse_chunk(obj: &Bound<'_, PyAny>, idx: usize, vector: Vec<f32>) -> PyResult<(String, InputChunk)> {
    let dict = py_dict(obj, "chunk")?;
    let external_id = optional_string(dict, "doc_id")?.unwrap_or_else(|| "default".to_owned());
    let metadata = optional_json(dict, "metadata")?.unwrap_or_else(empty_json_object);
    let chunk_no = optional_u32(dict, "chunk_no")?.unwrap_or_else(|| u32::try_from(idx).unwrap_or(u32::MAX));
    let chunk = InputChunk {
        chunk_no,
        text: required_string(dict, "text", "chunk")?,
        vector,
        metadata,
        source_path: optional_string(dict, "source")?,
    };
    Ok((external_id, chunk))
}

fn parse_indexed_fields(obj: &Bound<'_, PyAny>) -> PyResult<Vec<IndexedFieldConfig>> {
    py_sequence(obj, "indexed_fields")?
        .into_iter()
        .map(|value| parse_indexed_field(&value))
        .collect()
}

fn parse_indexed_field(obj: &Bound<'_, PyAny>) -> PyResult<IndexedFieldConfig> {
    let dict = py_dict(obj, "indexed field")?;
    let name = required_string(dict, "name", "indexed field")?;
    Ok(IndexedFieldConfig {
        path: optional_string(dict, "path")?.unwrap_or_else(|| format!("metadata.{name}")),
        kind: optional_string(dict, "kind")?
            .as_deref()
            .map(parse_field_kind)
            .transpose()?
            .unwrap_or(MetadataFieldKind::String),
        searchable: optional_bool(dict, "searchable")?.unwrap_or(false),
        filterable: optional_bool(dict, "filterable")?.unwrap_or(true),
        facetable: optional_bool(dict, "facetable")?.unwrap_or(false),
        stored: optional_bool(dict, "stored")?.unwrap_or(true),
        name,
    })
}

fn parse_field_kind(kind: &str) -> PyResult<MetadataFieldKind> {
    match kind.replace('-', "_").to_ascii_lowercase().as_str() {
        "string" | "str" => Ok(MetadataFieldKind::String),
        "facet" => Ok(MetadataFieldKind::Facet),
        "i64" | "int" | "integer" => Ok(MetadataFieldKind::I64),
        "u64" | "uint" | "unsigned" => Ok(MetadataFieldKind::U64),
        "f64" | "float" | "number" => Ok(MetadataFieldKind::F64),
        "bool" | "boolean" => Ok(MetadataFieldKind::Bool),
        other => Err(PyValueError::new_err(format!(
            "unsupported indexed field kind '{other}'"
        ))),
    }
}

fn parse_optional_filter(filter: Option<&Bound<'_, PyAny>>) -> PyResult<SearchFilters> {
    match filter {
        Some(value) if !value.is_none() => parse_filter(value),
        _ => Ok(SearchFilters::default()),
    }
}

fn parse_filter(obj: &Bound<'_, PyAny>) -> PyResult<SearchFilters> {
    Ok(SearchFilters {
        clauses: vec![parse_filter_clause(obj)?],
    })
}

fn parse_filter_clause(obj: &Bound<'_, PyAny>) -> PyResult<MetadataFilter> {
    let dict = py_dict(obj, "filter")?;
    if let Some(payload) = dict.get_item("eq")? {
        let payload = py_dict(&payload, "eq filter")?;
        return Ok(MetadataFilter::Eq {
            field: required_string(payload, "field", "eq filter")?,
            value: py_to_json(&required_item(payload, "value", "eq filter")?)?,
        });
    }
    if let Some(payload) = dict.get_item("in")? {
        let payload = py_dict(&payload, "in filter")?;
        let values = py_sequence(&required_item(payload, "values", "in filter")?, "in values")?
            .into_iter()
            .map(|value| py_to_json(&value))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(MetadataFilter::In {
            field: required_string(payload, "field", "in filter")?,
            values,
        });
    }
    if let Some(payload) = dict.get_item("range")? {
        let payload = py_dict(&payload, "range filter")?;
        return Ok(MetadataFilter::Range {
            field: required_string(payload, "field", "range filter")?,
            gte: optional_json(payload, "gte")?,
            lte: optional_json(payload, "lte")?,
        });
    }
    if let Some(payload) = dict.get_item("and")? {
        return Ok(MetadataFilter::And {
            clauses: parse_filter_clauses(&payload, "and filter")?,
        });
    }
    if let Some(payload) = dict.get_item("or")? {
        return Ok(MetadataFilter::Or {
            clauses: parse_filter_clauses(&payload, "or filter")?,
        });
    }
    if let Some(payload) = dict.get_item("not")? {
        return Ok(MetadataFilter::Not {
            clause: Box::new(parse_filter_clause(&payload)?),
        });
    }
    Err(PyValueError::new_err(
        "filter must contain one of: eq, in, range, and, or, not",
    ))
}

fn parse_filter_clauses(obj: &Bound<'_, PyAny>, label: &str) -> PyResult<Vec<MetadataFilter>> {
    py_sequence(obj, label)?
        .into_iter()
        .map(|value| parse_filter_clause(&value))
        .collect()
}

fn parse_mode(mode: Option<&str>) -> PyResult<SearchMode> {
    match mode
        .unwrap_or("parallel_rrf")
        .replace('-', "_")
        .to_ascii_lowercase()
        .as_str()
    {
        "vector" => Ok(SearchMode::Vector),
        "keyword" | "bm25" | "lexical" => Ok(SearchMode::Lexical),
        "lexical_then_vector" | "bm25_then_vector" => Ok(SearchMode::LexicalCandidateVectorRerank),
        "vector_then_lexical" | "vector_then_bm25" => Ok(SearchMode::VectorCandidateLexicalFusion),
        "progressive" => Ok(SearchMode::Progressive),
        "parallel_rrf" | "rrf" => Ok(SearchMode::ParallelRrf),
        other => Err(PyValueError::new_err(format!("unsupported search mode '{other}'"))),
    }
}

fn py_sequence<'py>(obj: &Bound<'py, PyAny>, label: &str) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if let Ok(list) = obj.cast::<PyList>() {
        return Ok(list.iter().collect());
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        return Ok(tuple.iter().collect());
    }
    Err(PyTypeError::new_err(format!("{label} must be a list or tuple")))
}

fn py_dict<'a, 'py>(obj: &'a Bound<'py, PyAny>, label: &str) -> PyResult<&'a Bound<'py, PyDict>> {
    obj.cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err(format!("{label} must be a dict")))
}

fn required_item<'py>(dict: &Bound<'py, PyDict>, key: &str, label: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| PyValueError::new_err(format!("{label} is missing required key '{key}'")))
}

fn required_string(dict: &Bound<'_, PyDict>, key: &str, label: &str) -> PyResult<String> {
    required_item(dict, key, label)?.extract::<String>()
}

fn optional_string(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<String>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => value.extract::<String>().map(Some),
        _ => Ok(None),
    }
}

fn optional_bool(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<bool>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => value.extract::<bool>().map(Some),
        _ => Ok(None),
    }
}

fn optional_u32(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<u32>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => value.extract::<u32>().map(Some),
        _ => Ok(None),
    }
}

fn optional_json(dict: &Bound<'_, PyDict>, key: &str) -> PyResult<Option<Value>> {
    match dict.get_item(key)? {
        Some(value) if !value.is_none() => py_to_json(&value).map(Some),
        _ => Ok(None),
    }
}

fn empty_json_object() -> Value {
    Value::Object(Map::new())
}

fn py_to_json(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::Null);
    }
    if let Ok(value) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(value.is_true()));
    }
    if let Ok(value) = obj.cast::<PyString>() {
        return Ok(Value::String(value.to_cow()?.into_owned()));
    }
    if let Ok(value) = obj.cast::<PyInt>() {
        if let Ok(number) = value.extract::<i64>() {
            return Ok(Value::Number(Number::from(number)));
        }
        let number = value
            .extract::<u64>()
            .map_err(|_| PyValueError::new_err("JSON integer is outside supported range"))?;
        return Ok(Value::Number(Number::from(number)));
    }
    if let Ok(value) = obj.cast::<PyFloat>() {
        let number = value.extract::<f64>()?;
        return Number::from_f64(number)
            .map(Value::Number)
            .ok_or_else(|| PyValueError::new_err("JSON float must be finite"));
    }
    if let Ok(list) = obj.cast::<PyList>() {
        return list
            .iter()
            .map(|value| py_to_json(&value))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    if let Ok(tuple) = obj.cast::<PyTuple>() {
        return tuple
            .iter()
            .map(|value| py_to_json(&value))
            .collect::<PyResult<Vec<_>>>()
            .map(Value::Array);
    }
    if let Ok(dict) = obj.cast::<PyDict>() {
        let mut map = Map::new();
        for (key, value) in dict {
            map.insert(key.extract::<String>()?, py_to_json(&value)?);
        }
        return Ok(Value::Object(map));
    }
    Err(PyTypeError::new_err("value must be JSON-compatible"))
}

fn search_response_to_py(py: Python<'_>, response: &engo::HybridSearchResponse) -> PyResult<Py<PyAny>> {
    let list = PyList::empty(py);
    for hit in &response.hits {
        let dict = PyDict::new(py);
        dict.set_item("id", hit.id.0)?;
        dict.set_item("chunk_id", hit.id.0)?;
        dict.set_item("document_id", hit.id.0)?;
        dict.set_item("doc_id", &hit.doc_id)?;
        dict.set_item("score", hit.score)?;
        dict.set_item("vector_score", hit.breakdown.vector_score)?;
        dict.set_item("lexical_score", hit.breakdown.lexical_score)?;
        dict.set_item("text", &hit.text)?;
        dict.set_item("metadata", json_to_py(py, &hit.metadata)?)?;
        dict.set_item("source", hit.source_path.as_deref())?;
        list.append(dict)?;
    }
    Ok(list.into_any().unbind())
}

fn json_to_py(py: Python<'_>, value: &Value) -> PyResult<Py<PyAny>> {
    match value {
        Value::Null => Ok(py.None()),
        Value::Bool(value) => Ok(PyBool::new(py, *value).to_owned().into_any().unbind()),
        Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                Ok(PyInt::new(py, value).into_any().unbind())
            } else if let Some(value) = value.as_u64() {
                Ok(PyInt::new(py, value).into_any().unbind())
            } else if let Some(value) = value.as_f64() {
                Ok(PyFloat::new(py, value).into_any().unbind())
            } else {
                Ok(py.None())
            }
        }
        Value::String(value) => Ok(PyString::new(py, value).into_any().unbind()),
        Value::Array(values) => {
            let list = PyList::empty(py);
            for value in values {
                list.append(json_to_py(py, value)?)?;
            }
            Ok(list.into_any().unbind())
        }
        Value::Object(values) => {
            let dict = PyDict::new(py);
            for (key, value) in values {
                dict.set_item(key, json_to_py(py, value)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

#[pymodule]
fn _engo(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEngoEngine>()?;
    module.add("__version__", engo::VERSION)?;
    Ok(())
}
