//! Command-line entry point for engo.

#![allow(
    clippy::missing_errors_doc,
    clippy::needless_pass_by_value,
    clippy::print_stdout,
    clippy::too_many_lines,
    missing_docs
)]

use std::env;
use std::fmt;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde::Serialize;
use serde_json::Value;
use engo::{
    CatalogRecord, CollapseMode, CollectionId, CollectionManifest, HybridSearchRequest, MetadataFilter, SearchFilters,
    SearchMode, EngoEngine,
};

fn main() -> ExitCode {
    match run(env::args().skip(1).collect()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = write_error(&error);
            ExitCode::from(error.exit_code)
        }
    }
}

fn run(args: Vec<String>) -> CliResult<()> {
    let Some((command, rest)) = args.split_first() else {
        return print_version(false);
    };

    match command.as_str() {
        "-h" | "--help" | "help" => {
            print_help();
            Ok(())
        }
        "-V" | "--version" | "version" => command_version(rest),
        "diagnostics" | "diag" => command_diagnostics(rest),
        "collections" => command_collections(rest),
        "search" => command_search(rest),
        other => Err(CliError::usage(format!("unknown command '{other}'"))),
    }
}

fn command_version(args: &[String]) -> CliResult<()> {
    let mut json = false;
    for arg in args {
        match arg.as_str() {
            "--json" => json = true,
            "-h" | "--help" => {
                println!("Usage: engo version [--json]");
                return Ok(());
            }
            other => return Err(CliError::usage(format!("unknown version option '{other}'"))),
        }
    }
    print_version(json)
}

fn command_diagnostics(args: &[String]) -> CliResult<()> {
    let mut path = None;
    let mut jsonl = false;
    let mut cursor = ArgCursor::new(args);
    while let Some(arg) = cursor.next() {
        match arg.as_str() {
            "--path" => path = Some(PathBuf::from(cursor.value("--path")?)),
            "--json" => {}
            "--jsonl" => jsonl = true,
            "-h" | "--help" => {
                println!("Usage: engo diagnostics --path <root> [--jsonl]");
                return Ok(());
            }
            other => return Err(CliError::usage(format!("unknown diagnostics option '{other}'"))),
        }
    }

    let root = required_path(path)?;
    let engine = EngoEngine::open(&root)?;
    let collections = collection_diagnostics(engine.path(), engine.list_collections()?)?;
    let output = DiagnosticsOutput {
        version: engo::VERSION,
        root: engine.path().display().to_string(),
        collections,
    };

    if jsonl {
        print_jsonl(&DiagnosticsLine::Engine {
            version: output.version,
            root: &output.root,
            collection_count: output.collections.len(),
        })?;
        for collection in &output.collections {
            print_jsonl(&DiagnosticsLine::Collection { collection })?;
        }
    } else {
        print_json(&output)?;
    }
    Ok(())
}

fn command_collections(args: &[String]) -> CliResult<()> {
    let mut path = None;
    let mut jsonl = false;
    let mut cursor = ArgCursor::new(args);
    while let Some(arg) = cursor.next() {
        match arg.as_str() {
            "--path" => path = Some(PathBuf::from(cursor.value("--path")?)),
            "--json" => {}
            "--jsonl" => jsonl = true,
            "-h" | "--help" => {
                println!("Usage: engo collections --path <root> [--jsonl]");
                return Ok(());
            }
            other => return Err(CliError::usage(format!("unknown collections option '{other}'"))),
        }
    }

    let engine = EngoEngine::open(required_path(path)?)?;
    let collections = engine.list_collections()?;
    if jsonl {
        for collection in &collections {
            print_jsonl(&CollectionLine::new(collection))?;
        }
    } else {
        print_json(&collections)?;
    }
    Ok(())
}

fn command_search(args: &[String]) -> CliResult<()> {
    let mut path = None;
    let mut collection = None;
    let mut text = None;
    let mut vector = None;
    let mut limit = 10;
    let mut candidate_limit = None;
    let mut mode = SearchMode::ParallelRrf;
    let mut filters = SearchFilters::default();
    let mut collapse = CollapseMode::None;
    let mut explain = false;
    let mut jsonl = false;

    let mut cursor = ArgCursor::new(args);
    while let Some(arg) = cursor.next() {
        match arg.as_str() {
            "--path" => path = Some(PathBuf::from(cursor.value("--path")?)),
            "--collection" => collection = Some(parse_collection_id(&cursor.value("--collection")?)?),
            "--text" | "--query" => text = Some(cursor.value(&arg)?),
            "--vector" => vector = Some(parse_vector(&cursor.value("--vector")?)?),
            "--limit" | "-k" => limit = parse_usize(&cursor.value(&arg)?, &arg)?,
            "--candidate-limit" | "--candidate-k" => {
                candidate_limit = Some(parse_usize(&cursor.value(&arg)?, &arg)?);
            }
            "--mode" => mode = parse_mode(&cursor.value("--mode")?)?,
            "--filter" => filters = parse_filter_json(&cursor.value("--filter")?)?,
            "--collapse" => collapse = parse_collapse(&cursor.value("--collapse")?)?,
            "--explain" => explain = true,
            "--json" => {}
            "--jsonl" => jsonl = true,
            "-h" | "--help" => {
                print_search_help();
                return Ok(());
            }
            other => return Err(CliError::usage(format!("unknown search option '{other}'"))),
        }
    }

    let collection = collection.ok_or_else(|| CliError::usage("missing --collection <id>"))?;
    let engine = EngoEngine::open(required_path(path)?)?;
    let response = engine.search(HybridSearchRequest {
        collection,
        vector,
        text,
        limit,
        candidate_limit,
        mode,
        filters,
        collapse,
        explain,
    })?;

    if jsonl {
        for warning in &response.warnings {
            print_jsonl(&SearchWarningLine::new(response.revision.0, warning))?;
        }
        for hit in &response.hits {
            print_jsonl(&SearchHitLine::new(response.revision.0, hit))?;
        }
        print_jsonl(&SearchSummaryLine::new(
            response.revision.0,
            response.hits.len(),
            response.warnings.len(),
        ))?;
    } else {
        print_json(&response)?;
    }
    Ok(())
}

fn print_version(json: bool) -> CliResult<()> {
    if json {
        print_json(&VersionOutput {
            version: engo::VERSION,
        })
    } else {
        println!("engo {}", engo::VERSION);
        Ok(())
    }
}

fn print_help() {
    println!(
        "Usage: engo <command> [options]\n\nCommands:\n  version [--json]\n  diagnostics --path <root> [--jsonl]\n  collections --path <root> [--jsonl]\n  search --path <root> --collection <id> [--text <query>] [--vector <json-or-csv>] [options]\n\nSearch options:\n  --limit <n>              Final hit count (default: 10)\n  --candidate-limit <n>    Retrieval candidate count\n  --mode <mode>            vector, lexical, parallel_rrf, lexical_then_vector, vector_then_lexical, progressive\n  --filter <json>          Filter clause JSON using eq/in/range/and/or/not\n  --collapse <mode>        none or document\n  --explain                Include non-fatal warnings\n  --jsonl                  Emit line-delimited records"
    );
}

fn print_search_help() {
    println!(
        "Usage: engo search --path <root> --collection <id> [--text <query>] [--vector <json-or-csv>] [--limit <n>] [--jsonl]"
    );
}

fn collection_diagnostics(root: &Path, records: Vec<CatalogRecord>) -> CliResult<Vec<CollectionDiagnostics>> {
    records
        .into_iter()
        .map(|record| {
            let manifest_path = root.join(&record.path).join("manifest.json");
            let manifest = match std::fs::read(&manifest_path) {
                Ok(bytes) => match serde_json::from_slice::<CollectionManifest>(&bytes) {
                    Ok(manifest) => ManifestRead::Present(manifest),
                    Err(error) => ManifestRead::Error(error.to_string()),
                },
                Err(error) => ManifestRead::Error(error.to_string()),
            };

            let (manifest, manifest_error) = match manifest {
                ManifestRead::Present(manifest) => (
                    Some(ManifestDiagnostics {
                        revision: manifest.revision.0,
                        dim: manifest.config.dim,
                        bit_width: manifest.config.bit_width,
                        max_active_chunks: manifest.config.max_active_chunks,
                        published_shard_count: manifest.published_shards.len(),
                        retired_shard_count: manifest.retired_shards.len(),
                        active_shard: u64::from(manifest.active_shard.0),
                    }),
                    None,
                ),
                ManifestRead::Error(error) => (None, Some(error)),
            };

            Ok(CollectionDiagnostics {
                id: u64::from(record.id.0),
                name: record.name,
                path: record.path.display().to_string(),
                dropped: record.dropped,
                manifest,
                manifest_error,
            })
        })
        .collect()
}

fn parse_vector(raw: &str) -> CliResult<Vec<f32>> {
    let vector = if raw.trim_start().starts_with('[') {
        serde_json::from_str(raw)?
    } else {
        raw.split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| {
                value
                    .parse::<f32>()
                    .map_err(|_| CliError::usage(format!("invalid vector component '{value}'")))
            })
            .collect::<CliResult<Vec<_>>>()?
    };
    if vector.is_empty() {
        return Err(CliError::usage("query vector must not be empty"));
    }
    Ok(vector)
}

fn parse_filter_json(raw: &str) -> CliResult<SearchFilters> {
    let value = serde_json::from_str::<Value>(raw)?;
    if let Some(clauses) = value.get("clauses") {
        return Ok(SearchFilters {
            clauses: parse_filter_clauses(clauses, "clauses")?,
        });
    }
    if value.is_array() {
        return Ok(SearchFilters {
            clauses: parse_filter_clauses(&value, "filter")?,
        });
    }
    Ok(SearchFilters {
        clauses: vec![parse_filter_clause(&value)?],
    })
}

fn parse_filter_clause(value: &Value) -> CliResult<MetadataFilter> {
    let object = value
        .as_object()
        .ok_or_else(|| CliError::usage("filter clause must be a JSON object"))?;

    if let Some(payload) = object.get("eq") {
        let payload = required_object(payload, "eq filter")?;
        return Ok(MetadataFilter::Eq {
            field: required_string_field(payload, "field", "eq filter")?,
            value: required_value_field(payload, "value", "eq filter")?.clone(),
        });
    }
    if let Some(payload) = object.get("in") {
        let payload = required_object(payload, "in filter")?;
        let values = required_value_field(payload, "values", "in filter")?
            .as_array()
            .ok_or_else(|| CliError::usage("in filter field 'values' must be an array"))?
            .clone();
        return Ok(MetadataFilter::In {
            field: required_string_field(payload, "field", "in filter")?,
            values,
        });
    }
    if let Some(payload) = object.get("range") {
        let payload = required_object(payload, "range filter")?;
        return Ok(MetadataFilter::Range {
            field: required_string_field(payload, "field", "range filter")?,
            gte: payload.get("gte").cloned(),
            lte: payload.get("lte").cloned(),
        });
    }
    if let Some(payload) = object.get("and") {
        return Ok(MetadataFilter::And {
            clauses: parse_filter_clauses(payload, "and filter")?,
        });
    }
    if let Some(payload) = object.get("or") {
        return Ok(MetadataFilter::Or {
            clauses: parse_filter_clauses(payload, "or filter")?,
        });
    }
    if let Some(payload) = object.get("not") {
        return Ok(MetadataFilter::Not {
            clause: Box::new(parse_filter_clause(payload)?),
        });
    }

    Err(CliError::usage(
        "filter must contain one of: eq, in, range, and, or, not",
    ))
}

fn parse_filter_clauses(value: &Value, label: &str) -> CliResult<Vec<MetadataFilter>> {
    value
        .as_array()
        .ok_or_else(|| CliError::usage(format!("{label} must be an array")))?
        .iter()
        .map(parse_filter_clause)
        .collect()
}

fn required_object<'a>(value: &'a Value, label: &str) -> CliResult<&'a serde_json::Map<String, Value>> {
    value
        .as_object()
        .ok_or_else(|| CliError::usage(format!("{label} must be a JSON object")))
}

fn required_string_field(object: &serde_json::Map<String, Value>, field: &str, label: &str) -> CliResult<String> {
    required_value_field(object, field, label)?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| CliError::usage(format!("{label} field '{field}' must be a string")))
}

fn required_value_field<'a>(
    object: &'a serde_json::Map<String, Value>,
    field: &str,
    label: &str,
) -> CliResult<&'a Value> {
    object
        .get(field)
        .ok_or_else(|| CliError::usage(format!("{label} is missing required field '{field}'")))
}

fn parse_mode(raw: &str) -> CliResult<SearchMode> {
    match raw.replace('-', "_").to_ascii_lowercase().as_str() {
        "vector" => Ok(SearchMode::Vector),
        "keyword" | "bm25" | "lexical" => Ok(SearchMode::Lexical),
        "parallel_rrf" | "rrf" => Ok(SearchMode::ParallelRrf),
        "lexical_then_vector" | "bm25_then_vector" => Ok(SearchMode::LexicalCandidateVectorRerank),
        "vector_then_lexical" | "vector_then_bm25" => Ok(SearchMode::VectorCandidateLexicalFusion),
        "progressive" => Ok(SearchMode::Progressive),
        other => Err(CliError::usage(format!("unsupported search mode '{other}'"))),
    }
}

fn parse_collapse(raw: &str) -> CliResult<CollapseMode> {
    match raw.replace('-', "_").to_ascii_lowercase().as_str() {
        "none" | "chunk" | "chunks" => Ok(CollapseMode::None),
        "document" | "by_document" | "doc" => Ok(CollapseMode::ByDocument),
        other => Err(CliError::usage(format!("unsupported collapse mode '{other}'"))),
    }
}

fn parse_collection_id(raw: &str) -> CliResult<CollectionId> {
    raw.parse::<u32>()
        .map(CollectionId)
        .map_err(|_| CliError::usage(format!("invalid collection id '{raw}'")))
}

fn parse_usize(raw: &str, flag: &str) -> CliResult<usize> {
    raw.parse::<usize>()
        .map_err(|_| CliError::usage(format!("{flag} must be a positive integer")))
}

fn required_path(path: Option<PathBuf>) -> CliResult<PathBuf> {
    path.ok_or_else(|| CliError::usage("missing --path <root>"))
}

fn print_json<T: Serialize>(value: &T) -> CliResult<()> {
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    serde_json::to_writer_pretty(&mut stdout, value)?;
    writeln!(stdout)?;
    Ok(())
}

fn print_jsonl<T: Serialize>(value: &T) -> CliResult<()> {
    let stdout = io::stdout();
    let mut stdout = stdout.lock();
    serde_json::to_writer(&mut stdout, value)?;
    writeln!(stdout)?;
    Ok(())
}

fn write_error(error: &CliError) -> io::Result<()> {
    let stderr = io::stderr();
    let mut stderr = stderr.lock();
    let payload = ErrorOutput {
        error: ErrorBody {
            code: error.code,
            message: &error.message,
        },
    };
    serde_json::to_writer(&mut stderr, &payload)?;
    writeln!(stderr)
}

struct ArgCursor<'a> {
    args: &'a [String],
    index: usize,
}

impl<'a> ArgCursor<'a> {
    fn new(args: &'a [String]) -> Self {
        Self { args, index: 0 }
    }

    fn next(&mut self) -> Option<String> {
        let arg = self.args.get(self.index)?.clone();
        self.index += 1;
        Some(arg)
    }

    fn value(&mut self, flag: &str) -> CliResult<String> {
        self.next()
            .ok_or_else(|| CliError::usage(format!("{flag} requires a value")))
    }
}

enum ManifestRead {
    Present(CollectionManifest),
    Error(String),
}

type CliResult<T> = std::result::Result<T, CliError>;

#[derive(Debug)]
struct CliError {
    code: &'static str,
    message: String,
    exit_code: u8,
}

impl CliError {
    fn usage(message: impl Into<String>) -> Self {
        Self {
            code: "usage",
            message: message.into(),
            exit_code: 2,
        }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for CliError {}

impl From<engo::EngoError> for CliError {
    fn from(error: engo::EngoError) -> Self {
        let (code, message) = match error {
            engo::EngoError::Collection(e) => ("collection", e.to_string()),
            engo::EngoError::Store(e) => ("store", e.to_string()),
            engo::EngoError::Lexical(e) => ("lexical", e.to_string()),
            engo::EngoError::Search(e) => ("search", e.to_string()),
            engo::EngoError::Embedding(e) => ("embedding", e.to_string()),
            engo::EngoError::Rerank(e) => ("rerank", e.to_string()),
            engo::EngoError::Vector(e) => ("vector", e.to_string()),
        };
        Self {
            code,
            message,
            exit_code: 1,
        }
    }
}

impl From<serde_json::Error> for CliError {
    fn from(error: serde_json::Error) -> Self {
        Self {
            code: "json",
            message: error.to_string(),
            exit_code: 1,
        }
    }
}

impl From<io::Error> for CliError {
    fn from(error: io::Error) -> Self {
        Self {
            code: "io",
            message: error.to_string(),
            exit_code: 1,
        }
    }
}

#[derive(Serialize)]
struct VersionOutput {
    version: &'static str,
}

#[derive(Serialize)]
struct DiagnosticsOutput {
    version: &'static str,
    root: String,
    collections: Vec<CollectionDiagnostics>,
}

#[derive(Serialize)]
struct CollectionDiagnostics {
    id: u64,
    name: String,
    path: String,
    dropped: bool,
    manifest: Option<ManifestDiagnostics>,
    manifest_error: Option<String>,
}

#[derive(Serialize)]
struct ManifestDiagnostics {
    revision: u64,
    dim: usize,
    bit_width: usize,
    max_active_chunks: usize,
    published_shard_count: usize,
    retired_shard_count: usize,
    active_shard: u64,
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum DiagnosticsLine<'a> {
    Engine {
        version: &'static str,
        root: &'a str,
        collection_count: usize,
    },
    Collection {
        collection: &'a CollectionDiagnostics,
    },
}

#[derive(Serialize)]
struct CollectionLine<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    collection: &'a CatalogRecord,
}

impl<'a> CollectionLine<'a> {
    fn new(collection: &'a CatalogRecord) -> Self {
        Self {
            kind: "collection",
            collection,
        }
    }
}

#[derive(Serialize)]
struct SearchHitLine<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    revision: u64,
    hit: &'a engo::SearchResultHit,
}

impl<'a> SearchHitLine<'a> {
    fn new(revision: u64, hit: &'a engo::SearchResultHit) -> Self {
        Self {
            kind: "hit",
            revision,
            hit,
        }
    }
}

#[derive(Serialize)]
struct SearchWarningLine<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    revision: u64,
    warning: &'a engo::SearchWarning,
}

impl<'a> SearchWarningLine<'a> {
    fn new(revision: u64, warning: &'a engo::SearchWarning) -> Self {
        Self {
            kind: "warning",
            revision,
            warning,
        }
    }
}

#[derive(Serialize)]
struct SearchSummaryLine {
    #[serde(rename = "type")]
    kind: &'static str,
    revision: u64,
    hit_count: usize,
    warning_count: usize,
}

impl SearchSummaryLine {
    fn new(revision: u64, hit_count: usize, warning_count: usize) -> Self {
        Self {
            kind: "summary",
            revision,
            hit_count,
            warning_count,
        }
    }
}

#[derive(Serialize)]
struct ErrorOutput<'a> {
    error: ErrorBody<'a>,
}

#[derive(Serialize)]
struct ErrorBody<'a> {
    code: &'static str,
    message: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn parses_json_and_csv_vectors() -> CliResult<()> {
        assert_eq!(parse_vector("[1.0,2.5]")?, vec![1.0, 2.5]);
        assert_eq!(parse_vector("1, 2,3")?, vec![1.0, 2.0, 3.0]);
        Ok(())
    }

    #[test]
    fn parses_pipeline_filter_json() -> CliResult<()> {
        let filters =
            parse_filter_json(r#"{"and":[{"eq":{"field":"tenant","value":"a"}},{"range":{"field":"rank","gte":1}}]}"#)?;
        assert_eq!(
            filters.clauses,
            vec![MetadataFilter::And {
                clauses: vec![
                    MetadataFilter::Eq {
                        field: "tenant".to_owned(),
                        value: json!("a"),
                    },
                    MetadataFilter::Range {
                        field: "rank".to_owned(),
                        gte: Some(json!(1)),
                        lte: None,
                    },
                ],
            }]
        );
        Ok(())
    }
}
