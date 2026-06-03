//! Tantivy lexical index with manual snapshot visibility.

mod error;
mod index;
mod types;

pub use error::{LexicalError, LexicalResult};
pub use index::{LexicalIndex, LexicalSnapshot};
pub use types::LexicalHit;
