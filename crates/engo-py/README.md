# engo Python

Python bindings for the Rust `engo` embedded hybrid retrieval engine.

```python
from engo import Engo, eq

engine = Engo.create("store", dim=8)
ids = engine.add_chunks(
    docs=[{"doc_id": "doc-1", "metadata": {"tenant_id": "tenant-a"}}],
    chunks=[
        {
            "doc_id": "doc-1",
            "chunk_no": 0,
            "text": "rust vector search",
            "metadata": {"tenant_id": "tenant-a"},
        }
    ],
    embeddings=[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
)

hits = engine.vector_search(
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    k=5,
    filter=eq("tenant_id", "tenant-a"),
)
```

Build locally with:

```bash
maturin develop --manifest-path crates/engo-py/Cargo.toml
```
