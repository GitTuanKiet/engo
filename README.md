# engo

Fast hybrid search for Rust.

## Development

The Rust toolchain is pinned in `rust-toolchain.toml`. Common checks:

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --all-targets
cargo build --release --workspace
```

If `go-task` is installed, the same workflow is available through:

```bash
task check
task build:release
```

## Python

Python bindings live in `crates/engo-py` and expose the same embedded
engine through a `engo` package:

```bash
uv run --with maturin maturin develop --manifest-path crates/engo-py/Cargo.toml
uv run --with pytest --with ./crates/engo-py pytest -q crates/engo-py/tests
```

All `x86_64` builds target the `x86-64-v3` CPU baseline via `.cargo/config.toml`; ARM and other targets use their default Rust codegen baseline.

Publishing is currently disabled in `crates/engo/Cargo.toml` until license and repository metadata are finalized.
