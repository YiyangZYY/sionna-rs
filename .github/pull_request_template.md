## What changes

<!-- What this pull request does, in a sentence or two. Link the issue it closes: "Closes #123". -->

## Why

<!-- The problem it solves, or the reason for the change. -->

## How I checked it

<!-- What you ran. For new or changed blocks: which Sionna test vectors or BER/BLER curves you compared against. For speed changes: benchmark numbers and the GPU. -->

## Checklist

- [ ] `cargo fmt --all --check`, `cargo clippy --workspace --all-targets -- -D warnings` and `cargo test --workspace` pass
- [ ] New or changed block? Its reference version is checked against Sionna, and the header names the Sionna file it follows
- [ ] Changed a kernel in `crates/cuda/`? Tested against its reference version in `crates/ref/` on a GPU
- [ ] Copied code from another project? Its licence is compatible with Apache-2.0 and its notice is in `NOTICE`
