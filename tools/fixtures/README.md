# Test vectors from Sionna

Each script here runs Sionna 2.2.1 and writes the test vectors for one block:
`tools/fixtures/<path>.py` writes `fixtures/<path>/*.npz`, where `<path>` is the
block's Sionna module path (`phy/mapping`, `phy/fec/ldpc`, ...).

The vectors are committed, so tests need neither Sionna nor a GPU. Rerun a
script only when the block or the Sionna version changes:

```bash
python tools/fixtures/phy/mapping.py
```

Every file records the Sionna version it came from (`sionna_version`) and the
settings used. Keep each block well under 1 MB; for random blocks, save
statistics to compare against, not draws.
