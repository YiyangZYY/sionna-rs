# Decode Sionna 5G LDPC transmissions with sionna-rs

Keep the NVIDIA Sionna encoder and pass PyTorch logits to the sionna-rs decoder.
This example uses Sionna 2.2.1, PyTorch and a local [sionna-rs installation](../README.md).
Sionna is optional for the library itself. Use a separate environment for this comparison.

## One transmission

Both packages need the same information length `k`, rate-matched length `n`,
output interleaver (`num_bits_per_symbol`) and base graph (`bg`). Build the local
encoder once to supply the decoder's parity checks and rate recovery tables.
Only the official encoder processes the transmitted bits.

```python
import torch
from sionna.phy.fec.ldpc import LDPC5GEncoder as SionnaEncoder
from sionna_rs.phy.fec.ldpc import LDPC5GEncoder, LDPC5GDecoder

config = dict(k=512, n=1024, num_bits_per_symbol=4, bg=None, device="cpu")
encoder = SionnaEncoder(**config)
code = LDPC5GEncoder(**config)
decoder = LDPC5GDecoder(code, num_iter=8, device=config["device"])

rng = torch.Generator(device=config["device"]).manual_seed(42)
bits = torch.randint(2, (2, 3, config["k"]), device=config["device"],
                     generator=rng, dtype=torch.float32)

def channel_logits(coded, sigma=0.4):
    # Independent real AWGN samples on each interleaved bit. Map 0 to -1 and 1 to +1.
    noise = torch.randn(coded.shape, dtype=coded.dtype, device=coded.device, generator=rng)
    y = 2 * coded - 1 + sigma * noise
    return 2 * y / sigma**2

logits = channel_logits(encoder(bits))
decoded = decoder(logits)
assert decoded.shape == bits.shape
print("Bit errors", (decoded != bits).sum().item())
```

In an existing receiver, replace `channel_logits` with the demapper's output.
Both decoders expect log probabilities in the order `log(P(bit=1) / P(bit=0))`.
Negate incoming values if your receiver uses the opposite convention. Leave
the bits in transmission order. The decoder reverses the interleaver.
Here `num_bits_per_symbol=4` selects the interleaver only. The example uses
a binary test channel and does not simulate a 16-QAM waveform.

## Combine redundancy versions

Continue with the same objects. Each redundancy version (RV) carries `n`
transmitted bits. Keep the RV indices in the same order at both ends.

```python
rv = [0, 2]
combined = LDPC5GDecoder(code, num_iter=8, hard_out=False, harq_mode=True,
                         device=config["device"])
coded = encoder(bits, rv=rv)                  # [2, 3, 2, 1024]
posterior = combined(channel_logits(coded), rv=rv)
assert posterior.shape == bits.shape         # [2, 3, 512]
print("Bit errors after combining", ((posterior >= 0) != bits).sum().item())
```

- The default decoder returns hard decisions on the information bits.
  `hard_out=False` returns posterior logits with the same sign convention.
- HARQ accepts nonempty lists of RV indices 0 through 3. Keep an explicit
  RV axis before the last axis even for a single version when batching.
  A lone nonzero RV may omit information needed for decoding.
- Without `harq_mode=True`, omit `rv` or pass `[0]` on the decoder.
  All leading dimensions then count as batch axes. Sionna 2.2.1 ignores
  the decoder's `rv` argument in that mode. This decoder rejects other lists
  to catch incorrect rate recovery.
- The interoperation boundary is the tensor. Passing an official encoder
  object directly to `LDPC5GDecoder` raises `TypeError`. The example covers
  individual code blocks, without transport block segmentation or CRC.

## Check the result

Run the [interop tests](../python/tests/phy/fec/ldpc/test_interop.py) from the repository root.

```bash
python -m pytest -q -rs python/tests/phy/fec/ldpc/test_interop.py
```

The tests decode committed Sionna codewords even when Sionna is absent.
With Sionna installed they also compare CPU hard decisions and double-precision
soft outputs using identical noisy logits. The live comparisons cover both
base graphs, multiple batch dimensions and all four RVs. They do not measure
GPU performance or establish error-rate equivalence over an SNR sweep.
