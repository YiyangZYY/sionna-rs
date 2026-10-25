# 3GPP turbo interleaver coefficients

`turbo_coeffs.csv` lists the block sizes `K` and the quadratic permutation
polynomial coefficients `f1`, `f2` of 3GPP TS 36.212 Table 5.1.3-3, copied
unchanged from Sionna 2.2.1 (`sionna/phy/fec/turbo/coeffs/turbo_coeffs.csv`,
Apache-2.0).

Format, `,`-separated with a header line (which starts with a byte-order mark):
row index `i`, block size `K`, `f1`, `f2`.
