# 5G LDPC base graphs

`5G_bg1.csv` and `5G_bg2.csv` are the shift values of 3GPP TS 38.212 Tables
5.3.2-2 (base graph 1, 46 x 68) and 5.3.2-3 (base graph 2, 42 x 52), copied
unchanged from Sionna 2.2.1 (`sionna/phy/fec/ldpc/codes/`, Apache-2.0).

Format, `;`-separated: row index (given only on a row's first entry), column
index, then the shift for each of the eight lifting sets i_LS = 0..7. A
position missing from the file is an all-zero block.

`example_codes.npz` holds five example parity-check matrices (`pcm_0` the
(7,4) Hamming code up to `pcm_4` a (648,324) LDPC code), copied unchanged from
the same Sionna folder; `coding.load_parity_check_examples` reads it.
