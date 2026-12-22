# PHY Tutorials

Sionna 2.2.1 PHY tutorials migrated to `sionna_rs.phy` (PyTorch + Rust/CUDA backend).

All 22 pure-PHY tutorials below have been adapted to `sionna_rs.phy` (using `torch.nn.Module` and explicit `device` selection) and verified end-to-end on CUDA. Each notebook also ends with a self-contained **Benchmark: `sionna_rs.phy` vs. Native `sionna.phy` (Accuracy & Speed)** cell that compares numerical accuracy and runtime on identical inputs (automatically skipped if native `sionna` is not installed).

## Getting Started

- [Hello_World.ipynb](Hello_World.ipynb) — Random bits, 16-QAM constellation, mapper, and AWGN channel
- [Discover_Sionna.ipynb](Discover_Sionna.ipynb) — Overview of `sionna_rs.phy` building blocks and an end-to-end OFDM link
- [Sionna_tutorial_part1.ipynb](Sionna_tutorial_part1.ipynb) — Part 1: Getting started with `sionna_rs.phy` (uncoded & coded AWGN)
- [Sionna_tutorial_part2.ipynb](Sionna_tutorial_part2.ipynb) — Part 2: Differentiable communication systems and neural demappers
- [Sionna_tutorial_part3.ipynb](Sionna_tutorial_part3.ipynb) — Part 3: Advanced link-level simulations (OFDM + 3GPP CDL)
- [Sionna_tutorial_part4.ipynb](Sionna_tutorial_part4.ipynb) — Part 4: Toward learned receivers (neural OFDM receiver)

## Channel Coding & FEC

- [5G_Channel_Coding_Polar_vs_LDPC_Codes.ipynb](5G_Channel_Coding_Polar_vs_LDPC_Codes.ipynb) — 5G Polar vs. LDPC codes, OSD, HARQ, and throughput
- [Bit_Interleaved_Coded_Modulation.ipynb](Bit_Interleaved_Coded_Modulation.ipynb) — BICM, EXIT charts, interleaving, and mismatched demapping
- [Evolution_of_FEC.ipynb](Evolution_of_FEC.ipynb) — Historical comparison: Uncoded, Convolutional/Viterbi, Turbo, 5G LDPC, and 5G Polar
- [Weighted_BP_Algorithm.ipynb](Weighted_BP_Algorithm.ipynb) — Neural weighted belief propagation decoding

## MIMO, OFDM & 5G NR

- [Simple_MIMO_Simulation.ipynb](Simple_MIMO_Simulation.ipynb) — Flat-fading MIMO with Kronecker spatial correlation
- [MIMO_OFDM_Transmissions_over_CDL.ipynb](MIMO_OFDM_Transmissions_over_CDL.ipynb) — Uplink/downlink MIMO-OFDM in frequency and time domains over CDL A–E
- [OFDM_MIMO_Detection.ipynb](OFDM_MIMO_Detection.ipynb) — Channel estimation and LMMSE / K-Best / EP / MMSE-PIC MIMO detection
- [5G_NR_PUSCH.ipynb](5G_NR_PUSCH.ipynb) — 5G NR PUSCH transmitter, receiver, and multi-user MIMO simulations
- [Realistic_Multiuser_MIMO_Simulations.ipynb](Realistic_Multiuser_MIMO_Simulations.ipynb) — Multi-user MIMO over 3GPP TR 38.901 UMi, UMa, and RMa topologies

## Channel Models, Signal Processing & Optical

- [Pulse_Shaping_Basics.ipynb](Pulse_Shaping_Basics.ipynb) — Upsampling, Root-Raised Cosine filtering, PSD, and ACLR
- [Optical_Lumped_Amplification_Channel.ipynb](Optical_Lumped_Amplification_Channel.ipynb) — Split-Step Fourier Method (SSFM) and EDFA fiber channel
- [CIR_Dataset.ipynb](CIR_Dataset.ipynb) — Loading custom Channel Impulse Responses (CIRs) with `CIRDataset`
- [Introduction_to_Iterative_Detection_and_Decoding.ipynb](Introduction_to_Iterative_Detection_and_Decoding.ipynb) — Iterative Detection and Decoding (IDD) with MMSE-PIC and LDPC

## End-to-End Learning & Neural Receivers

- [Autoencoder.ipynb](Autoencoder.ipynb) — End-to-end constellation/demapper learning (conventional & RL training)
- [Neural_Receiver.ipynb](Neural_Receiver.ipynb) — End-to-end neural OFDM receiver over 3GPP CDL channels
- [Superimposed_Pilots.ipynb](Superimposed_Pilots.ipynb) — Jointly learned superimposed pilots and neural receiver

## Related Tutorials

- For Ray Tracing (`sionna_rs.rt`) tutorials, see [../rt/README.md](../rt/README.md).
- For System-Level (`sionna_rs.sys`) tutorials, see [../sys/README.md](../sys/README.md).
