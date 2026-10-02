//! Reference versions of the blocks: the maths written to be read next to the
//! paper or the 3GPP spec, one folder per Sionna module path (`phy/mapping`,
//! `phy/fec/ldpc`, ...).
//!
//! What is correct is defined here. These run on CPU and are what every CUDA
//! kernel is tested against, so nothing here touches a device, a stream or
//! Python.
