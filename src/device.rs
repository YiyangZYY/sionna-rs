//! Where an operation runs, as the caller's tensors say.

/// The device of an operation's tensors, taken from them once per call.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Device {
    Cpu,
    /// A CUDA GPU, and the stream (`cudaStream_t`, as an integer) to run on:
    /// PyTorch's current stream, so ordering needs no extra synchronisation.
    Cuda {
        index: usize,
        stream: u64,
    },
}
