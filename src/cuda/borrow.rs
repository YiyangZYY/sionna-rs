//! Borrowing what PyTorch owns: its CUDA context, its streams and its memory.
//!
//! Kernels run in PyTorch's (primary) context and on its current stream, so
//! ordering with PyTorch's own work needs no synchronisation, and read and
//! write tensors that PyTorch allocated. Nothing here frees anything.
//!
//! The context and stream are borrowed once per `(device, stream)` and cached:
//! borrowing and dropping them per call made cuda-core track each dropped
//! stream with an event, about 40 µs a launch instead of 3 (spike step 2b).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use crate::{Error, Result};
use cutile::cuda_core::sys;
use cutile::cuda_core::{Context, DeviceAllocation, Stream};
use cutile::prelude::Tensor;

fn check(r: sys::CUresult, what: &str) -> Result<()> {
    if r == sys::cudaError_enum_CUDA_SUCCESS {
        Ok(())
    } else {
        Err(Error::Cuda(format!("{what} failed: CUresult {r}")))
    }
}

/// PyTorch's current context and the stream `stream` on GPU `device`.
pub(crate) fn context_and_stream(
    device: usize,
    stream: u64,
) -> Result<(Arc<Context>, Arc<Stream>)> {
    type Borrowed = HashMap<(usize, u64), (Arc<Context>, Arc<Stream>)>;
    static CACHE: OnceLock<Mutex<Borrowed>> = OnceLock::new();
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap();
    if let Some(hit) = cache.get(&(device, stream)) {
        return Ok(hit.clone());
    }

    let mut raw_ctx: sys::CUcontext = std::ptr::null_mut();
    let mut dev: sys::CUdevice = 0;
    // SAFETY: plain driver queries; PyTorch keeps its primary context alive for
    // the whole process, so borrowing it without ownership is sound.
    let ctx = unsafe {
        check(sys::cuCtxGetCurrent(&mut raw_ctx), "cuCtxGetCurrent")?;
        if raw_ctx.is_null() {
            return Err(Error::Cuda(
                "no current CUDA context: use the GPU from PyTorch first".into(),
            ));
        }
        check(sys::cuCtxGetDevice(&mut dev), "cuCtxGetDevice")?;
        Context::borrow_raw(raw_ctx as *mut c_void, dev as _, device)
    };
    // SAFETY: PyTorch's stream pool never destroys its streams.
    // NOTE: a stream the user created and destroyed outside that pool would stay
    // in this cache; if its handle is reused, the cached entry still points at
    // a valid stream of the same context, but one that is no longer theirs.
    let s = unsafe { Stream::borrow_raw(stream as *mut c_void, &ctx) };
    cache.insert((device, stream), (ctx.clone(), s.clone()));
    Ok((ctx, s))
}

/// A view of PyTorch-owned device memory.
struct TorchMemory {
    ptr: sys::CUdeviceptr,
    len_bytes: usize,
    ctx: Arc<Context>,
}

// SAFETY: the caller keeps every tensor alive while a kernel can touch it, and
// PyTorch's caching allocator does not reuse memory before the work already
// queued on its stream has finished.
unsafe impl DeviceAllocation for TorchMemory {
    fn device_ptr(&self) -> sys::CUdeviceptr {
        self.ptr
    }
    fn len_bytes(&self) -> usize {
        self.len_bytes
    }
    fn context(&self) -> Arc<Context> {
        self.ctx.clone()
    }
}

/// A contiguous `f32` PyTorch tensor at `ptr` with `shape`, as a cutile tensor
/// that borrows its memory.
///
/// # Safety
/// `ptr` must point to at least `shape.product()` `f32`s of live device memory
/// in `ctx`, used only by work ordered on the launch stream while the kernel
/// runs.
pub(crate) unsafe fn tensor(ptr: u64, shape: &[usize], ctx: &Arc<Context>) -> Tensor<f32> {
    let numel: usize = shape.iter().product();
    let mem = Arc::new(TorchMemory {
        ptr: ptr as sys::CUdeviceptr,
        len_bytes: numel * size_of::<f32>(),
        ctx: ctx.clone(),
    });
    // Row-major strides of a contiguous tensor.
    let mut strides = vec![1i32; shape.len()];
    for d in (0..shape.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * shape[d + 1] as i32;
    }
    let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
    // SAFETY: forwarded from the caller; shape and strides describe the memory.
    unsafe { Tensor::<f32>::from_foreign(mem, shape, strides) }
}
