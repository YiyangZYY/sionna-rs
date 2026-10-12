//! Launching the Polar decoding kernels on PyTorch's memory and stream.
//!
//! Layouts are those in `../ops.rs` (with `rows` padded to a multiple of
//! [`BLOCK`] on GPU, and `n` a power of two of at least 16 so every integer
//! kernel argument is a multiple of 16 for the shipped kernel cache).

mod bp;
mod sc;
mod scl;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::Variant;
use bp::bp_kernel;
use sc::sc_kernel;
use scl::scl_kernel;

/// Minimum codeword length the GPU kernels accept (a multiple of 16 so `n`
/// matches the kernel cache's `DivHint(16)`). All 5G Polar codes have `n >= 32`.
pub const MIN_N: usize = 16;

/// List sizes covered by the shipped Fast-SCL kernels.
pub const LIST_SIZES: [usize; 6] = [1, 2, 4, 8, 16, 32];
pub const MAX_LIST_SIZE: usize = 32;

/// Sizes of one Polar GPU launch, in elements.
#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub rows: usize, // batch padded to a multiple of BLOCK
    pub n: usize,    // codeword length, power of two >= MIN_N
}

impl Launch {
    /// Floats in the SC work buffer: `alpha[2n]` + `beta_l[n]` + `beta_r[n]`.
    pub fn sc_work_len(&self) -> usize {
        4 * self.n * self.rows
    }

    /// Floats in the BP work buffer: `r[num_stages * n]` + `l[(num_stages + 1) * n]`.
    pub fn bp_work_len(&self) -> usize {
        let stages = self.n.trailing_zeros() as usize;
        (2 * stages + 1) * self.n * self.rows
    }

    /// Floats in the Fast-SCL work buffer: double-buffered `llr`/`uhat`/`bits`
    /// plus `llr_root`, `pm`, and `pm_cand`.
    pub fn scl_work_len(&self, list_size: usize) -> usize {
        (8 * list_size * self.n + self.n + 3 * list_size) * self.rows
    }

    fn check(&self, work_len: usize) -> Result<()> {
        if self.rows == 0 || !self.rows.is_multiple_of(BLOCK) {
            return Err(Error::Invalid(format!(
                "codewords must be a positive multiple of {BLOCK}, got {}",
                self.rows
            )));
        }
        if !self.n.is_power_of_two() || self.n < MIN_N {
            return Err(Error::Unsupported(format!(
                "the GPU polar decoder takes power-of-two lengths >= {MIN_N}, got {}",
                self.n
            )));
        }
        if work_len.max(self.rows * self.n) > i32::MAX as usize {
            return Err(Error::Unsupported(format!(
                "{} codewords of length {} overflow 32-bit offsets: decode fewer at a time",
                self.rows, self.n
            )));
        }
        Ok(())
    }
}

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: address only; the caller guarantees what it points to.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

fn failed<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Cuda(format!("polar {what} launch failed: {e:?}"))
}

/// Queues SC decoding on `stream` in a single kernel launch.
///
/// # Safety
/// Pointers must be live device buffers on GPU `device` of the sizes in
/// `../ops.rs` (`work` holds [`Launch::sc_work_len`] floats).
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_sc(
    u_hat: u64,
    llr: u64,
    frozen: u64,
    work: u64,
    launch: Launch,
    llr_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    launch.check(launch.sc_work_len())?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let Launch { rows, n } = launch;
    let f32_bytes = size_of::<f32>() as u64;
    let alpha = work;
    let beta_l = alpha + (2 * n * rows) as u64 * f32_bytes;
    let beta_r = beta_l + (n * rows) as u64 * f32_bytes;
    let row_blocks = (rows / BLOCK) as u32;

    // SAFETY: memory and lifetime are guaranteed by the caller.
    let _ = unsafe {
        sc_kernel::decode(
            ptr::<f32>(u_hat),
            ptr::<f32>(llr),
            ptr::<u8>(frozen),
            ptr::<f32>(alpha),
            ptr::<f32>(beta_l),
            ptr::<f32>(beta_r),
            rows as i32,
            n as i32,
            llr_max,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(failed("sc"))?;
    Ok(())
}

/// Queues BP decoding on `stream`: `init`, `num_iter` × `iter`, `finish`.
///
/// # Safety
/// Pointers must be live device buffers on GPU `device` of the sizes in
/// `../ops.rs` (`work` holds [`Launch::bp_work_len`] floats).
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_bp(
    u_llr: u64,
    llr: u64,
    frozen: u64,
    work: u64,
    launch: Launch,
    num_iter: usize,
    llr_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    launch.check(launch.bp_work_len())?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let Launch { rows, n } = launch;
    let stages = n.trailing_zeros() as usize;
    let f32_bytes = size_of::<f32>() as u64;
    let r = work;
    let l = r + (stages * n * rows) as u64 * f32_bytes;
    let row_blocks = (rows / BLOCK) as u32;
    let (rows_i, n_i) = (rows as i32, n as i32);

    // SAFETY: stream orders init -> iter* -> finish on caller-owned buffers.
    let _ = unsafe {
        bp_kernel::init(
            ptr::<f32>(r),
            ptr::<f32>(l),
            ptr::<f32>(llr),
            ptr::<u8>(frozen),
            rows_i,
            n_i,
            llr_max,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK]))
        .async_on(&stream)
    }
    .map_err(failed("bp init"))?;

    for _ in 0..num_iter {
        let _ = unsafe {
            bp_kernel::iter(ptr::<f32>(r), ptr::<f32>(l), rows_i, n_i, llr_max)
                .grid((row_blocks, 1, 1))
                .generics(gens(&[BLOCK]))
                .async_on(&stream)
        }
        .map_err(failed("bp iter"))?;
    }

    let _ = unsafe {
        bp_kernel::finish(ptr::<f32>(u_llr), ptr::<f32>(l), rows_i, n_i)
            .grid((row_blocks, 1, 1))
            .generics(gens(&[BLOCK]))
            .async_on(&stream)
    }
    .map_err(failed("bp finish"))?;
    Ok(())
}

/// Queues Fast-SCL decoding on `stream` in a single kernel launch.
///
/// # Safety
/// Pointers must be live device buffers on GPU `device` (`tape` is `[tape_len, 8]`
/// `i32` padded to a multiple of 16 rows; `work` holds [`Launch::scl_work_len`]
/// floats).
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode_scl(
    u_hat: u64,
    pm_out: u64,
    llr: u64,
    tape: u64,
    tape_len: usize,
    work: u64,
    launch: Launch,
    list_size: usize,
    llr_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    if !list_size.is_power_of_two() || list_size > MAX_LIST_SIZE {
        return Err(Error::Unsupported(format!(
            "the GPU SCL decoder takes power-of-two list sizes up to {MAX_LIST_SIZE}, got {list_size}"
        )));
    }
    if tape_len == 0 || !tape_len.is_multiple_of(16) {
        return Err(Error::Invalid(format!(
            "tape_len must be a positive multiple of 16, got {tape_len}"
        )));
    }
    launch.check(launch.scl_work_len(list_size))?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let Launch { rows, n } = launch;
    let f32_bytes = size_of::<f32>() as u64;
    let llr_sz = (list_size * n * rows) as u64 * f32_bytes;
    let uhat_sz = (2 * list_size * n * rows) as u64 * f32_bytes;
    let bits_sz = llr_sz;
    let root_sz = (n * rows) as u64 * f32_bytes;
    let pm_sz = (list_size * rows) as u64 * f32_bytes;

    let llr_a = work;
    let llr_b = llr_a + llr_sz;
    let uhat_a = llr_b + llr_sz;
    let uhat_b = uhat_a + uhat_sz;
    let bits_a = uhat_b + uhat_sz;
    let bits_b = bits_a + bits_sz;
    let llr_root = bits_b + bits_sz;
    let pm = llr_root + root_sz;
    let pm_cand = pm + pm_sz;
    let row_blocks = (rows / BLOCK) as u32;

    // SAFETY: memory and lifetime are guaranteed by the caller.
    let _ = unsafe {
        scl_kernel::decode(
            ptr::<u8>(u_hat),
            ptr::<f32>(pm_out),
            ptr::<f32>(llr),
            ptr::<i32>(tape),
            ptr::<f32>(llr_a),
            ptr::<f32>(llr_b),
            ptr::<f32>(uhat_a),
            ptr::<f32>(uhat_b),
            ptr::<f32>(bits_a),
            ptr::<f32>(bits_b),
            ptr::<f32>(llr_root),
            ptr::<f32>(pm),
            ptr::<f32>(pm_cand),
            rows as i32,
            n as i32,
            tape_len as i32,
            llr_max,
        )
        .grid((row_blocks, 1, 1))
        .generics(gens(&[BLOCK, list_size]))
        .async_on(&stream)
    }
    .map_err(failed("scl"))?;
    Ok(())
}

/// Every Polar kernel variant, for filling the shipped kernel cache.
pub(crate) fn variants() -> Vec<Variant> {
    let mut out = vec![
        Variant {
            ast: sc_kernel::__module_ast_self,
            module: "sc_kernel",
            function: "decode",
            generics: gens(&[BLOCK]),
            params: Vec::new(),
            scalars: vec![
                "u_hat", "llr", "frozen", "alpha", "beta_l", "beta_r", "rows", "n",
            ],
        },
        Variant {
            ast: bp_kernel::__module_ast_self,
            module: "bp_kernel",
            function: "init",
            generics: gens(&[BLOCK]),
            params: Vec::new(),
            scalars: vec!["r", "l", "llr", "frozen", "rows", "n"],
        },
        Variant {
            ast: bp_kernel::__module_ast_self,
            module: "bp_kernel",
            function: "iter",
            generics: gens(&[BLOCK]),
            params: Vec::new(),
            scalars: vec!["r", "l", "rows", "n"],
        },
        Variant {
            ast: bp_kernel::__module_ast_self,
            module: "bp_kernel",
            function: "finish",
            generics: gens(&[BLOCK]),
            params: Vec::new(),
            scalars: vec!["u_llr", "l", "rows", "n"],
        },
    ];
    for list_size in LIST_SIZES {
        out.push(Variant {
            ast: scl_kernel::__module_ast_self,
            module: "scl_kernel",
            function: "decode",
            generics: gens(&[BLOCK, list_size]),
            params: Vec::new(),
            scalars: vec![
                "u_hat", "pm_out", "llr_ch", "tape", "llr_a", "llr_b", "uhat_a", "uhat_b",
                "bits_a", "bits_b", "llr_root", "pm", "pm_cand", "rows", "n", "tape_len",
            ],
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launches_need_padded_rows_and_power_of_two_n() {
        let ok = Launch { rows: BLOCK, n: 64 };
        assert!(ok.check(ok.sc_work_len()).is_ok());
        assert!(ok.check(ok.bp_work_len()).is_ok());
        assert!(ok.check(ok.scl_work_len(8)).is_ok());
        for rows in [0, BLOCK + 1] {
            let l = Launch { rows, n: 64 };
            assert!(matches!(l.check(l.sc_work_len()), Err(Error::Invalid(_))));
        }
        for n in [8, 48] {
            let l = Launch { rows: BLOCK, n };
            assert!(matches!(
                l.check(l.sc_work_len()),
                Err(Error::Unsupported(_))
            ));
        }
    }

    #[test]
    fn shipped_variants_are_registered() {
        assert_eq!(variants().len(), 4 + LIST_SIZES.len());
    }
}
