//! The kernel cache, and filling it at build time so the wheel can ship it.
//!
//! cutile compiles a kernel the first time it is launched: Rust to Tile IR in
//! process, then Tile IR to a cubin with `tileiras` from the CUDA toolkit,
//! which pip users may not have. Its on-disk cache stores the cubins by key, so
//! a cache filled for every GPU target at build time and shipped in the wheel
//! lets a user's machine skip `tileiras` (spike step 4).
//!
//! A kernel's key covers its source (with the source path relative to the
//! crate root), its generics, the target, the `tileiras` version, and hints
//! taken from the tensors at launch: which strides are 1, and how shapes,
//! strides and base pointers divide by powers of two (up to 16). [`fill`]
//! describes the tensors as the Python side hands them over: contiguous,
//! 16-byte aligned, with a row count padded to a multiple of [`BLOCK`] (64, so
//! it divides by 16). Any such call then finds its kernel in the cache.

use std::path::PathBuf;
use std::sync::Arc;

use crate::{Error, Result};
use cutile::cutile_compiler::ast::Module;

use crate::cuda::BLOCK;

/// One kernel and the generics and tensor shapes it is launched with.
pub(crate) struct Variant {
    pub ast: fn() -> Module,
    pub module: &'static str,
    pub function: &'static str,
    pub generics: Vec<String>,
    /// Each tensor parameter's name and shape, in the kernel's order.
    pub params: Vec<(&'static str, Vec<usize>)>,
    /// The raw-pointer and integer parameters. Their launch hint is how they
    /// divide by powers of two (up to 16), so the callers keep every pointer
    /// 16-byte aligned and every listed integer a multiple of 16. Pass
    /// variable dimensions through dynamic_count and omit them here.
    pub scalars: Vec<&'static str>,
}

/// The row count [`fill`] describes tensors with. Any multiple of [`BLOCK`]
/// gives the same hints.
const FILL_ROWS: usize = 16 * BLOCK;

/// Encode a nonnegative launch argument with no divisibility hint.
///
/// cutile specializes i32 scalars on powers of two. An odd value always
/// selects the unspecialized variant, independent of scene dimensions.
/// The kernel divides by two before using the original count.
pub(crate) fn dynamic_count(value: impl TryInto<i32>) -> Result<i32> {
    let value = value
        .try_into()
        .map_err(|_| Error::Unsupported("CUDA count exceeds i32".into()))?;
    if !(0..=i32::MAX / 2).contains(&value) {
        return Err(Error::Unsupported(format!(
            "CUDA count {value} is out of range"
        )));
    }
    Ok(2 * value + 1)
}

/// The shape `[rows, rest...]` of a tensor with one row per symbol (codeword, ...).
pub(crate) fn rows(rest: &[usize]) -> Vec<usize> {
    [&[FILL_ROWS], rest].concat()
}

/// Every kernel the engine launches.
fn variants() -> Vec<Variant> {
    let mut out = crate::phy::mapping::cuda::variants();
    out.extend(crate::phy::mimo::cuda::variants());
    out.extend(crate::phy::fec::conv::cuda::variants());
    out.extend(crate::phy::fec::ldpc::cuda::variants());
    out.extend(crate::phy::fec::linear::cuda::variants());
    out.extend(crate::phy::fec::polar::cuda::variants());
    out.extend(crate::links::coded_qam::cuda::variants());
    out.extend(crate::links::coded_ofdm::cuda::variants());
    out.extend(crate::sys::effective_sinr::cuda::variants());
    out.extend(crate::sys::link_adaptation::cuda::variants());
    out.extend(crate::sys::metrics::cuda::variants());
    out.extend(crate::sys::phy_abstraction::cuda::variants());
    out.extend(crate::sys::power_control::cuda::variants());
    out.extend(crate::sys::scheduling::cuda::variants());
    out.extend(crate::sys::topology::cuda::variants());
    out.extend(crate::rt::bvh::cuda::variants());
    out.extend(crate::rt::path_solvers::cuda::variants());
    out.extend(crate::rt::radio_map_solvers::cuda::variants());
    out
}

/// Uses the cubin cache in `dir`, or none when `dir` is `None`. Never evicts:
/// a shipped cache is read as it is.
pub fn use_dir(dir: Option<PathBuf>) -> Result<()> {
    let Some(dir) = dir else {
        cutile::jit_cache::disable();
        return Ok(());
    };
    let store = cutile::jit_cache::FileSystemJitStore::builder(dir)
        .capacity_bytes(0)
        .open()
        .map_err(|e| Error::Cuda(format!("kernel cache: {e}")))?;
    cutile::jit_cache::enable(Arc::new(store));
    Ok(())
}

/// What the cache did in this process.
#[derive(Clone, Copy, Debug)]
pub struct Stats {
    pub compiled: u64, // kernels compiled by tileiras
    pub loaded: u64,   // kernels read from the cache
    pub written: u64,  // entries written to the cache
    pub errors: u64,   // cache I/O errors
}

pub fn stats() -> Stats {
    let s = cutile::jit_cache::stats();
    Stats {
        compiled: cutile::jit_cache::jit_backend_compile_count(),
        loaded: cutile::jit_cache::jit_disk_hit_count(),
        written: s.puts,
        errors: s.io_errors,
    }
}

/// Compiles every kernel for GPU `target` (e.g. "sm_90") into the cache in
/// use, without launching anything, so no GPU of that kind is needed. Returns
/// each kernel's key, which a launch looks up.
pub fn fill(target: &str) -> Result<Vec<String>> {
    use cutile::compile_api::KernelCompiler;
    use cutile::cutile_compiler::cuda_tile_runtime_utils as rt;
    use cutile::cutile_compiler::hints::CompileOptions;
    use cutile::cutile_compiler::specialization::{DivHint, compute_spec};
    use cutile::cutile_compiler::tile_library::link_tile_libraries;

    let err = |e: &dyn std::fmt::Debug| Error::Cuda(format!("{e:?}"));
    let ptr = 0x1000; // any 16-byte-aligned address gives the same hints
    let options = CompileOptions::default()
        .with_jit_env_overrides()
        .map_err(|e| err(&e))?
        .with_default_tile_libraries();

    // Each specialization is independent. Limit concurrent compiles to keep
    // memory bounded on build hosts with many logical cores.
    use rayon::prelude::*;
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(rayon::current_num_threads().min(4))
        .stack_size(16 * 1024 * 1024)
        .build()
        .map_err(|e| err(&e))?;
    let compile = |v: Variant| {
        // The exact (contiguous) strides go in the specialisation; the stride
        // hint is 1 where a stride is 1 and -1 (known only at launch) elsewhere.
        let shapes: Vec<(Vec<i32>, Vec<i32>)> = v
            .params
            .iter()
            .map(|(_, shape)| {
                let shape: Vec<i32> = shape.iter().map(|&d| d as i32).collect();
                let mut strides = vec![1i32; shape.len()];
                for d in (0..shape.len().saturating_sub(1)).rev() {
                    strides[d] = strides[d + 1] * shape[d + 1];
                }
                (shape, strides)
            })
            .collect();
        let hints: Vec<Vec<i32>> = shapes
            .iter()
            .map(|(_, st)| st.iter().map(|&s| if s == 1 { 1 } else { -1 }).collect())
            .collect();
        let strides: Vec<(&str, &[i32])> = v
            .params
            .iter()
            .zip(&hints)
            .map(|((p, _), h)| (*p, h.as_slice()))
            .collect();
        let specs: Vec<_> = v
            .params
            .iter()
            .zip(&shapes)
            .map(|((p, _), (sh, st))| (*p, compute_spec(ptr, sh, st, 4)))
            .collect();
        let scalars: Vec<(&str, DivHint)> = v
            .scalars
            .iter()
            .map(|&p| (p, DivHint::from_value(16)))
            .collect();
        let compiler = || {
            KernelCompiler::new(v.ast, v.module, v.function)
                .target(target)
                .generics(v.generics.clone())
                .strides(&strides)
                .spec_args(&specs)
                .scalar_hints(&scalars)
        };

        let key = compiler().l2_cache_key().map_err(|e| err(&e))?;
        let artifacts = compiler().compile().map_err(|e| err(&e))?;
        let bytecode = artifacts.bytecode().map_err(|e| err(&e))?;
        let libs = link_tile_libraries(artifacts.module(), &options.tile_libraries)
            .map_err(|e| err(&e))?;
        let tileiras = rt::TileirasOptions::from_compile_options(&options).with_tilelibs(libs);
        let version = rt::selected_bytecode_version().map_err(|e| err(&e))?;
        rt::compile_bytecode_cached(&bytecode, version, target, &tileiras).map_err(|e| err(&e))?;
        Ok(key)
    };
    pool.install(|| variants().into_par_iter().map(compile).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dynamic_counts_are_odd_and_reversible() {
        for n in [0, 1, 2, 3, 64, 1025, 100_000, i32::MAX / 2] {
            let encoded = dynamic_count(n).unwrap();
            assert_eq!(encoded % 2, 1);
            assert_eq!(encoded / 2, n);
        }
        assert!(dynamic_count(usize::MAX).is_err());
        assert!(dynamic_count(-1).is_err());
        assert!(dynamic_count(i32::MAX / 2 + 1).is_err());
    }
}
