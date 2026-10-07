//! Launching the LDPC decoding kernels on PyTorch's memory and stream.
//!
//! Layouts are those in the header of `../ops.rs`. One decoding call is
//! `start`, then `check` and `variable` for each iteration, then `finish`, all
//! queued on the same stream.

mod decode;

use crate::{Error, Result};
use cutile::cuda_async::device_buffer::DevicePointer;
use cutile::prelude::*;

use super::CheckNodeRule;
use crate::cuda::BLOCK;
use crate::cuda::borrow::context_and_stream;
use crate::cuda::kernel_cache::Variant;
use decode::decode_kernel as k;

/// The widest edge table the kernels take: a node's tile is `[BLOCK, D]`.
pub const MAX_DEGREE: usize = 64;

/// The sizes of one launch, in elements. The callers pad: `rows` to a multiple
/// of [`BLOCK`], the strides to a multiple of 16, the table widths to powers of
/// two.
#[derive(Clone, Copy, Debug)]
pub struct Launch {
    pub rows: usize,
    pub num_cns: usize,
    pub num_vns: usize,
    pub num_edges: usize,
    pub cn_width: usize,    // DC
    pub vn_width: usize,    // DV
    pub vn_stride: usize,   // row length of `llr` and `x_hat`
    pub edge_stride: usize, // row length of `state_in` and `state_out`
}

impl Launch {
    /// Floats in the work buffer: v2c and c2v messages, edge-major, then the
    /// channel LLRs, node-major.
    pub fn work_len(&self) -> usize {
        (2 * self.num_edges + self.num_vns) * self.rows
    }

    fn check(&self) -> Result<()> {
        let Self {
            rows,
            num_cns,
            num_vns,
            num_edges,
            cn_width,
            vn_width,
            vn_stride,
            edge_stride,
        } = *self;
        if rows == 0 || !rows.is_multiple_of(BLOCK) {
            return Err(Error::Invalid(format!(
                "codewords must be a positive multiple of {BLOCK}, got {rows}"
            )));
        }
        for (name, width) in [("check", cn_width), ("variable", vn_width)] {
            if !width.is_power_of_two() || width > MAX_DEGREE {
                return Err(Error::Unsupported(format!(
                    "{name}-node tables must be a power of two up to {MAX_DEGREE} wide, got {width}"
                )));
            }
        }
        if vn_stride < num_vns || edge_stride < num_edges {
            return Err(Error::Invalid("rows shorter than the code".into()));
        }
        if !(vn_stride.is_multiple_of(16) && edge_stride.is_multiple_of(16)) {
            return Err(Error::Invalid(format!(
                "row lengths must be multiples of 16, got {vn_stride} and {edge_stride}"
            )));
        }
        // Offsets are i32 inside the kernels.
        let largest = self
            .work_len()
            .max(rows * vn_stride.max(edge_stride))
            .max(num_cns * cn_width);
        if largest > i32::MAX as usize {
            return Err(Error::Unsupported(format!(
                "{rows} codewords of this code overflow 32-bit offsets: decode fewer at a time"
            )));
        }
        Ok(())
    }
}

fn rule_id(rule: CheckNodeRule) -> u8 {
    match rule {
        CheckNodeRule::BoxplusPhi => 0,
        CheckNodeRule::Boxplus => 1,
        CheckNodeRule::MinSum => 2,
        CheckNodeRule::OffsetMinSum => 3,
    }
}

fn ptr<T>(p: u64) -> DevicePointer<T> {
    // SAFETY: an address only; the kernels' callers guarantee what it points to.
    unsafe { DevicePointer::from_cu_deviceptr(p) }
}

fn gens(parts: &[usize]) -> Vec<String> {
    parts.iter().map(usize::to_string).collect()
}

fn failed<E: std::fmt::Debug>(what: &str) -> impl Fn(E) -> Error + '_ {
    move |e| Error::Cuda(format!("ldpc {what} launch failed: {e:?}"))
}

/// Queues a whole decoding on `stream`.
///
/// - `state_in` is 0 to start from the channel;
/// - `work` holds [`Launch::work_len`] floats the kernels may overwrite.
///
/// # Safety
/// The pointers are live device buffers on GPU `device` of the sizes in the
/// header of `../ops.rs` (padded as [`Launch`] says), `f32` except the `i32`
/// edge tables, kept alive by the caller until the stream has run the kernels.
#[allow(clippy::too_many_arguments)]
pub unsafe fn decode(
    x_hat: u64,
    state_out: u64,
    llr: u64,
    state_in: u64,
    cn_edges: u64,
    vn_edges: u64,
    work: u64,
    launch: Launch,
    rule: CheckNodeRule,
    num_iter: usize,
    llr_max: f32,
    device: usize,
    stream: u64,
) -> Result<()> {
    launch.check()?;
    let (_ctx, stream) = context_and_stream(device, stream)?;
    let Launch {
        rows,
        num_cns,
        num_vns,
        num_edges,
        cn_width,
        vn_width,
        vn_stride,
        edge_stride,
    } = launch;
    let f32_bytes = size_of::<f32>() as u64;
    let v2c = work;
    let c2v = v2c + (num_edges * rows) as u64 * f32_bytes;
    let llr_vn = c2v + (num_edges * rows) as u64 * f32_bytes;
    let (row_blocks, rows_i) = ((rows / BLOCK) as u32, rows as i32);
    let resume = usize::from(state_in != 0);
    // A null state is never read (RESUME is 0); pass a real address anyway.
    let state = if state_in != 0 { state_in } else { llr };

    // SAFETY (every launch below): the memory is as the caller guarantees; the
    // stream orders the launches, so each one sees the previous one's writes.
    let _ = unsafe {
        k::start(
            ptr::<f32>(v2c),
            ptr::<f32>(c2v),
            ptr::<f32>(llr_vn),
            ptr::<f32>(llr),
            ptr::<f32>(state),
            ptr::<i32>(vn_edges),
            rows_i,
            vn_stride as i32,
            edge_stride as i32,
            llr_max,
        )
        .grid((num_vns as u32, row_blocks, 1))
        .generics(gens(&[BLOCK, vn_width, resume]))
        .async_on(&stream)
    }
    .map_err(failed("start"))?;

    let check_generics = gens(&[BLOCK, cn_width, usize::from(rule_id(rule))]);
    for _ in 0..num_iter {
        let _ = unsafe {
            k::check(
                ptr::<f32>(c2v),
                ptr::<f32>(v2c),
                ptr::<i32>(cn_edges),
                rows_i,
                llr_max,
            )
            .grid((num_cns as u32, row_blocks, 1))
            .generics(check_generics.clone())
            .async_on(&stream)
        }
        .map_err(failed("check"))?;
        let _ = unsafe {
            k::variable(
                ptr::<f32>(v2c),
                ptr::<f32>(c2v),
                ptr::<f32>(llr_vn),
                ptr::<i32>(vn_edges),
                rows_i,
                llr_max,
            )
            .grid((num_vns as u32, row_blocks, 1))
            .generics(gens(&[BLOCK, vn_width]))
            .async_on(&stream)
        }
        .map_err(failed("variable"))?;
    }

    let _ = unsafe {
        k::finish(
            ptr::<f32>(x_hat),
            ptr::<f32>(state_out),
            ptr::<f32>(v2c),
            ptr::<f32>(c2v),
            ptr::<f32>(llr_vn),
            ptr::<i32>(vn_edges),
            rows_i,
            vn_stride as i32,
            edge_stride as i32,
            llr_max,
        )
        .grid((num_vns as u32, row_blocks, 1))
        .generics(gens(&[BLOCK, vn_width]))
        .async_on(&stream)
    }
    .map_err(failed("finish"))?;
    Ok(())
}

/// The table widths the shipped kernel cache covers.
const WIDTHS: [usize; 6] = [2, 4, 8, 16, 32, 64];

/// Every kernel this module launches, for filling the shipped kernel cache:
/// each table width, each rule, starting fresh or resuming.
pub(crate) fn variants() -> Vec<Variant> {
    // Every pointer and integer parameter of each kernel (`llr_max` is a float
    // and has no hint).
    let kernel = |function: &'static str, generics: Vec<String>| Variant {
        ast: k::__module_ast_self,
        module: "decode_kernel",
        function,
        generics,
        params: Vec::new(),
        scalars: match function {
            "start" => vec![
                "v2c",
                "c2v",
                "llr_vn",
                "llr",
                "state",
                "vn_edges",
                "rows",
                "vn_stride",
                "edge_stride",
            ],
            "check" => vec!["c2v", "v2c", "cn_edges", "rows"],
            "variable" => vec!["v2c", "c2v", "llr_vn", "vn_edges", "rows"],
            _ => vec![
                "x_hat",
                "state_out",
                "v2c",
                "c2v",
                "llr_vn",
                "vn_edges",
                "rows",
                "vn_stride",
                "edge_stride",
            ],
        },
    };
    let mut out = Vec::new();
    for width in WIDTHS {
        for resume in [0, 1] {
            out.push(kernel("start", gens(&[BLOCK, width, resume])));
        }
        for rule in 0..4 {
            out.push(kernel("check", gens(&[BLOCK, width, rule])));
        }
        out.push(kernel("variable", gens(&[BLOCK, width])));
        out.push(kernel("finish", gens(&[BLOCK, width])));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn launch() -> Launch {
        Launch {
            rows: 2 * BLOCK,
            num_cns: 3,
            num_vns: 7,
            num_edges: 12,
            cn_width: 4,
            vn_width: 4,
            vn_stride: 16,
            edge_stride: 16,
        }
    }

    #[test]
    fn launches_need_padded_sizes() {
        assert!(launch().check().is_ok());
        for rows in [0, BLOCK + 1] {
            let r = Launch { rows, ..launch() }.check();
            assert!(matches!(r, Err(Error::Invalid(_))), "{rows}");
        }
        for width in [3, 128] {
            let r = Launch {
                cn_width: width,
                ..launch()
            }
            .check();
            assert!(matches!(r, Err(Error::Unsupported(_))), "{width}");
        }
        let r = Launch {
            vn_stride: 8,
            ..launch()
        }
        .check();
        assert!(matches!(r, Err(Error::Invalid(_))));
        let r = Launch {
            rows: 1 << 30,
            ..launch()
        }
        .check();
        assert!(matches!(r, Err(Error::Unsupported(_))));
    }

    #[test]
    fn every_shipped_variant_is_one_the_launcher_accepts() {
        // The cache is filled from `variants()`; each width must pass `check`,
        // or the wheel would ship kernels no launch can use.
        let variants = variants();
        assert_eq!(variants.len(), WIDTHS.len() * 8);
        for v in &variants {
            let width: usize = v.generics[1].parse().unwrap();
            let l = Launch {
                cn_width: width,
                vn_width: width,
                ..launch()
            };
            assert!(l.check().is_ok(), "{} {width}", v.function);
        }
    }
}
