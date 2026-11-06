//! The OSD operation: ordered-statistics decoding of a batch of words.
//!
//! On CPU it runs the reference version (`osd.rs`) on each word, across the
//! batch with rayon, in `f64` whatever the element type. There are no GPU
//! kernels yet: a GPU call is refused.
//!
//! All buffers are owned by the caller (PyTorch), laid out as:
//! - `llr`: `[batch, n]` channel logits;
//! - `gm`: `[k, n]` `u8`, the generator matrix, 0 or 1;
//! - `c_hat`: `[batch, n]` the decoded codewords, as 0.0 and 1.0.

use rayon::prelude::*;

use super::osd;
use crate::{Device, Error, Real, Result};

/// The sizes of one call.
#[derive(Clone, Copy, Debug)]
pub struct OsdShape {
    pub batch: usize,
    pub k: usize,
    pub n: usize,
}

/// OSD-decodes `shape.batch` words with flips of up to `t` information bits.
///
/// # Safety
/// Every pointer must be valid on `device` for the sizes in the module
/// header, and `c_hat` must not overlap the inputs.
pub unsafe fn decode_osd<T: Real>(
    c_hat: *mut T,
    llr: *const T,
    gm: *const u8,
    shape: OsdShape,
    t: usize,
    device: Device,
) -> Result<()> {
    if let Device::Cuda { .. } = device {
        return Err(Error::Unsupported(
            "the OSD decoder has no GPU kernels yet".into(),
        ));
    }
    let OsdShape { batch, k, n } = shape;
    if k == 0 || k > n {
        return Err(Error::Invalid(format!(
            "the generator matrix must be [k, n] with 0 < k <= n, got [{k}, {n}]"
        )));
    }
    // SAFETY: the caller guarantees `gm` holds k n bytes on the CPU.
    let gm = unsafe { std::slice::from_raw_parts(gm, k * n) };
    if gm.iter().any(|&b| b > 1) {
        return Err(Error::Invalid("the generator matrix must be binary".into()));
    }
    if batch == 0 {
        return Ok(()); // PyTorch's empty tensors may have null pointers
    }
    // SAFETY: as above, for the [batch, n] buffers.
    let (c_hat, llr) = unsafe {
        (
            std::slice::from_raw_parts_mut(c_hat, batch * n),
            std::slice::from_raw_parts(llr, batch * n),
        )
    };
    c_hat
        .par_chunks_mut(n)
        .zip(llr.par_chunks(n))
        .try_for_each(|(out, llr)| {
            let wide: Vec<f64> = llr.iter().map(|v| v.to_f64()).collect();
            let mut c = vec![0; n];
            osd::decode(gm, k, &wide, t, &mut c)?;
            for (dst, &b) in out.iter_mut().zip(&c) {
                *dst = T::from_f64(f64::from(b));
            }
            Ok(())
        })
}

#[cfg(test)]
mod tests {
    use super::super::osd::tests::{HAMMING, encode};
    use super::*;

    const SHAPE: OsdShape = OsdShape {
        batch: 2,
        k: 4,
        n: 7,
    };

    #[test]
    fn a_batch_decodes_row_by_row() {
        let (c1, c2) = (encode(&[1, 0, 1, 1]), encode(&[0, 1, 1, 0]));
        let mut llr: Vec<f32> = c1
            .iter()
            .chain(&c2)
            .map(|&b| if b == 1 { 2.0 } else { -2.0 })
            .collect();
        llr[3] = -llr[3] * 0.25; // one weak wrong bit in the first word
        let mut c_hat = vec![0.0f32; 14];
        // SAFETY: every buffer has the sizes in the module header.
        unsafe {
            decode_osd(
                c_hat.as_mut_ptr(),
                llr.as_ptr(),
                HAMMING.as_ptr(),
                SHAPE,
                1,
                Device::Cpu,
            )
        }
        .unwrap();
        let expected: Vec<f32> = c1.iter().chain(&c2).map(|&b| f32::from(b)).collect();
        assert_eq!(c_hat, expected);
    }

    #[test]
    fn bad_matrices_and_gpus_are_refused() {
        let (mut c_hat, llr) = (vec![0.0f64; 14], vec![0.0f64; 14]);
        let mut bad = HAMMING;
        bad[0] = 2;
        // SAFETY: the buffers have the sizes in the module header.
        let r = unsafe {
            decode_osd(
                c_hat.as_mut_ptr(),
                llr.as_ptr(),
                bad.as_ptr(),
                SHAPE,
                1,
                Device::Cpu,
            )
        };
        assert!(matches!(r, Err(Error::Invalid(_))));
        let gpu = Device::Cuda {
            index: 0,
            stream: 0,
        };
        // SAFETY: refused before any pointer is read.
        let r = unsafe {
            decode_osd(
                c_hat.as_mut_ptr(),
                llr.as_ptr(),
                HAMMING.as_ptr(),
                SHAPE,
                1,
                gpu,
            )
        };
        assert!(matches!(r, Err(Error::Unsupported(_))));
    }
}
