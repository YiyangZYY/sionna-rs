//! The real element types an operation accepts: `f32` everywhere, `f64` on CPU
//! for validation.
//!
//! Reference versions compute in `f64`; this converts each element on the way
//! in and out, so one reference serves both precisions.

pub trait Real: Copy + Send + Sync + 'static {
    /// PyTorch's name for the type.
    const NAME: &'static str;
    fn to_f64(self) -> f64;
    fn from_f64(x: f64) -> Self;
}

impl Real for f32 {
    const NAME: &'static str = "float32";
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn from_f64(x: f64) -> Self {
        x as f32
    }
}

impl Real for f64 {
    const NAME: &'static str = "float64";
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f64(x: f64) -> Self {
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_pytorch_dtypes() {
        assert_eq!((f32::NAME, f64::NAME), ("float32", "float64"));
    }

    #[test]
    fn float32_rounds_once_on_the_way_out() {
        assert_eq!(f32::from_f64(0.1), 0.1_f32);
        assert_eq!(f32::to_f64(0.5), 0.5);
        assert_eq!(f64::from_f64(0.1).to_f64(), 0.1);
    }
}
