//! The errors an operation can return. The Python binding turns each kind into
//! the matching Python exception.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// The arguments are wrong: a shape, a size, a value out of range.
    Invalid(String),
    /// The arguments are valid, but this build or device cannot run them yet.
    Unsupported(String),
    /// The CUDA driver or a kernel launch failed.
    Cuda(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Invalid(m) | Error::Unsupported(m) | Error::Cuda(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn displays_the_message_alone() {
        // The kind becomes the Python exception type; the message is its text.
        assert_eq!(
            Error::Unsupported("odd bits".into()).to_string(),
            "odd bits"
        );
    }
}
