//! Language-neutral, validated GPU intermediate representation.
pub mod flat;

pub mod float;
pub use float::{BF16, F16};

pub mod low_precision;

pub mod matrix;
