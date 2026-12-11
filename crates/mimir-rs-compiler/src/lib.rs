//! Rust syntax frontend for the reusable Mimir AST.
//! Rust memory indices and sizes require `usize`; `u32` remains numeric data.
//! The source distinction is checked before both lower to portable IR u32.
//! GPU usize values remain 32-bit, independent of host pointer width.
pub mod frontend;

mod index_types;
mod resolve;
mod syntax;

mod source;
pub use source::SourceFunction;

pub mod checking;
