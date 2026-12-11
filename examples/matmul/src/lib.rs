//! Shared GEMM workloads and reference checks for the matmul and tuning examples.
pub mod benchmark;
pub mod cli;
mod cpu;
mod kernels;
pub mod output;
mod reference;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
