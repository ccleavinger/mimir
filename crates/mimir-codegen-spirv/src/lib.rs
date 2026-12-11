//! Vulkan SPIR-V generation from validated, specialized flat IR.
mod cfg;
mod compile;
mod coop_matrix;
mod inline;
mod interface;
mod low_p;
mod mem;
mod module;
mod native;
mod scalar;
pub use compile::{compile, compile_with_options, uses_distributed_matrices};
pub use coop_matrix::uses_native_matrices;
use mimir_ir::flat::*;
use module::{Compiler, storage_class};
use rspirv::{binary::Assemble, dr::Builder, spirv::*};
use std::collections::BTreeMap;

#[derive(Debug, thiserror::Error)]
#[error("SPIR-V compilation: {0}")]
pub struct CompileError(pub String);

type Result<T> = std::result::Result<T, CompileError>;

fn build<T>(r: std::result::Result<T, rspirv::dr::Error>) -> Result<T> {
    r.map_err(|e| CompileError(e.to_string()))
}

/// Enabled context features and numerical controls. The default is the portable
/// software path. Native f16 additionally requires RTE, denorm, and special-value
/// preservation; callers must have enabled the corresponding Vulkan contracts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompileOptions {
    pub low_precision: mimir_ir::low_precision::LowPrecisionSupport,
    pub preserve_denorm32: bool,
    pub rounding_rte32: bool,
    /// Enabled KHR cooperative matrix + Vulkan memory model contracts.
    pub cooperative_matrices: Vec<mimir_ir::matrix::CooperativeMatrixProperty>,
    /// Required subgroup size enforced by the pipeline; zero disables native matrices.
    pub subgroup_size: u32,
    pub cooperative_bf16: bool,
    pub cooperative_f16: bool,
    /// Enabled subgroup indexed exchange support for scalar lane fragments.
    pub subgroup_shuffle: bool,
}

impl CompileOptions {
    /// Stable value encoding for cache keys; never hash raw Rust/API structs.
    pub fn fingerprint(&self) -> Vec<u8> {
        let p = self.low_precision;
        let mut bytes = vec![
            p.storage16_global as u8,
            p.storage16_local as u8,
            p.native_f16 as u8,
            p.native_bf16 as u8,
            self.preserve_denorm32 as u8,
            self.rounding_rte32 as u8,
        ];

        bytes.extend(self.subgroup_size.to_le_bytes());
        bytes.push(self.cooperative_bf16 as u8);
        bytes.push(self.cooperative_f16 as u8);
        bytes.push(self.subgroup_shuffle as u8);
        bytes.extend((self.cooperative_matrices.len() as u64).to_le_bytes());

        for property in &self.cooperative_matrices {
            bytes.extend(property.fingerprint())
        }

        bytes
    }
}
