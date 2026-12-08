#![doc = include_str!("../README.md")]
mod emitter;
mod matrix;
use emitter::Emitter;
pub use matrix::{CudaCode, CudaTarget, MatrixMode};

use mimir_ir::flat::*;
use std::{collections::BTreeMap, fmt::Write};

pub const ENTRY_NAME: &str = "mimir_kernel";

#[derive(Debug, thiserror::Error)]
#[error("PTX compilation: {0}")]
pub struct CompileError(pub String);

type Result<T> = std::result::Result<T, CompileError>;

fn signature(name: &str, routine: &Routine, returns: Option<ScalarType>, entry: bool) -> String {
    let parameters = routine
        .header
        .parameters
        .iter()
        .map(|p| format!(".param .{} param{}", emitter::abi_type(p.ty), p.id.0))
        .collect::<Vec<_>>()
        .join(", ");
    if entry {
        format!(".visible .entry {name}({parameters})")
    } else {
        let ret = returns
            .map(|t| {
                format!(
                    "(.param .{} return_value) ",
                    emitter::abi_type(Type::Scalar(t))
                )
            })
            .unwrap_or_default();
        format!(".func {ret}{name}({parameters})")
    }
}

/// Emit a self-contained PTX 6.0 module targeting `sm_50` with entry `mimir_kernel`.
/// Parameters follow header order: buffers are 64-bit generic pointers;
/// scalars occupy 32 bits (booleans use 0/1). Workgroup dimensions are read from
/// launch-time special registers, so this output can be reused across block sizes.
/// No CUDA toolkit, libdevice, LLVM, or GPU is required to generate PTX.
pub fn compile(module: &ValidatedModule, specialized: &SpecializedKernel) -> Result<String> {
    verify_specialization(module, specialized)?;
    if matrix::requires_mma(module, specialized) {
        return Err(CompileError(
            "explicit CUDA MMA cannot use scalar lowering".into(),
        ));
    }
    compile_scalar(module, specialized)
}

/// Compile against the device and launch geometry. A required native candidate
/// fails preparation if it cannot implement the complete fragment graph.
pub fn compile_cuda(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    target: CudaTarget,
    mode: MatrixMode,
) -> Result<CudaCode> {
    verify_specialization(module, specialized)?;
    let required = matrix::requires_mma(module, specialized)
        || matches!(mode, MatrixMode::Native | MatrixMode::Vectorized);
    if mode != MatrixMode::Scalar
        && target.supports_mma()
        && module.uses_reg_tiles(specialized.kernel_index)
    {
        let kernel = &module.module().kernels[specialized.kernel_index];
        match matrix::Plan::select(
            &kernel.routine,
            &specialized.kernel,
            target.workgroup,
            mode == MatrixMode::Vectorized,
        ) {
            Ok(_) => {
                let lowered = if mode == MatrixMode::Vectorized {
                    module.lower_scalar_mem_tile_accesses(
                        specialized.kernel_index,
                        &specialized.constant_values,
                    )
                } else {
                    module.lower_mem_tiles_for_matrices(
                        specialized.kernel_index,
                        &specialized.constant_values,
                    )
                }
                .map_err(|error| CompileError(error.to_string()))?
                .ok_or_else(|| CompileError("CUDA MMA needs memory tiles".into()))?;
                let spec = lowered
                    .specialize_kernel(0, &specialized.constant_values)
                    .map_err(|error| CompileError(error.to_string()))?;
                let routine = &lowered.module().kernels[0].routine;
                let plan = matrix::Plan::select(
                    routine,
                    &spec.kernel,
                    target.workgroup,
                    mode == MatrixMode::Vectorized,
                )?;
                let names = BTreeMap::new();
                // The minimum native ISA is accepted by CUDA 11 drivers. The
                // driver specializes this Ampere PTX for the actual target.
                let mut ptx = String::from(".version 7.0\n.target sm_80\n.address_size 64\n\n");
                writeln!(ptx, "{}", signature(ENTRY_NAME, routine, None, true)).unwrap();
                let mut emitter = Emitter::new(&spec.kernel, &names);
                emitter.matrix = Some(&plan);
                ptx.push_str(&emitter.routine(routine));
                return Ok(CudaCode {
                    ptx,
                    native_matrix: true,
                });
            }
            Err(error) if required => return Err(error),
            Err(_) => {}
        }
    }
    if required {
        return Err(CompileError(
            "native CUDA MMA requires CUDA 11+, SM 8.0+, and a supported register tile kernel"
                .into(),
        ));
    }
    Ok(CudaCode {
        ptx: compile_scalar(module, specialized)?,
        native_matrix: false,
    })
}

/// Report whether a prepared graph can use native CUDA warp MMA.
pub fn can_use_cuda_mma(
    module: &ValidatedModule,
    spec: &SpecializedKernel,
    target: CudaTarget,
    vectorized: bool,
) -> bool {
    target.supports_mma()
        && verify_specialization(module, spec).is_ok()
        && module
            .module()
            .kernels
            .get(spec.kernel_index)
            .is_some_and(|kernel| {
                matrix::Plan::select(&kernel.routine, &spec.kernel, target.workgroup, vectorized)
                    .is_ok()
            })
}

fn verify_specialization(module: &ValidatedModule, specialized: &SpecializedKernel) -> Result<()> {
    if module.needs_target_specialization(specialized.kernel_index) {
        return Err(CompileError(
            "run specialize_for_target before backend lowering".into(),
        ));
    }
    // Specialized structures are public and mutable: reconstruct the proof before
    // indexing them, including transitive function identities and allocations.
    let expected = module
        .specialize_kernel(specialized.kernel_index, &specialized.constant_values)
        .map_err(|e| CompileError(e.to_string()))?;
    if expected.identity != specialized.identity
        || !same_specialization(&expected.kernel, &specialized.kernel)
        || expected.functions.len() != specialized.functions.len()
        || expected.functions.iter().any(|(k, v)| {
            specialized
                .functions
                .get(k)
                .is_none_or(|other| !same_specialization(v, other))
        })
    {
        return Err(CompileError(
            "specialization does not match module and kernel constant values".into(),
        ));
    }
    Ok(())
}

fn compile_scalar(module: &ValidatedModule, specialized: &SpecializedKernel) -> Result<String> {
    if let Some(lowered) = module
        .lower_reg_tiles(specialized.kernel_index, &specialized.constant_values)
        .map_err(|e| CompileError(e.to_string()))?
    {
        let spec = lowered
            .specialize_kernel(0, &specialized.constant_values)
            .map_err(|e| CompileError(e.to_string()))?;
        return compile(&lowered, &spec);
    }
    if let Some(lowered) = module
        .lower_mem_tiles(specialized.kernel_index, &specialized.constant_values)
        .map_err(|e| CompileError(e.to_string()))?
    {
        let spec = lowered
            .specialize_kernel(0, &specialized.constant_values)
            .map_err(|e| CompileError(e.to_string()))?;
        return compile(&lowered, &spec);
    }
    let names: BTreeMap<_, _> = specialized
        .functions
        .keys()
        .enumerate()
        .map(|(i, instance)| (instance.clone(), format!("mimir_function{i}")))
        .collect();
    let mut out = String::from(".version 6.0\n.target sm_50\n.address_size 64\n\n");
    for (instance, name) in &names {
        let f = module
            .module()
            .functions
            .iter()
            .find(|f| f.id == instance.function)
            .unwrap();
        writeln!(out, "{};", signature(name, &f.routine, f.returns, false)).unwrap();
    }
    for (instance, name) in &names {
        let f = module
            .module()
            .functions
            .iter()
            .find(|f| f.id == instance.function)
            .unwrap();
        writeln!(out, "{}", signature(name, &f.routine, f.returns, false)).unwrap();
        out.push_str(&Emitter::new(&specialized.functions[instance], &names).routine(&f.routine));
    }
    let kernel = &module.module().kernels[specialized.kernel_index];
    writeln!(
        out,
        "{}",
        signature(ENTRY_NAME, &kernel.routine, None, true)
    )
    .unwrap();
    out.push_str(&Emitter::new(&specialized.kernel, &names).routine(&kernel.routine));
    Ok(out)
}

fn same_specialization(a: &SpecializedRoutine, b: &SpecializedRoutine) -> bool {
    a.constants == b.constants && a.allocations == b.allocations && a.calls == b.calls
}

#[cfg(test)]
mod tests;
