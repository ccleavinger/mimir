#![doc = include_str!("../README.md")]
mod emitter;
mod matrix;
mod ptx;
use emitter::Emitter;
pub use matrix::{CudaCode, CudaMatrixForm, CudaTarget, MatrixMode};

use mimir_ir::flat::*;
use std::collections::BTreeMap;

pub const ENTRY_NAME: &str = "mimir_kernel";

#[derive(Debug, thiserror::Error)]
#[error("PTX compilation: {0}")]
pub struct CompileError(pub String);

type Result<T> = std::result::Result<T, CompileError>;

fn emit_function(
    name: &str,
    routine: &Routine,
    returns: Option<ScalarType>,
    entry: bool,
    emitter: Emitter<'_>,
) -> ptx::Function {
    ptx::Function {
        name: name.to_owned(),
        parameters: routine
            .header
            .parameters
            .iter()
            .map(|p| (ptx::Parameter::Formal(p.id.0), emitter::abi_type(p.ty)))
            .collect(),
        result: returns.map(|ty| emitter::abi_type(Type::Scalar(ty))),
        entry,
        body: emitter.routine(routine),
    }
}

/// Emit a self-contained PTX 6.0 module targeting `sm_50` with entry `mimir_kernel`.
/// Parameters follow header order: buffers are 64-bit generic pointers;
/// scalars occupy 32 bits (booleans use 0/1). Workgroup dimensions are read from
/// launch-time special registers, so this output can be reused across block sizes.
/// No CUDA toolkit, libdevice, LLVM, or GPU is required to generate PTX.
pub fn compile(module: &ValidatedModule, specialized: &SpecializedKernel) -> Result<String> {
    compile_scalar_checked(module, specialized, ptx::Target::Baseline)
}

fn compile_scalar_checked(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    target: ptx::Target,
) -> Result<String> {
    verify_specialization(module, specialized)?;
    if matrix::requires_native_matrix(module, specialized) {
        return Err(CompileError(
            "explicit CUDA matrix instructions cannot use scalar lowering".into(),
        ));
    }
    compile_scalar(module, specialized, target)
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
    let required = matrix::requires_native_matrix(module, specialized)
        || matches!(mode, MatrixMode::Native | MatrixMode::Vectorized);
    if mode != MatrixMode::Scalar
        && target.supports_wmma()
        && module.uses_reg_tiles(specialized.kernel_index)
    {
        match compile_native(module, specialized, target, mode == MatrixMode::Vectorized) {
            Ok(code) => return Ok(code),
            Err(error) if required => return Err(error),
            Err(_) => {}
        }
    }
    if required {
        return Err(CompileError(
            "native CUDA matrix lowering requires a supported CUDA target and register tile kernel"
                .into(),
        ));
    }
    let scalar_target = if target.supports_mma() {
        ptx::Target::Ampere
    } else if target.compute_capability >= [7, 5] && target.driver_version >= 11000 {
        ptx::Target::Turing
    } else if target.supports_wmma() {
        ptx::Target::Volta
    } else {
        ptx::Target::Baseline
    };
    Ok(CudaCode {
        ptx: compile_scalar(module, specialized, scalar_target)?,
        native_matrix: false,
        matrix_form: None,
    })
}

fn compile_native(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    target: CudaTarget,
    vectorized: bool,
) -> Result<CudaCode> {
    let kernel = &module.module().kernels[specialized.kernel_index];
    matrix::Plan::select(&kernel.routine, &specialized.kernel, target, vectorized)?;
    let lowered = if vectorized {
        module
            .lower_scalar_mem_tile_accesses(specialized.kernel_index, &specialized.constant_values)
    } else {
        module.lower_mem_tiles_for_matrices(specialized.kernel_index, &specialized.constant_values)
    }
    .map_err(|error| CompileError(error.to_string()))?
    .ok_or_else(|| CompileError("CUDA matrix lowering needs memory tiles".into()))?;
    let spec = lowered
        .specialize_kernel(0, &specialized.constant_values)
        .map_err(|error| CompileError(error.to_string()))?;
    let routine = &lowered.module().kernels[0].routine;
    let plan = matrix::Plan::select(routine, &spec.kernel, target, vectorized)?;
    let names = BTreeMap::new();
    let mut emitter = Emitter::new(&spec.kernel, &names);
    emitter.matrix = Some(&plan);
    let ptx = ptx::Module {
        target: if target.supports_mma() {
            ptx::Target::Ampere
        } else {
            ptx::Target::Volta
        },
        functions: vec![emit_function(ENTRY_NAME, routine, None, true, emitter)],
    };
    let matrix_form = ptx.matrix_form();
    if matrix_form != Some(plan.form) {
        return Err(CompileError(
            "native lowering did not emit the selected CUDA matrix instruction".into(),
        ));
    }
    Ok(CudaCode {
        ptx: ptx.render()?,
        native_matrix: matrix_form.is_some(),
        matrix_form,
    })
}

/// Report whether a prepared graph can use a native CUDA warp matrix form.
pub fn can_use_cuda_mma(
    module: &ValidatedModule,
    spec: &SpecializedKernel,
    target: CudaTarget,
    vectorized: bool,
) -> bool {
    cuda_matrix_form(module, spec, target, vectorized).is_some()
}

/// Predict the instruction family from the specialized graph and launch geometry.
pub fn cuda_matrix_form(
    module: &ValidatedModule,
    spec: &SpecializedKernel,
    target: CudaTarget,
    vectorized: bool,
) -> Option<CudaMatrixForm> {
    if !target.supports_wmma() || verify_specialization(module, spec).is_err() {
        return None;
    }
    let kernel = module.module().kernels.get(spec.kernel_index)?;
    matrix::Plan::select(&kernel.routine, &spec.kernel, target, vectorized)
        .ok()
        .map(|plan| plan.form)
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

fn compile_scalar(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    target: ptx::Target,
) -> Result<String> {
    if let Some(lowered) = module
        .lower_reg_tiles(specialized.kernel_index, &specialized.constant_values)
        .map_err(|e| CompileError(e.to_string()))?
    {
        let spec = lowered
            .specialize_kernel(0, &specialized.constant_values)
            .map_err(|e| CompileError(e.to_string()))?;
        return compile_scalar_checked(&lowered, &spec, target);
    }
    if let Some(lowered) = module
        .lower_mem_tiles(specialized.kernel_index, &specialized.constant_values)
        .map_err(|e| CompileError(e.to_string()))?
    {
        let spec = lowered
            .specialize_kernel(0, &specialized.constant_values)
            .map_err(|e| CompileError(e.to_string()))?;
        return compile_scalar_checked(&lowered, &spec, target);
    }
    let names: BTreeMap<_, _> = specialized
        .functions
        .keys()
        .enumerate()
        .map(|(i, instance)| (instance.clone(), format!("mimir_function{i}")))
        .collect();
    let mut functions = Vec::with_capacity(names.len() + 1);
    for (instance, name) in &names {
        let f = module
            .module()
            .functions
            .iter()
            .find(|f| f.id == instance.function)
            .unwrap();
        let emitter = Emitter::new(&specialized.functions[instance], &names);
        functions.push(emit_function(name, &f.routine, f.returns, false, emitter));
    }
    let kernel = &module.module().kernels[specialized.kernel_index];
    functions.push(emit_function(
        ENTRY_NAME,
        &kernel.routine,
        None,
        true,
        Emitter::new(&specialized.kernel, &names),
    ));
    ptx::Module { target, functions }.render()
}

fn same_specialization(a: &SpecializedRoutine, b: &SpecializedRoutine) -> bool {
    a.constants == b.constants && a.allocations == b.allocations && a.calls == b.calls
}
