#![doc = include_str!("../README.md")]
mod emitter;
use emitter::Emitter;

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
