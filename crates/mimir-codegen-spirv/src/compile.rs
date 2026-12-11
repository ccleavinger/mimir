use mimir_ir::flat::{SpecializedKernel, ValidatedModule};

use crate::{CompileError, CompileOptions, Result, coop_matrix, inline, module};

pub fn uses_distributed_matrices(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    workgroup: [u32; 3],
    options: &CompileOptions,
) -> Result<bool> {
    let size = options.subgroup_size;
    if !options.subgroup_shuffle
        || size == 0
        || workgroup.contains(&0)
        || workgroup[0] % size != 0
        || !module.uses_reg_tiles(specialized.kernel_index)
    {
        return Ok(false);
    }
    if !specialized.functions.is_empty() {
        let module = inline::inline(module, specialized)?;
        let spec = module
            .specialize_kernel(0, &[])
            .map_err(|e| CompileError(e.to_string()))?;
        return uses_distributed_matrices(&module, &spec, workgroup, options);
    }
    let routine = &module.module().kernels[specialized.kernel_index].routine;
    if !mimir_ir::flat::subgroup_matrices_are_uniform(routine) {
        return Ok(false);
    }
    mimir_ir::flat::subgroup_tile_budget(routine, &specialized.kernel.constants, size)
        .map_err(|e| CompileError(e.to_string()))
}

/// Workgroup size is a pipeline input and must be included in compilation options.
pub fn compile(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    workgroup: [u32; 3],
) -> Result<Vec<u32>> {
    compile_with_options(module, specialized, workgroup, CompileOptions::default())
}

pub fn compile_with_options(
    module: &ValidatedModule,
    specialized: &SpecializedKernel,
    workgroup: [u32; 3],
    options: CompileOptions,
) -> Result<Vec<u32>> {
    if module.needs_target_specialization(specialized.kernel_index) {
        return Err(CompileError(
            "run specialize_for_target before backend lowering".into(),
        ));
    }

    if module
        .kernel_hash(specialized.kernel_index)
        .map_err(|e| CompileError(e.to_string()))?
        != specialized.identity
    {
        return Err(CompileError(
            "specialization belongs to another kernel".into(),
        ));
    }

    let has_tiles = module.uses_reg_tiles(specialized.kernel_index);
    if has_tiles
        && !specialized.functions.is_empty()
        && (!options.cooperative_matrices.is_empty() || options.subgroup_shuffle)
    {
        let module = inline::inline(module, specialized)?;
        let spec = module
            .specialize_kernel(0, &[])
            .map_err(|e| CompileError(e.to_string()))?;
        return compile_with_options(&module, &spec, workgroup, options);
    }

    if !options.cooperative_matrices.is_empty() && has_tiles {
        if coop_matrix::select(module, specialized, workgroup, &options)?.is_some() {
            let lowered = module
                .lower_mem_tiles_for_matrices(
                    specialized.kernel_index,
                    &specialized.constant_values,
                )
                .map_err(|e| CompileError(e.to_string()))?;
            if let Some(lowered) = lowered {
                let spec = lowered
                    .specialize_kernel(0, &specialized.constant_values)
                    .map_err(|e| CompileError(e.to_string()))?;
                if let Some(matrices) = coop_matrix::select(&lowered, &spec, workgroup, &options)? {
                    return module::emit(&lowered, &spec, workgroup, options, matrices);
                }
            }
        }
    }

    let scalar_tiles = if uses_distributed_matrices(module, specialized, workgroup, &options)? {
        module.lower_reg_tiles_for_subgroup(
            specialized.kernel_index,
            &specialized.constant_values,
            options.subgroup_size,
        )
    } else {
        module.lower_reg_tiles(specialized.kernel_index, &specialized.constant_values)
    };

    if let Some(lowered) = scalar_tiles.map_err(|e| CompileError(e.to_string()))? {
        let spec = lowered
            .specialize_kernel(0, &specialized.constant_values)
            .map_err(|e| CompileError(e.to_string()))?;
        return compile_with_options(&lowered, &spec, workgroup, options);
    }

    if let Some(lowered) = module
        .lower_mem_tiles(specialized.kernel_index, &specialized.constant_values)
        .map_err(|e| CompileError(e.to_string()))?
    {
        let spec = lowered
            .specialize_kernel(0, &specialized.constant_values)
            .map_err(|e| CompileError(e.to_string()))?;
        return compile_with_options(&lowered, &spec, workgroup, options);
    }

    if !specialized.functions.is_empty() {
        let module = inline::inline(module, specialized)?;
        let specialized = module
            .specialize_kernel(0, &[])
            .map_err(|e| CompileError(e.to_string()))?;
        return compile_with_options(&module, &specialized, workgroup, options);
    }

    module::emit(
        module,
        specialized,
        workgroup,
        options,
        coop_matrix::NativePlan::default(),
    )
}
