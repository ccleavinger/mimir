use mimir::ir::*;
use mimir::{Runtime, mimir_global};

#[mimir_global]
fn nested(a: &[f32], out: &mut [f32], row: usize) {
    let root = MemTile::from_slice(a, 4, 6, Layout::RowMajor);
    let panel = root.slice(1, 2, 2, 3);
    let transposed = panel.transpose();
    let sub = transposed.slice(1, 0, 2, 2);
    let result = MemTile::from_strided_mut(out, 2, 1, 1, 1);
    result.store(row, 0, sub.load(row, 1));
}
#[mimir_global]
fn constant_slice(a: &[usize], out: &mut [usize]) {
    let root = MemTile::from_slice(a, 4, 6, Layout::RowMajor);
    let panel = root.slice(1, 2, 2, 3);
    let transposed = panel.transpose();
    out[0] = transposed.load(1, 1);
}
#[mimir_global]
fn column_major(a: &[usize], out: &mut [usize]) {
    let root = MemTile::from_slice(a, 4, 6, Layout::ColMajor);
    out[0] = root.load(2, 3);
}
#[mimir_global]
fn dynamic(a: &[usize], out: &mut [usize], rows: usize, cols: usize, rs: usize, cs: usize, row: usize, col: usize) {
    let root = MemTile::from_strided(a, rows, cols, rs, cs);
    let panel = root.slice(row, col, 1, 1);
    if row == 0 {
        out[0] = panel.load(0, 0);
    } else {
        out[1] = panel.load(0, 0);
    }
}
#[mimir_global]
fn shared_view(out: &mut [usize]) {
    #[shared]
    let mut shared = [0usize; 16usize];
    let tile = MemTile::from_slice_mut(shared, 4, 4, Layout::RowMajor);
    tile.store(0, thread_idx.x, thread_idx.x + 5);
    syncthreads();
    let transposed = tile.transpose();
    out[thread_idx.x] = transposed.load(thread_idx.x, 0);
}
#[mimir_global]
fn low_precision(a: &[f16], b: &mut [f16], c: &[bf16], d: &mut [bf16]) {
    let a_view = MemTile::from_slice(a, 2, 2, Layout::RowMajor);
    let b_view = MemTile::from_slice_mut(b, 2, 2, Layout::ColMajor);
    b_view.store(1, 0, a_view.load(0, 1));
    let c_view = MemTile::from_slice(c, 2, 2, Layout::ColMajor);
    let d_view = MemTile::from_slice_mut(d, 2, 2, Layout::RowMajor);
    d_view.store(1, 0, c_view.load(0, 1));
}
#[mimir_global]
fn view_with_constant_row<const ROW: usize>(a: &[usize], out: &mut [usize]) {
    let root = MemTile::from_slice(a, 4, 6, Layout::RowMajor);
    let panel = root.slice(ROW, 1, 1, 2);
    out[0] = panel.load(0, 1);
}
fn lowered(hash: mimir::KernelHash, constant_values: &[u32]) -> ValidatedModule {
    let r = Runtime::new().unwrap();
    let handle = r.kernel(hash).unwrap();
    let lowered = handle
        .ir()
        .lower_mem_tiles(handle.index(), constant_values)
        .unwrap()
        .unwrap();
    lowered.clone().into_module().validate().unwrap();
    assert!(
        lowered
            .module()
            .kernels
            .iter()
            .all(|k| k.routine.header.variables.iter().all(|v| !matches!(
                v,
                Variable::Value {
                    ty: Type::MemTile { .. },
                    ..
                }
            )))
    );
    lowered
}
#[test]
fn folds_nested_slice_transpose_and_column_major_offsets() {
    for (hash, constant_values, expected) in [
        (constant_slice, vec![], 15),
        (column_major, vec![], 14),
        (view_with_constant_row, vec![2], 14),
    ] {
        let module = lowered(hash, &constant_values);
        let r = &module.module().kernels[0].routine;
        assert!(r.body.blocks.iter().flat_map(|b| &b.instructions).any(|i| matches!(i, Instruction::Value { op: ValueOp::Load { buffer: Operand::Parameter(ParameterId(0)), index: Operand::Literal(Literal::U32(n)) }, .. } if *n == expected)));
    }
}
#[test]
fn views_preserve_allocations_permissions_and_both_backends_compile() {
    let runtime = Runtime::new().unwrap();
    for hash in [
        nested,
        constant_slice,
        column_major,
        dynamic,
        shared_view,
        low_precision,
        view_with_constant_row,
    ] {
        let kernel = runtime.kernel(hash).unwrap();
        let constant_values: &[u32] = if hash == view_with_constant_row { &[2] } else { &[] };
        let module = lowered(hash, constant_values);
        let count = |m: &ValidatedModule| {
            m.module().kernels[0]
                .routine
                .header
                .variables
                .iter()
                .filter(|v| matches!(v, Variable::Storage { .. }))
                .count()
        };
        assert_eq!(count(kernel.ir()), count(&module));
        let spec = kernel
            .ir()
            .specialize_kernel(kernel.index(), constant_values)
            .unwrap();
        let ptx = mimir_codegen_ptx::compile(kernel.ir(), &spec).unwrap();
        assert!(!ptx.contains("tile"));
        let words = mimir_codegen_spirv::compile(kernel.ir(), &spec, [4, 1, 1]).unwrap();
        validate_spirv(&words);
    }
}
fn validate_spirv(words: &[u32]) {
    use std::io::Write;
    use std::process::{Command, Stdio};
    // Feed the validator directly, avoiding shared temporary filenames.
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{e}"),
    };
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
#[test]
fn rejects_specialized_out_of_bounds_slice() {
    let runtime = Runtime::new().unwrap();
    let kernel = runtime.kernel(view_with_constant_row).unwrap();
    assert!(
        kernel
            .ir()
            .lower_mem_tiles(kernel.index(), &[4])
            .unwrap_err()
            .to_string()
            .contains("slice is out of bounds")
    );
}
#[test]
#[ignore = "requires a CUDA or Vulkan compute device"]
fn gpu_views_match_flat_reference_and_shared_memory() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .next()
        .expect("compute device");
    eprintln!(
        "memory view hardware: {} ({})",
        device.name(),
        device.backend_name()
    );
    let a = device
        .buffer_from_slice(&(0..24).map(|i| i as f32).collect::<Vec<_>>())
        .unwrap();
    let out = device.buffer_from_slice(&[0.0f32; 2]).unwrap();
    let kernel = runtime.kernel(nested).unwrap();
    for row in 0..2 {
        unsafe {
            device.launch(
                &kernel,
                &[],
                [1; 3],
                [1; 3],
                &[
                    mimir::Argument::Buffer(&a),
                    mimir::Argument::Buffer(&out),
                    mimir::Argument::Scalar(Literal::U32(row)),
                ],
            )
        }
        .unwrap();
    }
    assert_eq!(device.read_typed::<f32>(&out).unwrap(), [15.0, 16.0]);
    let out = device.buffer_from_slice(&[0u32; 4]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(shared_view).unwrap(),
            &[],
            [1; 3],
            [4, 1, 1],
            &[mimir::Argument::Buffer(&out)],
        )
    }
    .unwrap();
    assert_eq!(device.read_typed::<u32>(&out).unwrap(), [5, 6, 7, 8]);

    let a = device
        .buffer_from_slice(&(0u32..60).collect::<Vec<_>>())
        .unwrap();
    let out = device.buffer_from_slice(&[0u32; 2]).unwrap();
    for (row, col) in [(0, 1), (2, 3)] {
        let mut args = vec![mimir::Argument::Buffer(&a), mimir::Argument::Buffer(&out)];
        args.extend(
            [3, 4, 10, 2, row, col]
                .into_iter()
                .map(|n| mimir::Argument::Scalar(Literal::U32(n))),
        );
        unsafe {
            device.launch(
                &runtime.kernel(dynamic).unwrap(),
                &[],
                [1; 3],
                [1; 3],
                &args,
            )
        }
        .unwrap();
    }
    assert_eq!(device.read_typed::<u32>(&out).unwrap(), [2, 26]);
    let a = device
        .buffer_from_slice(&[
            mimir::F16::from_f32(1.0),
            mimir::F16::from_f32(2.0),
            mimir::F16::from_f32(3.0),
            mimir::F16::from_f32(4.0),
        ])
        .unwrap();
    let b = device
        .buffer_from_slice(&[mimir::F16::from_f32(0.0); 4])
        .unwrap();
    let c = device
        .buffer_from_slice(&[
            mimir::BF16::from_f32(1.0),
            mimir::BF16::from_f32(2.0),
            mimir::BF16::from_f32(3.0),
            mimir::BF16::from_f32(4.0),
        ])
        .unwrap();
    let d = device
        .buffer_from_slice(&[mimir::BF16::from_f32(0.0); 4])
        .unwrap();
    let args = [
        mimir::Argument::Buffer(&a),
        mimir::Argument::Buffer(&b),
        mimir::Argument::Buffer(&c),
        mimir::Argument::Buffer(&d),
    ];
    unsafe {
        device.launch(
            &runtime.kernel(low_precision).unwrap(),
            &[],
            [1; 3],
            [1; 3],
            &args,
        )
    }
    .unwrap();
    assert_eq!(
        device
            .read_typed::<mimir::F16>(&b)
            .unwrap()
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<_>>(),
        [0.0, 2.0, 0.0, 0.0]
    );
    assert_eq!(
        device
            .read_typed::<mimir::BF16>(&d)
            .unwrap()
            .iter()
            .map(|v| v.to_f32())
            .collect::<Vec<_>>(),
        [0.0, 0.0, 3.0, 0.0]
    );
}

#[test]
fn ir_verifier_rejects_permission_promotion_and_bad_layout_metadata() {
    let runtime = Runtime::new().unwrap();
    let handle = runtime.kernel(constant_slice).unwrap();
    let module = handle.ir().module();
    let mut bad = module.clone();
    if let Type::Buffer { access, .. } = &mut bad.kernels[0].routine.header.parameters[0].ty {
        *access = Access::Write;
    }
    assert!(bad.validate().unwrap_err().to_string().contains("promote"));
    let mut bad = module.clone();
    let instruction = bad.kernels[0]
        .routine
        .body
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
        .find(|i| {
            matches!(
                i,
                Instruction::Value {
                    op: ValueOp::MemTile { .. },
                    ..
                }
            )
        })
        .unwrap();
    if let Instruction::Value {
        op: ValueOp::MemTile { strides, .. },
        ..
    } = instruction
    {
        strides[0] = Operand::Literal(Literal::U32(1));
    }
    assert!(
        bad.validate()
            .unwrap_err()
            .to_string()
            .contains("layout and strides")
    );
    let mut bad = module.clone();
    let instruction = bad.kernels[0]
        .routine
        .body
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
        .find(|i| {
            matches!(
                i,
                Instruction::Value {
                    op: ValueOp::TileSlice { .. },
                    ..
                }
            )
        })
        .unwrap();
    if let Instruction::Value {
        op: ValueOp::TileSlice { origin, .. },
        ..
    } = instruction
    {
        origin[0] = Operand::Literal(Literal::Bool(true));
    }
    assert!(
        bad.validate()
            .unwrap_err()
            .to_string()
            .contains("metadata must be u32")
    );
}

#[mimir::mimir_module]
mod helper_views {
    #[device]
    fn read(a: &[usize], row: usize) -> usize {
        let view = MemTile::from_slice(a, 4, 6, Layout::RowMajor);
        return view.load(row, 1);
    }
    #[kernel]
    pub fn caller(a: &[usize], out: &mut [usize]) {
        out[0] = read(a, 2usize);
    }
}
#[test]
fn views_inside_device_helpers_lower_before_backend_function_handling() {
    let runtime = Runtime::new().unwrap();
    let handle = runtime.kernel(helper_views::caller).unwrap();
    let spec = handle.ir().specialize_kernel(handle.index(), &[]).unwrap();
    assert!(!spec.functions.is_empty());
    mimir_codegen_ptx::compile(handle.ir(), &spec).unwrap();
    validate_spirv(&mimir_codegen_spirv::compile(handle.ir(), &spec, [1; 3]).unwrap());
}
#[test]
fn lowering_selected_kernel_ignores_unrelated_invalid_slice() {
    let runtime = Runtime::new().unwrap();
    let handle = runtime.kernel(constant_slice).unwrap();
    let mut module = handle.ir().module().clone();
    module.kernels.push(module.kernels[0].clone());
    for instruction in module.kernels[0]
        .routine
        .body
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
    {
        if let Instruction::Value {
            op: ValueOp::TileSlice { origin, .. },
            ..
        } = instruction
        {
            origin[0] = Operand::Literal(Literal::U32(999));
        }
    }
    let module = module.validate().unwrap();
    let spec = module.specialize_kernel(1, &[]).unwrap();
    mimir_codegen_ptx::compile(&module, &spec).unwrap();
    validate_spirv(&mimir_codegen_spirv::compile(&module, &spec, [1; 3]).unwrap());
}

#[test]
fn static_storage_bounds_and_address_overflow_are_rejected() {
    let runtime = Runtime::new().unwrap();
    let handle = runtime.kernel(shared_view).unwrap();
    for (rows, cols, expected) in [(4, 5, "backing storage"), (u32::MAX, u32::MAX, "overflow")] {
        let mut module = handle.ir().module().clone();
        for instruction in module.kernels[0]
            .routine
            .body
            .blocks
            .iter_mut()
            .flat_map(|b| &mut b.instructions)
        {
            if let Instruction::Value {
                op: ValueOp::MemTile { shape, strides, .. },
                ..
            } = instruction
            {
                *shape = [
                    Operand::Literal(Literal::U32(rows)),
                    Operand::Literal(Literal::U32(cols)),
                ];
                strides[0] = shape[1];
            }
        }
        let module = module.validate().unwrap();
        assert!(
            module
                .lower_mem_tiles(0, &[])
                .unwrap_err()
                .to_string()
                .contains(expected)
        );
    }
}
