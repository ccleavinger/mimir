use mimir::ir::*;
use mimir::{Runtime, mimir_global};
#[mimir_global]
fn matrix<const M: usize, const N: usize, const K: usize>(
    a: &[f32],
    b: &[f32],
    c: &[f32],
    out: &mut [f32],
) {
    let av = MemTile::from_slice(a, M, K, Layout::RowMajor);
    let bv = MemTile::from_slice(b, N, K, Layout::RowMajor);
    let bt = bv.transpose();
    let cv = MemTile::from_slice(c, M, N, Layout::RowMajor);
    let dst = MemTile::from_slice_mut(out, M, N, Layout::ColMajor);
    let ar = RegTile::load_a(av, M, K);
    let br = RegTile::load_b(bt, K, N);
    let acc = RegTile::load_acc(cv, M, N);
    let saved = acc;
    let sum = matmul_add(ar, br, acc);
    let twice = matmul_add(ar, br, sum);
    saved.store(dst);
    twice.store(dst);
}
#[mimir_global]
fn matrix_half(a: &[f16], b: &[f16], out: &mut [f32]) {
    let av = MemTile::from_slice(a, 2, 3, Layout::RowMajor);
    let bv = MemTile::from_slice(b, 3, 2, Layout::RowMajor);
    let dst = MemTile::from_slice_mut(out, 2, 2, Layout::RowMajor);
    let ar = RegTile::load_a(av, 2, 3);
    let br = RegTile::load_b(bv, 3, 2);
    let acc = RegTile::fill(2, 2, 1.0);
    let result = matmul_add(ar, br, acc);
    result.store(dst);
}
#[mimir_global]
fn matrix_bfloat(a: &[bf16], b: &[bf16], out: &mut [f32]) {
    let av = MemTile::from_slice(a, 2, 3, Layout::RowMajor);
    let bv = MemTile::from_slice(b, 3, 2, Layout::RowMajor);
    let dst = MemTile::from_slice_mut(out, 2, 2, Layout::RowMajor);
    let ar = RegTile::load_a(av, 2, 3);
    let br = RegTile::load_b(bv, 3, 2);
    let acc = RegTile::fill(2, 2, 1.0);
    let result = matmul_add(ar, br, acc);
    result.store(dst);
}
#[mimir_global]
fn fill_in_loop(out: &mut [f32]) {
    let dst = MemTile::from_slice_mut(out, 4, 3, Layout::RowMajor);
    for i in 0usize..2usize {
        let panel = dst.slice(i * 2usize, 0, 2, 3);
        let acc = RegTile::fill(2, 3, i as f32);
        acc.store(panel);
    }
}
fn source(hash: mimir::KernelHash) -> mimir::KernelHandle {
    Runtime::new().unwrap().kernel(hash).unwrap()
}

#[mimir_global]
fn disagreeing_accumulator_shapes(output: &mut [f32], steps: usize) {
    let cv = MemTile::from_slice_mut(output, 2, 2, Layout::RowMajor);
    let mut accumulator = RegTile::fill(2, 2, 0.0);
    for i in 0usize..steps {
        accumulator = RegTile::fill(4, 4, i as f32);
    }
    accumulator.store(cv);
}

#[test]
fn loop_carried_tile_rejects_mismatched_shapes_even_with_a_zero_trip_path() {
    let kernel = source(disagreeing_accumulator_shapes);
    let spec = kernel.ir().specialize_kernel(kernel.index(), &[]).unwrap();
    let result = mimir_codegen_ptx::compile(kernel.ir(), &spec).unwrap_err();
    assert!(result.to_string().contains("shapes must agree"));
}
fn validate(words: &[u32]) {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.1", "-"])
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{e}"),
    };
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            &words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
#[test]
fn portable_matrix_lowering_validates_and_compiles_on_both_backends() {
    for (hash, constant_values) in [
        (matrix, vec![2, 4, 3]),
        (matrix_half, vec![]),
        (matrix_bfloat, vec![]),
        (fill_in_loop, vec![]),
        (shared_matrix, vec![]),
    ] {
        let source = source(hash);
        let lowered = source
            .ir()
            .lower_reg_tiles(source.index(), &constant_values)
            .unwrap()
            .unwrap();
        lowered.clone().into_module().validate().unwrap();
        assert!(!lowered.uses_reg_tiles(0));
        let lowered = lowered
            .lower_mem_tiles(0, &constant_values)
            .unwrap()
            .unwrap_or(lowered);
        lowered.clone().into_module().validate().unwrap();
        let barriers = |m: &ValidatedModule, index: usize| {
            m.module().kernels[index]
                .routine
                .body
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .filter(|i| matches!(i, Instruction::Barrier))
                .count()
        };
        assert_eq!(barriers(&lowered, 0), barriers(source.ir(), source.index()));
        let spec = source
            .ir()
            .specialize_kernel(source.index(), &constant_values)
            .unwrap();
        let ptx = mimir_codegen_ptx::compile(source.ir(), &spec).unwrap();
        assert!(ptx.contains("%laneid"));
        let spirv = mimir_codegen_spirv::compile(source.ir(), &spec, [8, 1, 1]).unwrap();
        validate(&spirv);
    }
}
#[test]
#[ignore = "requires CUDA or Vulkan compute device"]
fn gpu_matrix_emulation_preserves_ssa_and_reports_fallback() {
    use std::sync::{Arc, Mutex};
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .next()
        .expect("compute device");
    eprintln!(
        "matrix hardware: {} ({})",
        device.name(),
        device.backend_name()
    );
    let reports = Arc::new(Mutex::new(vec![]));
    let captured = reports.clone();
    device.set_fallback_reporting(
        mimir::FallbackPolicy::Warn,
        Some(Arc::new(move |d| captured.lock().unwrap().push(d.clone()))),
    );
    let a = device
        .buffer_from_slice(&[1f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let b = device
        .buffer_from_slice(&[1f32, 0., 1., 0., 1., 0., 2., 0., 2., 0., 2., 0.])
        .unwrap();
    let c = device.buffer_from_slice(&[1f32; 8]).unwrap();
    for block in [[1, 1, 1], [4, 2, 1]] {
        let out = device.buffer_from_slice(&[999f32; 8]).unwrap();
        unsafe {
            device.launch(
                &runtime.kernel(matrix).unwrap(),
                &[2, 4, 3],
                [1; 3],
                block,
                &[
                    mimir::Argument::Buffer(&a),
                    mimir::Argument::Buffer(&b),
                    mimir::Argument::Buffer(&c),
                    mimir::Argument::Buffer(&out),
                ],
            )
        }
        .unwrap();
        assert_eq!(
            device.read_typed::<f32>(&out).unwrap(),
            [9., 21., 5., 11., 17., 41., 9., 21.]
        );
    }
    assert!(
        reports
            .lock()
            .unwrap()
            .iter()
            .any(|d| d.reasons.contains(&mimir::FallbackReason::MatrixEmulation))
    );
    let out = device.buffer_from_slice(&[999f32; 12]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(fill_in_loop).unwrap(),
            &[],
            [1; 3],
            [8, 1, 1],
            &[mimir::Argument::Buffer(&out)],
        )
    }
    .unwrap();
    assert_eq!(
        device.read_typed::<f32>(&out).unwrap(),
        [0., 0., 0., 0., 0., 0., 1., 1., 1., 1., 1., 1.]
    );
    for (hash, is_bf16) in [(matrix_half, false), (matrix_bfloat, true)] {
        let a: Vec<u16> = [1f32, 2., 3., 4., 5., 6.]
            .into_iter()
            .map(|v| {
                if is_bf16 {
                    mimir::BF16::from_f32(v).to_bits()
                } else {
                    mimir::F16::from_f32(v).to_bits()
                }
            })
            .collect();
        // Upload typed buffers so runtime ABI verification sees the primitive.
        let (a, b) = if is_bf16 {
            let a: Vec<_> = a.into_iter().map(mimir::BF16::from_bits).collect();
            let b: Vec<_> = [1f32, 0., 0., 1., 1., 1.]
                .into_iter()
                .map(mimir::BF16::from_f32)
                .collect();
            (
                device.buffer_from_slice(&a).unwrap(),
                device.buffer_from_slice(&b).unwrap(),
            )
        } else {
            let a: Vec<_> = a.into_iter().map(mimir::F16::from_bits).collect();
            let b: Vec<_> = [1f32, 0., 0., 1., 1., 1.]
                .into_iter()
                .map(mimir::F16::from_f32)
                .collect();
            (
                device.buffer_from_slice(&a).unwrap(),
                device.buffer_from_slice(&b).unwrap(),
            )
        };
        let out = device.buffer_from_slice(&[999f32; 4]).unwrap();
        unsafe {
            device.launch(
                &runtime.kernel(hash).unwrap(),
                &[],
                [1; 3],
                [8, 1, 1],
                &[
                    mimir::Argument::Buffer(&a),
                    mimir::Argument::Buffer(&b),
                    mimir::Argument::Buffer(&out),
                ],
            )
        }
        .unwrap();
        assert_eq!(device.read_typed::<f32>(&out).unwrap(), [5., 6., 11., 12.]);
    }
    let out = device.buffer_from_slice(&[999f32; 6]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(helpers::selected).unwrap(),
            &[],
            [1; 3],
            [8, 1, 1],
            &[mimir::Argument::Buffer(&out)],
        )
    }
    .unwrap();
    assert_eq!(device.read_typed::<f32>(&out).unwrap(), [5.; 6]);
    let before = reports.lock().unwrap().len();
    // One invocation keeps this scalar fallback store race-free.
    unsafe {
        device.launch(
            &runtime.kernel(dead_matrix).unwrap(),
            &[0],
            [1; 3],
            [1; 3],
            &[mimir::Argument::Buffer(&out)],
        )
    }
    .unwrap();
    assert_eq!(device.read_typed::<f32>(&out).unwrap()[0], 7.);
    assert_eq!(reports.lock().unwrap().len(), before);
    let a = device
        .buffer_from_slice(&[1f32, 2., 3., 4., 5., 6.])
        .unwrap();
    let b = device
        .buffer_from_slice(&[1f32, 0., 0., 1., 1., 1.])
        .unwrap();
    let out = device.buffer_from_slice(&[999f32; 4]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(shared_matrix).unwrap(),
            &[],
            [1; 3],
            [8, 1, 1],
            &[
                mimir::Argument::Buffer(&a),
                mimir::Argument::Buffer(&b),
                mimir::Argument::Buffer(&out),
            ],
        )
    }
    .unwrap();
    assert_eq!(device.read_typed::<f32>(&out).unwrap(), [4., 5., 10., 11.]);
}

#[mimir_global]
fn incompatible_mma(a: &[f32], b: &[f32], out: &mut [f32]) {
    let av = MemTile::from_slice(a, 2, 3, Layout::RowMajor);
    let bv = MemTile::from_slice(b, 4, 2, Layout::RowMajor);
    let dst = MemTile::from_slice_mut(out, 2, 2, Layout::RowMajor);
    let ar = RegTile::load_a(av, 2, 3);
    let br = RegTile::load_b(bv, 4, 2);
    let acc = RegTile::fill(2, 2, 0.0);
    let result = matmul_add(ar, br, acc);
    result.store(dst);
}
#[mimir_global]
fn inconsistent_view(a: &[f32], out: &mut [f32]) {
    let av = MemTile::from_slice(a, 2, 3, Layout::RowMajor);
    let acc = RegTile::load_acc(av, 2, 2);
    let dst = MemTile::from_slice_mut(out, 2, 2, Layout::RowMajor);
    acc.store(dst);
}
#[mimir_global]
fn fill_shape<const R: usize, const C: usize>(out: &mut [f32]) {
    let dst = MemTile::from_slice_mut(out, R, C, Layout::RowMajor);
    let acc = RegTile::fill(R, C, 0.0);
    acc.store(dst);
}
#[mimir_global]
fn dead_matrix<const R: usize>(out: &mut [f32]) {
    match matrix_engine.capability::<Wmma>() {
        Capability::Capable(native) => {
            native.require();
            let dst = MemTile::from_slice_mut(out, R, R, Layout::RowMajor);
            let acc = RegTile::fill(R, R, 0.0);
            acc.store(dst);
        }
        Capability::Fallback => {
            out[0] = 7.0;
        }
    }
}
#[test]
fn rejects_static_shape_errors_and_prunes_discarded_matrix_resources() {
    for (hash, constant_values, message) in [
        (incompatible_mma, vec![], "multiply dimensions"),
        (inconsistent_view, vec![], "shapes must match"),
        (fill_shape, vec![0, 2], "positive"),
        (fill_shape, vec![u32::MAX, 2], "fit u32"),
    ] {
        let source = source(hash);
        let error = source
            .ir()
            .lower_reg_tiles(source.index(), &constant_values)
            .unwrap_err()
            .to_string();
        assert!(error.contains(message), "{error}");
    }
    let source = source(dead_matrix);
    let prepared = source
        .ir()
        .specialize_for_target(source.index(), &[0], &TargetProfile::default())
        .unwrap();
    prepared.clone().into_module().validate().unwrap();
    assert!(!prepared.uses_reg_tiles(0));
    assert!(prepared.lower_reg_tiles(0, &[0]).unwrap().is_none());
    let spec = prepared.specialize_kernel(0, &[0]).unwrap();
    assert!(
        !mimir_codegen_ptx::compile(&prepared, &spec)
            .unwrap()
            .contains("laneid")
    );
    validate(&mimir_codegen_spirv::compile(&prepared, &spec, [1; 3]).unwrap());
}
#[test]
fn verifier_rejects_register_role_corruption_and_memory_escape() {
    let handle = source(matrix);
    let original = handle.ir().module();
    let mut invalid = original.clone();
    for i in invalid.kernels[handle.index()]
        .routine
        .body
        .blocks
        .iter_mut()
        .flat_map(|b| &mut b.instructions)
    {
        if let Instruction::Value {
            op: ValueOp::MatMulAdd { a, b, .. },
            ..
        } = i
        {
            std::mem::swap(a, b);
            break;
        }
    }
    assert!(
        invalid
            .validate()
            .unwrap_err()
            .to_string()
            .contains("A tile")
    );
    let mut invalid = original.clone();
    let r = &mut invalid.kernels[handle.index()].routine;
    let tile = r
        .header
        .variables
        .iter()
        .find_map(|v| {
            if let Variable::Value {
                id,
                ty: Type::RegTile { .. },
            } = v
            {
                Some(*id)
            } else {
                None
            }
        })
        .unwrap();
    r.body
        .blocks
        .last_mut()
        .unwrap()
        .instructions
        .push(Instruction::Store {
            buffer: Operand::Parameter(ParameterId(3)),
            index: Operand::Literal(Literal::U32(0)),
            value: Operand::Value(tile),
        });
    assert!(
        invalid
            .validate()
            .unwrap_err()
            .to_string()
            .contains("cannot escape")
    );
}

#[mimir::mimir_module]
mod helpers {
    #[device]
    fn fill(out: &mut [f32], value: f32) -> f32 {
        let dst = MemTile::from_slice_mut(out, 2, 3, Layout::RowMajor);
        let acc = RegTile::fill(2, 3, value);
        acc.store(dst);
        return value;
    }
    #[kernel]
    pub fn selected(out: &mut [f32]) {
        let ignored = fill(out, 4.0);
        let ignored = fill(out, 5.0);
    }
}
#[test]
fn matrix_values_are_local_to_helpers() {
    let handle = source(helpers::selected);
    let prepared = handle
        .ir()
        .lower_reg_tiles(handle.index(), &[])
        .unwrap()
        .unwrap();
    prepared.clone().into_module().validate().unwrap();
    assert_eq!(prepared.module().functions.len(), 1);
    let spec = handle.ir().specialize_kernel(handle.index(), &[]).unwrap();
    mimir_codegen_ptx::compile(handle.ir(), &spec).unwrap();
    validate(&mimir_codegen_spirv::compile(handle.ir(), &spec, [8, 1, 1]).unwrap());
}

#[mimir_global]
fn shared_matrix(a: &[f32], b: &[f32], out: &mut [f32]) {
    let av = MemTile::from_slice(a, 2, 3, Layout::RowMajor);
    let bv = MemTile::from_slice(b, 3, 2, Layout::RowMajor);
    #[shared]
    let mut sa = [0f32; 6usize];
    #[shared]
    let mut sb = [0f32; 6usize];
    #[shared]
    let mut sc = [0f32; 4usize];
    let shared_a = MemTile::from_slice_mut(sa, 2, 3, Layout::RowMajor);
    let shared_b = MemTile::from_slice_mut(sb, 3, 2, Layout::RowMajor);
    let shared_c = MemTile::from_slice_mut(sc, 2, 2, Layout::RowMajor);
    tile_copy(av, shared_a);
    tile_copy(bv, shared_b);
    syncthreads();
    let ar = RegTile::load_a(shared_a, 2, 3);
    let br = RegTile::load_b(shared_b, 3, 2);
    let acc = RegTile::fill(2, 2, 0.0);
    let result = matmul_add(ar, br, acc);
    result.store(shared_c);
    syncthreads();
    for i in (thread_idx.x..4usize).step_by(block_dim.x) {
        out[i] = shared_c.load(i / 2usize, i % 2usize);
    }
}
#[test]
fn matrix_lowering_ignores_physical_block_order() {
    let handle = source(fill_in_loop);
    let mut module = handle.ir().module().clone();
    module.kernels[handle.index()].routine.body.blocks.reverse();
    let module = module.validate().unwrap();
    let lowered = module
        .lower_reg_tiles(handle.index(), &[])
        .unwrap()
        .unwrap();
    lowered.clone().into_module().validate().unwrap();
    let spec = module.specialize_kernel(handle.index(), &[]).unwrap();
    validate(&mimir_codegen_spirv::compile(&module, &spec, [8, 1, 1]).unwrap());
}
