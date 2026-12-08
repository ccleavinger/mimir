use mimir::ir::*;
use mimir::{Runtime, mimir_global};

#[mimir_global]
fn padded_copy(input: &[usize], output: &mut [usize], row_stride: usize) {
    let source = MemTile::from_strided(input, 5, 7, row_stride, 1);
    let panel = source.slice(1, 2, 3, 5);
    #[shared]
    let mut shared = [0usize; 24usize];
    let base = MemTile::from_slice_mut(shared, 4, 6, Layout::RowMajor);
    let destination = base.slice(1, 1, 3, 5);
    tile_copy(panel, destination);
    syncthreads();
    let rank = thread_idx.x + block_dim.x * (thread_idx.y + block_dim.y * thread_idx.z);
    let lanes = block_dim.x * block_dim.y * block_dim.z;
    for i in (rank..15usize).step_by(lanes) {
        output[i] = destination.load(i / 5usize, i % 5usize);
    }
}
#[mimir_global]
fn repeated_copy(input: &[usize], output: &mut [usize]) {
    let source = MemTile::from_slice(input, 9, 5, Layout::RowMajor);
    #[shared]
    let mut shared = [0usize; 15usize];
    let destination = MemTile::from_slice_mut(shared, 3, 5, Layout::ColMajor);
    for panel in 0usize..3usize {
        let tile = source.slice(panel * 3usize, 0, 3, 5);
        tile_copy(tile, destination);
        syncthreads();
        for i in (thread_idx.x..15usize).step_by(block_dim.x) {
            output[panel * 15usize + i] = destination.load(i / 5usize, i % 5usize);
        }
        syncthreads();
    }
}
#[mimir_global]
fn copies_before_selection(input: &[usize], output: &mut [usize], rows: usize, cols: usize) {
    let source = MemTile::from_slice(input, rows, cols, Layout::RowMajor);
    #[shared]
    let mut shared = [0usize; 12usize];
    let base = MemTile::from_slice_mut(shared, 4, 3, Layout::ColMajor);
    let destination = base.slice(0, 0, rows, cols);
    tile_copy(source, destination);
    syncthreads();
    tile_copy(source, destination);
    syncthreads();
    if rows > 0usize && cols > 0usize {
        if thread_idx.x == 0usize {
            output[0] = destination.load(0, 0);
        }
    }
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
        Ok(child) => child,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return,
        Err(e) => panic!("{e}"),
    };
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    child.stdin.take().unwrap().write_all(&bytes).unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
}
#[test]
fn collective_copies_lower_to_valid_loops_without_implicit_barriers() {
    let runtime = Runtime::new().unwrap();
    for hash in [padded_copy, repeated_copy, copies_before_selection] {
        let handle = runtime.kernel(hash).unwrap();
        let module = handle
            .ir()
            .lower_mem_tiles(handle.index(), &[])
            .unwrap()
            .unwrap();
        module.clone().into_module().validate().unwrap();
        let instructions = |m: &ValidatedModule| {
            m.module().kernels[0]
                .routine
                .body
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .filter(|i| matches!(i, Instruction::Barrier))
                .count()
        };
        assert_eq!(instructions(handle.ir()), instructions(&module));
        assert!(
            module.module().kernels[0]
                .routine
                .body
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .any(|i| matches!(i, Instruction::CopyElement { .. }))
        );
        let spec = handle.ir().specialize_kernel(handle.index(), &[]).unwrap();
        let ptx = mimir_codegen_ptx::compile(handle.ir(), &spec).unwrap();
        assert!(ptx.contains("ld.global.b32"));
        assert!(ptx.contains("st.shared.b32"));
        validate(&mimir_codegen_spirv::compile(handle.ir(), &spec, [2, 2, 2]).unwrap());
    }
}
#[test]
#[ignore = "requires a CUDA or Vulkan compute device"]
fn gpu_copies_cover_tails_strides_3d_groups_and_stage_reuse() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .next()
        .expect("compute device");
    eprintln!(
        "tile copy hardware: {} ({})",
        device.name(),
        device.backend_name()
    );
    let input = device
        .buffer_from_slice(&(0u32..40).collect::<Vec<_>>())
        .unwrap();
    for block in [[1, 1, 1], [2, 2, 2], [4, 4, 2]] {
        let output = device.buffer_from_slice(&[999u32; 15]).unwrap();
        unsafe {
            device.launch(
                &runtime.kernel(padded_copy).unwrap(),
                &[],
                [1; 3],
                block,
                &[
                    mimir::Argument::Buffer(&input),
                    mimir::Argument::Buffer(&output),
                    mimir::Argument::Scalar(Literal::U32(8)),
                ],
            )
        }
        .unwrap();
        assert_eq!(
            device.read_typed::<u32>(&output).unwrap(),
            [10, 11, 12, 13, 14, 18, 19, 20, 21, 22, 26, 27, 28, 29, 30]
        );
    }
    let input = device
        .buffer_from_slice(&(0u32..45).collect::<Vec<_>>())
        .unwrap();
    let output = device.buffer_from_slice(&[999u32; 45]).unwrap();
    unsafe {
        device.launch(
            &runtime.kernel(repeated_copy).unwrap(),
            &[],
            [1; 3],
            [8, 1, 1],
            &[
                mimir::Argument::Buffer(&input),
                mimir::Argument::Buffer(&output),
            ],
        )
    }
    .unwrap();
    assert_eq!(
        device.read_typed::<u32>(&output).unwrap(),
        (0u32..45).collect::<Vec<_>>()
    );
    for (rows, cols) in [(0, 3), (1, 3), (4, 3), (2, 0)] {
        let output = device.buffer_from_slice(&[999u32]).unwrap();
        unsafe {
            device.launch(
                &runtime.kernel(copies_before_selection).unwrap(),
                &[],
                [1; 3],
                [8, 1, 1],
                &[
                    mimir::Argument::Buffer(&input),
                    mimir::Argument::Buffer(&output),
                    mimir::Argument::Scalar(Literal::U32(rows)),
                    mimir::Argument::Scalar(Literal::U32(cols)),
                ],
            )
        }
        .unwrap();
        assert_eq!(
            device.read_typed::<u32>(&output).unwrap(),
            [if rows == 0 || cols == 0 { 999 } else { 0 }]
        );
    }
}

#[mimir_global]
fn half_bits(input: &[f16], output: &mut [f16]) {
    let source = MemTile::from_slice(input, 1, 17, Layout::RowMajor);
    #[shared]
    let mut shared = [0.0f32 as f16; 17usize];
    let destination = MemTile::from_slice_mut(shared, 1, 17, Layout::RowMajor);
    tile_copy(source, destination);
    syncthreads();
    if thread_idx.x < 17usize {
        output[thread_idx.x] = destination.load(0, thread_idx.x);
    }
}
// A raw scalar readback sink isolates TileCopy's storage-bit contract from the
// numerical conversion semantics of ordinary low-precision scalar loads/stores.
fn bit_kernel(element: ScalarType) -> ValidatedModule {
    let runtime = Runtime::new().unwrap();
    let handle = runtime.kernel(half_bits).unwrap();
    let mut module = handle.ir().module().clone();
    let r = &mut module.kernels[0].routine;
    let removed: std::collections::BTreeSet<_> = r
        .body
        .blocks
        .iter()
        .flat_map(|b| &b.instructions)
        .filter_map(|i| match i {
            Instruction::Value {
                result,
                op: ValueOp::TileLoad { .. },
            } => Some(*result),
            _ => None,
        })
        .collect();
    for block in &mut r.body.blocks {
        block.instructions.retain(
            |i| !matches!(i, Instruction::Value { result, .. } if removed.contains(result)),
        );
        for instruction in &mut block.instructions {
            if let Instruction::Store {
                buffer: Operand::Parameter(ParameterId(1)),
                index,
                ..
            } = instruction
            {
                *instruction = Instruction::CopyElement {
                    source: Operand::Storage(StorageId(0)),
                    source_index: *index,
                    destination: Operand::Parameter(ParameterId(1)),
                    destination_index: *index,
                };
            }
        }
    }
    r.header
        .variables
        .retain(|v| !matches!(v, Variable::Value { id, .. } if removed.contains(id)));
    fn update(ty: &mut Type, element: ScalarType) {
        match ty {
            Type::Buffer { element: e, .. } | Type::MemTile { element: e, .. } => *e = element,
            _ => {}
        }
    }
    for parameter in &mut r.header.parameters {
        update(&mut parameter.ty, element);
    }
    for variable in &mut r.header.variables {
        match variable {
            Variable::Value { ty, .. } => update(ty, element),
            Variable::Storage { element: e, .. } => *e = element,
        }
    }
    module.validate().unwrap()
}
#[test]
fn bit_transport_validates_for_packed_native_and_mixed_storage() {
    use mimir_ir::low_precision::LowPrecisionSupport as Support;
    for element in [
        ScalarType::F16,
        ScalarType::BF16,
        ScalarType::F32,
        ScalarType::I32,
        ScalarType::U32,
        ScalarType::Bool,
    ] {
        let module = bit_kernel(element);
        let spec = module.specialize_kernel(0, &[]).unwrap();
        let ptx = mimir_codegen_ptx::compile(&module, &spec).unwrap();
        assert!(!ptx.contains("cvt.f32.f16"));
        assert!(!ptx.contains("cvt.rn.f16"));
        for support in [
            Support::default(),
            Support {
                storage16_global: true,
                ..Support::default()
            },
            Support {
                storage16_local: true,
                ..Support::default()
            },
            Support {
                native_f16: true,
                ..Support::default()
            },
            Support {
                native_bf16: true,
                ..Support::default()
            },
            Support {
                storage16_global: true,
                storage16_local: true,
                ..Support::default()
            },
            Support {
                storage16_global: true,
                native_f16: true,
                native_bf16: true,
                ..Support::default()
            },
        ] {
            let words = mimir_codegen_spirv::compile_with_options(
                &module,
                &spec,
                [32, 1, 1],
                mimir_codegen_spirv::CompileOptions {
                    low_precision: support,
                    ..Default::default()
                },
            )
            .unwrap();
            let generated = rspirv::dr::load_words(&words).unwrap();
            assert!(
                !generated
                    .all_inst_iter()
                    .any(|i| i.class.opcode == rspirv::spirv::Op::FConvert)
            );
            validate(&words);
        }
    }
}
#[test]
#[ignore = "requires a CUDA or Vulkan compute device"]
fn gpu_tile_copy_preserves_storage_bits_including_signaling_nans() {
    let device = Runtime::new()
        .unwrap()
        .devices()
        .unwrap()
        .into_iter()
        .next()
        .expect("compute device");
    use std::sync::Arc;
    for element in [
        ScalarType::F16,
        ScalarType::BF16,
        ScalarType::F32,
        ScalarType::I32,
        ScalarType::U32,
        ScalarType::Bool,
    ] {
        let bytes = if element.is_low_precision() {
            [
                0u16, 0x8000, 1, 0x7c01, 0x7f81, 0x7fff, 0xffff, 0x1234, 0x4321, 0x7c00, 0xfc00,
                0x7f80, 0xff80, 0x3555, 0x8001, 0x7e00, 0x3c00,
            ]
            .into_iter()
            .flat_map(|n| n.to_le_bytes())
            .collect::<Vec<_>>()
        } else {
            (0u32..17)
                .map(|i| {
                    if element == ScalarType::Bool {
                        i % 2
                    } else {
                        [0, 0x8000_0000, 0x7f80_0001, 0xffff_ffff][i as usize % 4]
                    }
                })
                .flat_map(|n| n.to_le_bytes())
                .collect()
        };
        let input = device.buffer_bytes(element, 17, &bytes).unwrap();
        let output = device
            .buffer_bytes(element, 17, &vec![0; bytes.len()])
            .unwrap();
        let handle = mimir::KernelHandle::new(Arc::new(bit_kernel(element)), 0).unwrap();
        unsafe {
            device.launch(
                &handle,
                &[],
                [1; 3],
                [32, 1, 1],
                &[
                    mimir::Argument::Buffer(&input),
                    mimir::Argument::Buffer(&output),
                ],
            )
        }
        .unwrap();
        assert_eq!(device.read_bytes(&output).unwrap(), bytes, "{element:?}");
    }
}

#[test]
fn statically_mismatched_shapes_fail_before_backend_emission() {
    let runtime = Runtime::new().unwrap();
    let handle = runtime.kernel(padded_copy).unwrap();
    let mut module = handle.ir().module().clone();
    // The first slice is the source panel; shrink one axis while keeping its
    // extent within the backing view so only copy compatibility is violated.
    let source_slice = module.kernels[0]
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
        op: ValueOp::TileSlice { shape, .. },
        ..
    } = source_slice
    {
        shape[1] = Operand::Literal(Literal::U32(4));
    }
    let module = module.validate().unwrap();
    assert!(
        module
            .lower_mem_tiles(0, &[])
            .unwrap_err()
            .to_string()
            .contains("shapes must match")
    );
}
