use mimir::{Runtime, ir::*, mimir_global};
macro_rules! kernel {
    ($name:ident,$t:ident) => {
        #[mimir_global]
        fn $name<const M: usize, const N: usize, const K: usize>(
            a: &[$t],
            b: &[$t],
            out: &mut [f32],
        ) {
            #[shared]
            let mut stage = [0f32 as $t; M * K];
            let av = MemTile::from_slice(a, M, K, Layout::RowMajor);
            let bv = MemTile::from_slice(b, K, N, Layout::RowMajor);
            let shared = MemTile::from_slice_mut(stage, M, K, Layout::RowMajor);
            let dst = MemTile::from_slice_mut(out, M, N, Layout::RowMajor);
            tile_copy(av, shared);
            syncthreads();
            let ar = RegTile::load_a(shared, M, K);
            let br = RegTile::load_b(bv, K, N);
            syncthreads();
            if thread_idx.x == 0usize {
                shared.store(0, 0, -1000f32 as $t);
            }
            syncthreads();
            let acc = RegTile::fill(M, N, 1.0);
            let result = matmul_add(ar, br, acc);
            let alias = result;
            let twice = matmul_add(ar, br, result);
            alias.store(dst);
            twice.store(dst);
        }
    };
}
kernel!(single, f32);
kernel!(half, f16);
kernel!(bfloat, bf16);
fn source(hash: mimir::KernelHash) -> mimir::KernelHandle {
    Runtime::new().unwrap().kernel(hash).unwrap()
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
fn options(size: u32) -> mimir_codegen_spirv::CompileOptions {
    mimir_codegen_spirv::CompileOptions {
        subgroup_size: size,
        subgroup_shuffle: true,
        ..Default::default()
    }
}
#[test]
fn small_tiles_use_lane_values_and_ssa_reductions_without_private_tile_arrays() {
    for hash in [single, half, bfloat] {
        let k = source(hash);
        let module = k
            .ir()
            .lower_reg_tiles_for_subgroup(k.index(), &[3, 5, 4], 32)
            .unwrap()
            .unwrap();
        module.clone().into_module().validate().unwrap();
        let r = &module.module().kernels[0].routine;
        assert!(!r.header.variables.iter().any(|v| matches!(
            v,
            Variable::Storage {
                space: AddressSpace::Local,
                ..
            }
        )));
        assert!(
            r.body
                .blocks
                .iter()
                .flat_map(|b| &b.instructions)
                .any(|i| matches!(
                    i,
                    Instruction::Value {
                        op: ValueOp::SubgroupShuffle { .. },
                        ..
                    }
                ))
        );
        let spec = module.specialize_kernel(0, &[3, 5, 4]).unwrap();
        let ptx = mimir_codegen_ptx::compile(&module, &spec).unwrap();
        assert!(ptx.contains("shfl.sync.idx.b32"));
        let s = k.ir().specialize_kernel(k.index(), &[3, 5, 4]).unwrap();
        let words =
            mimir_codegen_spirv::compile_with_options(k.ir(), &s, [32, 1, 1], options(32)).unwrap();
        validate(&words);
        let generated = rspirv::dr::load_words(&words).unwrap();
        assert!(
            generated
                .all_inst_iter()
                .any(|i| i.class.opcode == rspirv::spirv::Op::GroupNonUniformShuffle)
        );
        assert!(
            !generated
                .all_inst_iter()
                .any(|i| i.class.opcode == rspirv::spirv::Op::CooperativeMatrixMulAddKHR)
        );
    }
}
#[test]
fn partial_subgroups_large_tiles_and_disabled_shuffles_keep_general_fallback() {
    let k = source(single);
    for (shape, block, opts) in [
        ([3, 5, 4], [1, 1, 1], options(32)),
        ([9, 9, 9], [32, 1, 1], options(32)),
        (
            [3, 5, 4],
            [32, 1, 1],
            mimir_codegen_spirv::CompileOptions::default(),
        ),
    ] {
        let s = k.ir().specialize_kernel(k.index(), &shape).unwrap();
        let words = mimir_codegen_spirv::compile_with_options(k.ir(), &s, block, opts).unwrap();
        validate(&words);
        assert!(
            !rspirv::dr::load_words(&words)
                .unwrap()
                .all_inst_iter()
                .any(|i| i.class.opcode == rspirv::spirv::Op::GroupNonUniformShuffle)
        );
    }
}

#[test]
fn two_elements_per_lane_use_shuffles_and_keep_accumulators_in_ssa() {
    let k = source(single);
    let s = k.ir().specialize_kernel(k.index(), &[8, 8, 8]).unwrap();
    let options = options(32);
    assert!(
        mimir_codegen_spirv::uses_distributed_matrices(k.ir(), &s, [32, 1, 1], &options).unwrap()
    );
    let words = mimir_codegen_spirv::compile_with_options(k.ir(), &s, [32, 1, 1], options).unwrap();
    validate(&words);
    let generated = rspirv::dr::load_words(&words).unwrap();
    assert!(
        generated
            .all_inst_iter()
            .filter(|i| i.class.opcode == rspirv::spirv::Op::GroupNonUniformShuffle)
            .count()
            >= 4
    );
}
#[test]
#[ignore = "requires a Vulkan subgroup-shuffle compute device"]
fn gpu_fragments_preserve_snapshots_aliases_quantization_and_surplus_lanes() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .find(|d| d.backend_name() == "vulkan")
        .expect("Vulkan device");
    let mimir::BackendCapabilities::Vulkan(c) = device.capabilities().backend else {
        panic!()
    };
    assert!(c.subgroup_shuffle_supported && c.subgroup_size_control_enabled);
    let a: Vec<f32> = (0..12).map(|i| (i % 7) as f32 * 0.125 - 0.25).collect();
    let b: Vec<f32> = (0..20).map(|i| (i % 5) as f32 * 0.125 - 0.125).collect();
    let expected: Vec<f32> = (0..15)
        .map(|index| {
            1.0 + 2.0
                * (0..4)
                    .map(|j| a[index / 5 * 4 + j] * b[j * 5 + index % 5])
                    .sum::<f32>()
        })
        .collect();
    for hash in [single, half, bfloat] {
        let (ag, bg) = if hash == single {
            (
                device.buffer_from_slice(&a).unwrap(),
                device.buffer_from_slice(&b).unwrap(),
            )
        } else if hash == half {
            (
                device
                    .buffer_from_slice(
                        &a.iter()
                            .copied()
                            .map(mimir::F16::from_f32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                device
                    .buffer_from_slice(
                        &b.iter()
                            .copied()
                            .map(mimir::F16::from_f32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
            )
        } else {
            (
                device
                    .buffer_from_slice(
                        &a.iter()
                            .copied()
                            .map(mimir::BF16::from_f32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
                device
                    .buffer_from_slice(
                        &b.iter()
                            .copied()
                            .map(mimir::BF16::from_f32)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap(),
            )
        };
        let out = device.buffer_from_slice(&[f32::NAN; 15]).unwrap();
        let k = runtime.kernel(hash).unwrap();
        unsafe {
            device.launch(
                &k,
                &[3, 5, 4],
                [1; 3],
                [c.subgroup_size, 1, 1],
                &[
                    mimir::Argument::Buffer(&ag),
                    mimir::Argument::Buffer(&bg),
                    mimir::Argument::Buffer(&out),
                ],
            )
        }
        .unwrap();
        assert_eq!(device.read_typed::<f32>(&out).unwrap(), expected);
    }
}

#[test]
fn shuffle_ir_checks_lane_types_and_zero_subgroup_sizes() {
    let k = source(single);
    assert!(
        k.ir()
            .lower_reg_tiles_for_subgroup(k.index(), &[3, 5, 4], 0)
            .is_err()
    );
    let lowered = k
        .ir()
        .lower_reg_tiles_for_subgroup(k.index(), &[3, 5, 4], 32)
        .unwrap()
        .unwrap();
    for bad_lane in [
        Operand::Literal(Literal::Bool(false)),
        Operand::Literal(Literal::F32(0)),
    ] {
        let mut invalid = lowered.module().clone();
        let op = invalid.kernels[0]
            .routine
            .body
            .blocks
            .iter_mut()
            .flat_map(|b| &mut b.instructions)
            .find_map(|i| {
                if let Instruction::Value {
                    op: ValueOp::SubgroupShuffle { index, .. },
                    ..
                } = i
                {
                    Some(index)
                } else {
                    None
                }
            })
            .unwrap();
        *op = bad_lane;
        assert!(
            invalid
                .validate()
                .unwrap_err()
                .to_string()
                .contains("lane must be u32")
        );
    }
}
