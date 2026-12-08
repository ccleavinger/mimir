use mimir::{Runtime, ir::*, mimir_global};
use mimir_codegen_spirv::{CompileOptions, uses_native_matrices};
use mimir_ir::matrix::CooperativeMatrixProperty;

#[mimir_global]
fn matrix<const M: usize, const N: usize, const K: usize>(a: &[f16], b: &[f16], out: &mut [f32]) {
    let av = MemTile::from_slice(a, M, K, Layout::RowMajor);
    let bv = MemTile::from_slice(b, N, K, Layout::RowMajor);
    let bt = bv.transpose();

    let cv = MemTile::from_slice_mut(out, M, N, Layout::RowMajor);

    let ar = RegTile::load_a(av, M, K);
    let br = RegTile::load_b(bt, K, N);

    let acc = RegTile::fill(M, N, 1.0);

    let saved = acc;

    let result = matmul_add(ar, br, acc);
    let result2 = matmul_add(ar, br, result);

    saved.store(cv);
    result2.store(cv);
}

fn options() -> CompileOptions {
    CompileOptions {
        cooperative_matrices: vec![CooperativeMatrixProperty {
            m: 16,
            n: 16,
            k: 16,
            a: ScalarType::F16,
            b: ScalarType::F16,
            accumulator: ScalarType::F32,
            result: ScalarType::F32,
        }],
        subgroup_size: 32,
        cooperative_f16: true,
        low_precision: mimir_ir::low_precision::LowPrecisionSupport {
            storage16_global: true,
            storage16_local: true,
            ..Default::default()
        },
        ..Default::default()
    }
}

fn source() -> mimir::KernelHandle {
    Runtime::new().unwrap().kernel(matrix).unwrap()
}

#[mimir_global]
fn loop_accumulator(a: &[f16], b: &[f16], output: &mut [f32], steps: usize, replace: bool) {
    let av = MemTile::from_slice(a, 16, 16, Layout::RowMajor);
    let bv = MemTile::from_slice(b, 16, 16, Layout::RowMajor);
    let cv = MemTile::from_slice_mut(output, 16, 16, Layout::RowMajor);
    let ar = RegTile::load_a(av, 16, 16);
    let br = RegTile::load_b(bv, 16, 16);
    let mut acc = RegTile::fill(16, 16, 0.0);
    let initial = acc;
    for i in 0usize..steps {
        if replace && i == 0usize {
            acc = initial;
        } else {
            acc = matmul_add(ar, br, acc);
        }
    }
    acc.store(cv);
}

#[mimir_global]
fn lane_dependent_tile(a: &[f16], b: &[f16], output: &mut [f32]) {
    let av = MemTile::from_slice(a, 512, 16, Layout::RowMajor);
    let at = av.slice(thread_idx.x * 16usize, 0, 16, 16);
    let bv = MemTile::from_slice(b, 16, 16, Layout::RowMajor);
    let cv = MemTile::from_slice_mut(output, 16, 16, Layout::RowMajor);
    let ar = RegTile::load_a(at, 16, 16);
    let br = RegTile::load_b(bv, 16, 16);
    let acc = RegTile::fill(16, 16, 0.0);
    let result = matmul_add(ar, br, acc);
    result.store(cv);
}

#[mimir_global]
fn divergent_tile(output: &mut [f32]) {
    let cv = MemTile::from_slice_mut(output, 16, 16, Layout::RowMajor);
    if thread_idx.x == 0usize {
        let acc = RegTile::fill(16, 16, 1.0);
        acc.store(cv);
    }
}

#[test]
fn controls_and_aligned_lane_dependent_addresses_disable_collective_lowering() {
    let runtime = Runtime::new().unwrap();
    for hash in [lane_dependent_tile, divergent_tile] {
        let kernel = runtime.kernel(hash).unwrap();
        let spec = kernel.ir().specialize_kernel(kernel.index(), &[]).unwrap();
        assert!(!subgroup_matrices_are_uniform(
            &kernel.ir().module().kernels[kernel.index()].routine
        ));
        assert!(!uses_native_matrices(kernel.ir(), &spec, [32, 1, 1], &options()).unwrap());
    }
}

#[test]
fn accumulator_phi_has_a_native_type_and_only_one_final_matrix_store() {
    use rspirv::spirv::Op;
    let kernel = Runtime::new().unwrap().kernel(loop_accumulator).unwrap();
    let spec = kernel.ir().specialize_kernel(kernel.index(), &[]).unwrap();
    let words =
        mimir_codegen_spirv::compile_with_options(kernel.ir(), &spec, [32, 1, 1], options())
            .unwrap();
    validate(&words);
    let generated = rspirv::dr::load_words(words).unwrap();
    let types: Vec<_> = generated
        .all_inst_iter()
        .filter(|i| i.class.opcode == Op::TypeCooperativeMatrixKHR)
        .filter_map(|i| i.result_id)
        .collect();
    assert!(generated.all_inst_iter().any(|i| {
        i.class.opcode == Op::Phi && i.result_type.is_some_and(|id| types.contains(&id))
    }));
    assert_eq!(
        generated
            .all_inst_iter()
            .filter(|i| i.class.opcode == Op::CooperativeMatrixStoreKHR)
            .count(),
        1
    );
    let ptx = mimir_codegen_ptx::compile(kernel.ir(), &spec).unwrap();
    assert!(ptx.contains("st.global"));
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
fn emits_real_cooperative_matrix_instructions_and_vulkan_memory_model() {
    use rspirv::spirv::Op;
    let source = source();

    let spec = source
        .ir()
        .specialize_kernel(source.index(), &[16, 16, 16])
        .unwrap();

    let opts = options();
    assert!(uses_native_matrices(source.ir(), &spec, [32, 1, 1], &opts).unwrap());

    let words =
        mimir_codegen_spirv::compile_with_options(source.ir(), &spec, [32, 1, 1], opts).unwrap();
    validate(&words);

    let module = rspirv::dr::load_words(&words).unwrap();

    for op in [
        Op::TypeCooperativeMatrixKHR,
        Op::CooperativeMatrixLoadKHR,
        Op::CooperativeMatrixMulAddKHR,
        Op::CooperativeMatrixStoreKHR,
    ] {
        assert!(
            module.all_inst_iter().any(|i| i.class.opcode == op),
            "{op:?}"
        );
    }

    assert!(module.memory_model.as_ref().unwrap().operands.contains(
        &rspirv::dr::Operand::MemoryModel(rspirv::spirv::MemoryModel::Vulkan)
    ));
    assert!(!module.all_inst_iter().any(|i| i.class.opcode == Op::FMul));
}

#[test]
fn eligibility_is_exact_and_does_not_enable_partial_subgroups_or_packed_buffers() {
    let s = source();
    let spec = s.ir().specialize_kernel(s.index(), &[16, 16, 16]).unwrap();
    let opts = options();

    for block in [[1, 1, 1], [16, 1, 1], [33, 1, 1], [8, 4, 1]] {
        assert!(!uses_native_matrices(s.ir(), &spec, block, &opts).unwrap())
    }

    for modified in [
        CompileOptions::default(),
        CompileOptions {
            cooperative_f16: false,
            ..opts.clone()
        },
        CompileOptions {
            subgroup_size: 0,
            ..opts.clone()
        },
        CompileOptions {
            low_precision: Default::default(),
            ..opts.clone()
        },
        CompileOptions {
            cooperative_matrices: vec![CooperativeMatrixProperty {
                k: 8,
                ..opts.cooperative_matrices[0]
            }],
            ..opts.clone()
        },
    ] {
        assert!(!uses_native_matrices(s.ir(), &spec, [32, 1, 1], &modified).unwrap());

        let words =
            mimir_codegen_spirv::compile_with_options(s.ir(), &spec, [32, 1, 1], modified).unwrap();

        validate(&words);

        let m = rspirv::dr::load_words(&words).unwrap();
        assert!(
            !m.all_inst_iter()
                .any(|i| i.class.opcode == rspirv::spirv::Op::CooperativeMatrixMulAddKHR)
        );
    }

    let wrong = s.ir().specialize_kernel(s.index(), &[8, 16, 16]).unwrap();
    assert!(!uses_native_matrices(s.ir(), &wrong, [32, 1, 1], &opts).unwrap());

    let mut invalid = s.ir().module().clone();
    let r = &mut invalid.kernels[s.index()].routine;

    for i in r.body.blocks.iter_mut().flat_map(|b| &mut b.instructions) {
        if let Instruction::Value {
            op: ValueOp::MemTile {
                strides, layout, ..
            },
            ..
        } = i
        {
            strides[0] = Operand::Literal(Literal::U32(17));
            *layout = TileLayout::Strided;
            break;
        }
    }

    let invalid = invalid.validate().unwrap();
    let spec = invalid.specialize_kernel(s.index(), &[16, 16, 16]).unwrap();

    assert!(!uses_native_matrices(&invalid, &spec, [32, 1, 1], &opts).unwrap());

    let irregular = s.ir().specialize_kernel(s.index(), &[16, 3, 16]).unwrap();

    let mut irregular_options = opts.clone();
    irregular_options.cooperative_matrices[0].n = 3;

    assert!(!uses_native_matrices(s.ir(), &irregular, [32, 1, 1], &irregular_options).unwrap());

    let mut other = opts.clone();
    other.cooperative_matrices[0].k = 32;

    assert_ne!(opts.fingerprint(), other.fingerprint());
}

#[test]
#[ignore = "requires a Vulkan cooperative-matrix device"]
fn gpu_native_matrix_matches_reference_without_matrix_emulation() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .find(|d| d.backend_name() == "vulkan")
        .expect("Vulkan device");
    let caps = device.capabilities();

    let mimir::BackendCapabilities::Vulkan(caps) = caps.backend else {
        panic!()
    };

    eprintln!(
        "native matrix: {} subgroup={} enabled={} operations={:?}",
        device.name(),
        caps.subgroup_size,
        caps.cooperative_matrix_enabled,
        caps.cooperative_matrix_properties
    );

    assert!(
        caps.cooperative_matrix_enabled,
        "native cooperative matrices were not enabled"
    );

    let property = caps
        .cooperative_matrix_properties
        .iter()
        .find(|p| {
            p.a == ScalarType::F16
                && p.b == ScalarType::F16
                && p.accumulator == ScalarType::F32
                && p.result == ScalarType::F32
        })
        .expect("f16/f32 operation");

    let (m, n, k) = (property.m, property.n, property.k);

    let a: Vec<_> = (0..m * k)
        .map(|i| mimir::F16::from_f32((i % 7) as f32 * 0.125 - 0.375))
        .collect();
    let b: Vec<_> = (0..n * k)
        .map(|i| mimir::F16::from_f32((i % 5) as f32 * 0.125 - 0.25))
        .collect();

    let ag = device.buffer_from_slice(&a).unwrap();
    let bg = device.buffer_from_slice(&b).unwrap();

    let out = device
        .buffer_from_slice(&vec![f32::NAN; (m * n) as usize])
        .unwrap();

    let handle = runtime.kernel(matrix).unwrap();

    let args = [
        mimir::Argument::Buffer(&ag),
        mimir::Argument::Buffer(&bg),
        mimir::Argument::Buffer(&out),
    ];

    let block = [caps.subgroup_size, 1, 1];

    let plan = device
        .inspect_kernel(&handle, &[m, n, k], [1; 3], block, &args)
        .unwrap()
        .unwrap();

    assert_eq!(plan.matrix, mimir::MatrixLowering::Cooperative);
    assert!(
        !plan
            .reasons
            .contains(&mimir::FallbackReason::MatrixEmulation)
    );

    unsafe { device.launch(&handle, &[m, n, k], [1; 3], block, &args) }.unwrap();

    let result = device.read_typed::<f32>(&out).unwrap();

    for row in 0..m {
        for col in 0..n {
            let expected = 1.0
                + 2.0
                    * (0..k)
                        .map(|i| {
                            a[(row * k + i) as usize].to_f32() * b[(col * k + i) as usize].to_f32()
                        })
                        .sum::<f32>();
            assert_eq!(result[(row * n + col) as usize], expected, "[{row},{col}]");
        }
    }
}

#[test]
fn native_components_keep_explicit_f32_and_bf16_formats() {
    use rspirv::{
        dr::Operand as S,
        spirv::{FPEncoding, Op},
    };

    let handle = source();

    for format in [ScalarType::F32, ScalarType::BF16] {
        let mut module = handle.ir().module().clone();

        let r = &mut module.kernels[handle.index()].routine;

        let replace = |ty: &mut Type| match ty {
            Type::Buffer { element, .. }
            | Type::MemTile { element, .. }
            | Type::RegTile { element, .. }
                if *element == ScalarType::F16 =>
            {
                *element = format
            }
            _ => {}
        };

        for p in &mut r.header.parameters {
            replace(&mut p.ty)
        }

        for v in &mut r.header.variables {
            if let Variable::Value { ty, .. } = v {
                replace(ty)
            }
        }

        let module = module.validate().unwrap();
        let spec = module
            .specialize_kernel(handle.index(), &[16, 16, 16])
            .unwrap();

        let mut opts = options();
        opts.cooperative_matrices[0].a = format;
        opts.cooperative_matrices[0].b = format;
        opts.cooperative_bf16 = true;

        let words =
            mimir_codegen_spirv::compile_with_options(&module, &spec, [32, 1, 1], opts).unwrap();

        validate(&words);

        let m = rspirv::dr::load_words(&words).unwrap();

        assert!(
            m.all_inst_iter()
                .any(|i| i.class.opcode == Op::CooperativeMatrixMulAddKHR)
        );

        if format == ScalarType::BF16 {
            assert!(m.all_inst_iter().any(|i| i.class.opcode == Op::TypeFloat
                && i.operands == [S::LiteralBit32(16), S::FPEncoding(FPEncoding::BFloat16KHR)]));
        } else {
            assert!(!m.all_inst_iter().any(|i| i.class.opcode == Op::FConvert));
        }
    }
}

#[mimir::mimir_module]
mod helpers {
    #[device]
    fn multiply(a: &[f16], b: &[f16], out: &mut [f32]) -> usize {
        let av = MemTile::from_slice(a, 16, 16, Layout::RowMajor);
        let bv = MemTile::from_slice(b, 16, 16, Layout::RowMajor);
        let cv = MemTile::from_slice_mut(out, 16, 16, Layout::RowMajor);

        let ar = RegTile::load_a(av, 16, 16);
        let br = RegTile::load_b(bv, 16, 16);

        let acc = RegTile::fill(16, 16, 0.0);

        let result = matmul_add(ar, br, acc);

        result.store(cv);

        return 0usize;
    }

    #[kernel]
    pub fn selected(a: &[f16], b: &[f16], out: &mut [f32]) {
        let ignored = multiply(a, b, out);
        let ignored = multiply(a, b, out);
    }
}

#[test]
fn native_matrix_helpers_inline_with_consistent_shapes_and_types() {
    let k = Runtime::new().unwrap().kernel(helpers::selected).unwrap();
    let s = k.ir().specialize_kernel(k.index(), &[]).unwrap();

    assert!(uses_native_matrices(k.ir(), &s, [32, 1, 1], &options()).unwrap());

    validate(
        &mimir_codegen_spirv::compile_with_options(k.ir(), &s, [32, 1, 1], options()).unwrap(),
    );
}
