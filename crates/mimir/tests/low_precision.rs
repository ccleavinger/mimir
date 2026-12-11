use mimir::{BF16, F16, Runtime, mimir_global};

#[mimir_global]
fn half_arithmetic(a: &[F16], out: &mut [F16], scalar: F16) {
    let i = global_id.x;
    out[i] = (a[i] + scalar) * (0.5f32 as F16);
}

#[mimir_global]
fn brain_arithmetic(a: &[BF16], out: &mut [BF16], scalar: BF16) {
    let i = global_id.x;
    out[i] = (a[i] + scalar) * (0.5f32 as BF16);
}

#[mimir_global]
fn half_shared(a: &[F16], out: &mut [F16]) {
    #[shared]
    let mut scratch = [0.0f32 as F16; 5usize];
    let i = thread_idx.x;
    scratch[i] = a[i];
    syncthreads();
    out[i] = scratch[4usize - i];
}

#[mimir_global]
fn integer_formats(a: &[usize], signed: &[i32], out: &mut [BF16]) {
    let i = global_id.x;
    out[i] = (a[i] as BF16) + (signed[i] as BF16);
}

#[test]
fn low_precision_spirv_is_valid_without_narrow_capabilities() {
    let runtime = Runtime::new().unwrap();

    for hash in [
        half_arithmetic,
        brain_arithmetic,
        half_shared,
        integer_formats,
        convert_formats,
        half_operations,
        integer_half,
    ] {
        let kernel = runtime.kernel(hash).unwrap();
        let specialized = kernel.ir().specialize_kernel(kernel.index(), &[]).unwrap();
        let words = mimir_codegen_spirv::compile(kernel.ir(), &specialized, [5, 1, 1]).unwrap();

        let path = std::env::temp_dir().join(format!(
            "mimir-low-{}-{}.spv",
            std::process::id(),
            hash.0[0]
        ));

        let bytes: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(&path, bytes).unwrap();

        match std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.1"])
            .arg(&path)
            .output()
        {
            Ok(output) => assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("spirv-val unavailable")
            }
            Err(e) => panic!("{e}"),
        }

        std::fs::remove_file(path).unwrap();
    }
}

#[test]
#[ignore = "requires a Vulkan compute device"]
fn adjacent_halfword_execution() {
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .find(|d| d.backend_name() == "vulkan")
        .unwrap();

    let a: Vec<_> = (0..5).map(|v| F16::from_f32(v as f32)).collect();

    let input = device.buffer_from_slice(&a).unwrap();
    let output = device.buffer_from_slice(&[F16::default(); 5]).unwrap();

    let kernel = runtime.kernel(half_arithmetic).unwrap();

    unsafe {
        device
            .launch(
                &kernel,
                &[],
                [1, 1, 1],
                [5, 1, 1],
                &[
                    mimir::Argument::Buffer(&input),
                    mimir::Argument::Buffer(&output),
                    mimir::Argument::Scalar(mimir::ir::Literal::F16(F16::from_f32(1.0).to_bits())),
                ],
            )
            .unwrap();
    }

    let values = device.read_typed::<F16>(&output).unwrap();
    assert_eq!(
        values.iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
        [0.5, 1.0, 1.5, 2.0, 2.5]
    );
}

#[mimir_global]
fn brain_shared(a: &[BF16], out: &mut [BF16]) {
    #[shared]
    let mut scratch = [0.0f32 as BF16; 5usize];
    let i = thread_idx.x;
    scratch[i] = a[i];
    syncthreads();
    out[i] = scratch[4usize - i];
}

#[test]
fn native_and_mixed_low_precision_paths_pass_vulkan_validation() {
    use mimir_codegen_spirv::{CompileOptions, compile_with_options};
    use mimir_ir::low_precision::LowPrecisionSupport;
    let runtime = Runtime::new().unwrap();
    for (case, support) in [
        LowPrecisionSupport {
            storage16_global: true,
            ..Default::default()
        },
        LowPrecisionSupport {
            storage16_local: true,
            ..Default::default()
        },
        LowPrecisionSupport {
            native_f16: true,
            ..Default::default()
        },
        LowPrecisionSupport {
            native_bf16: true,
            ..Default::default()
        },
        LowPrecisionSupport {
            storage16_global: true,
            storage16_local: true,
            native_f16: true,
            native_bf16: true,
        },
    ]
    .into_iter()
    .enumerate()
    {
        for (kernel_index, hash) in [
            half_arithmetic,
            brain_arithmetic,
            half_shared,
            brain_shared,
            integer_formats,
            convert_formats,
            half_operations,
            integer_half,
        ]
        .into_iter()
        .enumerate()
        {
            let kernel = runtime.kernel(hash).unwrap();
            let spec = kernel.ir().specialize_kernel(kernel.index(), &[]).unwrap();
            let words = compile_with_options(
                kernel.ir(),
                &spec,
                [5, 1, 1],
                CompileOptions {
                    low_precision: support,
                    ..Default::default()
                },
            )
            .unwrap();
            // Check the emitted path itself, independently of capability
            // inspection: native arithmetic, dense stride, and no word atomics.
            use rspirv::{
                dr::Operand as S,
                spirv::{Capability, Decoration, Op},
            };
            let module = rspirv::dr::load_words(&words).unwrap();
            if hash == half_arithmetic || hash == brain_arithmetic {
                let half = hash == half_arithmetic;
                let native = if half {
                    support.native_f16
                } else {
                    support.native_bf16
                };
                let capability = if half {
                    Capability::Float16
                } else {
                    Capability::BFloat16TypeKHR
                };
                assert_eq!(
                    module
                        .capabilities
                        .iter()
                        .any(|i| i.operands == [S::Capability(capability)]),
                    native
                );
                let strides: Vec<_> = module
                    .annotations
                    .iter()
                    .filter_map(|i| match i.operands.as_slice() {
                        [
                            _,
                            S::Decoration(Decoration::ArrayStride),
                            S::LiteralBit32(stride),
                        ] => Some(*stride),
                        _ => None,
                    })
                    .collect();
                assert!(!strides.is_empty());
                assert!(
                    strides
                        .iter()
                        .all(|s| *s == if support.storage16_global { 2 } else { 4 })
                );
                let instructions: Vec<_> = module
                    .functions
                    .iter()
                    .flat_map(|f| &f.blocks)
                    .flat_map(|b| &b.instructions)
                    .collect();
                let has_atomics = instructions.iter().any(|i| {
                    matches!(
                        i.class.opcode,
                        Op::AtomicLoad | Op::AtomicAnd | Op::AtomicOr | Op::AtomicIAdd
                    )
                });
                assert_eq!(has_atomics, !support.storage16_global);
                if half && native {
                    let narrow = module
                        .types_global_values
                        .iter()
                        .find(|i| {
                            i.class.opcode == Op::TypeFloat && i.operands == [S::LiteralBit32(16)]
                        })
                        .unwrap()
                        .result_id;
                    assert!(
                        instructions
                            .iter()
                            .any(|i| i.class.opcode == Op::FAdd && i.result_type == narrow)
                    );
                    assert!(
                        instructions
                            .iter()
                            .any(|i| i.class.opcode == Op::FMul && i.result_type == narrow)
                    );
                }
            }
            let path = std::env::temp_dir().join(format!(
                "mimir-native-low-{}-{case}-{kernel_index}.spv",
                std::process::id()
            ));
            std::fs::write(
                &path,
                words
                    .iter()
                    .flat_map(|w| w.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .unwrap();
            let result = std::process::Command::new("spirv-val")
                .args(["--target-env", "vulkan1.1"])
                .arg(&path)
                .output();
            std::fs::remove_file(path).unwrap();
            match result {
                Ok(output) => assert!(
                    output.status.success(),
                    "case {case}, kernel {kernel_index}: {}",
                    String::from_utf8_lossy(&output.stderr)
                ),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    eprintln!("spirv-val unavailable")
                }
                Err(e) => panic!("{e}"),
            }
        }
    }
}

#[mimir_global]
fn convert_formats(a: &[f32], half: &mut [F16], brain: &mut [BF16]) {
    let i = global_id.x;
    half[i] = a[i] as F16;
    brain[i] = a[i] as BF16;
}

#[mimir_global]
fn integer_half(a: &[usize], out: &mut [F16]) {
    let i = global_id.x;
    out[i] = a[i] as F16;
}

#[mimir_global]
fn half_operations(a: &[F16], b: &[F16], out: &mut [F16]) {
    let i = global_id.x;
    out[i * 5usize] = a[i] + b[i];
    out[i * 5usize + 1usize] = a[i] - b[i];
    out[i * 5usize + 2usize] = a[i] * b[i];
    out[i * 5usize + 3usize] = -a[i];
    out[i * 5usize + 4usize] = (a[i] * b[i]) + a[i];
}

#[test]
#[ignore = "requires a Vulkan compute device"]
fn selected_native_paths_match_format_contracts() {
    use mimir::{Argument, BackendCapabilities, FallbackReason, GpuScalar};
    use std::sync::{Arc, Mutex};
    let runtime = Runtime::new().unwrap();
    let device = runtime
        .devices()
        .unwrap()
        .into_iter()
        .find(|d| d.backend_name() == "vulkan")
        .unwrap();
    let BackendCapabilities::Vulkan(caps) = device.capabilities().backend else {
        unreachable!()
    };
    eprintln!("{}: {:?}", device.name(), caps.low_precision_support());
    assert!(
        caps.optional_feature_error.is_none(),
        "{:?}",
        caps.optional_feature_error
    );
    let reports = Arc::new(Mutex::new(Vec::new()));
    let sink = reports.clone();
    device.set_fallback_reporting(
        mimir::FallbackPolicy::Warn,
        Some(Arc::new(move |d| sink.lock().unwrap().push(d.clone()))),
    );

    // Every finite half midpoint, its two f32 neighbours, both signs, as well
    // as all raw half/bfloat encodings exercise subnormals and special values.
    let mut values = vec![
        0.0,
        -0.0,
        65519.996,
        65520.0,
        -65520.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    for bits in 0..=u16::MAX {
        values.push(F16::from_bits(bits).to_f32());
        values.push(BF16::from_bits(bits).to_f32());
    }
    for bits in 0..0x7bff {
        let lo = F16::from_bits(bits).to_f32();
        let hi = F16::from_bits(bits + 1).to_f32();
        let mid = ((lo as f64 + hi as f64) * 0.5) as f32;
        for value in [
            f32::from_bits(mid.to_bits() - 1),
            mid,
            f32::from_bits(mid.to_bits() + 1),
        ] {
            values.extend([value, -value]);
        }
    }
    while values.len() % 64 != 0 {
        values.push(0.0);
    }
    let n = values.len();
    let input = device.buffer_from_slice(&values).unwrap();
    let half = device.buffer_from_slice(&vec![F16::default(); n]).unwrap();
    let brain = device.buffer_from_slice(&vec![BF16::default(); n]).unwrap();
    let kernel = runtime.kernel(convert_formats).unwrap();
    let args = [
        Argument::Buffer(&input),
        Argument::Buffer(&half),
        Argument::Buffer(&brain),
    ];
    // Pad the conversion corpus to full workgroups; odd lengths are exercised
    // separately below.
    let plan = device
        .inspect_kernel(&kernel, &[], [(n / 64) as u32, 1, 1], [64, 1, 1], &args)
        .unwrap()
        .unwrap();
    assert!(
        reports.lock().unwrap().is_empty(),
        "inspection must not emit warnings"
    );
    assert_eq!(
        plan.reasons
            .contains(&FallbackReason::PackedStorage(F16::TYPE)),
        !caps.storage_buffer16_enabled
    );
    assert_eq!(
        plan.reasons
            .contains(&FallbackReason::SoftwareConversion(F16::TYPE)),
        !caps.low_precision_support().native_f16
    );
    // Deterministic BF16 narrowing is explicitly software even with native type
    // support: Vulkan also permits RTZ for its general BF16 conversion.
    assert!(
        plan.reasons
            .contains(&FallbackReason::SoftwareConversion(BF16::TYPE))
    );
    unsafe {
        device
            .launch(&kernel, &[], [(n / 64) as u32, 1, 1], [64, 1, 1], &args)
            .unwrap();
    }
    for (i, (actual, expected)) in device
        .read_typed::<F16>(&half)
        .unwrap()
        .into_iter()
        .zip(values.iter().copied().map(F16::from_f32))
        .enumerate()
    {
        if expected.to_f32().is_nan() {
            assert!(actual.to_f32().is_nan());
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "f16 cast at {i}: {}",
                values[i]
            );
        }
    }
    for (i, (actual, expected)) in device
        .read_typed::<BF16>(&brain)
        .unwrap()
        .into_iter()
        .zip(values.iter().copied().map(BF16::from_f32))
        .enumerate()
    {
        if expected.to_f32().is_nan() {
            assert!(actual.to_f32().is_nan());
        } else {
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "bf16 cast at {i}: {}",
                values[i]
            );
        }
    }
    let report_count = reports.lock().unwrap().len();
    unsafe {
        device
            .launch(&kernel, &[], [(n / 64) as u32, 1, 1], [64, 1, 1], &args)
            .unwrap();
    }
    assert_eq!(
        reports.lock().unwrap().len(),
        report_count,
        "warnings repeat per variant"
    );

    // Random raw finite operands include underflow, overflow, cancellation, and
    // cases where fusing multiply-add would violate per-operation half rounding.
    let mut seed = 0xabcdu32;
    let mut random_half = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        let raw = seed as u16;
        F16::from_bits(if raw & 0x7c00 == 0x7c00 {
            raw & !0x0400
        } else {
            raw
        })
    };
    let a: Vec<_> = (0..4097).map(|_| random_half()).collect();
    let b: Vec<_> = (0..a.len()).map(|_| random_half()).collect();
    let a_gpu = device.buffer_from_slice(&a).unwrap();
    let b_gpu = device.buffer_from_slice(&b).unwrap();
    let output = device
        .buffer_from_slice(&vec![F16::default(); a.len() * 5])
        .unwrap();
    let kernel = runtime.kernel(half_operations).unwrap();
    let args = [
        Argument::Buffer(&a_gpu),
        Argument::Buffer(&b_gpu),
        Argument::Buffer(&output),
    ];
    let plan = device
        .inspect_kernel(&kernel, &[], [a.len() as u32, 1, 1], [1, 1, 1], &args)
        .unwrap()
        .unwrap();
    if caps.low_precision_support().native_f16 && caps.storage_buffer16_enabled {
        assert!(plan.reasons.is_empty(), "{plan:?}");
    }
    unsafe {
        device
            .launch(&kernel, &[], [a.len() as u32, 1, 1], [1, 1, 1], &args)
            .unwrap();
    }
    let actual = device.read_typed::<F16>(&output).unwrap();
    for (i, (&a, &b)) in a.iter().zip(&b).enumerate() {
        for (op, expected) in [a + b, a - b, a * b, -a, (a * b) + a]
            .into_iter()
            .enumerate()
        {
            let got = actual[i * 5 + op];
            if expected.to_f32().is_nan() {
                assert!(got.to_f32().is_nan());
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "operation {op}, {a:?} {b:?}"
                );
            }
        }
    }
    let integers = [
        0u32,
        1,
        2049,
        32767,
        65504,
        65519,
        65520,
        16777217,
        16842751,
        u32::MAX,
    ];
    let input = device.buffer_from_slice(&integers).unwrap();
    let out = device.buffer_from_slice(&[F16::default(); 10]).unwrap();
    let kernel = runtime.kernel(integer_half).unwrap();
    unsafe {
        device
            .launch(
                &kernel,
                &[],
                [10, 1, 1],
                [1, 1, 1],
                &[Argument::Buffer(&input), Argument::Buffer(&out)],
            )
            .unwrap();
    }
    assert_eq!(
        device
            .read_typed::<F16>(&out)
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        integers
            .iter()
            .map(|v| F16::from_f32(*v as f32).to_bits())
            .collect::<Vec<_>>()
    );

    // Odd shared arrays, reversed indices, and both formats exercise workgroup
    // addressing independently of global-buffer and arithmetic capabilities.
    for (hash, t, data) in [
        (
            half_shared,
            F16::TYPE,
            (0..5)
                .map(|i| F16::from_f32(i as f32).to_bits() as u32)
                .collect::<Vec<_>>(),
        ),
        (
            brain_shared,
            BF16::TYPE,
            (0..5)
                .map(|i| BF16::from_f32(i as f32).to_bits() as u32)
                .collect(),
        ),
    ] {
        let input = device.buffer(t, &data).unwrap();
        let out = device.buffer(t, &[0; 5]).unwrap();
        let kernel = runtime.kernel(hash).unwrap();
        unsafe {
            device
                .launch(
                    &kernel,
                    &[],
                    [1, 1, 1],
                    [5, 1, 1],
                    &[Argument::Buffer(&input), Argument::Buffer(&out)],
                )
                .unwrap();
        }
        assert_eq!(
            device.read(&out).unwrap(),
            data.into_iter().rev().collect::<Vec<_>>()
        );
    }
}
