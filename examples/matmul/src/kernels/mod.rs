//! Scalar baselines and a portable matrix-tile implementation for each format.
pub mod bf16;
pub mod f32;
pub mod fp16;
pub mod portable;

use mimir::KernelHash;

// 64 invocations also fit Vulkan devices with a 128-invocation workgroup limit.
pub const TILE: u32 = 8;

#[derive(Clone)]
pub struct Kernel {
    pub name: &'static str,
    pub hash: KernelHash,
    pub constant_values: Vec<u32>,
    pub block: [u32; 3],
    pub output_tile: [u32; 2],
}

pub fn variants(naive: KernelHash, shared: KernelHash, portable: KernelHash) -> [Kernel; 3] {
    [
        Kernel {
            name: "naive",
            hash: naive,
            constant_values: vec![],
            block: [TILE, TILE, 1],
            output_tile: [TILE, TILE],
        },
        Kernel {
            name: "shared",
            hash: shared,
            constant_values: vec![TILE],
            block: [TILE, TILE, 1],
            output_tile: [TILE, TILE],
        },
        Kernel {
            name: "portable",
            hash: portable,
            constant_values: vec![TILE, TILE, TILE],
            block: [1; 3],
            output_tile: [TILE, TILE],
        },
    ]
}

impl Kernel {
    // Target support filters candidates. Geometry and priority stay in the
    // example, where they can be tuned for the matrix shapes it serves.
    pub fn schedules(
        &self,
        device: &mimir::Device,
        element: mimir::ir::ScalarType,
        shared: &Self,
        workload: [u32; 3],
    ) -> Vec<(Self, mimir::LoweringPreference)> {
        self.schedules_for_backend(&device.capabilities().backend, element, shared, workload)
    }

    fn schedules_for_backend(
        &self,
        backend: &mimir::BackendCapabilities,
        element: mimir::ir::ScalarType,
        shared: &Self,
        workload: [u32; 3],
    ) -> Vec<(Self, mimir::LoweringPreference)> {
        use mimir::ir::ScalarType;
        use mimir::LoweringPreference::*;
        if self.name != "portable" {
            return vec![(self.clone(), ScalarOnly)];
        }
        let mut candidates = vec![];
        if let mimir::BackendCapabilities::Vulkan(caps) = backend {
            let size = caps.subgroup_size;
            if size > 0 && caps.subgroup_size_control_enabled {
                for property in &caps.cooperative_matrix_properties {
                    if caps.cooperative_matrix_enabled
                        && property.a == element
                        && property.b == element
                        && property.accumulator == ScalarType::F32
                        && property.result == ScalarType::F32
                    {
                        candidates.push((
                            self.subgroup_schedule(property.m, property.n, property.k, size),
                            RequireNativeMatrix,
                        ));
                    }
                }
                if caps.subgroup_shuffle_supported {
                    let budget = size.saturating_mul(mimir::ir::SUBGROUP_TILE_ELEMENTS_PER_LANE);
                    for (m, n, k) in [(8, 8, 8), (8, 8, 4), (4, 4, 4)] {
                        if [m * n, m * k, k * n]
                            .into_iter()
                            .all(|elements| elements <= budget)
                        {
                            candidates.push((
                                self.subgroup_schedule(m, n, k, size),
                                RequireDistributedMatrix,
                            ));
                        }
                    }
                }
            }
        }
        if let mimir::BackendCapabilities::Cuda(caps) = backend {
            if element.is_low_precision() && caps.supports_mma_sync() {
                let [m, n, k] = workload;
                for warps in [1, 2, 4] {
                    let width = 8 * warps;
                    let mut vectorized = self.subgroup_schedule(16, width, 16, 32 * warps);
                    vectorized.name = "cuda-mma-vectorized";
                    if m % 16 == 0 && n % width == 0 && k % 16 == 0 {
                        let mut direct = vectorized.clone();
                        direct.name = "cuda-mma-direct-output";
                        direct.hash = if element == ScalarType::BF16 {
                            portable::bf16_direct
                        } else {
                            portable::fp16_direct
                        };
                        candidates.push((direct, RequireNativeMatrixVectorized));
                    }
                    candidates.push((vectorized, RequireNativeMatrixVectorized));
                }
                let mut staged = self.subgroup_schedule(16, 8, 16, 32);
                staged.name = "cuda-mma-staged";
                candidates.push((staged, RequireNativeMatrix));
                let mut explicit = self.subgroup_schedule(16, 8, 16, 32);
                explicit.name = "cuda-matrix-engine";
                explicit.hash = if element == ScalarType::BF16 {
                    portable::bf16_mma_sync
                } else {
                    portable::fp16_mma_sync
                };
                candidates.push((explicit, RequireNativeMatrix));
            }
            if element.is_low_precision()
                && caps.supports_wmma()
                && (element == ScalarType::F16 || caps.supports_mma_sync())
            {
                let mut wmma = self.subgroup_schedule(16, 16, 16, 32);
                wmma.name = "cuda-wmma-staged";
                if element == ScalarType::F16 {
                    wmma.hash = portable::fp16_wmma;
                }
                candidates.push((wmma, RequireNativeMatrixVectorized));
            }
        }
        for tile in [TILE, 4, 16] {
            let mut baseline = shared.clone();
            baseline.constant_values = vec![tile];
            baseline.block = [tile, tile, 1];
            baseline.output_tile = [tile, tile];
            candidates.push((baseline, ScalarOnly));
        }
        candidates
    }

    fn subgroup_schedule(&self, m: u32, n: u32, k: u32, size: u32) -> Self {
        Self {
            name: self.name,
            hash: self.hash,
            constant_values: vec![m, n, k],
            block: [size, 1, 1],
            output_tile: [m, n],
        }
    }
}

#[mimir::mimir_global]
pub fn reset_output(out: &mut [f32], length: usize, sentinel: f32) {
    let i = block_idx.x * block_dim.x + thread_idx.x;
    if i < length {
        out[i] = sentinel;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{path::Path, process::Command};

    pub(super) fn check_tool(
        tool: &str,
        args: &[&str],
        input: &Path,
        source: &[u8],
        output: Option<&Path>,
    ) {
        std::fs::write(input, source).unwrap();
        let result = Command::new(tool).args(args).arg(input).output();
        std::fs::remove_file(input).unwrap();
        if let Some(path) = output.filter(|p| p.exists()) {
            std::fs::remove_file(path).unwrap();
        }
        match result {
            Ok(result) => assert!(
                result.status.success(),
                "{tool}: {}",
                String::from_utf8_lossy(&result.stderr)
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("{tool} unavailable; skipped external validation")
            }
            Err(e) => panic!("{tool}: {e}"),
        }
    }

    #[test]
    fn all_kernels_compile_and_validate() {
        let runtime = mimir::Runtime::new().unwrap();
        for (format, variants) in [
            ("f32", variants(f32::naive, f32::shared, portable::f32)),
            ("fp16", variants(fp16::naive, fp16::shared, portable::fp16)),
            ("bf16", variants(bf16::naive, bf16::shared, portable::bf16)),
        ] {
            for variant in variants {
                let kernel = runtime.kernel(variant.hash).unwrap();
                let spec = kernel
                    .ir()
                    .specialize_kernel(kernel.index(), &variant.constant_values)
                    .unwrap();
                let words =
                    mimir_codegen_spirv::compile(kernel.ir(), &spec, variant.block).unwrap();
                let prefix = std::env::temp_dir().join(format!(
                    "mimir-matmul-demo-{}-{format}-{}",
                    std::process::id(),
                    variant.name
                ));
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                check_tool(
                    "spirv-val",
                    &["--target-env", "vulkan1.1"],
                    &prefix.with_extension("spv"),
                    &bytes,
                    None,
                );
                let ptx = mimir_codegen_ptx::compile(kernel.ir(), &spec).unwrap();
                let cubin = prefix.with_extension("cubin");
                check_tool(
                    "ptxas",
                    &[
                        "--gpu-name",
                        "sm_50",
                        "--output-file",
                        cubin.to_str().unwrap(),
                    ],
                    &prefix.with_extension("ptx"),
                    ptx.as_bytes(),
                    Some(&cubin),
                );
            }
        }
    }
}

#[cfg(test)]
mod native_tests {
    use super::*;
    #[test]
    fn staged_portable_kernel_emits_native_khr_matrices() {
        use mimir::ir::ScalarType;
        let runtime = mimir::Runtime::new().unwrap();
        let k = runtime.kernel(portable::fp16).unwrap();
        let selected = k
            .ir()
            .specialize_for_target(
                k.index(),
                &[16, 16, 16],
                &mimir::ir::TargetProfile::new([mimir::ir::CapabilityKind::CooperativeMatrix]),
            )
            .unwrap();
        let spec = selected.specialize_kernel(0, &[16, 16, 16]).unwrap();
        let options = mimir_codegen_spirv::CompileOptions {
            subgroup_size: 64,
            cooperative_f16: true,
            cooperative_matrices: vec![mimir::ir::CooperativeMatrixProperty {
                m: 16,
                n: 16,
                k: 16,
                a: ScalarType::F16,
                b: ScalarType::F16,
                accumulator: ScalarType::F32,
                result: ScalarType::F32,
            }],
            low_precision: mimir::ir::LowPrecisionSupport {
                storage16_global: true,
                storage16_local: true,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(
            mimir_codegen_spirv::uses_native_matrices(&selected, &spec, [64, 1, 1], &options)
                .unwrap()
        );
        let words =
            mimir_codegen_spirv::compile_with_options(&selected, &spec, [64, 1, 1], options)
                .unwrap();
        let input = std::env::temp_dir().join(format!(
            "mimir-native-tile-matmul-{}.spv",
            std::process::id()
        ));
        std::fs::write(
            &input,
            words
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let result = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.1"])
            .arg(&input)
            .output();
        std::fs::remove_file(input).unwrap();
        match result {
            Ok(result) => assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => panic!("{e}"),
        }
    }
}

#[cfg(test)]
mod cuda_matrix_tests {
    use super::*;
    use mimir::ir::{CapabilityKind, TargetProfile};
    use mimir_codegen_ptx::{compile_cuda, CudaTarget, MatrixMode};

    fn target(workgroup: [u32; 3]) -> CudaTarget {
        CudaTarget {
            compute_capability: [8, 7],
            driver_version: 11040,
            workgroup,
        }
    }

    fn compile_case(
        hash: KernelHash,
        constants: &[u32],
        target: CudaTarget,
        mode: MatrixMode,
    ) -> Result<mimir_codegen_ptx::CudaCode, mimir_codegen_ptx::CompileError> {
        let kernel = mimir::Runtime::new().unwrap().kernel(hash).unwrap();
        let mut features = vec![CapabilityKind::TileCopy];
        if target.supports_wmma() && mode != MatrixMode::Scalar {
            features.push(CapabilityKind::Wmma);
        }
        if target.supports_mma() && mode != MatrixMode::Scalar {
            features.push(CapabilityKind::MmaSync);
        }
        let selected = kernel
            .ir()
            .specialize_for_target(kernel.index(), constants, &TargetProfile::new(features))
            .unwrap();
        let spec = selected.specialize_kernel(0, constants).unwrap();
        compile_cuda(&selected, &spec, target, mode)
    }

    #[test]
    fn cuda_default_order_prefers_native_tiles_and_keeps_scalar_candidates() {
        use mimir::ir::ScalarType::{BF16, F16, F32};
        use mimir::{BackendCapabilities, CudaCapabilities, LoweringPreference::*};

        let kernels = variants(bf16::naive, bf16::shared, portable::bf16);
        let ampere = target([32, 1, 1]);
        let backend = |target: CudaTarget| {
            BackendCapabilities::Cuda(CudaCapabilities {
                compute_capability: target.compute_capability,
                driver_version: target.driver_version,
                emitted_ptx: [7, 0],
            })
        };
        for (workload, name) in [
            ([1024, 1024, 1024], "cuda-mma-direct-output"),
            ([33, 47, 29], "cuda-mma-vectorized"),
        ] {
            let schedules =
                kernels[2].schedules_for_backend(&backend(ampere), BF16, &kernels[1], workload);
            let (first, preference) = &schedules[0];
            assert_eq!(first.name, name);
            assert_eq!(*preference, RequireNativeMatrixVectorized);
            let code = compile_case(
                first.hash,
                &first.constant_values,
                CudaTarget {
                    workgroup: first.block,
                    ..ampere
                },
                MatrixMode::Vectorized,
            )
            .unwrap();
            assert!(code
                .ptx
                .contains("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"));
            assert!(schedules
                .last()
                .is_some_and(|(_, mode)| *mode == ScalarOnly));
        }
        let volta = backend(CudaTarget {
            compute_capability: [7, 0],
            driver_version: 10000,
            ..ampere
        });
        let fp16 = variants(fp16::naive, fp16::shared, portable::fp16);
        let schedules = fp16[2].schedules_for_backend(&volta, F16, &fp16[1], [1024; 3]);
        assert_eq!(schedules[0].0.name, "cuda-wmma-staged");
        for (backend, element) in [(volta, BF16), (backend(ampere), F32)] {
            let schedules =
                kernels[2].schedules_for_backend(&backend, element, &kernels[1], [1024; 3]);
            assert!(schedules.iter().all(|(_, mode)| *mode == ScalarOnly));
        }
    }

    fn assemble_cuda_matrix(name: &str, architecture: &str, ptx: &str) {
        let source = std::env::temp_dir().join(format!(
            "mimir-{architecture}-{}-{name}.ptx",
            std::process::id()
        ));
        let cubin = source.with_extension("cubin");
        super::tests::check_tool(
            "ptxas",
            &[
                "--gpu-name",
                architecture,
                "--output-file",
                cubin.to_str().unwrap(),
            ],
            &source,
            ptx.as_bytes(),
            None,
        );
        if cubin.exists() {
            let result = std::process::Command::new("cuobjdump")
                .arg("--dump-sass")
                .arg(&cubin)
                .output();
            std::fs::remove_file(cubin).unwrap();
            match result {
                Ok(result) => {
                    assert!(
                        result.status.success(),
                        "{}",
                        String::from_utf8_lossy(&result.stderr)
                    );
                    assert!(
                        String::from_utf8_lossy(&result.stdout).contains("HMMA"),
                        "{name} did not assemble to HMMA"
                    );
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => panic!("{error}"),
            }
        }
    }

    #[test]
    fn cuda_ampere_matrix_candidates_emit_register_mma_and_optionally_assemble() {
        for (name, hash, columns, threads, mode) in [
            ("portable", portable::fp16, 8, 32, MatrixMode::Auto),
            (
                "explicit",
                portable::fp16_mma_sync,
                8,
                32,
                MatrixMode::Native,
            ),
            ("vectorized", portable::fp16, 16, 64, MatrixMode::Vectorized),
            (
                "direct",
                portable::fp16_direct,
                32,
                128,
                MatrixMode::Vectorized,
            ),
        ] {
            let code =
                compile_case(hash, &[16, columns, 16], target([threads, 1, 1]), mode).unwrap();
            assert!(code.native_matrix);
            assert!(code.ptx.starts_with(".version 7.0\n.target sm_80"));
            assert!(code
                .ptx
                .contains("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"));
            assert!(code
                .ptx
                .contains("ldmatrix.sync.aligned.m8n8.x4.shared.b16"));
            assert!(code
                .ptx
                .contains("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16"));
            assert_eq!(
                code.ptx.contains("ld.global.v4.b32"),
                mode == MatrixMode::Vectorized
            );
            assert!(code.ptx.contains("st.global.f32"));
            if name == "direct" {
                assert!(!code.ptx.contains("st.shared.f32"));
                assert!(!code.ptx.contains("st.shared.v2.f32"));
            } else {
                assert!(code.ptx.contains("st.shared.v2.f32"));
            }
            assemble_cuda_matrix(name, "sm_87", &code.ptx);
        }
    }

    #[test]
    fn cuda_bfloat16_and_wmma_assemble_at_their_minimum_targets() {
        let volta = CudaTarget {
            compute_capability: [7, 0],
            driver_version: 10000,
            ..target([32, 1, 1])
        };
        for (name, hash, cols, device, mode, op, isa) in [
            (
                "bf16-portable",
                portable::bf16,
                8,
                target([32, 1, 1]),
                MatrixMode::Auto,
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
                "sm_87",
            ),
            (
                "bf16-explicit",
                portable::bf16_mma_sync,
                8,
                target([32, 1, 1]),
                MatrixMode::Native,
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
                "sm_87",
            ),
            (
                "bf16-vector",
                portable::bf16_direct,
                32,
                target([128, 1, 1]),
                MatrixMode::Vectorized,
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
                "sm_87",
            ),
            (
                "fp16-wmma",
                portable::fp16_wmma,
                16,
                volta,
                MatrixMode::Native,
                "wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32",
                "sm_70",
            ),
            (
                "fp16-wmma-vector",
                portable::fp16_wmma,
                16,
                volta,
                MatrixMode::Vectorized,
                "wmma.mma.sync.aligned.row.row.m16n16k16.f32.f32",
                "sm_70",
            ),
            (
                "bf16-wmma",
                portable::bf16,
                16,
                target([32, 1, 1]),
                MatrixMode::Vectorized,
                "wmma.mma.sync.aligned.row.row.m16n16k16.f32.bf16.bf16.f32",
                "sm_87",
            ),
        ] {
            let code = compile_case(hash, &[16, cols, 16], device, mode).unwrap();
            assert!(code.native_matrix);
            assert!(code.ptx.contains(op), "wrong matrix instruction in {name}");
            let vectorized = mode == MatrixMode::Vectorized;
            assert_eq!(code.ptx.contains("ld.global.v4.b32"), vectorized);
            if vectorized {
                assert!(
                    code.ptx.contains("st.shared.b16"),
                    "scalar copy fallback missing"
                );
            }
            if op.starts_with("wmma") {
                assert!(code.ptx.contains("wmma.load.a.sync"));
                assert!(code.ptx.contains("wmma.store.d.sync"));
            }
            let expected = if op.starts_with("wmma") {
                mimir_codegen_ptx::CudaMatrixForm::Wmma
            } else {
                mimir_codegen_ptx::CudaMatrixForm::Mma
            };
            assert_eq!(code.matrix_form, Some(expected));
            assemble_cuda_matrix(name, isa, &code.ptx);
        }

        let bf16_volta = compile_case(
            portable::bf16_mma_sync,
            &[16, 8, 16],
            volta,
            MatrixMode::Auto,
        )
        .unwrap();
        assert!(!bf16_volta.native_matrix);
        assert_eq!(bf16_volta.matrix_form, None);
        assert!(!bf16_volta.ptx.contains("mma.sync"));
        // A generic global output pointer has no WMMA alignment guarantee.
        let direct = compile_case(
            portable::fp16_direct,
            &[16, 16, 16],
            volta,
            MatrixMode::Auto,
        )
        .unwrap();
        assert_eq!(direct.matrix_form, None);
        assert!(compile_case(
            portable::fp16_direct,
            &[16, 16, 16],
            volta,
            MatrixMode::Native
        )
        .is_err());
        let pascal = CudaTarget {
            compute_capability: [6, 1],
            ..volta
        };
        let fp16_pascal =
            compile_case(portable::fp16_wmma, &[16, 16, 16], pascal, MatrixMode::Auto).unwrap();
        assert!(!fp16_pascal.native_matrix);
        assert!(!fp16_pascal.ptx.contains("wmma."));
    }

    #[mimir::mimir_global]
    fn unaligned_or_divergent<const OFFSET: usize, const DIVERGENT: usize>(out: &mut [f32]) {
        #[shared]
        let mut a_stage = [0.0f32 as F16; 16 * 24];
        #[shared]
        let mut b_stage = [0.0f32 as F16; 16 * 8];
        let av = MemTile::from_slice_mut(a_stage, 16, 24, Layout::RowMajor);
        let at = av.slice(0, OFFSET, 16, 16);
        let bt = MemTile::from_slice_mut(b_stage, 16, 8, Layout::RowMajor);
        let cv = MemTile::from_slice_mut(out, 16, 8, Layout::RowMajor);
        if DIVERGENT != 0 {
            if thread_idx.x != 0 {
                return;
            }
        }
        let ar = RegTile::load_a(at, 16, 16);
        let br = RegTile::load_b(bt, 16, 8);
        let acc = RegTile::fill(16, 8, 0.0);
        let result = matmul_add(ar, br, acc);
        result.store(cv);
    }

    #[test]
    fn native_cuda_preparation_rejects_bad_targets_shapes_alignment_and_control() {
        let sm75 = CudaTarget {
            compute_capability: [7, 5],
            ..target([32, 1, 1])
        };
        let fallback = compile_case(
            portable::fp16_mma_sync,
            &[16, 8, 16],
            sm75,
            MatrixMode::Auto,
        )
        .unwrap();
        assert!(!fallback.native_matrix);
        assert!(fallback.ptx.starts_with(".version 7.0\n.target sm_75"));
        assert!(compile_case(portable::fp16, &[16, 8, 16], sm75, MatrixMode::Native).is_err());
        assert!(compile_case(
            portable::fp16,
            &[16, 8, 16],
            target([31, 1, 1]),
            MatrixMode::Native
        )
        .is_err());
        assert!(compile_case(
            portable::fp16_mma_sync,
            &[8, 8, 16],
            target([32, 1, 1]),
            MatrixMode::Auto
        )
        .is_err());
        assert!(compile_case(
            unaligned_or_divergent,
            &[1, 0],
            target([32, 1, 1]),
            MatrixMode::Native
        )
        .unwrap_err()
        .to_string()
        .contains("aligned"));
        assert!(compile_case(
            unaligned_or_divergent,
            &[0, 1],
            target([32, 1, 1]),
            MatrixMode::Native
        )
        .unwrap_err()
        .to_string()
        .contains("convergent"));
    }
}
