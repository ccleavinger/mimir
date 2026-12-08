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
    ) -> Vec<(Self, mimir::LoweringPreference)> {
        use mimir::ir::ScalarType;
        use mimir::LoweringPreference::*;
        if self.name != "portable" {
            return vec![(self.clone(), ScalarOnly)];
        }
        let mut candidates = vec![];
        if let mimir::BackendCapabilities::Vulkan(caps) = device.capabilities().backend {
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

    fn check_tool(tool: &str, args: &[&str], input: &Path, source: &[u8], output: Option<&Path>) {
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
        let spec = k.ir().specialize_kernel(k.index(), &[16, 16, 16]).unwrap();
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
            mimir_codegen_spirv::uses_native_matrices(k.ir(), &spec, [64, 1, 1], &options).unwrap()
        );
        let words =
            mimir_codegen_spirv::compile_with_options(k.ir(), &spec, [64, 1, 1], options).unwrap();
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
