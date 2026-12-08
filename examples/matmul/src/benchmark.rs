//! Input preparation, direct kernel launches, timing, and readback for the demo.
use crate::{
    cli::{Algorithm, Precision},
    cpu,
    kernels::{self, Kernel},
    output::{self, ExecutionPath, RunResult, Timings},
    reference::Reference,
    Result,
};
use mimir::tuning::{tune, FastestMedian, TimingMode, TuneOptions, TuningRejection};
use mimir::{
    Argument, Device, GpuArray, GpuScalar, KernelCandidate, LoweringPreference, Runtime, BF16, F16,
};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
}
impl Shape {
    pub fn new(m: u32, n: u32, k: u32) -> Result<Self> {
        if m == 0 || n == 0 || k == 0 {
            return Err("matrix dimensions must be positive".into());
        }
        for (a, b) in [(m, k), (k, n), (m, n)] {
            a.checked_mul(b)
                .ok_or("matrix element count exceeds u32 indexing")?;
        }
        // The example's f32 error bound requires k * epsilon < 1.
        if k as f64 * f32::EPSILON as f64 >= 1.0 {
            return Err("K is too large for the demo's verification bound".into());
        }
        Ok(Self { m, n, k })
    }
    pub fn output_len(self) -> usize {
        (self.m * self.n) as usize
    }
}

#[derive(Clone, Copy)]
struct RunConfig {
    algorithm: Algorithm,
    iterations: u32,
    details: bool,
    tuning: Option<TimingMode>,
}

fn gemm_arguments<'a>(
    a: &'a mimir::Buffer,
    b: &'a mimir::Buffer,
    output: &'a mimir::Buffer,
    shape: Shape,
) -> [Argument<'a>; 6] {
    [
        Argument::Buffer(a),
        Argument::Buffer(b),
        Argument::Buffer(output),
        Argument::Usize(shape.m as usize),
        Argument::Usize(shape.n as usize),
        Argument::Usize(shape.k as usize),
    ]
}
impl Algorithm {
    fn includes(self, kernel: &Kernel) -> bool {
        match self {
            Self::Naive => kernel.name == "naive",
            Self::Shared => kernel.name == "shared",
            Self::Portable => kernel.name == "portable",
            Self::All => true,
        }
    }
}

pub fn run(
    precision: Precision,
    algorithm: Algorithm,
    shapes: &[Shape],
    iterations: u32,
    details: bool,
    tuning: Option<TimingMode>,
) -> Result<()> {
    let config = RunConfig {
        algorithm,
        iterations,
        details,
        tuning,
    };
    let device = mimir::default_device()?;
    let runtime = mimir::default_runtime()?;
    output::install_fallback_handler(&device);
    output::device(&device, iterations);
    for &shape in shapes {
        let mut rng = StdRng::seed_from_u64(0x16bf16);
        let a: Vec<f32> = (0..shape.m * shape.k)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let b: Vec<f32> = (0..shape.k * shape.n)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        output::shape(shape);
        if matches!(precision, Precision::F32 | Precision::All) {
            run_format(
                &device,
                runtime,
                config,
                shape,
                &a,
                &b,
                "f32",
                |v| v,
                |v| v,
                kernels::variants(
                    kernels::f32::naive,
                    kernels::f32::shared,
                    kernels::portable::f32,
                ),
            )?;
        }
        if matches!(precision, Precision::Fp16 | Precision::All) {
            run_format(
                &device,
                runtime,
                config,
                shape,
                &a,
                &b,
                "fp16",
                F16::from_f32,
                F16::to_f32,
                kernels::variants(
                    kernels::fp16::naive,
                    kernels::fp16::shared,
                    kernels::portable::fp16,
                ),
            )?;
        }
        if matches!(precision, Precision::Bf16 | Precision::All) {
            run_format(
                &device,
                runtime,
                config,
                shape,
                &a,
                &b,
                "bf16",
                BF16::from_f32,
                BF16::to_f32,
                kernels::variants(
                    kernels::bf16::naive,
                    kernels::bf16::shared,
                    kernels::portable::bf16,
                ),
            )?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_format<T: GpuScalar>(
    device: &Device,
    runtime: &Runtime,
    config: RunConfig,
    shape: Shape,
    a: &[f32],
    b: &[f32],
    label: &str,
    encode: fn(f32) -> T,
    decode: fn(T) -> f32,
    variants: [Kernel; 3],
) -> Result<()> {
    let a: Vec<T> = a.iter().copied().map(encode).collect();
    let b: Vec<T> = b.iter().copied().map(encode).collect();
    let a_gpu = GpuArray::from_slice_on(device, &a)?;
    let b_gpu = GpuArray::from_slice_on(device, &b)?;
    let a_decoded: Vec<f32> = a.iter().copied().map(decode).collect();
    let b_decoded: Vec<f32> = b.iter().copied().map(decode).collect();
    let reference = Reference::new(&a_decoded, &b_decoded, shape);
    output::format(label, (a.len() + b.len()) * T::TYPE.storage_bytes());
    output::warmup(label, "CPU");
    let cpu = cpu::benchmark(&a_decoded, &b_decoded, shape, &reference, config.iterations)?;
    let mut results = vec![cpu];
    for variant in variants.iter().filter(|v| config.algorithm.includes(v)) {
        let schedules = variant.schedules(device, T::TYPE, &variants[1]);
        let candidates = schedules
            .iter()
            .map(|(schedule, preference)| {
                Ok(KernelCandidate {
                    kernel: runtime.kernel(schedule.hash)?,
                    constants: schedule.constant_values.clone(),
                    grid: [
                        shape.n.div_ceil(schedule.output_tile[1]),
                        shape.m.div_ceil(schedule.output_tile[0]),
                        1,
                    ],
                    workgroup: schedule.block,
                    preference: *preference,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let c_gpu = GpuArray::from_slice_on(device, &vec![f32::NAN; shape.output_len()])?;
        let args = gemm_arguments(
            a_gpu.as_buffer(),
            b_gpu.as_buffer(),
            c_gpu.as_buffer(),
            shape,
        );
        let mut selected = None;
        let mut rejected = Vec::new();
        if let Some(mode) = config.tuning.filter(|_| variant.name == "portable") {
            let scratch = GpuArray::from_slice_on(device, &vec![f32::NAN; shape.output_len()])?;
            let scratch_args = gemm_arguments(
                a_gpu.as_buffer(),
                b_gpu.as_buffer(),
                scratch.as_buffer(),
                shape,
            );
            let reset_args = [
                Argument::Buffer(scratch.as_buffer()),
                Argument::Usize(shape.output_len()),
                Argument::Scalar(mimir::ir::Literal::F32(f32::NAN.to_bits())),
            ];
            let reset = device.prepare(
                &KernelCandidate {
                    kernel: runtime.kernel(kernels::reset_output)?,
                    constants: vec![],
                    grid: [(shape.output_len() as u32).div_ceil(64), 1, 1],
                    workgroup: [64, 1, 1],
                    preference: LoweringPreference::ScalarOnly,
                },
                &reset_args,
            )?;
            let result = unsafe {
                tune(
                    device,
                    &candidates,
                    &scratch_args,
                    TuneOptions {
                        mode,
                        samples: config.iterations as usize,
                        ..TuneOptions::default()
                    },
                    &FastestMedian,
                    |_| reset.launch(&reset_args),
                    |_| {
                        scratch
                            .to_vec()
                            .map_err(|e| e.to_string())
                            .and_then(|values| {
                                reference
                                    .verify(&values)
                                    .map(|_| ())
                                    .map_err(|e| e.to_string())
                            })
                    },
                )
            }?;
            for report in result.reports {
                if config.details {
                    eprintln!(
                        "candidate {} {:?}: {:?}, {:?}",
                        report.index, report.workgroup, report.lowering, report.rejection
                    );
                }
                if matches!(
                    report.rejection,
                    Some(TuningRejection::Validation(_) | TuningRejection::Preparation(_))
                ) {
                    rejected.push(report.index);
                }
            }
            selected = result.winner;
        }
        let (index, launch) = if let Some(winner) = selected {
            winner
        } else {
            let viable: Vec<_> = (0..candidates.len())
                .filter(|index| !rejected.contains(index))
                .collect();
            let ordered: Vec<_> = viable
                .iter()
                .map(|&index| candidates[index].clone())
                .collect();
            let selection = device.prepare_first(&ordered, &args)?;
            if config.details {
                for rejection in &selection.rejections {
                    eprintln!(
                        "candidate {} rejected: {}",
                        viable[rejection.index],
                        rejection.error.message()
                    );
                }
            }
            (viable[selection.index], selection.launch)
        };
        let plan = launch.lowering();
        output::warmup(label, variant.name);
        if config.details {
            if let Some(plan) = plan {
                output::details(plan, candidates[index].grid, candidates[index].workgroup);
            }
        }
        // Candidate grids own disjoint output tiles and all group barriers are uniform.
        unsafe { launch.launch(&args)? };
        let mut samples = Vec::with_capacity(config.iterations as usize);
        for _ in 0..config.iterations {
            let start = Instant::now();
            unsafe { launch.launch(&args)? };
            samples.push(start.elapsed());
        }
        let max_error = reference
            .verify(&c_gpu.to_vec()?)
            .map_err(|error| format!("{label}/{}: {error}", variant.name))?;
        results.push(RunResult {
            kernel: variant.name,
            path: match plan {
                Some(plan) if plan.matrix == mimir::MatrixLowering::Cooperative => {
                    ExecutionPath::CooperativeGpu
                }
                Some(plan) if !plan.reasons.is_empty() => ExecutionPath::EmulatedGpu,
                Some(_) => ExecutionPath::ScalarGpu,
                None => ExecutionPath::UnknownGpu,
            },
            timings: Timings::new(&samples),
            max_error,
        });
    }
    output::results(&results);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shapes_reject_zero_and_overflow() {
        assert!(Shape::new(0, 1, 1).is_err());
        assert!(Shape::new(u32::MAX, 2, 1).is_err());
        Shape::new(33, 47, 29).unwrap();
    }
    #[test]
    #[ignore = "requires a CUDA or Vulkan compute device"]
    fn all_written_kernels_match_reference() {
        run(
            Precision::All,
            Algorithm::All,
            &[
                Shape::new(9, 11, 13).unwrap(),
                Shape::new(1, 1, 1).unwrap(),
                Shape::new(16, 16, 24).unwrap(),
                Shape::new(17, 9, 25).unwrap(),
            ],
            2,
            false,
            None,
        )
        .unwrap();
    }
}
