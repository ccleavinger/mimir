//! Input preparation, direct kernel launches, timing, and readback for the demo.
use crate::{
    cli::{Algorithm, Backend, Precision},
    cpu,
    kernels::{self, Kernel},
    output::{self, ExecutionPath, RunResult, Timings},
    reference::Reference,
    Result,
};
use mimir::tuning::{
    tune, CandidateReport, CandidateSelector, FastestMedian, TimingMode, TuneOptions,
    TuningRejection, TuningResult,
};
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
    backend: Backend,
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
    let device = backend.device()?;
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
        let schedules =
            variant.schedules(device, T::TYPE, &variants[1], [shape.m, shape.n, shape.k]);
        let candidates = build_candidates(runtime, shape, &schedules)?;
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
            let result = tune_candidates(
                device,
                runtime,
                shape,
                [a_gpu.as_buffer(), b_gpu.as_buffer()],
                &reference,
                &candidates,
                TuneOptions {
                    mode,
                    samples: config.iterations as usize,
                    ..TuneOptions::default()
                },
                &FastestMedian,
            )?;
            for report in result.reports {
                print_candidate(
                    &candidates[report.index],
                    schedules[report.index].0.name,
                    &report,
                );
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
                println!(
                    "      selected {} {:?} ({:?})",
                    schedules[index].0.name,
                    candidates[index].constants,
                    candidates[index].kernel.semantic_hash()
                );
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
                Some(plan) if plan.matrix == mimir::MatrixLowering::CudaMma => {
                    ExecutionPath::CudaMma
                }
                Some(plan) if plan.matrix == mimir::MatrixLowering::CudaWmma => {
                    ExecutionPath::CudaWmma
                }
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

fn build_candidates(
    runtime: &Runtime,
    shape: Shape,
    schedules: &[(Kernel, LoweringPreference)],
) -> Result<Vec<KernelCandidate>> {
    schedules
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
        .collect()
}

fn tune_candidates(
    device: &Device,
    runtime: &Runtime,
    shape: Shape,
    inputs: [&mimir::Buffer; 2],
    reference: &Reference,
    candidates: &[KernelCandidate],
    options: TuneOptions,
    selector: &dyn CandidateSelector,
) -> Result<TuningResult> {
    let scratch = GpuArray::from_slice_on(device, &vec![f32::NAN; shape.output_len()])?;
    let scratch_args = gemm_arguments(inputs[0], inputs[1], scratch.as_buffer(), shape);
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
    // Each candidate covers the whole output and owns disjoint tiles.
    Ok(unsafe {
        tune(
            device,
            candidates,
            &scratch_args,
            options,
            selector,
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
    }?)
}

fn print_candidate(candidate: &KernelCandidate, name: &str, report: &CandidateReport) {
    let median = |samples: Vec<std::time::Duration>| {
        if samples.is_empty() {
            "n/a".into()
        } else {
            format!("{:.4} ms", Timings::new(&samples).median_ms)
        }
    };
    let host = median(report.samples.iter().map(|sample| sample.host).collect());
    let device = median(
        report
            .samples
            .iter()
            .filter_map(|sample| sample.device)
            .collect(),
    );
    println!(
        "    candidate {} {name} {:?}  grid={:?} block={:?}  host={host} device={device}",
        report.index, candidate.constants, candidate.grid, candidate.workgroup
    );
    if let Some(plan) = &report.lowering {
        println!(
            "      lowering={:?} shared={} B (declared {} B) registers/thread={}",
            plan.matrix,
            plan.compiled_shared_bytes
                .map_or_else(|| "n/a".into(), |bytes| bytes.to_string()),
            report.declared_shared_bytes,
            plan.registers_per_thread
                .map_or_else(|| "n/a".into(), |registers| registers.to_string())
        );
    }
    if let Some(reason) = &report.rejection {
        println!("      rejected {reason:?}");
    }
}

/// FP16 GEMM fixture shared by the benchmark and the standalone tuning demo.
pub struct Fp16Tuning {
    device: Device,
    runtime: &'static Runtime,
    shape: Shape,
    a: GpuArray<F16>,
    b: GpuArray<F16>,
    reference: Reference,
    candidates: Vec<KernelCandidate>,
    schedules: Vec<(Kernel, LoweringPreference)>,
}

impl Fp16Tuning {
    pub fn new(backend: Backend, shape: Shape) -> Result<Self> {
        let device = backend.device()?;
        let runtime = mimir::default_runtime()?;
        let mut rng = StdRng::seed_from_u64(0x16bf16);
        let mut input = |length| {
            (0..length)
                .map(|_| F16::from_f32(rng.random_range(-1.0..1.0)))
                .collect::<Vec<_>>()
        };
        let a = input(shape.m * shape.k);
        let b = input(shape.k * shape.n);
        let reference = Reference::new(
            &a.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
            &b.iter().copied().map(F16::to_f32).collect::<Vec<_>>(),
            shape,
        );
        let options = kernels::variants(
            kernels::fp16::naive,
            kernels::fp16::shared,
            kernels::portable::fp16,
        );
        let schedules =
            options[2].schedules(&device, F16::TYPE, &options[1], [shape.m, shape.n, shape.k]);
        let candidates = build_candidates(runtime, shape, &schedules)?;
        let a = GpuArray::from_slice_on(&device, &a)?;
        let b = GpuArray::from_slice_on(&device, &b)?;
        Ok(Self {
            device,
            runtime,
            shape,
            a,
            b,
            reference,
            candidates,
            schedules,
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn candidates(&self) -> &[KernelCandidate] {
        &self.candidates
    }

    pub fn tune(
        &self,
        options: TuneOptions,
        selector: &dyn CandidateSelector,
    ) -> Result<TuningResult> {
        tune_candidates(
            &self.device,
            self.runtime,
            self.shape,
            [self.a.as_buffer(), self.b.as_buffer()],
            &self.reference,
            &self.candidates,
            options,
            selector,
        )
    }

    pub fn describe(&self, report: &CandidateReport) {
        print_candidate(
            &self.candidates[report.index],
            self.schedules[report.index].0.name,
            report,
        );
    }

    pub fn verify_candidate(&self, index: usize) -> Result<f64> {
        let output =
            GpuArray::from_slice_on(&self.device, &vec![f32::NAN; self.shape.output_len()])?;
        let args = gemm_arguments(
            self.a.as_buffer(),
            self.b.as_buffer(),
            output.as_buffer(),
            self.shape,
        );
        let candidate = self
            .candidates
            .get(index)
            .ok_or("invalid candidate index")?;
        let prepared = self.device.prepare(candidate, &args)?;
        // The output is fresh and each candidate owns disjoint tiles.
        unsafe {
            prepared.launch(&args)?;
        }
        self.reference.verify(&output.to_vec()?)
    }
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
    #[ignore = "requires a CUDA SM 8.0+ device and driver"]
    fn cuda_tensor_core_candidates_match_reference_and_fall_back_on_rejection() {
        use mimir::{ExecutionErrorKind, MatrixLowering};
        for shape in [
            Shape::new(64, 64, 64).unwrap(),
            Shape::new(32, 64, 48).unwrap(),
            Shape::new(33, 47, 29).unwrap(),
        ] {
            let fixture = Fp16Tuning::new(Backend::Cuda, shape).unwrap();
            let output = GpuArray::<f32>::from_slice_on(
                fixture.device(),
                &vec![f32::NAN; shape.output_len()],
            )
            .unwrap();
            let args = gemm_arguments(
                fixture.a.as_buffer(),
                fixture.b.as_buffer(),
                output.as_buffer(),
                shape,
            );
            let native: Vec<_> = fixture
                .candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    matches!(
                        c.preference,
                        LoweringPreference::RequireNativeMatrix
                            | LoweringPreference::RequireNativeMatrixVectorized
                    )
                })
                .collect();
            assert!(
                native.len() >= 5,
                "expected staged, explicit and 1/2/4-warp candidates"
            );
            for (index, candidate) in &native {
                let prepared = fixture.device().prepare(candidate, &args).unwrap();
                let expected = if fixture.schedules[*index].0.name == "cuda-wmma-staged" {
                    MatrixLowering::CudaWmma
                } else {
                    MatrixLowering::CudaMma
                };
                assert_eq!(prepared.lowering().unwrap().matrix, expected);
                fixture.verify_candidate(*index).unwrap();
            }
            let mut invalid = native[0].1.clone();
            invalid.workgroup = [31, 1, 1];
            let scalar = fixture
                .candidates
                .iter()
                .find(|candidate| candidate.preference == LoweringPreference::ScalarOnly)
                .unwrap();
            let selected = fixture
                .device()
                .prepare_first(&[invalid, scalar.clone()], &args)
                .unwrap();
            assert_eq!(selected.index, 1);
            assert_eq!(
                selected.rejections[0].error.kind,
                ExecutionErrorKind::Unsupported
            );
            unsafe { selected.launch.launch(&args).unwrap() };
            fixture.reference.verify(&output.to_vec().unwrap()).unwrap();
        }
    }
    #[test]
    #[ignore = "requires a CUDA SM 8.0+ device and driver"]
    fn cuda_bf16_native_candidates_match_reference() {
        let device = Backend::Cuda.device().unwrap();
        let runtime = mimir::default_runtime().unwrap();
        let variants = kernels::variants(
            kernels::bf16::naive,
            kernels::bf16::shared,
            kernels::portable::bf16,
        );
        let mut rng = StdRng::seed_from_u64(0xbf16);
        for shape in [
            Shape::new(64, 64, 64).unwrap(),
            Shape::new(33, 47, 29).unwrap(),
        ] {
            let mut input = |length| {
                (0..length)
                    .map(|_| BF16::from_f32(rng.random_range(-1.0..1.0)))
                    .collect::<Vec<_>>()
            };
            let a = input(shape.m * shape.k);
            let b = input(shape.k * shape.n);
            let reference = Reference::new(
                &a.iter().copied().map(BF16::to_f32).collect::<Vec<_>>(),
                &b.iter().copied().map(BF16::to_f32).collect::<Vec<_>>(),
                shape,
            );
            let a = GpuArray::from_slice_on(&device, &a).unwrap();
            let b = GpuArray::from_slice_on(&device, &b).unwrap();
            let schedules = variants[2].schedules(
                &device,
                BF16::TYPE,
                &variants[1],
                [shape.m, shape.n, shape.k],
            );
            let candidates = build_candidates(runtime, shape, &schedules).unwrap();
            let mut tested = vec![];
            for (candidate, (schedule, preference)) in candidates.iter().zip(&schedules) {
                if !matches!(
                    preference,
                    LoweringPreference::RequireNativeMatrix
                        | LoweringPreference::RequireNativeMatrixVectorized
                ) {
                    continue;
                }
                let output =
                    GpuArray::from_slice_on(&device, &vec![f32::NAN; shape.output_len()]).unwrap();
                let args = gemm_arguments(a.as_buffer(), b.as_buffer(), output.as_buffer(), shape);
                let prepared = device.prepare(candidate, &args).unwrap();
                let form = if schedule.name == "cuda-wmma-staged" {
                    mimir::MatrixLowering::CudaWmma
                } else {
                    mimir::MatrixLowering::CudaMma
                };
                assert_eq!(prepared.lowering().unwrap().matrix, form);
                unsafe { prepared.launch(&args).unwrap() };
                reference.verify(&output.to_vec().unwrap()).unwrap();
                tested.push(form);
            }
            assert!(tested.contains(&mimir::MatrixLowering::CudaMma));
            assert!(tested.contains(&mimir::MatrixLowering::CudaWmma));
        }
    }

    #[test]
    #[ignore = "requires a CUDA or Vulkan compute device"]
    fn all_written_kernels_match_reference() {
        run(
            Backend::Auto,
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
