//! Typed command-line options and validation, before initializing a GPU backend.
use crate::{benchmark::Shape, Result};
use clap::{ColorChoice, Parser, ValueEnum};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Precision {
    F32,
    #[value(alias = "f16")]
    Fp16,
    Bf16,
    All,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Algorithm {
    Naive,
    Shared,
    Portable,
    All,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum Backend {
    #[default]
    Auto,
    Cuda,
    Vulkan,
}

impl Backend {
    pub fn device(self) -> Result<mimir::Device> {
        let backend = match self {
            Self::Auto => return Ok(mimir::default_device()?),
            Self::Cuda => "cuda",
            Self::Vulkan => "vulkan",
        };
        mimir::Device::discover_backend(backend)?
            .into_iter()
            .next()
            .ok_or_else(|| format!("no {backend} device is available in this build").into())
    }
}

#[derive(Debug, Parser)]
#[command(
    version,
    about = "Compare scalar and portable tile matrix kernels across f32, fp16, and bf16",
    after_help = "All kernels accumulate and output f32. The default workload is A[1024,1024] times B[1024,1024].\nEach table includes a single-threaded scalar f32 CPU baseline on the same quantized inputs.\nThe portable variant uses supported native subgroup matrices, with reported scalar fallback.\nGPU timings include submission and synchronization, not GPU timestamps. Speedup compares warmed medians; transfers are excluded."
)]
pub struct Args {
    /// GPU backend to benchmark
    #[arg(long, value_enum, default_value = "auto")]
    pub backend: Backend,
    /// Input precision (f16 is an alias for fp16)
    #[arg(long, value_enum, default_value = "all")]
    pub precision: Precision,
    /// Kernel implementation (portable uses RegTile native matrices or scalar fallback)
    #[arg(long = "kernel", value_enum, default_value = "all")]
    pub algorithm: Algorithm,
    /// Matrix dimensions: A[M,K] times B[K,N] (default: 1024 1024 1024)
    #[arg(long, num_args = 3, value_names = ["M", "N", "K"], value_parser = clap::value_parser!(u32).range(1..))]
    pub shape: Vec<u32>,
    /// Timed samples per CPU/GPU implementation after one untimed warm-up
    #[arg(short = 'i', long, default_value = "10", value_parser = clap::value_parser!(u32).range(1..))]
    pub iterations: u32,
    /// Show storage, arithmetic, and launch details
    #[arg(long)]
    pub details: bool,
    /// Explicitly tune portable candidates on scratch output
    #[arg(long, value_enum, num_args = 0..=1, default_missing_value = "device")]
    pub tune: Option<TuneClock>,
    /// Benchmark output colors; auto honors NO_COLOR and redirected output
    #[arg(long, value_enum, default_value = "auto")]
    pub color: ColorChoice,
}

#[derive(Clone, Copy, Debug, clap::ValueEnum)]
pub enum TuneClock {
    Device,
    Host,
}

impl From<TuneClock> for mimir::tuning::TimingMode {
    fn from(clock: TuneClock) -> Self {
        match clock {
            TuneClock::Device => Self::Device,
            TuneClock::Host => Self::Host,
        }
    }
}

impl Args {
    pub fn shapes(&self) -> Result<Vec<Shape>> {
        match self.shape.as_slice() {
            [] => Ok(vec![Shape::new(1024, 1024, 1024)?]),
            &[m, n, k] => Ok(vec![Shape::new(m, n, k)?]),
            _ => Err("--shape requires exactly M N K".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;
    #[test]
    fn cli_accepts_aliases_and_validates_values_before_discovery() {
        Args::command().debug_assert();
        let defaults = Args::try_parse_from(["matmul"]).unwrap().shapes().unwrap();
        assert_eq!(defaults.len(), 1);
        assert_eq!(
            [defaults[0].m, defaults[0].n, defaults[0].k],
            [1024, 1024, 1024]
        );
        let args = Args::try_parse_from([
            "matmul",
            "--precision",
            "f16",
            "--kernel",
            "portable",
            "--shape",
            "129",
            "97",
            "65",
            "-i",
            "5",
            "--color",
            "never",
            "--details",
        ])
        .unwrap();
        assert_eq!(args.precision, Precision::Fp16);
        assert_eq!(args.algorithm, Algorithm::Portable);
        assert_eq!(args.shapes().unwrap()[0].k, 65);
        assert_eq!(args.iterations, 5);
        assert!(args.details);
        assert_eq!(
            Args::try_parse_from(["matmul", "--backend", "cuda"])
                .unwrap()
                .backend,
            Backend::Cuda
        );
        assert!(matches!(
            Args::try_parse_from(["matmul", "--tune"]).unwrap().tune,
            Some(TuneClock::Device)
        ));
        assert!(matches!(
            Args::try_parse_from(["matmul", "--tune=host"])
                .unwrap()
                .tune,
            Some(TuneClock::Host)
        ));
        for args in [
            vec!["matmul", "--iterations", "0"],
            vec!["matmul", "--shape", "1", "2"],
            vec!["matmul", "--shape", "0", "2", "3"],
            vec!["matmul", "--kernel", "unknown"],
        ] {
            assert!(Args::try_parse_from(args).is_err());
        }
        let overflow = Args::try_parse_from(["matmul", "--shape", "4294967295", "2", "1"]).unwrap();
        assert!(overflow.shapes().is_err());
    }
}
