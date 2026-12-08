//! Human-readable presentation; terminal colors remain an example-level choice.
use crate::{benchmark::Shape, kernels};
use clap::ColorChoice;
use console::{style, Style};
use mimir::{Device, FallbackDiagnostic, FallbackPolicy, KernelHash, KernelLoweringPlan};
use std::{
    fmt::Write as _,
    io::{self, Write},
    sync::Arc,
    time::Duration,
};

pub fn configure_colors(choice: ColorChoice) {
    let enabled = match choice {
        ColorChoice::Always => Some(true),
        ColorChoice::Never => Some(false),
        ColorChoice::Auto if std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()) => {
            Some(false)
        }
        ColorChoice::Auto => None,
    };
    if let Some(enabled) = enabled {
        console::set_colors_enabled(enabled);
        console::set_colors_enabled_stderr(enabled);
    }
}

pub fn device(device: &Device, iterations: u32) {
    println!(
        "{} {} ({})",
        style("Device").cyan().bold(),
        device.name(),
        device.backend_name()
    );
    if let mimir::BackendCapabilities::Cuda(cuda) = device.capabilities().backend {
        println!(
            "CUDA driver {}  compute capability {}.{}",
            cuda.driver_version, cuda.compute_capability[0], cuda.compute_capability[1]
        );
    }
    println!(
        "{}",
        style(format!(
            "Timing: {iterations} samples per implementation after one warm-up."
        ))
        .dim()
    );
    println!("{}", style("CPU: single-threaded scalar f32 on decoded inputs (not optimized BLAS). GPU: synchronous launch including submission + synchronization. These are not GPU timestamps.").dim());
    println!("{}", style("Host conversion, allocation, compilation, transfers, and f64 verification are excluded; shader emulation is included. CPU/GPU speedup compares warmed medians with GPU inputs already resident.").dim());
    if cfg!(debug_assertions) {
        println!(
            "{}",
            style("DEBUG BUILD: use --release for performance comparisons.")
                .yellow()
                .bold()
        );
    }
    println!(
        "{}  {} / {} / {} / {}",
        style("Legend:").dim(),
        style("timings").cyan().bold(),
        style("fallback").yellow().bold(),
        style("emulation").magenta().bold(),
        style("PASS").green().bold()
    );
}

pub fn shape(shape: Shape) {
    println!(
        "\n{}  A[{},{}] x B[{},{}]  {}",
        style("MATRIX").cyan().bold(),
        shape.m,
        shape.k,
        shape.k,
        shape.n,
        style("f32 accumulation / output").dim()
    );
}

pub fn format(label: &str, bytes: usize) {
    println!(
        "\n  {}  {}",
        style(label.to_uppercase()).bold(),
        style(format!(
            "{:.2} KiB input payload (backing alignment excluded)",
            bytes as f64 / 1024.0
        ))
        .dim()
    );
}

pub fn warmup(label: &str, kernel: &str) {
    println!("    {} {label}/{kernel}", style("Warm-up").dim());
    let _ = io::stdout().flush();
}

pub fn details(plan: &KernelLoweringPlan, grid: [u32; 3], block: [u32; 3]) {
    println!(
        "      storage={}  arithmetic={}  matrix={:?}  grid={grid:?}  block={block:?}",
        plan.storage, plan.scalar_arithmetic, plan.matrix
    );
    for reason in &plan.reasons {
        println!("      {} {reason}", style("emulation:").magenta());
    }
}

fn kernel_name(hash: KernelHash) -> &'static str {
    [
        (kernels::f32::naive, "f32/naive"),
        (kernels::f32::shared, "f32/shared"),
        (kernels::fp16::naive, "fp16/naive"),
        (kernels::fp16::shared, "fp16/shared"),
        (kernels::bf16::naive, "bf16/naive"),
        (kernels::bf16::shared, "bf16/shared"),
        (kernels::portable::f32, "f32/portable"),
        (kernels::portable::fp16, "fp16/portable"),
        (kernels::portable::bf16, "bf16/portable"),
    ]
    .into_iter()
    .find_map(|(candidate, name)| (candidate == hash).then_some(name))
    .unwrap_or("kernel")
}

pub fn install_fallback_handler(device: &Device) {
    device.set_fallback_reporting(
        FallbackPolicy::Warn,
        Some(Arc::new(|diagnostic| {
            eprint!(
                "{}",
                fallback_text(diagnostic, console::colors_enabled_stderr())
            );
        })),
    );
}

fn fallback_text(diagnostic: &FallbackDiagnostic, color: bool) -> String {
    let mut text = String::new();
    writeln!(
        text,
        "    {} {} ({})",
        Style::new()
            .yellow()
            .bold()
            .force_styling(color)
            .apply_to("WARN [fallback]"),
        kernel_name(diagnostic.kernel),
        diagnostic.backend
    )
    .unwrap();
    for reason in &diagnostic.reasons {
        writeln!(
            text,
            "      {} {reason}",
            Style::new()
                .magenta()
                .bold()
                .force_styling(color)
                .apply_to("EMULATION")
        )
        .unwrap();
    }
    text
}

#[derive(Debug, Clone, Copy)]
pub struct Timings {
    pub median_ms: f64,
    pub min_ms: f64,
}
impl Timings {
    pub fn new(samples: &[Duration]) -> Self {
        assert!(
            !samples.is_empty(),
            "at least one timing sample is required"
        );
        let mut ordered: Vec<f64> = samples.iter().map(|d| d.as_secs_f64() * 1000.0).collect();
        ordered.sort_by(f64::total_cmp);
        let middle = ordered.len() / 2;
        let median_ms = if ordered.len() % 2 == 0 {
            (ordered[middle - 1] + ordered[middle]) / 2.0
        } else {
            ordered[middle]
        };
        Self {
            median_ms,
            min_ms: ordered[0],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionPath {
    Cpu,
    ScalarGpu,
    CooperativeGpu,
    CudaMma,
    CudaWmma,
    EmulatedGpu,
    UnknownGpu,
}

pub struct RunResult {
    pub kernel: &'static str,
    pub path: ExecutionPath,
    pub timings: Timings,
    pub max_error: f64,
}

pub fn results(rows: &[RunResult]) {
    print!("{}", results_text(rows, console::colors_enabled()));
}

fn results_text(rows: &[RunResult], color: bool) -> String {
    let mut text = String::new();
    let cpu_ms = rows
        .iter()
        .find(|row| row.path == ExecutionPath::Cpu)
        .map(|row| row.timings.median_ms);
    writeln!(
        text,
        "\n    {:<10} {:<13} {:>13} {:>13} {:>10} {:>12}  {}",
        "Kernel", "Execution", "Median (ms)", "Min (ms)", "vs CPU", "Max error", "Check"
    )
    .unwrap();
    writeln!(
        text,
        "{}",
        Style::new().dim().force_styling(color).apply_to(
            "    ----------------------------------------------------------------------------------------"
        )
    )
    .unwrap();
    for row in rows {
        let (path, path_style) = match row.path {
            ExecutionPath::Cpu => ("CPU 1 thread", Style::new().dim()),
            ExecutionPath::EmulatedGpu => ("GPU emulated", Style::new().magenta()),
            ExecutionPath::CooperativeGpu => ("GPU matrix", Style::new().green()),
            ExecutionPath::CudaMma => ("CUDA MMA", Style::new().green()),
            ExecutionPath::CudaWmma => ("CUDA WMMA", Style::new().green()),
            ExecutionPath::ScalarGpu => ("GPU scalar", Style::new()),
            ExecutionPath::UnknownGpu => ("GPU unknown", Style::new().dim()),
        };
        let (speedup, speedup_style) = if row.path == ExecutionPath::Cpu {
            ("baseline".to_owned(), Style::new().dim())
        } else if let Some(ratio) = cpu_ms.and_then(|cpu| speedup_ratio(cpu, row.timings.median_ms))
        {
            (
                format_speedup(ratio),
                if ratio >= 1.0 {
                    Style::new().green().bold()
                } else {
                    Style::new().yellow()
                },
            )
        } else {
            ("n/a".to_owned(), Style::new().dim())
        };
        writeln!(
            text,
            "    {:<10} {} {} {} {} {:>12.2e}  {}",
            row.kernel,
            path_style
                .force_styling(color)
                .apply_to(format!("{path:<13}")),
            Style::new()
                .cyan()
                .bold()
                .force_styling(color)
                .apply_to(format!("{:>13.4}", row.timings.median_ms)),
            Style::new()
                .cyan()
                .force_styling(color)
                .apply_to(format!("{:>13.4}", row.timings.min_ms)),
            speedup_style
                .force_styling(color)
                .apply_to(format!("{speedup:>10}")),
            row.max_error,
            Style::new()
                .green()
                .bold()
                .force_styling(color)
                .apply_to("PASS")
        )
        .unwrap();
    }
    writeln!(text, "{}", Style::new().dim().force_styling(color).apply_to("    vs CPU = CPU median / GPU median; >1x is faster, <1x is slower (transfers excluded).")).unwrap();
    text
}

fn format_speedup(ratio: f64) -> String {
    if (0.01..1_000_000.0).contains(&ratio) {
        format!("{ratio:.2}x")
    } else {
        format!("{ratio:.2e}x")
    }
}

fn speedup_ratio(cpu_ms: f64, gpu_ms: f64) -> Option<f64> {
    if !cpu_ms.is_finite() || !gpu_ms.is_finite() || cpu_ms <= 0.0 || gpu_ms <= 0.0 {
        return None;
    }
    let ratio = cpu_ms / gpu_ms;
    ratio.is_finite().then_some(ratio)
}

pub fn error(error: &dyn std::error::Error) {
    eprintln!("{} {error}", style("ERROR").red().bold().for_stderr());
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn timing_statistics_use_actual_sample_durations() {
        let stats = Timings::new(&[
            Duration::from_micros(400),
            Duration::from_micros(100),
            Duration::from_micros(200),
        ]);
        assert_eq!(stats.min_ms, 0.1);
        assert_eq!(stats.median_ms, 0.2);
        let stats = Timings::new(&[Duration::from_millis(2), Duration::from_millis(4)]);
        assert_eq!(stats.median_ms, 3.0);
    }
    #[test]
    fn colored_and_plain_reports_preserve_timings_and_explanations() {
        let rows = [RunResult {
            kernel: "shared",
            path: ExecutionPath::EmulatedGpu,
            timings: Timings {
                median_ms: 1.2345,
                min_ms: 1.1,
            },
            max_error: 0.000001,
        }];
        let plain = results_text(&rows, false);
        assert!(!plain.contains('\u{1b}'));
        assert!(
            plain.contains("Median (ms)") && plain.contains("1.2345") && plain.contains("1.1000")
        );
        assert!(plain.contains("emulated") && plain.contains("PASS"));
        let colored = results_text(&rows, true);
        assert!(colored.contains('\u{1b}'));
        assert_eq!(console::strip_ansi_codes(&colored), plain);
        let diagnostic = FallbackDiagnostic {
            kernel: kernels::bf16::shared,
            variant: mimir::ir::VariantKey([0; 32]),
            backend: "vulkan",
            device: "test".into(),
            reasons: vec![mimir::FallbackReason::SoftwareConversion(
                mimir::ir::ScalarType::BF16,
            )],
        };
        let plain = fallback_text(&diagnostic, false);
        assert!(plain.contains("bf16/shared") && plain.contains("WARN [fallback]"));
        assert!(plain.contains("bf16 conversions use software emulation"));
        assert!(!plain.contains("SoftwareConversion"));
        assert!(!plain.contains('\u{1b}'));
        assert_eq!(
            console::strip_ansi_codes(&fallback_text(&diagnostic, true)),
            plain
        );
    }
    #[test]
    fn cpu_comparison_reports_speedups_slowdowns_and_invalid_durations() {
        assert_eq!(speedup_ratio(8.0, 2.0), Some(4.0));
        assert_eq!(speedup_ratio(1.0, 2.0), Some(0.5));
        assert_eq!(format_speedup(0.001), "1.00e-3x");
        for (cpu, gpu) in [
            (0.0, 1.0),
            (1.0, 0.0),
            (f64::NAN, 1.0),
            (1.0, f64::INFINITY),
        ] {
            assert_eq!(speedup_ratio(cpu, gpu), None);
        }
        let rows = [
            RunResult {
                kernel: "CPU",
                path: ExecutionPath::Cpu,
                timings: Timings {
                    median_ms: 8.0,
                    min_ms: 7.0,
                },
                max_error: 0.0,
            },
            RunResult {
                kernel: "naive",
                path: ExecutionPath::ScalarGpu,
                timings: Timings {
                    median_ms: 16.0,
                    min_ms: 15.0,
                },
                max_error: 0.0,
            },
            RunResult {
                kernel: "shared",
                path: ExecutionPath::EmulatedGpu,
                timings: Timings {
                    median_ms: 2.0,
                    min_ms: 1.0,
                },
                max_error: 0.0,
            },
        ];
        let plain = results_text(&rows, false);
        assert!(plain.contains("CPU 1 thread") && plain.contains("baseline"));
        assert!(plain.contains("0.50x") && plain.contains("4.00x"));
        assert_eq!(console::strip_ansi_codes(&results_text(&rows, true)), plain);
    }
}
