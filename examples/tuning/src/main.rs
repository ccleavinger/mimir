//! Compare developer-provided GEMM candidates and reuse a validated winner.
use clap::Parser;
use matmul::{
    Result,
    benchmark::{Fp16Tuning, Shape},
    cli::{Backend, TuneClock},
    output::Timings,
};
use mimir::tuning::{
    CandidateReport, CandidateSelector, FastestMedian, TimingMode, TuneOptions, TuningCache,
};

#[derive(Parser)]
struct Args {
    #[arg(long, value_enum, default_value = "auto")]
    backend: Backend,

    #[arg(long, value_enum, default_value = "device")]
    clock: TuneClock,

    #[arg(long, num_args = 3, value_names = ["M", "N", "K"], default_values = ["128", "128", "128"])]
    shape: Vec<u32>,

    #[arg(long, default_value = "5", value_parser = clap::value_parser!(u32).range(1..))]
    samples: u32,
}

struct PreserveSharedMemory;

impl CandidateSelector for PreserveSharedMemory {
    fn select(&self, reports: &[CandidateReport], mode: TimingMode) -> Option<usize> {
        let eligible: Vec<_> = reports
            .iter()
            .filter_map(|report| {
                if report.rejection.is_some() || report.samples.is_empty() {
                    return None;
                }
                let samples = report
                    .samples
                    .iter()
                    .map(|sample| match mode {
                        TimingMode::Device => sample.device,
                        TimingMode::Host => Some(sample.host),
                    })
                    .collect::<Option<Vec<_>>>()?;
                let median = Timings::new(&samples).median_ms;
                let shared = report
                    .lowering
                    .as_ref()
                    .and_then(|plan| plan.compiled_shared_bytes)
                    .unwrap_or(report.declared_shared_bytes);
                Some((report.index, shared, median))
            })
            .collect();

        let fastest = eligible
            .iter()
            .map(|entry| entry.2)
            .min_by(f64::total_cmp)?;

        eligible
            .into_iter()
            .filter(|entry| entry.2 <= fastest * 1.05)
            .min_by_key(|entry| (entry.1, entry.0))
            .map(|entry| entry.0)
    }
}

fn demonstrate(
    fixture: &Fp16Tuning,
    workload: [u32; 3],
    options: TuneOptions,
    selector: &dyn CandidateSelector,
    label: &str,
) -> Result<()> {
    let mut cache = TuningCache::new(fixture.device());
    println!("\n{label}");

    let result = fixture.tune(options, selector)?;
    for report in &result.reports {
        fixture.describe(report);
    }
    cache.remember(workload, &result)?;

    let winner = cache
        .winner(&workload, fixture.candidates(), options.mode)
        .ok_or("no validated winner in this timing mode")?;
    let error = fixture.verify_candidate(winner)?;
    println!("    reused candidate {winner} on fresh output  max error {error:.3e}");

    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let &[m, n, k] = args.shape.as_slice() else {
        return Err("expected exactly three dimensions".into());
    };
    let workload = [m, n, k];
    let fixture = Fp16Tuning::new(args.backend, Shape::new(m, n, k)?)?;
    let options = TuneOptions {
        mode: args.clock.into(),
        samples: args.samples as usize,
        ..TuneOptions::default()
    };

    println!(
        "{} ({})  FP16 GEMM {workload:?}  {:?}",
        fixture.device().name(),
        fixture.device().backend_name(),
        options.mode
    );

    demonstrate(
        &fixture,
        workload,
        options,
        &FastestMedian,
        "Lowest median time",
    )?;

    demonstrate(
        &fixture,
        workload,
        options,
        &PreserveSharedMemory,
        "Least shared memory within 5% of fastest",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir::{LaunchTiming, tuning::TuningRejection};
    use std::time::Duration;

    fn report(index: usize, nanos: Option<u64>, shared: u64) -> CandidateReport {
        CandidateReport {
            index,
            workgroup: [32, 1, 1],
            lowering: None,
            declared_local_bytes: 0,
            declared_shared_bytes: shared,
            samples: vec![LaunchTiming {
                host: Duration::from_micros(1),
                device: nanos.map(Duration::from_nanos),
            }],
            rejection: None,
        }
    }

    #[test]
    fn custom_selector_obeys_the_timing_window_and_ignores_unavailable_results() {
        let mut rejected = report(5, Some(1), 0);
        rejected.rejection = Some(TuningRejection::Validation("bad output".into()));
        let reports = [
            report(0, Some(100), 64),
            report(1, Some(104), 32),
            report(2, Some(104), 32),
            report(3, Some(106), 0),
            report(4, None, 0),
            rejected,
        ];
        assert_eq!(FastestMedian.select(&reports, TimingMode::Device), Some(0));
        assert_eq!(
            PreserveSharedMemory.select(&reports, TimingMode::Device),
            Some(1)
        );
    }
}
