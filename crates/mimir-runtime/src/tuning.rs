//! Opt-in measurement and selection of developer-supplied kernel candidates.
use crate::execution::{PreparedKey, is_candidate_rejection};
use crate::{
    Argument, Device, ExecutionError, ExecutionErrorKind, ExecutionResult, KernelCandidate,
    KernelLoweringPlan, LaunchTiming, PreparedLaunch,
};
use mimir_ir::flat::AddressSpace;
use std::{collections::HashMap, hash::Hash, time::Duration};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TimingMode {
    #[default]
    Device,
    Host,
}

#[derive(Clone, Copy, Debug)]
pub struct TuneOptions {
    pub mode: TimingMode,
    pub warmups: usize,
    pub samples: usize,
}

impl Default for TuneOptions {
    fn default() -> Self {
        Self {
            mode: TimingMode::Device,
            warmups: 1,
            samples: 5,
        }
    }
}

#[derive(Clone, Debug)]
pub enum TuningRejection {
    Preparation(ExecutionError),
    Validation(String),
    DeviceTimingUnavailable,
}

#[derive(Clone, Debug)]
pub struct CandidateReport {
    pub index: usize,
    pub workgroup: [u32; 3],
    pub lowering: Option<KernelLoweringPlan>,
    pub declared_local_bytes: u64,
    pub declared_shared_bytes: u64,
    pub samples: Vec<LaunchTiming>,
    pub rejection: Option<TuningRejection>,
}

pub trait CandidateSelector {
    /// Return an eligible candidate's index in the original input list.
    fn select(&self, reports: &[CandidateReport], mode: TimingMode) -> Option<usize>;
}

impl<F> CandidateSelector for F
where
    F: Fn(&[CandidateReport], TimingMode) -> Option<usize>,
{
    fn select(&self, reports: &[CandidateReport], mode: TimingMode) -> Option<usize> {
        self(reports, mode)
    }
}

#[derive(Clone, Copy, Default)]
pub struct FastestMedian;

impl CandidateSelector for FastestMedian {
    fn select(&self, reports: &[CandidateReport], mode: TimingMode) -> Option<usize> {
        reports
            .iter()
            .filter_map(|report| {
                if report.rejection.is_some() || report.samples.is_empty() {
                    return None;
                }
                let mut samples: Vec<_> = report
                    .samples
                    .iter()
                    .map(|sample| measured(sample, mode))
                    .collect::<Option<_>>()?;
                samples.sort_unstable();
                let upper = samples.len() / 2;
                let lower = (samples.len() - 1) / 2;
                // Compare twice the median without truncating half nanoseconds.
                Some((
                    samples[lower].as_nanos() + samples[upper].as_nanos(),
                    report.index,
                ))
            })
            .min()
            .map(|(_, index)| index)
    }
}

fn measured(timing: &LaunchTiming, mode: TimingMode) -> Option<Duration> {
    match mode {
        TimingMode::Device => timing.device,
        TimingMode::Host => Some(timing.host),
    }
}

pub struct TuningResult {
    pub winner: Option<(usize, PreparedLaunch)>,
    pub reports: Vec<CandidateReport>,
    device: Device,
    candidates: Vec<PreparedKey>,
    mode: TimingMode,
}

/// Prepare and measure candidates on scratch buffers supplied by the caller.
/// Reset runs before every warmup and sample. Validation runs after each
/// candidate's final dispatch. Execution errors stop tuning because a dispatch
/// may have affected its arguments.
///
/// # Safety
/// Each candidate must be safe to execute with the scratch arguments and its
/// own geometry. The hooks must restore state required by the next invocation.
pub unsafe fn tune(
    device: &Device,
    candidates: &[KernelCandidate],
    scratch: &[Argument<'_>],
    options: TuneOptions,
    selector: &dyn CandidateSelector,
    mut reset: impl FnMut(usize) -> ExecutionResult<()>,
    mut validate: impl FnMut(usize) -> Result<(), String>,
) -> ExecutionResult<TuningResult> {
    if options.samples == 0 {
        return Err(ExecutionError::new(
            "tuning requires at least one sample".into(),
        ));
    }

    let mut reports = Vec::with_capacity(candidates.len());
    let mut prepared = Vec::with_capacity(candidates.len());

    for (index, candidate) in candidates.iter().enumerate() {
        let mut report = CandidateReport {
            index,
            workgroup: candidate.workgroup,
            lowering: None,
            declared_local_bytes: 0,
            declared_shared_bytes: 0,
            samples: Vec::new(),
            rejection: None,
        };

        let launch = match device.prepare(candidate, scratch) {
            Ok(launch) => launch,
            Err(error) if is_candidate_rejection(&error) => {
                report.rejection = Some(TuningRejection::Preparation(error));
                reports.push(report);
                prepared.push(None);
                continue;
            }
            Err(error) => return Err(error),
        };

        report.lowering = launch.lowering().cloned();
        report.declared_local_bytes = launch.declared_bytes(AddressSpace::Local);
        report.declared_shared_bytes = launch.declared_bytes(AddressSpace::Workgroup);

        for _ in 0..options.warmups {
            reset(index)?;
            unsafe { launch.launch(scratch) }?;
        }

        for _ in 0..options.samples {
            reset(index)?;
            let timing = match options.mode {
                TimingMode::Device => unsafe { launch.launch_timed(scratch) }?,
                TimingMode::Host => {
                    let start = std::time::Instant::now();
                    unsafe { launch.launch(scratch) }?;
                    LaunchTiming {
                        host: start.elapsed(),
                        device: None,
                    }
                }
            };
            report.samples.push(timing);
            if measured(&timing, options.mode).is_none() {
                report.rejection = Some(TuningRejection::DeviceTimingUnavailable);
                break;
            }
        }

        if report.rejection.is_none() {
            if let Err(reason) = validate(index) {
                report.rejection = Some(TuningRejection::Validation(reason));
            }
        }

        prepared.push(if report.rejection.is_none() {
            Some(launch)
        } else {
            None
        });

        reports.push(report);
    }

    let winner = match selector.select(&reports, options.mode) {
        Some(index) => {
            let launch = prepared
                .get_mut(index)
                .and_then(Option::take)
                .ok_or_else(|| {
                    ExecutionError::new(format!("selector chose ineligible candidate {index}"))
                })?;
            Some((index, launch))
        }
        None => None,
    };

    Ok(TuningResult {
        winner,
        reports,
        device: device.clone(),
        candidates: candidates.iter().map(PreparedKey::from).collect(),
        mode: options.mode,
    })
}

/// In-memory cache keyed by workload, ordered candidates, timing mode, and
/// device context. Use a separate cache for each selector policy.
pub struct TuningCache<K> {
    device: Device,
    winners: HashMap<(K, Vec<PreparedKey>, TimingMode), usize>,
}

impl<K: Eq + Hash + Clone> TuningCache<K> {
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
            winners: HashMap::new(),
        }
    }

    pub fn winner(
        &self,
        workload: &K,
        candidates: &[KernelCandidate],
        mode: TimingMode,
    ) -> Option<usize> {
        self.winners
            .get(&(
                workload.clone(),
                candidates.iter().map(PreparedKey::from).collect(),
                mode,
            ))
            .copied()
    }

    pub fn remember(&mut self, workload: K, result: &TuningResult) -> ExecutionResult<()> {
        if !self.device.same_context(&result.device) {
            return Err(ExecutionError::new(
                "tuning result belongs to another device context".into(),
            )
            .with_kind(ExecutionErrorKind::InvalidRequest));
        }
        if let Some((index, _)) = &result.winner {
            // Keys describe the exact ordered candidate set, including geometry.
            let keys = result.candidates.clone();
            self.winners.insert((workload, keys, result.mode), *index);
        }
        Ok(())
    }
}
