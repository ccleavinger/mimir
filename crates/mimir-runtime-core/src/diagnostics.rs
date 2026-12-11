//! Structured execution fallback reporting, shared by clones of one context.
use crate::{KernelHash, Launch};
use mimir_ir::flat::{Instruction, ScalarType, Type, ValueOp, Variable, VariantKey};
use std::{
    collections::HashSet,
    sync::{Arc, Mutex},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FallbackReason {
    MatrixEmulation,
    PackedStorage(ScalarType),
    SoftwareConversion(ScalarType),
    WidenedArithmetic(ScalarType),
}
impl std::fmt::Display for FallbackReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let format_name = |t: ScalarType| match t {
            ScalarType::Bool => "bool",
            ScalarType::I32 => "i32",
            ScalarType::U32 => "u32",
            ScalarType::F32 => "f32",
            ScalarType::F16 => "f16",
            ScalarType::BF16 => "bf16",
        };
        match self {
            Self::MatrixEmulation => f.write_str("subgroup matrix operations use scalar emulation"),
            Self::PackedStorage(t) => write!(
                f,
                "{} storage uses packed 32-bit word accesses",
                format_name(*t)
            ),
            Self::SoftwareConversion(t) => {
                write!(f, "{} conversions use software emulation", format_name(*t))
            }
            Self::WidenedArithmetic(t) => write!(
                f,
                "{} arithmetic runs in f32 and rounds back to {}",
                format_name(*t),
                format_name(*t)
            ),
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixLowering {
    None,
    Scalar,
    Cooperative,
    DistributedScalar,
    CudaMma,
    CudaWmma,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelLoweringPlan {
    pub backend: &'static str,
    pub matrix: MatrixLowering,
    /// Required scope size for a cooperative or distributed matrix lowering.
    pub matrix_subgroup_size: Option<u32>,
    pub compiled_shared_bytes: Option<u64>,
    pub registers_per_thread: Option<u32>,
    pub scalar_arithmetic: &'static str,
    pub storage: &'static str,
    pub physical_launches: u32,
    pub reasons: Vec<FallbackReason>,
}
#[derive(Debug, Clone)]
pub struct FallbackDiagnostic {
    pub kernel: KernelHash,
    pub variant: VariantKey,
    pub backend: &'static str,
    pub device: String,
    pub reasons: Vec<FallbackReason>,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FallbackPolicy {
    #[default]
    Warn,
    Silent,
}
pub type FallbackHandler = Arc<dyn Fn(&FallbackDiagnostic) + Send + Sync>;

#[derive(Default)]
struct State {
    executed: HashSet<VariantKey>,
    policy: FallbackPolicy,
    handler: Option<FallbackHandler>,
}
#[derive(Default)]
pub(crate) struct Diagnostics(Mutex<State>);
impl std::fmt::Debug for Diagnostics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Diagnostics")
    }
}
impl Diagnostics {
    pub(crate) fn configure(&self, policy: FallbackPolicy, handler: Option<FallbackHandler>) {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        state.policy = policy;
        state.handler = handler;
    }
    pub(crate) fn needs_report(&self, variant: &VariantKey) -> bool {
        !self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .executed
            .contains(variant)
    }
    pub(crate) fn report(&self, diagnostic: FallbackDiagnostic) {
        let handler = {
            let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if !state.executed.insert(diagnostic.variant)
                || diagnostic.reasons.is_empty()
                || state.policy == FallbackPolicy::Silent
            {
                return;
            }
            state.handler.clone()
        };
        // User callbacks run after releasing the diagnostic mutex. Built-in
        // backends also report after releasing their submission mutex.
        if let Some(handler) = handler {
            handler(&diagnostic);
        } else {
            eprintln!(
                "Mimir warning [fallback] on {} ({}):",
                diagnostic.device, diagnostic.backend
            );
            for reason in &diagnostic.reasons {
                eprintln!("  - {reason}");
            }
        }
    }
}

/// Actual baseline lowering used by the current emitters; advertised hardware
/// capabilities must never be substituted for compiler implementation coverage.
pub fn baseline_lowering_plan(
    launch: &Launch<'_>,
    backend: &'static str,
    packed: bool,
) -> KernelLoweringPlan {
    let module = launch.execution_kernel().ir().module();
    let kernel = &module.kernels[launch.execution_kernel().index()];
    let mut routines = vec![&kernel.routine];
    for instance in launch.specialized().functions.keys() {
        if let Some(f) = module.functions.iter().find(|f| f.id == instance.function) {
            routines.push(&f.routine);
        }
    }
    let mut reasons = Vec::new();
    if launch
        .execution_kernel()
        .ir()
        .uses_reg_tiles(launch.execution_kernel().index())
    {
        reasons.push(FallbackReason::MatrixEmulation);
    }
    let mut add = |reason| {
        if !reasons.contains(&reason) {
            reasons.push(reason);
        }
    };
    for routine in routines {
        for param in &routine.header.parameters {
            match param.ty {
                Type::Buffer { element, .. } if element.is_low_precision() && packed => {
                    add(FallbackReason::PackedStorage(element))
                }
                Type::Scalar(t) if t.is_low_precision() && (packed || t == ScalarType::BF16) => {
                    add(FallbackReason::SoftwareConversion(t))
                }
                _ => {}
            }
        }
        for block in &routine.body.blocks {
            for instruction in &block.instructions {
                if let Instruction::Value { result, op } = instruction {
                    if let Some(t) = routine.header.variables.iter().find_map(|v| match v {
                        Variable::Value {
                            id,
                            ty: Type::Scalar(t),
                        } if id == result && t.is_low_precision() => Some(*t),
                        _ => None,
                    }) {
                        if packed || t == ScalarType::BF16 {
                            add(FallbackReason::SoftwareConversion(t));
                        }
                        if matches!(
                            op,
                            ValueOp::Binary { .. }
                                | ValueOp::Unary { .. }
                                | ValueOp::BinaryIntrinsic { .. }
                                | ValueOp::TernaryIntrinsic { .. }
                        ) {
                            add(FallbackReason::WidenedArithmetic(t));
                        }
                    }
                }
            }
        }
    }
    KernelLoweringPlan {
        matrix: if reasons.contains(&FallbackReason::MatrixEmulation) {
            MatrixLowering::Scalar
        } else {
            MatrixLowering::None
        },
        backend,
        matrix_subgroup_size: None,
        compiled_shared_bytes: None,
        registers_per_thread: None,
        scalar_arithmetic: "f32-with-format-rounding",
        storage: if packed { "packed-u32" } else { "native-width" },
        physical_launches: 1,
        reasons,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeviceId;
    use std::sync::atomic::{AtomicUsize, Ordering};
    #[test]
    fn reports_once_per_variant_context_and_can_reenter_configuration() {
        let device = DeviceId::new();
        let reports = Arc::new(AtomicUsize::new(0));
        let count = reports.clone();
        let context = device.clone();
        device.set_fallback_reporting(
            FallbackPolicy::Warn,
            Some(Arc::new(move |_| {
                count.fetch_add(1, Ordering::SeqCst);
                context.set_fallback_reporting(FallbackPolicy::Silent, None);
            })),
        );
        let diagnostic = FallbackDiagnostic {
            kernel: KernelHash([0; 32]),
            variant: VariantKey([1; 32]),
            backend: "test",
            device: "test".into(),
            reasons: vec![FallbackReason::SoftwareConversion(ScalarType::BF16)],
        };
        device.clone().report_fallback(diagnostic.clone());
        device.report_fallback(diagnostic.clone());
        assert_eq!(reports.load(Ordering::SeqCst), 1);
        let other = DeviceId::new();
        let count = reports.clone();
        other.set_fallback_reporting(
            FallbackPolicy::Warn,
            Some(Arc::new(move |_| {
                count.fetch_add(1, Ordering::SeqCst);
            })),
        );
        other.report_fallback(diagnostic);
        assert_eq!(reports.load(Ordering::SeqCst), 2);
    }
}

/// Inspect the selected Vulkan scalar/storage paths. Native transport, format
/// conversion, and arithmetic are independent capabilities.
pub fn low_precision_lowering_plan(
    launch: &Launch<'_>,
    backend: &'static str,
    support: mimir_ir::low_precision::LowPrecisionSupport,
) -> KernelLoweringPlan {
    use mimir_ir::flat::{BinaryIntrinsic, Literal, Operand, TernaryIntrinsic};
    fn add(reasons: &mut Vec<FallbackReason>, reason: FallbackReason) {
        if !reasons.contains(&reason) {
            reasons.push(reason);
        }
    }
    let module = launch.execution_kernel().ir().module();
    let mut routines = vec![&module.kernels[launch.execution_kernel().index()].routine];
    for instance in launch.specialized().functions.keys() {
        if let Some(f) = module.functions.iter().find(|f| f.id == instance.function) {
            routines.push(&f.routine);
        }
    }
    let mut reasons = Vec::new();
    if launch
        .execution_kernel()
        .ir()
        .uses_reg_tiles(launch.execution_kernel().index())
    {
        reasons.push(FallbackReason::MatrixEmulation);
    }
    let (mut native_memory, mut packed_memory, mut native_arithmetic, mut widened) =
        (false, false, false, false);
    for routine in routines {
        let ty = |operand| match operand {
            Operand::Parameter(id) => routine
                .header
                .parameters
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.ty),
            Operand::Value(id) => routine.header.variables.iter().find_map(|v| match v {
                Variable::Value { id: v, ty } if *v == id => Some(*ty),
                _ => None,
            }),
            Operand::Storage(id) => routine.header.variables.iter().find_map(|v| match v {
                Variable::Storage {
                    id: v,
                    element,
                    space,
                    ..
                } if *v == id => Some(Type::Buffer {
                    element: *element,
                    space: *space,
                    access: mimir_ir::flat::Access::ReadWrite,
                }),
                _ => None,
            }),
            Operand::Literal(literal) => Some(Type::Scalar(literal.ty())),
            Operand::Constant(_) => Some(Type::Scalar(ScalarType::U32)),
        };
        for param in &routine.header.parameters {
            if let Type::Scalar(t) = param.ty {
                if t.is_low_precision() && !support.native_format(t) {
                    add(&mut reasons, FallbackReason::SoftwareConversion(t));
                }
            }
        }
        for block in &routine.body.blocks {
            for instruction in &block.instructions {
                let memory = match instruction {
                    Instruction::Value {
                        op: ValueOp::Load { buffer, .. },
                        ..
                    } => Some((*buffer, false)),
                    Instruction::Store { buffer, .. } => Some((*buffer, true)),
                    _ => None,
                };
                if let Some((buffer, store)) = memory {
                    if let Some(Type::Buffer {
                        element: t, space, ..
                    }) = ty(buffer)
                    {
                        if t.is_low_precision() {
                            let native = support.native_storage(t, space);
                            native_memory |= native;
                            packed_memory |= !native;
                            if !native {
                                add(&mut reasons, FallbackReason::PackedStorage(t));
                            }
                            // BF16 narrowing to packed words uses the deterministic
                            // software encoder even when a native BF16 type exists.
                            if !support.native_format(t)
                                || (store && !native && t == ScalarType::BF16)
                            {
                                add(&mut reasons, FallbackReason::SoftwareConversion(t));
                            }
                        }
                    }
                }
                let Instruction::Value { result, op } = instruction else {
                    continue;
                };
                let Some(Type::Scalar(t)) = ty(Operand::Value(*result)) else {
                    continue;
                };
                if !t.is_low_precision() {
                    continue;
                }
                let software_round = t == ScalarType::BF16 || !support.native_f16;
                match op {
                    ValueOp::Cast { value, to } => {
                        if ty(*value) == Some(Type::Scalar(*to))
                            || matches!(value, Operand::Literal(Literal::F32(_)))
                        {
                            continue;
                        }
                        if software_round {
                            add(&mut reasons, FallbackReason::SoftwareConversion(t));
                        } else {
                            native_arithmetic = true;
                        }
                    }
                    ValueOp::Binary { op, .. } if support.native_binary(t, *op) => {
                        native_arithmetic = true
                    }
                    ValueOp::Unary { .. } if t == ScalarType::F16 && support.native_f16 => {
                        native_arithmetic = true
                    }
                    ValueOp::BinaryIntrinsic {
                        op: BinaryIntrinsic::Min | BinaryIntrinsic::Max,
                        ..
                    }
                    | ValueOp::TernaryIntrinsic {
                        op: TernaryIntrinsic::Clamp,
                        ..
                    } if t == ScalarType::F16 && support.native_f16 => native_arithmetic = true,
                    ValueOp::Binary { .. }
                    | ValueOp::Unary { .. }
                    | ValueOp::UnaryIntrinsic { .. }
                    | ValueOp::BinaryIntrinsic { .. }
                    | ValueOp::TernaryIntrinsic { .. } => {
                        widened = true;
                        add(&mut reasons, FallbackReason::WidenedArithmetic(t));
                        if software_round && !matches!(op, ValueOp::Unary { .. }) {
                            add(&mut reasons, FallbackReason::SoftwareConversion(t));
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    KernelLoweringPlan {
        matrix: if reasons.contains(&FallbackReason::MatrixEmulation) {
            MatrixLowering::Scalar
        } else {
            MatrixLowering::None
        },
        backend,
        matrix_subgroup_size: None,
        compiled_shared_bytes: None,
        registers_per_thread: None,
        scalar_arithmetic: match (native_arithmetic, widened) {
            (true, true) => "mixed-native/widened",
            (true, false) => "native-low-precision/f32",
            (false, true) => "f32-with-format-rounding",
            _ => "f32",
        },
        storage: match (native_memory, packed_memory) {
            (true, true) => "mixed-16bit/packed-u32",
            (true, false) => "native-16bit",
            (false, true) => "packed-u32",
            _ => "native-width",
        },
        physical_launches: 1,
        reasons,
    }
}
