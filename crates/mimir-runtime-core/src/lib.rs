//! Backend-neutral execution contracts. This crate has no device discovery
//! policy, linked-module registry, global runtime, or platform dependencies.
use mimir_ir::flat::{
    Literal, ScalarType, SpecializedKernel, Type, ValidatedModule, ValidationError,
};
use std::{any::Any, sync::Arc};
mod capabilities;
mod diagnostics;
pub use capabilities::*;
pub use diagnostics::*;

/// Platform-independent identity of canonical kernel IR, including its callees.
pub use mimir_ir::flat::SemanticHash as KernelHash;
pub use mimir_ir::{BF16, F16};

mod error;
pub use error::*;
pub type ExecutionResult<T> = Result<T, ExecutionError>;

/// Retains validated IR independently of the registry that supplied it.
#[derive(Clone)]
pub struct KernelHandle {
    module: Arc<ValidatedModule>,
    index: usize,
    hash: KernelHash,
}
impl KernelHandle {
    /// Select a kernel and compute its identity; an invalid index is rejected.
    pub fn new(module: Arc<ValidatedModule>, index: usize) -> Result<Self, ValidationError> {
        let hash = module.kernel_hash(index)?;
        Ok(Self {
            module,
            index,
            hash,
        })
    }

    pub fn ir(&self) -> &ValidatedModule {
        &self.module
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn semantic_hash(&self) -> KernelHash {
        self.hash
    }
}

/// Identity of an execution context, rather than of a physical GPU. Clones
/// identify the same context; separately created contexts must use new tokens.
#[derive(Clone, Debug)]
pub struct DeviceId(Arc<diagnostics::Diagnostics>);

impl DeviceId {
    pub fn new() -> Self {
        Self(Arc::new(diagnostics::Diagnostics::default()))
    }

    pub fn set_fallback_reporting(&self, policy: FallbackPolicy, handler: Option<FallbackHandler>) {
        self.0.configure(policy, handler);
    }

    #[doc(hidden)]
    pub fn needs_fallback_report(&self, variant: &mimir_ir::flat::VariantKey) -> bool {
        self.0.needs_report(variant)
    }

    pub fn report_fallback(&self, diagnostic: FallbackDiagnostic) {
        self.0.report(diagnostic);
    }
}

impl Default for DeviceId {
    fn default() -> Self {
        Self::new()
    }
}

impl PartialEq for DeviceId {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for DeviceId {}

/// A complete PCI domain/bus/device/function address. All fields participate in
/// matching; neither an enumeration ordinal nor a device model identifies a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

impl PciAddress {
    pub fn is_valid(self) -> bool {
        self.bus <= 255 && self.device <= 31 && self.function <= 7
    }
}

/// Windows adapter identity plus the node within a linked adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLuid {
    pub bytes: [u8; 8],
    pub node_mask: u32,
}

/// Optional physical-device hints for discovery across APIs. UUIDs must identify
/// the device/partition, never the driver or a pipeline-cache format. Memory is
/// total device memory, not free memory or the current allocation budget.
/// These hints never replace `DeviceId` for allocation ownership or execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HardwareInfo {
    pub uuid: Option<[u8; 16]>,
    pub luid: Option<DeviceLuid>,
    pub pci: Option<PciAddress>,
    pub vendor_id: Option<u32>,
    pub total_memory_bytes: Option<u64>,
}

/// A compiled-in provider of device contexts. Discovery policy and ordering
/// belong to the runtime that aggregates providers.
pub trait Backend: Send + Sync {
    fn name(&self) -> &'static str;
    fn discover(&self) -> ExecutionResult<Vec<Arc<dyn DeviceBackend>>>;
}

/// An owned context with synchronous execution and four-byte scalar slots.
/// Implementations synchronize host access to their queues and allocations.
pub trait DeviceBackend: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    fn id(&self) -> DeviceId;

    fn name(&self) -> &str;

    fn backend_name(&self) -> &'static str;

    /// Preference over alternative backends for the same hardware. Larger wins;
    /// equal priorities retain the first discovered implementation.
    fn priority(&self) -> usize {
        0
    }

    /// Discovery hints. Unavailable identifiers remain `None`; context tokens
    /// and backend enumeration ordinals are not physical identities.
    fn hardware_info(&self) -> HardwareInfo {
        HardwareInfo::default()
    }

    /// Effective instruction support. Custom backends may override this only
    /// when their compiler and enabled execution context implement the feature.
    fn target_profile(&self) -> mimir_ir::flat::TargetProfile {
        self.capabilities().target_profile()
    }

    fn capabilities(&self) -> DeviceCapabilities {
        DeviceCapabilities::default()
    }

    /// Inspect actual lowering without executing or emitting fallback warnings.
    /// Third-party backends may return None until they implement inspection.
    fn inspect(&self, _launch: &Launch<'_>) -> Option<KernelLoweringPlan> {
        None
    }

    /// Validate and compile a candidate without submitting it.
    fn prepare(&self, _launch: &Launch<'_>) -> ExecutionResult<Option<KernelLoweringPlan>> {
        Err(
            ExecutionError::new("backend does not support prepared launches".into())
                .with_kind(ExecutionErrorKind::Unsupported),
        )
    }

    /// Execute synchronously and return device elapsed time if supported.
    ///
    /// # Safety
    /// The caller must uphold the same execution requirements as for `launch`.
    unsafe fn launch_timed(
        &self,
        launch: &Launch<'_>,
    ) -> ExecutionResult<Option<std::time::Duration>> {
        unsafe { self.launch(launch) }?;
        Ok(None)
    }

    /// Validate values with `validate_buffer_values` before allocating. The
    /// returned buffer must retain this context and preserve type/length.
    fn buffer(
        self: Arc<Self>,
        element: ScalarType,
        values: &[u32],
    ) -> ExecutionResult<Arc<dyn BufferBackend>>;

    /// Dense byte input, independent of legacy compatibility slots. Padding is
    /// internal; callers supply exactly the logical byte length.
    fn buffer_bytes(
        self: Arc<Self>,
        element: ScalarType,
        count: usize,
        bytes: &[u8],
    ) -> ExecutionResult<Arc<dyn BufferBackend>> {
        if element.byte_len(count) != Some(bytes.len()) {
            return Err(ExecutionError::new(
                "dense buffer byte length does not match element count".into(),
            ));
        }

        let values = decode_buffer(element, count, bytes)?;

        self.buffer(element, &values)
    }

    fn read_bytes(&self, buffer: &dyn BufferBackend) -> ExecutionResult<Vec<u8>> {
        let values = self.read(buffer)?;
        if values.len() != buffer.len() {
            return Err(ExecutionError::new(
                "backend returned incorrect readback length".into(),
            ));
        }
        let mut bytes = encode_buffer(buffer.element_type(), &values)?;
        bytes.truncate(
            buffer
                .element_type()
                .byte_len(buffer.len())
                .ok_or_else(|| ExecutionError::new("buffer byte length overflow".into()))?,
        );
        Ok(bytes)
    }

    /// Reject buffers from another context or implementation. Readback must be
    /// synchronized with submissions and return exactly `buffer.len()` slots.
    fn read(&self, buffer: &dyn BufferBackend) -> ExecutionResult<Vec<u32>>;

    /// Compile the module from `Launch::execution_kernel()` with its matching
    /// specialization, and use `Launch::variant_key` for cache identity. The
    /// source handle from `Launch::kernel()` is retained for diagnostics.
    ///
    /// Execute a structurally checked launch synchronously. Implementations
    /// must call `launch.validate_device(self)` and enforce device-specific
    /// dimensions, storage and argument limits before submitting GPU work.
    ///
    /// # Safety
    /// The caller must ensure bounds, uniform barriers, arithmetic validity and
    /// absence of data races, including all IR execution preconditions.
    unsafe fn launch(&self, launch: &Launch<'_>) -> ExecutionResult<()>;
}

/// Shared ownership of an allocation. Metadata is immutable and the allocation
/// retains its context until destruction. Backends use checked `Any` downcasts
/// before accessing native handles; a matching context token alone is not enough.
pub trait BufferBackend: Any + Send + Sync {
    fn as_any(&self) -> &dyn Any;

    fn device(&self) -> Arc<dyn DeviceBackend>;

    fn element_type(&self) -> ScalarType;

    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Copy)]
pub enum Argument<'a> {
    Scalar(Literal),
    Buffer(&'a dyn BufferBackend),
}

pub fn validate_buffer_values(element: ScalarType, values: &[u32]) -> ExecutionResult<()> {
    if values.is_empty() {
        return Err(ExecutionError::new(
            "buffers must have positive length".into(),
        ));
    }
    if element == ScalarType::Bool && values.iter().any(|v| *v > 1) {
        return Err(ExecutionError::new(
            "boolean memory slots must contain 0 or 1".into(),
        ));
    }
    if element.is_low_precision() && values.iter().any(|v| *v > u16::MAX as u32) {
        return Err(ExecutionError::new(
            "16-bit storage slots must have zero upper bits".into(),
        ));
    }
    Ok(())
}

/// Check both implementation type and execution-context identity before use.
pub fn validate_buffer_owner<D: DeviceBackend + ?Sized>(
    device: &D,
    buffer: &dyn BufferBackend,
) -> ExecutionResult<()> {
    let owner = buffer.device();
    if device.as_any().type_id() != owner.as_any().type_id() || device.id() != owner.id() {
        return Err(ExecutionError::new(
            "buffer belongs to another device".into(),
        ));
    }
    Ok(())
}

/// Native matrix selection for one independently runnable candidate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LoweringPreference {
    #[default]
    Auto,
    RequireNativeMatrix,
    ScalarOnly,
    RequireDistributedMatrix,
    /// Require native matrices and CUDA's guarded vectorized staging.
    RequireNativeMatrixVectorized,
}

/// Structurally checked launch with borrowed arguments and a reusable prepared kernel.
pub struct Launch<'a> {
    prepared: Arc<PreparedKernel>,
    arguments: &'a [Argument<'a>],
}

pub struct PreparedKernel {
    device: DeviceId,
    device_type: std::any::TypeId,
    kernel: KernelHandle,
    specialized: SpecializedKernel,
    execution: Option<KernelHandle>,
    target_profile: mimir_ir::flat::TargetProfile,
    grid: [u32; 3],
    workgroup: [u32; 3],
    preference: LoweringPreference,
}

impl PreparedKernel {
    pub fn declared_bytes(&self, space: mimir_ir::flat::AddressSpace) -> u64 {
        self.specialized
            .kernel
            .allocations
            .iter()
            .filter(|allocation| allocation.space == space)
            .fold(0u64, |bytes, allocation| {
                bytes.saturating_add(allocation.bytes)
            })
    }

    pub fn new<D: DeviceBackend + ?Sized>(
        device: &D,
        kernel: &KernelHandle,
        constant_values: &[u32],
        grid: [u32; 3],
        workgroup: [u32; 3],
        preference: LoweringPreference,
    ) -> ExecutionResult<Self> {
        if grid.contains(&0) || workgroup.contains(&0) {
            return Err(ExecutionError::new(
                "launch dimensions must be positive".into(),
            ));
        }
        workgroup
            .iter()
            .try_fold(1u64, |a, &b| a.checked_mul(b as u64))
            .ok_or_else(|| ExecutionError::new("workgroup size overflow".into()))?;
        let target_profile = device.target_profile();
        let target_profile = if matches!(
            preference,
            LoweringPreference::ScalarOnly | LoweringPreference::RequireDistributedMatrix
        ) {
            target_profile.without_matrices()
        } else {
            target_profile
        };
        let execution = if kernel.ir().needs_target_specialization(kernel.index())
            || kernel.ir().uses_reg_tiles(kernel.index())
        {
            let module = kernel
                .ir()
                .specialize_for_target(kernel.index(), constant_values, &target_profile)
                .map_err(|error| {
                    let kind = if matches!(
                        error,
                        mimir_ir::flat::TargetSpecializationError::UnsupportedHardware(_)
                    ) {
                        ExecutionErrorKind::Unsupported
                    } else {
                        ExecutionErrorKind::Compiler
                    };
                    ExecutionError::new(error.to_string())
                        .with_kind(kind)
                        .with_kernel(kernel.semantic_hash())
                        .with_source(error)
                })?;
            Some(
                KernelHandle::new(Arc::new(module), 0)
                    .map_err(|e| ExecutionError::new(e.to_string()))?,
            )
        } else {
            None
        };
        let effective = execution.as_ref().unwrap_or(kernel);
        let specialized = effective
            .ir()
            .specialize_kernel(effective.index(), constant_values)
            .map_err(|e| ExecutionError::new(e.to_string()))?;
        Ok(Self {
            device: device.id(),
            device_type: device.as_any().type_id(),
            kernel: kernel.clone(),
            specialized,
            execution,
            target_profile,
            grid,
            workgroup,
            preference,
        })
    }

    pub fn bind<'a, D: DeviceBackend + ?Sized>(
        self: &Arc<Self>,
        device: &D,
        arguments: &'a [Argument<'a>],
    ) -> ExecutionResult<Launch<'a>> {
        let launch = Launch {
            prepared: self.clone(),
            arguments,
        };
        launch.validate_device(device)?;
        validate_launch_arguments(device, &self.kernel, arguments)?;
        Ok(launch)
    }
}

pub fn validate_launch_arguments<D: DeviceBackend + ?Sized>(
    device: &D,
    kernel: &KernelHandle,
    arguments: &[Argument<'_>],
) -> ExecutionResult<()> {
    let parameters = &kernel.ir().module().kernels[kernel.index()]
        .routine
        .header
        .parameters;
    if parameters.len() != arguments.len() {
        return Err(ExecutionError::new("kernel argument count mismatch".into()));
    }
    for (parameter, argument) in parameters.iter().zip(arguments) {
        match (parameter.ty, argument) {
            (Type::Scalar(t), Argument::Scalar(v)) if t == v.ty() => {}
            (Type::Buffer { element, .. }, Argument::Buffer(b)) if element == b.element_type() => {
                validate_buffer_owner(device, *b)?
            }
            _ => return Err(ExecutionError::new("kernel argument type mismatch".into())),
        }
    }
    Ok(())
}

impl<'a> Launch<'a> {
    pub fn new<D: DeviceBackend + ?Sized>(
        device: &D,
        kernel: &KernelHandle,
        constant_values: &[u32],
        grid: [u32; 3],
        workgroup: [u32; 3],
        arguments: &'a [Argument<'a>],
    ) -> ExecutionResult<Self> {
        Arc::new(PreparedKernel::new(
            device,
            kernel,
            constant_values,
            grid,
            workgroup,
            LoweringPreference::Auto,
        )?)
        .bind(device, arguments)
    }

    pub fn validate_device<D: DeviceBackend + ?Sized>(&self, device: &D) -> ExecutionResult<()> {
        if self.prepared.device != device.id()
            || self.prepared.device_type != device.as_any().type_id()
        {
            return Err(ExecutionError::new(
                "launch belongs to another device".into(),
            ));
        }
        Ok(())
    }

    pub fn kernel(&self) -> &KernelHandle {
        &self.prepared.kernel
    }

    /// Module selected for backend compilation. User-facing kernel identity is
    /// retained separately by `kernel()`.
    pub fn execution_kernel(&self) -> &KernelHandle {
        self.prepared
            .execution
            .as_ref()
            .unwrap_or(&self.prepared.kernel)
    }
    /// Include source identity and effective capability facts in cache identities.
    pub fn variant_key(&self, target: &[u8], options: &[u8]) -> mimir_ir::flat::VariantKey {
        let profile = self.prepared.target_profile.fingerprint();
        let mut effective = (options.len() as u64).to_le_bytes().to_vec();
        effective.extend(options);
        effective.push(self.preference() as u8);
        effective.extend(self.prepared.kernel.semantic_hash().0);
        effective.extend((profile.len() as u32).to_le_bytes());
        effective.extend(profile);
        self.prepared.specialized.variant_key(target, &effective)
    }
    pub fn specialized(&self) -> &SpecializedKernel {
        &self.prepared.specialized
    }

    pub fn preference(&self) -> LoweringPreference {
        self.prepared.preference
    }

    pub fn grid(&self) -> [u32; 3] {
        self.prepared.grid
    }

    pub fn workgroup(&self) -> [u32; 3] {
        self.prepared.workgroup
    }

    pub fn arguments(&self) -> &[Argument<'a>] {
        self.arguments
    }
}
mod sealed {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for i32 {}
    impl Sealed for f32 {}
    impl Sealed for bool {}
    impl Sealed for super::F16 {}
    impl Sealed for super::BF16 {}
}

/// Scalar values encoded in four-byte launch/compatibility slots; buffer stride is independent.
pub trait GpuScalar: sealed::Sealed + Copy {
    const TYPE: ScalarType;
    fn to_word(self) -> u32;
    fn from_word(word: u32) -> Self;
}

impl GpuScalar for u32 {
    const TYPE: ScalarType = ScalarType::U32;
    fn to_word(self) -> u32 {
        self
    }
    fn from_word(v: u32) -> Self {
        v
    }
}

impl GpuScalar for i32 {
    const TYPE: ScalarType = ScalarType::I32;
    fn to_word(self) -> u32 {
        self as u32
    }
    fn from_word(v: u32) -> Self {
        v as i32
    }
}

impl GpuScalar for f32 {
    const TYPE: ScalarType = ScalarType::F32;
    fn to_word(self) -> u32 {
        self.to_bits()
    }
    fn from_word(v: u32) -> Self {
        Self::from_bits(v)
    }
}

impl GpuScalar for bool {
    const TYPE: ScalarType = ScalarType::Bool;
    fn to_word(self) -> u32 {
        u32::from(self)
    }
    fn from_word(v: u32) -> Self {
        v != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_ir::flat::*;
    #[test]
    fn context_identity_is_retained_by_clones_and_unique_per_context() {
        let first = DeviceId::new();
        assert_eq!(first, first.clone());
        assert_ne!(first, DeviceId::new());
    }
    #[test]
    fn standalone_kernel_handles_check_indices_and_retain_validated_ir() {
        let module = Arc::new(
            Module {
                kernels: vec![Kernel {
                    debug: DebugInfo::default(),
                    routine: Routine {
                        header: Header::default(),
                        body: Body {
                            entry: BlockId(0),
                            blocks: vec![Block {
                                id: BlockId(0),
                                arguments: vec![],
                                instructions: vec![],
                                merge: None,
                                terminator: Terminator::Return(None),
                            }],
                        },
                    },
                }],
                functions: vec![],
            }
            .validate()
            .unwrap(),
        );
        assert!(KernelHandle::new(module.clone(), 1).is_err());
        let handle = KernelHandle::new(module.clone(), 0).unwrap();
        assert_eq!(handle.semantic_hash(), module.kernel_hash(0).unwrap());
        drop(module);
        assert_eq!(handle.ir().module().kernels.len(), 1);
    }
}

impl GpuScalar for F16 {
    const TYPE: ScalarType = ScalarType::F16;
    fn to_word(self) -> u32 {
        self.to_bits() as u32
    }
    fn from_word(word: u32) -> Self {
        Self::from_bits(word as u16)
    }
}
impl GpuScalar for BF16 {
    const TYPE: ScalarType = ScalarType::BF16;
    fn to_word(self) -> u32 {
        self.to_bits() as u32
    }
    fn from_word(word: u32) -> Self {
        Self::from_bits(word as u16)
    }
}

/// Encode compatibility slots into dense little-endian storage, rounding only
/// backing capacity to a word for baseline Vulkan packed accesses.
pub fn encode_buffer(element: ScalarType, values: &[u32]) -> ExecutionResult<Vec<u8>> {
    validate_buffer_values(element, values)?;
    let bytes = element
        .byte_len(values.len())
        .and_then(|n| n.checked_add(3))
        .ok_or_else(|| ExecutionError::new("buffer size overflow".into()))?
        & !3;
    let mut out = vec![0; bytes];
    for (value, target) in values
        .iter()
        .zip(out.chunks_exact_mut(element.storage_bytes()))
    {
        target.copy_from_slice(&value.to_le_bytes()[..element.storage_bytes()]);
    }
    Ok(out)
}

/// Decode only logical elements; internal backing-word padding is never exposed.
pub fn decode_buffer(element: ScalarType, count: usize, bytes: &[u8]) -> ExecutionResult<Vec<u32>> {
    let length = element
        .byte_len(count)
        .ok_or_else(|| ExecutionError::new("buffer size overflow".into()))?;
    if bytes.len() < length {
        return Err(ExecutionError::new("truncated buffer readback".into()));
    }
    let values = bytes[..length]
        .chunks_exact(element.storage_bytes())
        .map(|chunk| {
            let mut word = [0; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(word)
        })
        .collect::<Vec<_>>();
    validate_buffer_values(element, &values)?;
    Ok(values)
}

#[cfg(test)]
mod storage_tests {
    use super::*;
    #[test]
    fn dense_half_transfers_preserve_bits_and_hide_tail_capacity() {
        for format in [ScalarType::F16, ScalarType::BF16] {
            let bits = [0x8000, 1, 0xffff];
            let bytes = encode_buffer(format, &bits).unwrap();
            assert_eq!(bytes, [0, 128, 1, 0, 255, 255, 0, 0]);
            assert_eq!(decode_buffer(format, 3, &bytes).unwrap(), bits);
            assert!(decode_buffer(format, 3, &bytes[..5]).is_err());
            assert!(encode_buffer(format, &[65536]).is_err());
        }
        assert!(decode_buffer(ScalarType::Bool, 1, &[2, 0, 0, 0]).is_err());
        assert_eq!(ScalarType::F16.byte_len(usize::MAX), None);
    }
}
