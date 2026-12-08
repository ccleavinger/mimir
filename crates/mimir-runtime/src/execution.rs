use crate::KernelHandle;
use mimir_ir::flat::{Literal, ScalarType};
pub use mimir_runtime_core::{
    BackendCapabilities, BackendFailure, CudaCapabilities, DeviceCapabilities, DeviceLuid,
    ExecutionError, ExecutionErrorKind, ExecutionResult, FallbackDiagnostic, FallbackHandler,
    FallbackPolicy, FallbackReason, FloatControlsCapabilities, FloatControlsIndependence,
    GpuScalar, HardwareInfo, KernelLoweringPlan, LoweringPreference, MatrixLowering, PciAddress,
    VulkanCapabilities,
};
use mimir_runtime_core::{
    BufferBackend, DeviceBackend, Launch, PreparedKernel, validate_buffer_owner,
    validate_buffer_values,
};
use std::{
    collections::HashMap,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// One developer-supplied implementation and its launch geometry.
#[derive(Clone)]
pub struct KernelCandidate {
    pub kernel: KernelHandle,
    pub constants: Vec<u32>,
    pub grid: [u32; 3],
    pub workgroup: [u32; 3],
    pub preference: LoweringPreference,
}

#[derive(Clone, PartialEq, Eq, Hash)]
pub(crate) struct PreparedKey {
    kernel: crate::KernelHash,
    constants: Vec<u32>,
    grid: [u32; 3],
    workgroup: [u32; 3],
    preference: LoweringPreference,
}

impl From<&KernelCandidate> for PreparedKey {
    fn from(candidate: &KernelCandidate) -> Self {
        Self {
            kernel: candidate.kernel.semantic_hash(),
            constants: candidate.constants.clone(),
            grid: candidate.grid,
            workgroup: candidate.workgroup,
            preference: candidate.preference,
        }
    }
}

/// A compiled candidate bound to its device context. Buffer arguments are
/// validated afresh on each launch and are never retained by this handle.
#[derive(Clone)]
pub struct PreparedLaunch {
    device: Device,
    kernel: Arc<PreparedKernel>,
    lowering: Option<KernelLoweringPlan>,
}

#[derive(Clone, Debug)]
pub struct CandidateRejection {
    pub index: usize,
    pub error: ExecutionError,
}

pub struct CandidateSelection {
    pub index: usize,
    pub launch: PreparedLaunch,
    pub rejections: Vec<CandidateRejection>,
}

#[derive(Clone, Copy, Debug)]
pub struct LaunchTiming {
    pub host: Duration,
    pub device: Option<Duration>,
}

pub(crate) fn is_candidate_rejection(error: &ExecutionError) -> bool {
    matches!(
        error.kind,
        ExecutionErrorKind::Unsupported
            | ExecutionErrorKind::Compiler
            | ExecutionErrorKind::ResourceExhausted
    )
}

/// A shared backend device context.
#[derive(Clone)]
pub struct Device {
    inner: Arc<dyn DeviceBackend>,
    prepared: Arc<Mutex<HashMap<PreparedKey, Arc<PreparedKernel>>>>,
}
/// A shared backend allocation, retaining its owning context.
#[derive(Clone)]
pub struct Buffer {
    inner: Arc<dyn BufferBackend>,
}
pub enum Argument<'a> {
    Scalar(Literal),
    /// Host-sized scalar, checked and narrowed to the GPU u32 ABI at launch.
    Usize(usize),
    Buffer(&'a Buffer),
}
impl Argument<'_> {
    fn lowered(&self) -> ExecutionResult<mimir_runtime_core::Argument<'_>> {
        Ok(match self {
            Self::Scalar(value) => mimir_runtime_core::Argument::Scalar(*value),
            Self::Usize(value) => mimir_runtime_core::Argument::Scalar(Literal::U32(
                u32::try_from(*value).map_err(|error| {
                    ExecutionError::new(format!(
                        "usize kernel argument {value} exceeds the GPU u32 range"
                    ))
                    .with_source(error)
                })?,
            )),
            Self::Buffer(buffer) => mimir_runtime_core::Argument::Buffer(buffer.inner.as_ref()),
        })
    }
}
impl From<usize> for Argument<'_> {
    fn from(value: usize) -> Self {
        Self::Usize(value)
    }
}

impl PreparedLaunch {
    pub fn lowering(&self) -> Option<&KernelLoweringPlan> {
        self.lowering.as_ref()
    }

    /// Bytes declared by the kernel before backend lowering.
    pub fn declared_bytes(&self, space: mimir_ir::flat::AddressSpace) -> u64 {
        self.kernel.declared_bytes(space)
    }

    /// # Safety
    /// Each invocation must uphold the same kernel execution preconditions
    /// as `Device::launch`, including bounds, synchronization and race freedom.
    pub unsafe fn launch(&self, args: &[Argument<'_>]) -> ExecutionResult<()> {
        let arguments = args
            .iter()
            .map(Argument::lowered)
            .collect::<ExecutionResult<Vec<_>>>()?;
        let launch = self.kernel.bind(self.device.inner.as_ref(), &arguments)?;
        unsafe { self.device.inner.launch(&launch) }
            .map_err(|error| error.with_kernel(launch.kernel().semantic_hash()))
    }

    /// Measure a synchronous launch. Device time is absent when its backend
    /// cannot measure the dispatch independently of host work.
    ///
    /// # Safety
    /// The caller must uphold the same execution requirements as for `launch`.
    pub unsafe fn launch_timed(&self, args: &[Argument<'_>]) -> ExecutionResult<LaunchTiming> {
        let start = Instant::now();
        let arguments = args
            .iter()
            .map(Argument::lowered)
            .collect::<ExecutionResult<Vec<_>>>()?;
        let launch = self.kernel.bind(self.device.inner.as_ref(), &arguments)?;
        let device = unsafe { self.device.inner.launch_timed(&launch) }
            .map_err(|error| error.with_kernel(launch.kernel().semantic_hash()))?;
        Ok(LaunchTiming {
            host: start.elapsed(),
            device,
        })
    }
}
impl Buffer {
    pub fn device(&self) -> Device {
        Device::from_backend(self.inner.device())
    }
    pub fn len(&self) -> usize {
        self.inner.len()
    }
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }
    pub fn element_type(&self) -> ScalarType {
        self.inner.element_type()
    }
}
impl Device {
    pub(crate) fn same_context(&self, other: &Self) -> bool {
        self.inner.id() == other.inner.id()
    }

    fn prepare_ir(&self, candidate: &KernelCandidate) -> ExecutionResult<Arc<PreparedKernel>> {
        let key = PreparedKey::from(candidate);
        let mut cache = self.prepared.lock().map_err(|_| {
            ExecutionError::new("prepared kernel cache is unavailable".into())
                .with_kind(ExecutionErrorKind::Backend)
        })?;
        if let Some(kernel) = cache.get(&key) {
            return Ok(kernel.clone());
        }
        let kernel = Arc::new(PreparedKernel::new(
            self.inner.as_ref(),
            &candidate.kernel,
            &candidate.constants,
            candidate.grid,
            candidate.workgroup,
            candidate.preference,
        )?);
        cache.insert(key, kernel.clone());
        Ok(kernel)
    }

    pub fn prepare(
        &self,
        candidate: &KernelCandidate,
        args: &[Argument<'_>],
    ) -> ExecutionResult<PreparedLaunch> {
        let arguments = args
            .iter()
            .map(Argument::lowered)
            .collect::<ExecutionResult<Vec<_>>>()?;
        mimir_runtime_core::validate_launch_arguments(
            self.inner.as_ref(),
            &candidate.kernel,
            &arguments,
        )?;
        let kernel = self.prepare_ir(candidate)?;
        let launch = kernel.bind(self.inner.as_ref(), &arguments)?;
        let lowering = self
            .inner
            .prepare(&launch)
            .map_err(|error| error.with_kernel(candidate.kernel.semantic_hash()))?;
        Ok(PreparedLaunch {
            device: self.clone(),
            kernel,
            lowering,
        })
    }

    /// Try candidates in order, advancing only on a typed preparation rejection.
    pub fn prepare_first(
        &self,
        candidates: &[KernelCandidate],
        args: &[Argument<'_>],
    ) -> ExecutionResult<CandidateSelection> {
        let mut rejections = Vec::new();
        for (index, candidate) in candidates.iter().enumerate() {
            match self.prepare(candidate, args) {
                Ok(launch) => {
                    return Ok(CandidateSelection {
                        index,
                        launch,
                        rejections,
                    });
                }
                Err(error) if is_candidate_rejection(&error) => {
                    rejections.push(CandidateRejection { index, error })
                }
                Err(error) => return Err(error),
            }
        }
        let details = rejections
            .iter()
            .map(|rejection| {
                format!(
                    "candidate {}: {}",
                    rejection.index,
                    rejection.error.message()
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        Err(ExecutionError::new(if details.is_empty() {
            "no kernel candidates supplied".into()
        } else {
            format!("no runnable kernel candidate: {details}")
        })
        .with_kind(ExecutionErrorKind::Unsupported))
    }

    pub fn set_fallback_reporting(&self, policy: FallbackPolicy, handler: Option<FallbackHandler>) {
        self.inner.id().set_fallback_reporting(policy, handler);
    }
    /// Inspect this backend's actual kernel lowering without compiling or executing it.
    pub fn inspect_kernel(
        &self,
        kernel: &KernelHandle,
        constant_values: &[u32],
        grid: [u32; 3],
        workgroup: [u32; 3],
        args: &[Argument<'_>],
    ) -> ExecutionResult<Option<KernelLoweringPlan>> {
        let arguments = args
            .iter()
            .map(Argument::lowered)
            .collect::<ExecutionResult<Vec<_>>>()
            .map_err(|e| e.with_kernel(kernel.semantic_hash()))?;
        let launch = Launch::new(
            self.inner.as_ref(),
            kernel,
            constant_values,
            grid,
            workgroup,
            &arguments,
        )?;
        Ok(self.inner.inspect(&launch))
    }
    /// Integrate an independently supplied backend context without rediscovery
    /// or automatic duplicate selection.
    pub fn from_backend(backend: Arc<dyn DeviceBackend>) -> Self {
        Self {
            inner: backend,
            prepared: Arc::default(),
        }
    }
    /// Discover enabled backends, retaining the preferred implementation of
    /// confidently matched duplicate hardware.
    pub fn discover() -> ExecutionResult<Vec<Self>> {
        Self::discover_with_backends(Self::builtin_backends())
    }

    /// Discover devices from one enabled built-in provider.
    pub fn discover_backend(name: &str) -> ExecutionResult<Vec<Self>> {
        let provider = Self::builtin_backends()
            .iter()
            .find(|provider| provider.name() == name)
            .ok_or_else(|| {
                ExecutionError::new(format!("backend {name} is unavailable in this build"))
                    .with_kind(ExecutionErrorKind::Unsupported)
            })?;
        Self::discover_with_backends(&[*provider])
    }

    fn builtin_backends() -> &'static [&'static dyn mimir_runtime_core::Backend] {
        &[
            #[cfg(all(
                feature = "vulkan",
                any(target_os = "linux", target_os = "android", target_os = "windows")
            ))]
            &mimir_vulkan_runtime::VulkanBackend,
            #[cfg(all(
                feature = "cuda",
                any(target_os = "linux", target_os = "windows"),
                target_pointer_width = "64"
            ))]
            &mimir_cuda_runtime::CudaBackend,
        ]
    }

    /// Discover physical device groups, with their preferred provider first.
    pub fn discover_groups() -> ExecutionResult<Vec<Vec<Self>>> {
        Self::discover_groups_with_backends(Self::builtin_backends())
    }
    /// Discover and resolve duplicate hardware from an explicit set of providers.
    /// Each physical device is represented by its highest-priority backend.
    /// Ambiguous identities are retained rather than hiding distinct devices.
    /// All providers are attempted. Discovery failures are returned together only
    /// when no provider discovers a device; otherwise usable devices are retained.
    /// No devices and no failures yields an empty list.
    pub fn discover_with_backends(
        backends: &[&dyn mimir_runtime_core::Backend],
    ) -> ExecutionResult<Vec<Self>> {
        Ok(Self::discover_groups_with_backends(backends)?
            .into_iter()
            .filter_map(|group| group.into_iter().next())
            .collect())
    }

    pub fn discover_groups_with_backends(
        backends: &[&dyn mimir_runtime_core::Backend],
    ) -> ExecutionResult<Vec<Vec<Self>>> {
        let mut devices = Vec::new();
        let mut failures = Vec::new();
        for backend in backends {
            match backend.discover() {
                Ok(found) => devices.extend(found.into_iter().map(Self::from_backend)),
                Err(error) => failures.push(format!("{}: {error}", backend.name())),
            }
        }
        if devices.is_empty() && !failures.is_empty() {
            return Err(ExecutionError::new(format!(
                "no compute device could be discovered; backend failures: {}",
                failures.join("; ")
            )));
        }
        Ok(crate::discovery::group(devices))
    }
    pub fn priority(&self) -> usize {
        self.inner.priority()
    }
    pub fn capabilities(&self) -> DeviceCapabilities {
        self.inner.capabilities()
    }
    pub fn hardware_info(&self) -> mimir_runtime_core::HardwareInfo {
        self.inner.hardware_info()
    }
    pub fn name(&self) -> &str {
        self.inner.name()
    }
    pub fn backend_name(&self) -> &'static str {
        self.inner.backend_name()
    }
    pub fn buffer(&self, element: ScalarType, values: &[u32]) -> ExecutionResult<Buffer> {
        validate_buffer_values(element, values)?;
        let inner = self.inner.clone().buffer(element, values)?;
        validate_buffer_owner(self.inner.as_ref(), inner.as_ref())?;
        if inner.element_type() != element || inner.len() != values.len() {
            return Err(ExecutionError::new(
                "backend returned incorrect buffer metadata".into(),
            ));
        }
        Ok(Buffer { inner })
    }
    /// Upload exactly the logical dense byte stream; no internal tail padding.
    pub fn buffer_bytes(
        &self,
        element: ScalarType,
        count: usize,
        bytes: &[u8],
    ) -> ExecutionResult<Buffer> {
        if element.byte_len(count) != Some(bytes.len()) {
            return Err(ExecutionError::new(
                "dense buffer byte length does not match element count".into(),
            ));
        }
        let inner = self.inner.clone().buffer_bytes(element, count, bytes)?;
        validate_buffer_owner(self.inner.as_ref(), inner.as_ref())?;
        if inner.element_type() != element || inner.len() != count {
            return Err(ExecutionError::new(
                "backend returned incorrect buffer metadata".into(),
            ));
        }
        Ok(Buffer { inner })
    }
    pub fn read_bytes(&self, buffer: &Buffer) -> ExecutionResult<Vec<u8>> {
        validate_buffer_owner(self.inner.as_ref(), buffer.inner.as_ref())?;
        let bytes = self.inner.read_bytes(buffer.inner.as_ref())?;
        if buffer.element_type().byte_len(buffer.len()) != Some(bytes.len()) {
            return Err(ExecutionError::new(
                "backend returned incorrect dense readback length".into(),
            ));
        }
        mimir_runtime_core::decode_buffer(buffer.element_type(), buffer.len(), &bytes)?;
        Ok(bytes)
    }
    pub fn read(&self, buffer: &Buffer) -> ExecutionResult<Vec<u32>> {
        validate_buffer_owner(self.inner.as_ref(), buffer.inner.as_ref())?;
        let values = self.inner.read(buffer.inner.as_ref())?;
        if values.len() != buffer.len() {
            return Err(ExecutionError::new(
                "backend returned incorrect readback length".into(),
            ));
        }
        validate_buffer_values(buffer.element_type(), &values)?;
        Ok(values)
    }
    /// Submit a synchronous compute launch.
    ///
    /// # Safety
    /// The caller must ensure bounds, uniform barriers, valid arithmetic and
    /// absence of data races, including all IR execution preconditions.
    pub unsafe fn launch(
        &self,
        kernel: &KernelHandle,
        constant_values: &[u32],
        grid: [u32; 3],
        workgroup: [u32; 3],
        args: &[Argument<'_>],
    ) -> ExecutionResult<()> {
        let arguments: Vec<_> = args
            .iter()
            .map(Argument::lowered)
            .collect::<ExecutionResult<_>>()
            .map_err(|e| e.with_kernel(kernel.semantic_hash()))?;
        let prepared = self.prepare_ir(&KernelCandidate {
            kernel: kernel.clone(),
            constants: constant_values.to_vec(),
            grid,
            workgroup,
            preference: LoweringPreference::Auto,
        })?;
        let launch = prepared.bind(self.inner.as_ref(), &arguments)?;
        unsafe { self.inner.launch(&launch) }.map_err(|e| e.with_kernel(kernel.semantic_hash()))
    }
}
impl crate::Runtime {
    pub fn devices(&self) -> ExecutionResult<Vec<Device>> {
        self.devices
            .get_or_init(|| Device::discover().map_err(|e| e.to_string()))
            .clone()
            .map_err(ExecutionError::new)
    }
}

impl Device {
    pub fn buffer_from_slice<T: GpuScalar>(&self, values: &[T]) -> ExecutionResult<Buffer> {
        self.buffer(
            T::TYPE,
            &values.iter().map(|v| v.to_word()).collect::<Vec<_>>(),
        )
    }
    pub fn read_typed<T: GpuScalar>(&self, buffer: &Buffer) -> ExecutionResult<Vec<T>> {
        if buffer.element_type() != T::TYPE {
            return Err(ExecutionError::new(
                "read element type does not match buffer".into(),
            ));
        }
        Ok(self.read(buffer)?.into_iter().map(T::from_word).collect())
    }
}

/// Borrow a host value as a checked kernel argument without moving buffers.
pub trait AsArgument {
    fn as_argument(&self) -> Argument<'_>;
}
/// A borrowable GPU allocation, shared by raw buffers, typed arrays and custom
/// owners. This trait is object-safe; it exposes the underlying allocation,
/// without introducing mutable access to typed wrappers' storage metadata.
pub trait GpuBuffer {
    fn as_buffer(&self) -> &Buffer;
    fn len(&self) -> usize {
        self.as_buffer().len()
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn element_type(&self) -> ScalarType {
        self.as_buffer().element_type()
    }
    fn device(&self) -> Device {
        self.as_buffer().device()
    }
}
impl GpuBuffer for Buffer {
    fn as_buffer(&self) -> &Buffer {
        self
    }
}
impl<B: GpuBuffer + ?Sized> GpuBuffer for &B {
    fn as_buffer(&self) -> &Buffer {
        (**self).as_buffer()
    }
}
impl<B: GpuBuffer + ?Sized> GpuBuffer for &mut B {
    fn as_buffer(&self) -> &Buffer {
        (**self).as_buffer()
    }
}
impl<B: GpuBuffer + ?Sized> GpuBuffer for Box<B> {
    fn as_buffer(&self) -> &Buffer {
        (**self).as_buffer()
    }
}
impl<B: GpuBuffer + ?Sized> GpuBuffer for Arc<B> {
    fn as_buffer(&self) -> &Buffer {
        (**self).as_buffer()
    }
}
impl<B: GpuBuffer + ?Sized> AsArgument for B {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Buffer(self.as_buffer())
    }
}
impl AsArgument for Literal {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(*self)
    }
}
impl AsArgument for Argument<'_> {
    fn as_argument(&self) -> Argument<'_> {
        match self {
            Argument::Scalar(v) => Argument::Scalar(*v),
            Argument::Usize(v) => Argument::Usize(*v),
            Argument::Buffer(b) => Argument::Buffer(b),
        }
    }
}
impl AsArgument for usize {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Usize(*self)
    }
}
impl AsArgument for u32 {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(Literal::U32(*self))
    }
}
impl AsArgument for i32 {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(Literal::I32(*self))
    }
}
impl AsArgument for f32 {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(Literal::F32(self.to_bits()))
    }
}
impl AsArgument for bool {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(Literal::Bool(*self))
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LaunchError {
    #[error(transparent)]
    Registration(#[from] crate::RegistrationError),
    #[error(transparent)]
    Execution(#[from] ExecutionError),
}
impl crate::Runtime {
    /// Resolve a platform-independent kernel hash and execute it on a device.
    ///
    /// # Safety
    /// The same bounds, race, arithmetic and barrier obligations as
    /// `Device::launch` apply.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        device: &Device,
        kernel: crate::KernelHash,
        constant_values: &[u32],
        grid: [u32; 3],
        workgroup: [u32; 3],
        args: &[Argument<'_>],
    ) -> Result<(), LaunchError> {
        let kernel = self.kernel(kernel)?;
        unsafe {
            device.launch(&kernel, constant_values, grid, workgroup, args)?;
        }
        Ok(())
    }
}

impl crate::Runtime {
    /// The first discovered device, retained by this runtime. No mutable global
    /// device selection is involved; use explicit handles to choose a device.
    pub fn default_device(&self) -> ExecutionResult<Device> {
        self.devices
            .get_or_init(|| Device::discover().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| ExecutionError::new(e.clone()))?
            .first()
            .cloned()
            .ok_or_else(|| ExecutionError::new("no compute device is available".into()))
    }
}
pub fn default_device() -> Result<Device, LaunchError> {
    Ok(crate::default_runtime()?.default_device()?)
}
/// Launch using the process-wide runtime and its default device.
///
/// # Safety
/// The execution obligations documented on `Device::launch` apply.
pub unsafe fn launch_default(
    kernel: crate::KernelHash,
    constant_values: &[u32],
    grid: [u32; 3],
    workgroup: [u32; 3],
    args: &[Argument<'_>],
) -> Result<(), LaunchError> {
    let runtime = crate::default_runtime()?;
    let device = runtime.default_device()?;
    unsafe { runtime.launch(&device, kernel, constant_values, grid, workgroup, args) }
}
/// Launch on an explicit device using the process-wide runtime.
///
/// # Safety
/// The execution obligations documented on `Device::launch` apply.
pub unsafe fn launch_on_default(
    device: &Device,
    kernel: crate::KernelHash,
    constant_values: &[u32],
    grid: [u32; 3],
    workgroup: [u32; 3],
    args: &[Argument<'_>],
) -> Result<(), LaunchError> {
    unsafe {
        crate::default_runtime()?.launch(device, kernel, constant_values, grid, workgroup, args)
    }
}

pub use mimir_runtime_core::{BF16, F16};

impl AsArgument for F16 {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(Literal::F16(self.to_bits()))
    }
}
impl AsArgument for BF16 {
    fn as_argument(&self) -> Argument<'_> {
        Argument::Scalar(Literal::BF16(self.to_bits()))
    }
}
