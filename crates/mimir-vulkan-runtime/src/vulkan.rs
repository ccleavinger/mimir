use ash::{Entry, vk};
use mimir_ir::flat::*;
use mimir_runtime_core::{
    Argument, BufferBackend, DeviceBackend, DeviceId, DeviceLuid, ExecutionError,
    ExecutionErrorKind, ExecutionResult, HardwareInfo, KernelLoweringPlan, Launch,
    LoweringPreference, PciAddress, validate_buffer_owner, validate_buffer_values,
};
use std::{
    collections::HashMap,
    ffi::{CStr, CString},
    sync::{Arc, Mutex},
    time::Duration,
};

fn err(e: impl std::fmt::Display) -> ExecutionError {
    ExecutionError::new(e.to_string())
}
fn vk_error(e: vk::Result) -> ExecutionError {
    let kind = match e {
        vk::Result::ERROR_DEVICE_LOST => mimir_runtime_core::ExecutionErrorKind::DeviceLost,
        vk::Result::ERROR_OUT_OF_HOST_MEMORY | vk::Result::ERROR_OUT_OF_DEVICE_MEMORY => {
            mimir_runtime_core::ExecutionErrorKind::ResourceExhausted
        }
        _ => mimir_runtime_core::ExecutionErrorKind::Backend,
    };
    ExecutionError::new(e.to_string())
        .with_backend("vulkan", "Vulkan API", e.as_raw() as i64)
        .with_kind(kind)
        .with_source(e)
}

struct Instance {
    _entry: Entry,
    raw: ash::Instance,
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { self.raw.destroy_instance(None) }
    }
}

struct Pipeline {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    descriptor: vk::DescriptorSetLayout,
    lowering: Option<KernelLoweringPlan>,
}

struct State {
    pipelines: HashMap<VariantKey, Pipeline>,
    submission: Option<Submission>,
}

struct Submission {
    raw: ash::Device,
    descriptors: vk::DescriptorPool,
    descriptor_capacity: usize,
    commands: vk::CommandPool,
    command: vk::CommandBuffer,
    fence: vk::Fence,
    timestamps: vk::QueryPool,
}

impl Drop for Submission {
    fn drop(&mut self) {
        unsafe {
            self.raw.destroy_query_pool(self.timestamps, None);
            self.raw.destroy_fence(self.fence, None);
            self.raw.destroy_command_pool(self.commands, None);
            self.raw.destroy_descriptor_pool(self.descriptors, None);
        }
    }
}

pub struct VulkanDevice {
    id: DeviceId,
    hardware: HardwareInfo,
    capabilities: mimir_runtime_core::DeviceCapabilities,
    instance: Arc<Instance>,
    physical: vk::PhysicalDevice,
    raw: ash::Device,
    queue: vk::Queue,
    family: u32,
    timestamp_bits: u32,
    pub name: String,
    properties: vk::PhysicalDeviceProperties,
    state: Mutex<State>,
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe {
            let _ = self.raw.device_wait_idle();
            let state = self
                .state
                .get_mut()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            state.submission.take();
            for (_, p) in state.pipelines.drain() {
                self.raw.destroy_pipeline(p.pipeline, None);
                self.raw.destroy_pipeline_layout(p.layout, None);
                self.raw.destroy_descriptor_set_layout(p.descriptor, None);
            }
            self.raw.destroy_device(None);
        }
    }
}
pub struct VulkanBuffer {
    element: ScalarType,
    length: usize,
    device: Arc<VulkanDevice>,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    bytes: u64,
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        unsafe {
            self.device.raw.destroy_buffer(self.buffer, None);
            self.device.raw.free_memory(self.memory, None);
        }
    }
}

pub(crate) fn discover() -> ExecutionResult<Vec<Arc<dyn DeviceBackend>>> {
    unsafe {
        let entry = Entry::load().map_err(err)?;
        let api_version = entry
            .try_enumerate_instance_version()
            .map_err(vk_error)?
            .unwrap_or(vk::API_VERSION_1_0)
            .min(vk::API_VERSION_1_2);
        if api_version < vk::API_VERSION_1_1 {
            return Ok(Vec::new());
        }
        let name = CString::new("Mimir").unwrap();
        let app = vk::ApplicationInfo::default()
            .application_name(&name)
            .api_version(api_version);
        let raw = entry
            .create_instance(
                &vk::InstanceCreateInfo::default().application_info(&app),
                None,
            )
            .map_err(vk_error)?;
        let instance = Arc::new(Instance { _entry: entry, raw });
        let mut devices: Vec<Arc<dyn DeviceBackend>> = vec![];
        for physical in instance
            .raw
            .enumerate_physical_devices()
            .map_err(vk_error)?
        {
            let properties = instance.raw.get_physical_device_properties(physical);
            if properties.api_version < vk::API_VERSION_1_1 {
                continue;
            }
            let hardware = hardware_info(&instance.raw, physical, &properties);
            let mut capabilities = query_capabilities(
                &instance._entry,
                &instance.raw,
                physical,
                properties.api_version,
                api_version.min(properties.api_version),
            );
            let families = instance
                .raw
                .get_physical_device_queue_family_properties(physical);
            let Some(family) = families
                .iter()
                .position(|p| p.queue_flags.contains(vk::QueueFlags::COMPUTE))
            else {
                continue;
            };
            let priorities = [1.0];
            let queues = [vk::DeviceQueueCreateInfo::default()
                .queue_family_index(family as u32)
                .queue_priorities(&priorities)];
            let raw = crate::low_precision::create_device(
                &instance.raw,
                physical,
                &queues,
                &mut capabilities,
            )
            .map_err(vk_error)?;
            let queue = raw.get_device_queue(family as u32, 0);
            let name = CStr::from_ptr(properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            devices.push(Arc::new(VulkanDevice {
                id: DeviceId::new(),
                hardware,
                capabilities,
                instance: instance.clone(),
                physical,
                raw,
                queue,
                family: family as u32,
                timestamp_bits: families[family].timestamp_valid_bits,
                name,
                properties,
                state: Mutex::new(State {
                    pipelines: HashMap::new(),
                    submission: None,
                }),
            }));
        }
        Ok(devices)
    }
}

// Physical-device identity is distinct from pipelineCacheUUID (which identifies
// compatible pipeline binaries and cannot correlate different driver APIs).
unsafe fn hardware_info(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    properties: &vk::PhysicalDeviceProperties,
) -> HardwareInfo {
    let pci_supported = unsafe { instance.enumerate_device_extension_properties(physical) }
        .unwrap_or_default().iter().any(|extension|
            unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) } == vk::EXT_PCI_BUS_INFO_NAME
        );
    let mut ids = vk::PhysicalDeviceIDProperties::default();
    let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
    {
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
        if pci_supported {
            properties = properties.push_next(&mut pci);
        }
        unsafe {
            instance.get_physical_device_properties2(physical, &mut properties);
        }
    }
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    let total_memory_bytes = memory.memory_heaps[..memory.memory_heap_count as usize]
        .iter()
        .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .try_fold(0u64, |sum, heap| sum.checked_add(heap.size))
        .filter(|bytes| *bytes > 0);
    HardwareInfo {
        uuid: (ids.device_uuid != [0; 16]).then_some(ids.device_uuid),
        luid: (ids.device_luid_valid == vk::TRUE
            && ids.device_luid != [0; 8]
            && ids.device_node_mask.count_ones() == 1)
            .then_some(DeviceLuid {
                bytes: ids.device_luid,
                node_mask: ids.device_node_mask,
            }),
        pci: pci_supported
            .then_some(PciAddress {
                domain: pci.pci_domain,
                bus: pci.pci_bus,
                device: pci.pci_device,
                function: pci.pci_function,
            })
            .filter(|address| address.is_valid()),
        vendor_id: (properties.vendor_id != 0).then_some(properties.vendor_id),
        total_memory_bytes,
    }
}

impl VulkanDevice {
    fn allocate(
        self: Arc<Self>,
        element: ScalarType,
        values: &[u32],
    ) -> ExecutionResult<Arc<dyn BufferBackend>> {
        validate_buffer_values(element, values)?;
        unsafe {
            let encoded = mimir_runtime_core::encode_buffer(element, values)?;
            let bytes = encoded.len() as u64;
            if bytes > self.properties.limits.max_storage_buffer_range as u64 {
                return Err(err("buffer exceeds device storage range"));
            }
            let info = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = self.raw.create_buffer(&info, None).map_err(vk_error)?;
            let requirements = self.raw.get_buffer_memory_requirements(buffer);
            let properties = self
                .instance
                .raw
                .get_physical_device_memory_properties(self.physical);
            let memory_type = (0..properties.memory_type_count).find(|i| {
                requirements.memory_type_bits & (1 << i) != 0
                    && properties.memory_types[*i as usize]
                        .property_flags
                        .contains(
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT,
                        )
            });

            let Some(memory_type) = memory_type else {
                self.raw.destroy_buffer(buffer, None);
                return Err(err("device lacks host coherent buffer memory"));
            };

            let memory = match self.raw.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(requirements.size)
                    .memory_type_index(memory_type),
                None,
            ) {
                Ok(m) => m,
                Err(e) => {
                    self.raw.destroy_buffer(buffer, None);
                    return Err(vk_error(e));
                }
            };

            let owned = Arc::new(VulkanBuffer {
                element,
                length: values.len(),
                device: self.clone(),
                buffer,
                memory,
                bytes,
            });

            self.raw
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(vk_error)?;

            let mapped = self
                .raw
                .map_memory(memory, 0, bytes, vk::MemoryMapFlags::empty())
                .map_err(vk_error)?;

            std::ptr::copy_nonoverlapping(encoded.as_ptr(), mapped.cast(), encoded.len());
            self.raw.unmap_memory(memory);

            Ok(owned)
        }
    }

    fn read_buffer(&self, buffer: &dyn BufferBackend) -> ExecutionResult<Vec<u32>> {
        let buffer = self.native_buffer(buffer)?;
        let _guard = self.state.lock().map_err(err)?;
        unsafe {
            let mapped = self
                .raw
                .map_memory(buffer.memory, 0, buffer.bytes, vk::MemoryMapFlags::empty())
                .map_err(vk_error)?;
            let values = mimir_runtime_core::decode_buffer(
                buffer.element,
                buffer.length,
                std::slice::from_raw_parts(mapped.cast::<u8>(), buffer.bytes as usize),
            );
            self.raw.unmap_memory(buffer.memory);
            values
        }
    }

    fn prepare_pipeline(
        &self,
        state: &mut State,
        launch: &Launch<'_>,
    ) -> ExecutionResult<VariantKey> {
        launch.validate_device(self)?;
        if launch.preference() == LoweringPreference::RequireNativeMatrixVectorized {
            return Err(
                err("CUDA vectorized matrix staging is unavailable on Vulkan")
                    .with_kind(ExecutionErrorKind::Unsupported),
            );
        }
        let handle = launch.execution_kernel();
        let grid = launch.grid();
        let workgroup = launch.workgroup();
        let args = launch.arguments();
        let limits = &self.properties.limits;
        if workgroup.contains(&0) || grid.contains(&0) {
            return Err(err("launch dimensions must be positive"));
        }
        let invocations = workgroup
            .iter()
            .try_fold(1u64, |a, &b| a.checked_mul(b as u64))
            .ok_or_else(|| err("workgroup size overflow"))?;
        if invocations > limits.max_compute_work_group_invocations as u64
            || (0..3).any(|i| {
                workgroup[i] > limits.max_compute_work_group_size[i]
                    || grid[i] > limits.max_compute_work_group_count[i]
            })
        {
            return Err(err("launch exceeds device dimensions")
                .with_kind(ExecutionErrorKind::ResourceExhausted));
        }
        let module = handle.ir();
        let buffer_count = args
            .iter()
            .filter(|arg| matches!(arg, Argument::Buffer(_)))
            .count();
        let push_bytes = (args.len() - buffer_count) * 4;
        if push_bytes > limits.max_push_constants_size as usize {
            return Err(err("scalar arguments exceed push constant limit")
                .with_kind(ExecutionErrorKind::ResourceExhausted));
        }
        if buffer_count > limits.max_per_stage_descriptor_storage_buffers as usize {
            return Err(err("buffer arguments exceed descriptor limit")
                .with_kind(ExecutionErrorKind::ResourceExhausted));
        }
        let specialized = launch.specialized();
        specialized
            .kernel
            .check_allocation_limits(u64::MAX, limits.max_compute_shared_memory_size as u64)
            .map_err(|e| err(e).with_kind(ExecutionErrorKind::ResourceExhausted))?;
        let target = format!(
            "vulkan:{}:{}:{}:{}",
            self.properties.vendor_id,
            self.properties.device_id,
            self.properties.driver_version,
            self.properties.api_version
        );
        let mut options = concat!("mimir.spirv.v5:", env!("CARGO_PKG_VERSION"))
            .as_bytes()
            .to_vec();
        for v in workgroup {
            options.extend(v.to_le_bytes())
        }
        let compile_options = self.compile_options(launch);
        options.extend(compile_options.fingerprint());
        let key = launch.variant_key(target.as_bytes(), &options);
        if let std::collections::hash_map::Entry::Vacant(entry) = state.pipelines.entry(key) {
            let plan = self.inspect(launch);
            if launch.preference() == LoweringPreference::RequireNativeMatrix
                && !plan
                    .as_ref()
                    .is_some_and(|p| p.matrix == mimir_runtime_core::MatrixLowering::Cooperative)
            {
                return Err(
                    err("candidate is not eligible for a native matrix instruction")
                        .with_kind(ExecutionErrorKind::Unsupported),
                );
            }
            if launch.preference() == LoweringPreference::RequireDistributedMatrix
                && !plan.as_ref().is_some_and(|p| {
                    p.matrix == mimir_runtime_core::MatrixLowering::DistributedScalar
                })
            {
                return Err(err("candidate exceeds the distributed tile budget or lacks a convergent full subgroup")
                    .with_kind(ExecutionErrorKind::Unsupported));
            }
            let words = mimir_codegen_spirv::compile_with_options(
                module,
                specialized,
                workgroup,
                compile_options.clone(),
            )
            .map_err(|e| {
                ExecutionError::new(e.to_string())
                    .with_kind(mimir_runtime_core::ExecutionErrorKind::Compiler)
                    .with_source(e)
            })?;
            // Matrix operations require full participation. Pin the subgroup
            // size even when this graph falls back to replicated scalar tiles.
            let required = if module.uses_reg_tiles(specialized.kernel_index)
                && compile_options.subgroup_size != 0
                && workgroup[0] % compile_options.subgroup_size == 0
            {
                Some(compile_options.subgroup_size)
            } else {
                None
            };
            let mut pipeline = self
                .pipeline(&words, buffer_count, push_bytes, required)
                .map_err(|error| {
                    if error.kind == ExecutionErrorKind::Backend {
                        error.with_kind(ExecutionErrorKind::Compiler)
                    } else {
                        error
                    }
                })?;
            pipeline.lowering = plan;
            entry.insert(pipeline);
        }
        Ok(key)
    }

    fn compile_options(&self, launch: &Launch<'_>) -> mimir_codegen_spirv::CompileOptions {
        let mut options = crate::low_precision::options(&self.capabilities);
        if matches!(
            launch.preference(),
            LoweringPreference::ScalarOnly | LoweringPreference::RequireDistributedMatrix
        ) {
            options.cooperative_matrices.clear();
        }
        options
    }

    fn submission_resources(&self, descriptor_capacity: usize) -> ExecutionResult<Submission> {
        let mut submission = Submission {
            raw: self.raw.clone(),
            descriptors: vk::DescriptorPool::null(),
            descriptor_capacity,
            commands: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            timestamps: vk::QueryPool::null(),
        };
        unsafe {
            let pool_sizes = [vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: descriptor_capacity.max(1) as u32,
            }];
            submission.descriptors = self
                .raw
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
                .map_err(vk_error)?;
            submission.commands = self
                .raw
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(self.family),
                    None,
                )
                .map_err(vk_error)?;
            submission.command = self
                .raw
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(submission.commands)
                        .level(vk::CommandBufferLevel::PRIMARY)
                        .command_buffer_count(1),
                )
                .map_err(vk_error)?[0];
            submission.fence = self
                .raw
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .map_err(vk_error)?;
        }
        Ok(submission)
    }

    fn ensure_submission(&self, state: &mut State, buffers: usize) -> ExecutionResult<()> {
        if state
            .submission
            .as_ref()
            .is_none_or(|s| s.descriptor_capacity < buffers)
        {
            state.submission = Some(self.submission_resources(buffers)?);
        }
        Ok(())
    }

    fn submit(
        &self,
        launch: &Launch<'_>,
        timed: bool,
    ) -> ExecutionResult<(VariantKey, Option<KernelLoweringPlan>, Option<Duration>)> {
        let args = launch.arguments();
        let grid = launch.grid();
        let mut state = self.state.lock().map_err(err)?;
        let key = self.prepare_pipeline(&mut state, launch)?;
        let mut push = vec![];
        let mut buffers = vec![];
        for argument in args {
            match argument {
                Argument::Scalar(value) => push.push(match value {
                    Literal::Bool(v) => u32::from(*v),
                    Literal::I32(v) => *v as u32,
                    Literal::U32(v) | Literal::F32(v) => *v,
                    Literal::F16(v) | Literal::BF16(v) => *v as u32,
                }),
                Argument::Buffer(buffer) => buffers.push(self.native_buffer(*buffer)?),
            }
        }
        self.ensure_submission(&mut state, buffers.len())?;
        let state = &mut *state;
        let pipeline = &state.pipelines[&key];
        let submission = state
            .submission
            .as_mut()
            .expect("submission resources initialized");
        let timed = timed && self.timestamp_bits != 0;
        unsafe {
            if timed && submission.timestamps == vk::QueryPool::null() {
                submission.timestamps = self
                    .raw
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_count(2)
                            .query_type(vk::QueryType::TIMESTAMP),
                        None,
                    )
                    .map_err(vk_error)?;
            }
            // Queue work is synchronous and holds the state lock until its fence completes.
            self.raw
                .reset_command_pool(submission.commands, vk::CommandPoolResetFlags::empty())
                .map_err(vk_error)?;
            self.raw
                .reset_descriptor_pool(
                    submission.descriptors,
                    vk::DescriptorPoolResetFlags::empty(),
                )
                .map_err(vk_error)?;
            self.raw
                .reset_fences(&[submission.fence])
                .map_err(vk_error)?;
            let result = (|| -> ExecutionResult<Option<Duration>> {
                let layouts = [pipeline.descriptor];
                let set = self
                    .raw
                    .allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(submission.descriptors)
                            .set_layouts(&layouts),
                    )
                    .map_err(vk_error)?[0];
                let infos = buffers
                    .iter()
                    .map(|b| vk::DescriptorBufferInfo {
                        buffer: b.buffer,
                        offset: 0,
                        range: b.bytes,
                    })
                    .collect::<Vec<_>>();
                let writes = infos
                    .iter()
                    .enumerate()
                    .map(|(i, info)| {
                        vk::WriteDescriptorSet::default()
                            .dst_set(set)
                            .dst_binding(i as u32)
                            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                            .buffer_info(std::slice::from_ref(info))
                    })
                    .collect::<Vec<_>>();
                self.raw.update_descriptor_sets(&writes, &[]);
                let command = submission.command;
                self.raw
                    .begin_command_buffer(
                        command,
                        &vk::CommandBufferBeginInfo::default()
                            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                    )
                    .map_err(vk_error)?;
                self.raw.cmd_bind_pipeline(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.pipeline,
                );
                self.raw.cmd_bind_descriptor_sets(
                    command,
                    vk::PipelineBindPoint::COMPUTE,
                    pipeline.layout,
                    0,
                    &[set],
                    &[],
                );
                if !push.is_empty() {
                    let bytes =
                        std::slice::from_raw_parts(push.as_ptr().cast::<u8>(), push.len() * 4);
                    self.raw.cmd_push_constants(
                        command,
                        pipeline.layout,
                        vk::ShaderStageFlags::COMPUTE,
                        0,
                        bytes,
                    );
                }
                if timed {
                    self.raw
                        .cmd_reset_query_pool(command, submission.timestamps, 0, 2);
                    self.raw.cmd_write_timestamp(
                        command,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        submission.timestamps,
                        0,
                    );
                }
                self.raw.cmd_dispatch(command, grid[0], grid[1], grid[2]);
                if timed {
                    self.raw.cmd_write_timestamp(
                        command,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        submission.timestamps,
                        1,
                    );
                }
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::HOST_READ
                            | vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                    )];
                self.raw.cmd_pipeline_barrier(
                    command,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                self.raw.end_command_buffer(command).map_err(vk_error)?;
                let fence = submission.fence;
                let commands = [command];
                let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
                let submitted = self
                    .raw
                    .queue_submit(self.queue, &submits, fence)
                    .map_err(vk_error);
                let result = match submitted {
                    Ok(()) => self
                        .raw
                        .wait_for_fences(&[fence], true, u64::MAX)
                        .map_err(vk_error),
                    Err(e) => Err(e),
                };
                if result.is_err() {
                    let _ = self.raw.device_wait_idle();
                }
                result?;
                if !timed {
                    return Ok(None);
                }
                let mut ticks = [0u64; 2];
                self.raw
                    .get_query_pool_results(
                        submission.timestamps,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64,
                    )
                    .map_err(vk_error)?;
                let mask = u64::MAX >> (64 - self.timestamp_bits.min(64));
                let elapsed = ticks[1].wrapping_sub(ticks[0]) & mask;
                let seconds =
                    elapsed as f64 * f64::from(self.properties.limits.timestamp_period) * 1e-9;
                Ok(Duration::try_from_secs_f64(seconds).ok())
            })();
            result.map(|time| (key, pipeline.lowering.clone(), time))
        }
    }

    fn pipeline(
        &self,
        words: &[u32],
        buffers: usize,
        push: usize,
        required_subgroup: Option<u32>,
    ) -> ExecutionResult<Pipeline> {
        unsafe {
            let bindings = (0..buffers)
                .map(|i| {
                    vk::DescriptorSetLayoutBinding::default()
                        .binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .descriptor_count(1)
                        .stage_flags(vk::ShaderStageFlags::COMPUTE)
                })
                .collect::<Vec<_>>();
            let descriptor = self
                .raw
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(vk_error)?;
            let layouts = [descriptor];
            let ranges = if push == 0 {
                vec![]
            } else {
                vec![vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                    offset: 0,
                    size: push as u32,
                }]
            };
            let layout = match self.raw.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default()
                    .set_layouts(&layouts)
                    .push_constant_ranges(&ranges),
                None,
            ) {
                Ok(v) => v,
                Err(e) => {
                    self.raw.destroy_descriptor_set_layout(descriptor, None);
                    return Err(vk_error(e));
                }
            };
            let shader = match self
                .raw
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            {
                Ok(v) => v,
                Err(e) => {
                    self.raw.destroy_pipeline_layout(layout, None);
                    self.raw.destroy_descriptor_set_layout(descriptor, None);
                    return Err(vk_error(e));
                }
            };
            let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(required_subgroup.unwrap_or(1));
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(shader)
                .name(c"main");
            if required_subgroup.is_some() {
                stage = stage
                    .push_next(&mut required)
                    .flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS)
            }
            let info = [vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(layout)];
            let result = self
                .raw
                .create_compute_pipelines(vk::PipelineCache::null(), &info, None);
            self.raw.destroy_shader_module(shader, None);
            match result {
                Ok(p) => Ok(Pipeline {
                    pipeline: p[0],
                    layout,
                    descriptor,
                    lowering: None,
                }),
                Err((partial, e)) => {
                    for p in partial {
                        self.raw.destroy_pipeline(p, None)
                    }
                    self.raw.destroy_pipeline_layout(layout, None);
                    self.raw.destroy_descriptor_set_layout(descriptor, None);
                    Err(vk_error(e))
                }
            }
        }
    }
}

impl VulkanDevice {
    fn native_buffer<'a>(
        &self,
        buffer: &'a dyn BufferBackend,
    ) -> ExecutionResult<&'a VulkanBuffer> {
        validate_buffer_owner(self, buffer)?;
        let native = buffer
            .as_any()
            .downcast_ref::<VulkanBuffer>()
            .ok_or_else(|| err("buffer is not a Vulkan allocation"))?;
        // Check native ownership too: a third-party trait adapter can expose
        // a different object's Any reference or report misleading metadata.
        if !std::ptr::eq(self, native.device.as_ref()) {
            return Err(err("buffer belongs to another device"));
        }
        if buffer.element_type() != native.element || buffer.len() != native.length {
            return Err(err("buffer metadata does not match Vulkan allocation"));
        }
        Ok(native)
    }
}
impl DeviceBackend for VulkanDevice {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn id(&self) -> DeviceId {
        self.id.clone()
    }
    fn name(&self) -> &str {
        &self.name
    }
    fn backend_name(&self) -> &'static str {
        "vulkan"
    }
    fn priority(&self) -> usize {
        100
    }
    fn capabilities(&self) -> mimir_runtime_core::DeviceCapabilities {
        self.capabilities.clone()
    }

    fn hardware_info(&self) -> HardwareInfo {
        self.hardware.clone()
    }
    fn buffer(
        self: Arc<Self>,
        element: ScalarType,
        values: &[u32],
    ) -> ExecutionResult<Arc<dyn BufferBackend>> {
        self.allocate(element, values)
    }
    fn read(&self, buffer: &dyn BufferBackend) -> ExecutionResult<Vec<u32>> {
        self.read_buffer(buffer)
    }
    fn inspect(&self, launch: &Launch<'_>) -> Option<mimir_runtime_core::KernelLoweringPlan> {
        let options = self.compile_options(launch);
        let mut plan = mimir_runtime_core::low_precision_lowering_plan(
            launch,
            "vulkan",
            options.low_precision,
        );
        if mimir_codegen_spirv::uses_native_matrices(
            launch.execution_kernel().ir(),
            launch.specialized(),
            launch.workgroup(),
            &options,
        )
        .unwrap_or(false)
        {
            plan.matrix = mimir_runtime_core::MatrixLowering::Cooperative;
            plan.matrix_subgroup_size = Some(options.subgroup_size);
            plan.reasons
                .retain(|r| *r != mimir_runtime_core::FallbackReason::MatrixEmulation);
        } else if mimir_codegen_spirv::uses_distributed_matrices(
            launch.execution_kernel().ir(),
            launch.specialized(),
            launch.workgroup(),
            &options,
        )
        .unwrap_or(false)
        {
            plan.matrix = mimir_runtime_core::MatrixLowering::DistributedScalar;
            plan.matrix_subgroup_size = Some(options.subgroup_size);
        }
        Some(plan)
    }

    fn prepare(&self, launch: &Launch<'_>) -> ExecutionResult<Option<KernelLoweringPlan>> {
        let mut state = self.state.lock().map_err(err)?;
        let key = self.prepare_pipeline(&mut state, launch)?;
        let buffers = launch
            .arguments()
            .iter()
            .filter(|arg| matches!(arg, Argument::Buffer(_)))
            .count();
        self.ensure_submission(&mut state, buffers)?;
        Ok(state.pipelines[&key].lowering.clone())
    }

    unsafe fn launch(&self, launch: &Launch<'_>) -> ExecutionResult<()> {
        self.run(launch, false).map(|_| ())
    }

    unsafe fn launch_timed(&self, launch: &Launch<'_>) -> ExecutionResult<Option<Duration>> {
        self.run(launch, true)
    }
}

impl VulkanDevice {
    fn run(&self, launch: &Launch<'_>, timed: bool) -> ExecutionResult<Option<Duration>> {
        let (key, plan, time) = self.submit(launch, timed)?;
        if !self.id.needs_fallback_report(&key) {
            return Ok(time);
        }
        self.id
            .report_fallback(mimir_runtime_core::FallbackDiagnostic {
                kernel: launch.kernel().semantic_hash(),
                variant: key,
                backend: "vulkan",
                device: self.name.clone(),
                reasons: plan.map_or_else(Vec::new, |plan| plan.reasons),
            });
        Ok(time)
    }
}
impl BufferBackend for VulkanBuffer {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn device(&self) -> Arc<dyn DeviceBackend> {
        self.device.clone()
    }
    fn element_type(&self) -> ScalarType {
        self.element
    }
    fn len(&self) -> usize {
        self.length
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mimir_runtime_core::KernelHandle;
    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn concurrent_requests_compile_one_pipeline() {
        let devices = discover().unwrap();
        let device = devices.first().unwrap();
        let module = Module {
            kernels: vec![Kernel {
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
                debug: DebugInfo::default(),
            }],
            functions: vec![],
        }
        .validate()
        .unwrap();
        let kernel = KernelHandle::new(Arc::new(module), 0).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                let kernel = &kernel;
                scope.spawn(move || {
                    let launch =
                        Launch::new(device.as_ref(), kernel, &[], [1, 1, 1], [1, 1, 1], &[])
                            .unwrap();
                    unsafe {
                        device.launch(&launch).unwrap();
                    }
                });
            }
        });
        assert_eq!(
            device
                .as_any()
                .downcast_ref::<VulkanDevice>()
                .unwrap()
                .state
                .lock()
                .unwrap()
                .pipelines
                .len(),
            1
        );
    }
}

fn query_capabilities(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    api: u32,
    context_api_version: u32,
) -> mimir_runtime_core::DeviceCapabilities {
    use mimir_runtime_core::{BackendCapabilities, DeviceCapabilities, VulkanCapabilities};
    // Optional discovery must not prevent creation of a valid baseline context.
    let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
        .ok()
        .map(|properties| {
            let mut names = properties
                .iter()
                .map(|p| {
                    unsafe { CStr::from_ptr(p.extension_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                })
                .collect::<Vec<_>>();
            names.sort();
            names.dedup();
            names
        });
    let advertised = |name: &str| {
        extensions
            .as_ref()
            .is_some_and(|names| names.iter().any(|n| n == name))
    };
    let float16_legal = api >= vk::API_VERSION_1_2 || advertised("VK_KHR_shader_float16_int8");
    let matrix_legal = advertised("VK_KHR_cooperative_matrix");
    let bf16_legal = advertised("VK_KHR_shader_bfloat16");
    let controls_legal = api >= vk::API_VERSION_1_2 || advertised("VK_KHR_shader_float_controls");
    let mut storage = vk::PhysicalDevice16BitStorageFeatures::default();
    let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
    let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let memory_legal = api >= vk::API_VERSION_1_2 || advertised("VK_KHR_vulkan_memory_model");
    let subgroup_legal = api >= vk::API_VERSION_1_3 || advertised("VK_EXT_subgroup_size_control");
    let mut memory = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
    let mut subgroup = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut bf16 = crate::low_precision::ShaderBfloat16Features::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut storage);
    if bf16_legal {
        features = features.push_next(&mut bf16);
    }
    if float16_legal {
        features = features.push_next(&mut float16);
    }
    if matrix_legal {
        features = features.push_next(&mut matrix);
    }
    unsafe {
        instance.get_physical_device_features2(physical, &mut features);
    }
    let shader_int16_supported = features.features.shader_int16 != 0;
    // Additional optional feature structs use a fresh chain to avoid aliasing
    // mutable references retained by ash's fluent builders.
    let mut extra = vk::PhysicalDeviceFeatures2::default();
    if memory_legal {
        extra = extra.push_next(&mut memory)
    }
    if subgroup_legal {
        extra = extra.push_next(&mut subgroup)
    }
    unsafe { instance.get_physical_device_features2(physical, &mut extra) };
    let mut subgroup_properties = vk::PhysicalDeviceSubgroupProperties::default();
    let mut size_properties = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut matrix_properties = vk::PhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut subgroup_properties);
    if subgroup_legal {
        props = props.push_next(&mut size_properties)
    }
    if matrix_legal {
        props = props.push_next(&mut matrix_properties)
    }
    unsafe { instance.get_physical_device_properties2(physical, &mut props) };
    let (mut matrix_operations, mut matrix_query_error) = (vec![], None);
    if matrix_legal && matrix.cooperative_matrix != 0 {
        let loader = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        match unsafe { loader.get_physical_device_cooperative_matrix_properties(physical) } {
            Ok(properties) => {
                for p in properties {
                    let ty = |t: vk::ComponentTypeKHR| match t {
                        vk::ComponentTypeKHR::FLOAT16 => Some(ScalarType::F16),
                        vk::ComponentTypeKHR::FLOAT32 => Some(ScalarType::F32),
                        t if t.as_raw() == 1000141000 => Some(ScalarType::BF16),
                        _ => None,
                    };
                    if p.scope != vk::ScopeKHR::SUBGROUP || p.saturating_accumulation != 0 {
                        continue;
                    }
                    if let (Some(a), Some(b), Some(accumulator), Some(result)) =
                        (ty(p.a_type), ty(p.b_type), ty(p.c_type), ty(p.result_type))
                    {
                        matrix_operations.push(mimir_ir::matrix::CooperativeMatrixProperty {
                            m: p.m_size,
                            n: p.n_size,
                            k: p.k_size,
                            a,
                            b,
                            accumulator,
                            result,
                        });
                    }
                }
            }
            Err(e) => matrix_query_error = Some(e.to_string()),
        }
    }

    let float_controls = if controls_legal {
        let mut controls = vk::PhysicalDeviceFloatControlsProperties::default();
        let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut controls);
        unsafe {
            instance.get_physical_device_properties2(physical, &mut properties);
        }
        let independence = |value| {
            use mimir_runtime_core::FloatControlsIndependence as I;
            match value {
                vk::ShaderFloatControlsIndependence::NONE => I::None,
                vk::ShaderFloatControlsIndependence::TYPE_32_ONLY => I::Float32Only,
                vk::ShaderFloatControlsIndependence::ALL => I::All,
                _ => I::Unknown,
            }
        };
        Some(mimir_runtime_core::FloatControlsCapabilities {
            denorm_independence: independence(controls.denorm_behavior_independence),
            rounding_independence: independence(controls.rounding_mode_independence),
            denorm_preserve16: controls.shader_denorm_preserve_float16 != 0,
            denorm_preserve32: controls.shader_denorm_preserve_float32 != 0,
            rounding_rte16: controls.shader_rounding_mode_rte_float16 != 0,
            rounding_rte32: controls.shader_rounding_mode_rte_float32 != 0,
            signed_zero_inf_nan_preserve16: controls.shader_signed_zero_inf_nan_preserve_float16
                != 0,
        })
    } else {
        None
    };
    DeviceCapabilities {
        backend: BackendCapabilities::Vulkan(VulkanCapabilities {
            api_version: api,
            context_api_version,
            shader_int16_supported,
            shader_bfloat16_supported: if bf16_legal {
                Some(bf16.shader_bfloat16_type != 0)
            } else {
                extensions.as_ref().map(|_| false)
            },
            float_controls,
            shader_float16_supported: if float16_legal {
                Some(float16.shader_float16 != 0)
            } else {
                extensions.as_ref().map(|_| false)
            },
            cooperative_matrix_supported: if matrix_legal {
                Some(matrix.cooperative_matrix != 0)
            } else {
                extensions.as_ref().map(|_| false)
            },
            storage_buffer16_supported: storage.storage_buffer16_bit_access != 0,
            advertised_extensions: extensions,
            enabled_extensions: Vec::new(),
            shader_float16_enabled: false,
            storage_buffer16_enabled: false,
            cooperative_matrix_enabled: false,
            cooperative_matrix_properties: matrix_operations,
            cooperative_matrix_query_error: matrix_query_error,
            cooperative_matrix_compute_supported: matrix_properties
                .cooperative_matrix_supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE),
            vulkan_memory_model_supported: memory.vulkan_memory_model != 0,
            subgroup_size: subgroup_properties.subgroup_size,
            subgroup_shuffle_supported: subgroup_properties
                .supported_stages
                .contains(vk::ShaderStageFlags::COMPUTE)
                && subgroup_properties
                    .supported_operations
                    .contains(vk::SubgroupFeatureFlags::SHUFFLE),
            subgroup_size_control_supported: subgroup.subgroup_size_control != 0
                && subgroup.compute_full_subgroups != 0
                && size_properties
                    .required_subgroup_size_stages
                    .contains(vk::ShaderStageFlags::COMPUTE),
            shader_bfloat16_cooperative_matrix_supported: bf16.shader_bfloat16_cooperative_matrix
                != 0,
            ..Default::default()
        }),
        software_low_precision: true,
        native_matrix_implemented: true,
        native_async_tiles_implemented: false,
    }
}
