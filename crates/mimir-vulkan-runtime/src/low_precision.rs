//! Optional Vulkan feature enablement and the enabled-context compiler contract.
use ash::vk;
use mimir_codegen_spirv::CompileOptions;
use mimir_runtime_core::{
    BackendCapabilities, DeviceCapabilities, FloatControlsIndependence, VulkanCapabilities,
};
use std::{
    ffi::{CStr, c_void},
    ptr,
};

pub(super) const BFLOAT16_EXTENSION: &CStr = c"VK_KHR_shader_bfloat16";

// ash 0.38 predates VK_KHR_shader_bfloat16. This ABI shim matches the ratified
// VkPhysicalDeviceShaderBfloat16FeaturesKHR layout and structure type 1000141000.
// Keep it private; no Vulkan API layout crosses the backend-neutral interface.
#[repr(C)]
pub(super) struct ShaderBfloat16Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    pub shader_bfloat16_type: vk::Bool32,
    pub shader_bfloat16_dot_product: vk::Bool32,
    pub shader_bfloat16_cooperative_matrix: vk::Bool32,
}
impl Default for ShaderBfloat16Features {
    fn default() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(1000141000),
            p_next: ptr::null_mut(),
            shader_bfloat16_type: 0,
            shader_bfloat16_dot_product: 0,
            shader_bfloat16_cooperative_matrix: 0,
        }
    }
}
unsafe impl vk::TaggedStructure for ShaderBfloat16Features {
    const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1000141000);
}
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for ShaderBfloat16Features {}
unsafe impl vk::ExtendsDeviceCreateInfo for ShaderBfloat16Features {}

pub(super) fn options(capabilities: &DeviceCapabilities) -> CompileOptions {
    let BackendCapabilities::Vulkan(caps) = &capabilities.backend else {
        return CompileOptions::default();
    };
    let support = caps.low_precision_support();
    let controls = caps.float_controls.as_ref();
    CompileOptions {
        low_precision: support,
        cooperative_matrices: if caps.cooperative_matrix_enabled {
            caps.cooperative_matrix_properties.clone()
        } else {
            vec![]
        },
        subgroup_size: if caps.subgroup_size_control_enabled {
            caps.subgroup_size
        } else {
            0
        },
        cooperative_bf16: caps.shader_bfloat16_cooperative_matrix_enabled,
        cooperative_f16: caps.shader_float16_enabled,
        subgroup_shuffle: caps.subgroup_shuffle_supported && caps.subgroup_size_control_enabled,
        rounding_rte32: support.native_f16
            && controls.is_some_and(|c| c.rounding_independence == FloatControlsIndependence::None),
        preserve_denorm32: support.native_f16
            && controls.is_some_and(|c| c.denorm_independence == FloatControlsIndependence::None),
    }
}

fn advertised(caps: &VulkanCapabilities, extension: &CStr) -> bool {
    caps.advertised_extensions.as_ref().is_some_and(|names| {
        names
            .iter()
            .any(|name| name.as_bytes() == extension.to_bytes())
    })
}

fn select_features(caps: &mut VulkanCapabilities) {
    caps.subgroup_size_control_enabled = caps.subgroup_size_control_supported
        && (caps.context_api_version >= vk::API_VERSION_1_3
            || advertised(caps, c"VK_EXT_subgroup_size_control"));
    if caps.subgroup_size_control_enabled && caps.context_api_version < vk::API_VERSION_1_3 {
        caps.enabled_extensions
            .push("VK_EXT_subgroup_size_control".into());
    }
    caps.cooperative_matrix_enabled = caps.cooperative_matrix_supported == Some(true)
        && caps.cooperative_matrix_compute_supported
        && !caps.cooperative_matrix_properties.is_empty()
        && caps.vulkan_memory_model_supported
        && caps.subgroup_size_control_supported
        && advertised(caps, c"VK_KHR_cooperative_matrix")
        && (caps.context_api_version >= vk::API_VERSION_1_2
            || advertised(caps, c"VK_KHR_vulkan_memory_model"))
        && (caps.context_api_version >= vk::API_VERSION_1_3
            || advertised(caps, c"VK_EXT_subgroup_size_control"));
    if caps.cooperative_matrix_enabled {
        caps.enabled_extensions
            .push("VK_KHR_cooperative_matrix".into());
        caps.vulkan_memory_model_enabled = true;
        caps.subgroup_size_control_enabled = true;
        if caps.context_api_version < vk::API_VERSION_1_2 {
            caps.enabled_extensions
                .push("VK_KHR_vulkan_memory_model".into())
        }
    }
    caps.storage_buffer16_enabled = caps.storage_buffer16_supported;
    caps.shader_int16_enabled = caps.shader_int16_supported;
    let float16_core = caps.context_api_version >= vk::API_VERSION_1_2;
    let float16_extension = c"VK_KHR_shader_float16_int8";
    caps.shader_float16_enabled = caps.shader_float16_supported == Some(true)
        && (float16_core || advertised(caps, float16_extension));
    if caps.shader_float16_enabled && !float16_core {
        caps.enabled_extensions
            .push(float16_extension.to_string_lossy().into_owned());
    }
    let controls_extension = c"VK_KHR_shader_float_controls";
    caps.float_controls_enabled =
        caps.float_controls.is_some() && (float16_core || advertised(caps, controls_extension));
    if caps.float_controls_enabled && !float16_core {
        caps.enabled_extensions
            .push(controls_extension.to_string_lossy().into_owned());
    }
    caps.shader_bfloat16_enabled =
        caps.shader_bfloat16_supported == Some(true) && advertised(caps, BFLOAT16_EXTENSION);
    caps.shader_bfloat16_cooperative_matrix_enabled = caps.shader_bfloat16_enabled
        && caps.cooperative_matrix_enabled
        && caps.shader_bfloat16_cooperative_matrix_supported;
    if caps.shader_bfloat16_enabled {
        caps.enabled_extensions
            .push(BFLOAT16_EXTENSION.to_string_lossy().into_owned());
    }
}

/// Try optional native features, preserving a baseline context if a driver
/// rejects the optional chain. Supported and enabled snapshots remain distinct.
pub(super) unsafe fn create_device(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    queues: &[vk::DeviceQueueCreateInfo<'_>],
    capabilities: &mut DeviceCapabilities,
) -> Result<ash::Device, vk::Result> {
    let BackendCapabilities::Vulkan(caps) = &mut capabilities.backend else {
        unreachable!("Vulkan snapshot");
    };
    let mut selected = caps.clone();
    select_features(&mut selected);
    let core = vk::PhysicalDeviceFeatures::default().shader_int16(selected.shader_int16_enabled);
    let mut storage = vk::PhysicalDevice16BitStorageFeatures::default()
        .storage_buffer16_bit_access(selected.storage_buffer16_enabled);
    let mut float16 = vk::PhysicalDeviceShaderFloat16Int8Features::default()
        .shader_float16(selected.shader_float16_enabled);
    let mut bfloat16 = ShaderBfloat16Features {
        shader_bfloat16_type: selected.shader_bfloat16_enabled as u32,
        shader_bfloat16_cooperative_matrix: selected.shader_bfloat16_cooperative_matrix_enabled
            as u32,
        ..Default::default()
    };
    let mut matrix = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default()
        .cooperative_matrix(selected.cooperative_matrix_enabled);
    let mut memory = vk::PhysicalDeviceVulkanMemoryModelFeatures::default()
        .vulkan_memory_model(selected.vulkan_memory_model_enabled);
    let mut subgroup = vk::PhysicalDeviceSubgroupSizeControlFeatures::default()
        .subgroup_size_control(selected.subgroup_size_control_enabled)
        .compute_full_subgroups(selected.subgroup_size_control_enabled);
    let names: Vec<_> = selected
        .enabled_extensions
        .iter()
        .map(|s| std::ffi::CString::new(s.as_str()).unwrap())
        .collect();
    let pointers: Vec<_> = names.iter().map(|name| name.as_ptr()).collect();
    let mut info = vk::DeviceCreateInfo::default()
        .queue_create_infos(queues)
        .enabled_features(&core)
        .enabled_extension_names(&pointers);
    if selected.storage_buffer16_enabled {
        info = info.push_next(&mut storage);
    }
    if selected.shader_float16_enabled {
        info = info.push_next(&mut float16);
    }
    if selected.shader_bfloat16_enabled {
        info = info.push_next(&mut bfloat16);
    }
    if selected.cooperative_matrix_enabled {
        info = info.push_next(&mut matrix).push_next(&mut memory)
    }
    if selected.subgroup_size_control_enabled {
        info = info.push_next(&mut subgroup)
    }
    match unsafe { instance.create_device(physical, &info, None) } {
        Ok(device) => {
            *caps = selected;
            Ok(device)
        }
        Err(optional_error) => {
            let baseline = vk::DeviceCreateInfo::default().queue_create_infos(queues);
            let device = unsafe { instance.create_device(physical, &baseline, None) }?;
            caps.optional_feature_error = Some(optional_error.to_string());
            Ok(device)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn supported(api: u32, extensions: &[&str]) -> VulkanCapabilities {
        VulkanCapabilities {
            context_api_version: api,
            advertised_extensions: Some(extensions.iter().map(|s| (*s).into()).collect()),
            shader_float16_supported: Some(true),
            storage_buffer16_supported: true,
            shader_int16_supported: true,
            shader_bfloat16_supported: Some(true),
            float_controls: Some(mimir_runtime_core::FloatControlsCapabilities {
                denorm_independence: FloatControlsIndependence::Float32Only,
                rounding_independence: FloatControlsIndependence::Float32Only,
                denorm_preserve16: true,
                rounding_rte16: true,
                signed_zero_inf_nan_preserve16: true,
                ..Default::default()
            }),
            ..Default::default()
        }
    }
    #[test]
    fn cooperative_matrices_require_context_memory_model_and_subgroup_contracts() {
        use mimir_ir::{flat::ScalarType, matrix::CooperativeMatrixProperty};
        let mut caps = supported(vk::API_VERSION_1_3, &["VK_KHR_cooperative_matrix"]);
        caps.cooperative_matrix_supported = Some(true);
        caps.cooperative_matrix_compute_supported = true;
        caps.vulkan_memory_model_supported = true;
        caps.subgroup_size_control_supported = true;
        caps.subgroup_size = 64;
        caps.cooperative_matrix_properties = vec![CooperativeMatrixProperty {
            m: 16,
            n: 16,
            k: 16,
            a: ScalarType::F16,
            b: ScalarType::F16,
            accumulator: ScalarType::F32,
            result: ScalarType::F32,
        }];
        let original = caps.clone();
        select_features(&mut caps);
        assert!(
            caps.cooperative_matrix_enabled
                && caps.vulkan_memory_model_enabled
                && caps.subgroup_size_control_enabled
        );
        assert!(
            caps.enabled_extensions
                .iter()
                .any(|s| s == "VK_KHR_cooperative_matrix")
        );
        for field in 0..5 {
            let mut c = original.clone();
            match field {
                0 => c.vulkan_memory_model_supported = false,
                1 => c.subgroup_size_control_supported = false,
                2 => c.cooperative_matrix_compute_supported = false,
                3 => c.cooperative_matrix_properties.clear(),
                _ => c.cooperative_matrix_supported = Some(false),
            }
            select_features(&mut c);
            assert!(!c.cooperative_matrix_enabled);
        }
        let mut legacy = original.clone();
        legacy.context_api_version = vk::API_VERSION_1_1;
        select_features(&mut legacy);
        assert!(!legacy.cooperative_matrix_enabled);
        legacy.advertised_extensions.as_mut().unwrap().extend([
            "VK_KHR_vulkan_memory_model".into(),
            "VK_EXT_subgroup_size_control".into(),
        ]);
        select_features(&mut legacy);
        assert!(legacy.cooperative_matrix_enabled);
        let options = options(&DeviceCapabilities {
            backend: BackendCapabilities::Vulkan(legacy),
            ..Default::default()
        });
        assert_eq!(options.subgroup_size, 64);
        assert_eq!(options.cooperative_matrices.len(), 1);
    }
    #[test]
    fn extension_and_promoted_core_routes_enable_only_available_features() {
        let mut core = supported(vk::API_VERSION_1_2, &[]);
        assert!(
            !core.low_precision_support().native_f16,
            "supported is not enabled"
        );
        select_features(&mut core);
        assert!(core.low_precision_support().native_f16);
        assert!(core.storage_buffer16_enabled && core.shader_int16_enabled);
        assert!(core.enabled_extensions.is_empty());
        assert!(
            !core.shader_bfloat16_enabled,
            "BF16 cannot be inferred from FP16"
        );

        let mut extension = supported(
            vk::API_VERSION_1_1,
            &[
                "VK_KHR_shader_float16_int8",
                "VK_KHR_shader_float_controls",
                "VK_KHR_shader_bfloat16",
            ],
        );
        select_features(&mut extension);
        assert!(extension.low_precision_support().native_f16);
        assert!(extension.low_precision_support().native_bf16);
        assert_eq!(extension.enabled_extensions.len(), 3);

        let mut missing = supported(vk::API_VERSION_1_1, &[]);
        select_features(&mut missing);
        assert!(!missing.shader_float16_enabled && !missing.float_controls_enabled);
        assert!(missing.low_precision_support().storage16_global);
        assert!(!missing.low_precision_support().native_f16);
        let mut disabled = supported(vk::API_VERSION_1_2, &[]);
        disabled.shader_float16_supported = Some(false);
        select_features(&mut disabled);
        assert!(!disabled.shader_float16_enabled);
    }
    #[test]
    fn native_fp16_requires_provable_numerical_controls() {
        let mut caps = supported(vk::API_VERSION_1_2, &[]);
        select_features(&mut caps);
        let mut missing_denorm = caps.clone();
        missing_denorm
            .float_controls
            .as_mut()
            .unwrap()
            .denorm_preserve16 = false;
        assert!(!missing_denorm.low_precision_support().native_f16);
        caps.float_controls.as_mut().unwrap().denorm_independence = FloatControlsIndependence::None;
        caps.float_controls.as_mut().unwrap().rounding_independence =
            FloatControlsIndependence::None;
        assert!(!caps.low_precision_support().native_f16);
        caps.float_controls.as_mut().unwrap().denorm_preserve32 = true;
        caps.float_controls.as_mut().unwrap().rounding_rte32 = true;
        assert!(caps.low_precision_support().native_f16);
        let options = options(&DeviceCapabilities {
            backend: BackendCapabilities::Vulkan(caps.clone()),
            ..Default::default()
        });
        assert!(options.preserve_denorm32 && options.rounding_rte32);
        caps.float_controls.as_mut().unwrap().rounding_independence =
            FloatControlsIndependence::Unknown;
        assert!(!caps.low_precision_support().native_f16);
    }
    #[test]
    fn bfloat_feature_shim_matches_vulkan_abi() {
        use std::mem::{offset_of, size_of};
        assert_eq!(offset_of!(ShaderBfloat16Features, s_type), 0);
        assert_eq!(
            offset_of!(ShaderBfloat16Features, p_next),
            size_of::<usize>()
        );
        assert_eq!(
            offset_of!(ShaderBfloat16Features, shader_bfloat16_type),
            size_of::<usize>() * 2
        );
        assert_eq!(
            size_of::<ShaderBfloat16Features>(),
            if size_of::<usize>() == 8 { 32 } else { 20 }
        );
        assert_eq!(
            ShaderBfloat16Features::default().s_type.as_raw(),
            1000141000
        );
    }
}
