//! Owned per-context facts. Hardware advertisement and compiler coverage are distinct.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaCapabilities {
    pub compute_capability: [u32; 2],
    pub driver_version: i32,
    pub emitted_ptx: [u32; 2],
}

impl CudaCapabilities {
    pub fn supports_wmma(&self) -> bool {
        self.compute_capability >= [7, 0] && self.driver_version >= 10000
    }

    pub fn supports_mma_sync(&self) -> bool {
        self.compute_capability >= [8, 0] && self.driver_version >= 11000
    }
}
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum FloatControlsIndependence {
    None,
    Float32Only,
    All,
    #[default]
    Unknown,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FloatControlsCapabilities {
    pub denorm_independence: FloatControlsIndependence,
    pub rounding_independence: FloatControlsIndependence,
    pub denorm_preserve16: bool,
    pub denorm_preserve32: bool,
    pub rounding_rte16: bool,
    pub rounding_rte32: bool,
    pub signed_zero_inf_nan_preserve16: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VulkanCapabilities {
    pub api_version: u32,
    pub context_api_version: u32,
    /// None means extension enumeration failed; it does not mean no extensions.
    pub advertised_extensions: Option<Vec<String>>,
    pub enabled_extensions: Vec<String>,
    pub shader_float16_supported: Option<bool>,
    pub shader_float16_enabled: bool,
    pub storage_buffer16_supported: bool,
    pub storage_buffer16_enabled: bool,
    pub shader_int16_supported: bool,
    pub shader_int16_enabled: bool,
    pub shader_bfloat16_supported: Option<bool>,
    pub shader_bfloat16_enabled: bool,
    pub float_controls: Option<FloatControlsCapabilities>,
    pub float_controls_enabled: bool,
    pub optional_feature_error: Option<String>,
    pub cooperative_matrix_supported: Option<bool>,
    pub cooperative_matrix_enabled: bool,
    /// Exact non-saturating subgroup operations; absent on query failure.
    pub cooperative_matrix_properties: Vec<mimir_ir::matrix::CooperativeMatrixProperty>,
    pub cooperative_matrix_query_error: Option<String>,
    pub cooperative_matrix_compute_supported: bool,
    pub vulkan_memory_model_supported: bool,
    pub vulkan_memory_model_enabled: bool,
    pub subgroup_size: u32,
    pub subgroup_shuffle_supported: bool,
    pub subgroup_size_control_supported: bool,
    pub subgroup_size_control_enabled: bool,
    pub shader_bfloat16_cooperative_matrix_supported: bool,
    pub shader_bfloat16_cooperative_matrix_enabled: bool,
}
impl VulkanCapabilities {
    /// Effective native paths include context enablement and the scalar numerical
    /// contract. Extension advertisement alone never enables native instructions.
    pub fn low_precision_support(&self) -> mimir_ir::low_precision::LowPrecisionSupport {
        use FloatControlsIndependence::*;
        let native_f16 = self.shader_float16_enabled
            && self.float_controls_enabled
            && self.float_controls.as_ref().is_some_and(|c| {
                c.rounding_rte16
                    && c.denorm_preserve16
                    && c.signed_zero_inf_nan_preserve16
                    && matches!(c.rounding_independence, All | Float32Only | None)
                    && matches!(c.denorm_independence, All | Float32Only | None)
                    && (c.rounding_independence != None || c.rounding_rte32)
                    && (c.denorm_independence != None || c.denorm_preserve32)
            });
        mimir_ir::low_precision::LowPrecisionSupport {
            storage16_global: self.storage_buffer16_enabled,
            storage16_local: self.shader_int16_enabled,
            native_f16,
            native_bf16: self.shader_bfloat16_enabled,
        }
    }
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendCapabilities {
    Unknown,
    Cuda(CudaCapabilities),
    Vulkan(VulkanCapabilities),
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub backend: BackendCapabilities,
    /// Portable software low-precision lowerings are available alongside native
    /// paths. This records compiler coverage, not a requirement to emulate.
    pub software_low_precision: bool,
    pub native_matrix_implemented: bool,
    pub native_async_tiles_implemented: bool,
}
impl Default for DeviceCapabilities {
    fn default() -> Self {
        Self {
            backend: BackendCapabilities::Unknown,
            software_low_precision: false,
            native_matrix_implemented: false,
            native_async_tiles_implemented: false,
        }
    }
}

impl DeviceCapabilities {
    /// Effective instruction families. Exact shapes and launch legality are
    /// checked during preparation.
    pub fn target_profile(&self) -> mimir_ir::flat::TargetProfile {
        use mimir_ir::flat::{CapabilityKind, TargetProfile};
        match self.backend {
            BackendCapabilities::Cuda(_) | BackendCapabilities::Vulkan(_) => {
                let mut supported = vec![CapabilityKind::TileCopy];
                if let BackendCapabilities::Cuda(c) = &self.backend {
                    if self.native_matrix_implemented && c.supports_wmma() {
                        supported.push(CapabilityKind::Wmma);
                    }
                    if self.native_matrix_implemented && c.supports_mma_sync() {
                        supported.push(CapabilityKind::MmaSync);
                    }
                }
                if let BackendCapabilities::Vulkan(c) = &self.backend {
                    if self.native_matrix_implemented
                        && c.cooperative_matrix_enabled
                        && c.cooperative_matrix_properties.iter().any(|p| {
                            use mimir_ir::flat::ScalarType::*;
                            p.accumulator == F32
                                && p.result == F32
                                && p.a == p.b
                                && match p.a {
                                    F32 => true,
                                    F16 => c.shader_float16_enabled,
                                    BF16 => c.shader_bfloat16_cooperative_matrix_enabled,
                                    _ => false,
                                }
                        })
                    {
                        supported.push(CapabilityKind::CooperativeMatrix);
                    }
                }
                TargetProfile::new(supported)
            }
            BackendCapabilities::Unknown => TargetProfile::default(),
        }
    }
}
