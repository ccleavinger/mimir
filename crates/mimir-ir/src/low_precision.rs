//! Effective compiler lowering paths, separate from device feature advertisement.
use crate::flat::{AddressSpace, BinaryOp, ScalarType};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LowPrecisionSupport {
    pub storage16_global: bool,
    pub storage16_local: bool,
    /// Native conversions and supported scalar arithmetic meet the f16 contract.
    pub native_f16: bool,
    /// Native bf16 type, exact widening and stores of pre-rounded values.
    /// General RNE narrowing and scalar arithmetic still require software.
    pub native_bf16: bool,
}

impl LowPrecisionSupport {
    pub fn native_format(self, t: ScalarType) -> bool {
        match t {
            ScalarType::F16 => self.native_f16,
            ScalarType::BF16 => self.native_bf16,
            _ => false,
        }
    }

    pub fn native_storage(self, t: ScalarType, space: AddressSpace) -> bool {
        t.is_low_precision()
            && match space {
                AddressSpace::Global => self.storage16_global,
                AddressSpace::Local | AddressSpace::Workgroup => {
                    self.storage16_local || self.native_format(t)
                }
            }
    }

    pub fn native_binary(self, t: ScalarType, op: BinaryOp) -> bool {
        t == ScalarType::F16
            && self.native_f16
            && matches!(op, BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul)
    }
}
