//! Backend-neutral native cooperative-matrix implementation properties.
use crate::flat::ScalarType;
/// One non-saturating subgroup operation supported by an enabled backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CooperativeMatrixProperty {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a: ScalarType,
    pub b: ScalarType,
    pub accumulator: ScalarType,
    pub result: ScalarType,
}

impl CooperativeMatrixProperty {
    pub fn fingerprint(self) -> Vec<u8> {
        let mut bytes = vec![];

        for value in [self.m, self.n, self.k] {
            bytes.extend(value.to_le_bytes())
        }

        for t in [self.a, self.b, self.accumulator, self.result] {
            bytes.push(match t {
                ScalarType::Bool => 0,
                ScalarType::I32 => 1,
                ScalarType::U32 => 2,
                ScalarType::F32 => 3,
                ScalarType::F16 => 4,
                ScalarType::BF16 => 5,
            })
        }
        bytes
    }
}
