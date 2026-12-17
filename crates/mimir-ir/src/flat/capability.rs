//! Instruction-family facts used by frontend-independent specialization.
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CapabilityKind {
    TileCopy,
    CpAsync,
    Tma,
    Wmma,
    MmaSync,
    Wgmma,
    Tcgen05,
    CooperativeMatrix,
}
impl CapabilityKind {
    pub fn is_copy(self) -> bool {
        matches!(
            crate::engines::engine_for(self).family,
            crate::engines::EngineFamily::Copy
        )
    }
}
/// Effective compiler/context support, not hardware advertisement. Explicitly
/// constructed profiles are trusted facts for offline compilation and tests.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TargetProfile {
    supported: BTreeSet<CapabilityKind>,
}
impl TargetProfile {
    pub fn new(capabilities: impl IntoIterator<Item = CapabilityKind>) -> Self {
        Self {
            supported: capabilities.into_iter().collect(),
        }
    }
    pub fn supports(&self, capability: CapabilityKind) -> bool {
        self.supported.contains(&capability)
    }
    pub fn without_matrices(&self) -> Self {
        Self::new(self.supported.iter().copied().filter(|kind| kind.is_copy()))
    }
    pub fn fingerprint(&self) -> Vec<u8> {
        self.supported.iter().map(|kind| *kind as u8).collect()
    }
}
