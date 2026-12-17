//! Builtin capability-engine and witness metadata shared by the frontends.
use crate::{
    flat::{CapabilityKind, ScalarType},
    operations::ArgumentPassing,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineFamily {
    Copy,
    Matrix,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Engine {
    pub name: &'static str,
    pub family: EngineFamily,
    pub rust_type: &'static str,
    pub rust_bound: &'static str,
    pub witnesses: &'static [Witness],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Witness {
    pub name: &'static str,
    pub kind: CapabilityKind,
    pub matrix_methods: &'static [MatrixMethod],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatrixMethod {
    pub name: &'static str,
    pub input: ScalarType,
    pub checking: MethodChecking,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MethodChecking {
    pub operation: &'static str,
    pub receiver: ArgumentPassing,
}

#[derive(Clone, Copy, Debug)]
pub struct EngineChecking {
    pub module: &'static str,
    pub capability_type: &'static str,
    pub capable_variant: &'static str,
    pub fallback_variant: &'static str,
    pub query: &'static str,
    pub query_receiver: ArgumentPassing,
    pub query_trap: &'static str,
    pub require: &'static str,
    pub require_receiver: ArgumentPassing,
    pub require_trap: &'static str,
    pub unsupported: &'static str,
    pub unsupported_trap: &'static str,
    pub sealed_module: &'static str,
    pub sealed_trait: &'static str,
    pub witness_field: &'static str,
    pub copy_capability: bool,
    pub copy_witnesses: bool,
    pub export_symbols: bool,
    pub export_module: bool,
    pub matrix_trap: &'static str,
}

pub fn capability(name: &str) -> Option<CapabilityKind> {
    ENGINES
        .iter()
        .flat_map(|engine| engine.witnesses)
        .find(|witness| witness.name == name)
        .map(|witness| witness.kind)
}

pub fn matrix_intrinsic(name: &str) -> Option<(CapabilityKind, &'static MatrixMethod)> {
    ENGINES
        .iter()
        .flat_map(|engine| engine.witnesses)
        .find_map(|witness| {
            witness
                .matrix_methods
                .iter()
                .find(|method| method.name == name)
                .map(|method| (witness.kind, method))
        })
}

include!(concat!(env!("OUT_DIR"), "/engines.rs"));
