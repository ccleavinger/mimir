//! Construction and serialization of the PTX subset emitted by Mimir.
//! Instruction selection and collective/memory proofs belong to the lowering.

mod module;
mod operand;
mod scalar;
mod statement;

#[cfg(test)]
mod tests;

use crate::{CompileError, Result};
pub(super) use module::{Body, Declaration, Function, Module, Target};
pub(super) use operand::{
    Address, Axis, Label, Parameter, Register, RegisterId, Space, Special, Ty, Value, float, uint,
};
pub(super) use scalar::*;
pub(super) use statement::{MatrixInput16, Statement, WmmaInput, WmmaLoad};

fn checked(condition: bool, instruction: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(CompileError(format!(
            "invalid PTX operands or target for {instruction}"
        )))
    }
}
