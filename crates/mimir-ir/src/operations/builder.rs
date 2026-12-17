//! Direct construction of flat IR using the same contracts as source frontends.
use super::{OperationError, TypedOperand, MATMUL_ADD, TILE_COPY};
use crate::flat::{Instruction, Type, ValueOp};

/// Construct a tile copy after checking the operand types against its contract.
pub fn tile_copy(
    source: TypedOperand,
    destination: TypedOperand,
) -> Result<Instruction, OperationError> {
    TILE_COPY.check(&[source.ty.into(), destination.ty.into()])?;
    Ok(Instruction::TileCopy {
        source: source.operand,
        destination: destination.operand,
    })
}

/// Construct a matrix multiply-add and return the type of its result.
pub fn matmul_add(
    a: TypedOperand,
    b: TypedOperand,
    accumulator: TypedOperand,
) -> Result<(ValueOp, Type), OperationError> {
    let operands = [a, b, accumulator];
    MATMUL_ADD.check(&operands.map(|operand| operand.ty.into()))?;
    let result = operands[MATMUL_ADD.result_from.expect("matmul_add has a result")].ty;
    Ok((
        ValueOp::MatMulAdd {
            a: a.operand,
            b: b.operand,
            accumulator: accumulator.operand,
        },
        result,
    ))
}
