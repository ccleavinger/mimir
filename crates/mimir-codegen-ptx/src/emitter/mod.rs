//! Lowering from specialized flat IR to typed PTX.

use crate::ptx::{
    self, Address, Arithmetic, Comparison, Label, Op, Parameter, Register, RegisterId, Rounding,
    Space, Special, Statement, Ty, Value, float, uint,
};
use mimir_ir::flat::*;
use std::collections::BTreeMap;

mod instruction;
mod math;
mod matrix;
mod memory;
mod routine;

#[cfg(test)]
mod tests;

pub(super) struct Emitter<'a> {
    body: ptx::Body,
    types: BTreeMap<ValueId, Type>,
    parameters: BTreeMap<ParameterId, Type>,
    storage: BTreeMap<StorageId, Type>,
    spec: &'a SpecializedRoutine,
    functions: &'a BTreeMap<FunctionInstance, String>,
    temporary: usize,
    pub(super) matrix: Option<&'a crate::matrix::Plan>,
}

fn suffix(ty: ScalarType) -> Ty {
    match ty {
        ScalarType::Bool => Ty::Pred,
        ScalarType::I32 => Ty::S32,
        ScalarType::U32 => Ty::U32,
        ScalarType::F32 | ScalarType::F16 | ScalarType::BF16 => Ty::F32,
    }
}

fn register_type(ty: Type) -> Ty {
    match ty {
        Type::Scalar(ty) => suffix(ty),
        Type::Buffer { .. } => Ty::U64,
        Type::Capability(_) | Type::RegTile { .. } | Type::MemTile { .. } => {
            unreachable!("value must be lowered before scalar emission")
        }
    }
}

pub(super) fn abi_type(ty: Type) -> Ty {
    match ty {
        Type::Scalar(ScalarType::Bool | ScalarType::F16 | ScalarType::BF16) => Ty::U32,
        _ => register_type(ty),
    }
}

fn ptx_space(space: AddressSpace) -> Space {
    match space {
        AddressSpace::Global => Space::Global,
        AddressSpace::Local => Space::Local,
        AddressSpace::Workgroup => Space::Shared,
    }
}

impl<'a> Emitter<'a> {
    pub(super) fn new(
        spec: &'a SpecializedRoutine,
        functions: &'a BTreeMap<FunctionInstance, String>,
    ) -> Self {
        Self {
            body: ptx::Body::default(),
            types: BTreeMap::new(),
            parameters: BTreeMap::new(),
            storage: BTreeMap::new(),
            spec,
            functions,
            temporary: 0,
            matrix: None,
        }
    }

    fn declare(&mut self, register: Register) {
        self.body
            .declarations
            .push(ptx::Declaration::Register(register));
    }

    fn temp(&mut self, ty: Ty) -> Register {
        let register = Register {
            id: RegisterId::Temporary(self.temporary),
            ty,
        };
        self.temporary += 1;
        self.declare(register);
        register
    }

    fn label(&mut self) -> Label {
        let label = Label::Temporary(self.temporary);
        self.temporary += 1;
        label
    }

    fn mark(&mut self, label: Label) {
        self.push(Statement::Label(label));
    }

    fn branch(&mut self, target: Label, predicate: Option<Value>, uniform: bool) {
        self.push(Statement::Branch {
            predicate: predicate.map(Value::register),
            target,
            uniform,
        });
    }

    fn push(&mut self, statement: Statement) {
        self.body.statements.push(statement);
    }

    fn emit<const N: usize>(&mut self, op: Op<N>, dest: Register, args: [Value; N]) {
        self.push(op.instruction(dest, args));
    }

    fn calc<const N: usize>(&mut self, op: Op<N>, ty: Ty, args: [Value; N]) -> Value {
        let result = self.temp(ty);
        self.emit(op, result, args);
        result.into()
    }

    fn read_special(&mut self, source: Special) -> Value {
        let result = self.temp(Ty::U32);
        self.push(Statement::ReadSpecial(result, source));
        result.into()
    }

    fn value_register(&self, id: ValueId) -> Register {
        Register {
            id: RegisterId::Value(id.0),
            ty: register_type(self.types[&id]),
        }
    }

    fn operand(&mut self, operand: Operand) -> (Value, Type) {
        match operand {
            Operand::Value(id) => (self.value_register(id).into(), self.types[&id]),
            Operand::Parameter(id) => {
                let ty = self.parameters[&id];
                (
                    Register {
                        id: RegisterId::Parameter(id.0),
                        ty: register_type(ty),
                    }
                    .into(),
                    ty,
                )
            }
            Operand::Storage(id) => (
                Register {
                    id: RegisterId::Storage(id.0),
                    ty: Ty::U64,
                }
                .into(),
                self.storage[&id],
            ),
            Operand::Constant(id) => (
                uint(self.spec.constants[&id]),
                Type::Scalar(ScalarType::U32),
            ),
            Operand::Literal(literal) => {
                let value = match literal {
                    Literal::Bool(v) => self.calc(
                        ptx::compare(Comparison::Ne, Ty::U32),
                        Ty::Pred,
                        [uint(u32::from(v)), uint(0)],
                    ),
                    Literal::I32(v) => Value::Signed(v),
                    Literal::U32(v) => uint(v),
                    Literal::F32(bits) => Value::Float(bits),
                    Literal::F16(bits) => float(mimir_ir::float::f16_to_f32(bits)),
                    Literal::BF16(bits) => float(mimir_ir::float::bf16_to_f32(bits)),
                };
                (value, Type::Scalar(literal.ty()))
            }
        }
    }

    fn copy(&mut self, dest: Register, source: Operand) {
        let (source, ty) = self.operand(source);
        self.emit(ptx::mov(register_type(ty)), dest, [source]);
    }

    fn binary(&mut self, dest: Register, op: BinaryOp, a: Operand, b: Operand) {
        let (a, ty) = self.operand(a);
        let (b, _) = self.operand(b);
        let Type::Scalar(ty) = ty else {
            unreachable!("validated scalar")
        };
        if ty == ScalarType::Bool {
            let opcode = match op {
                BinaryOp::And => ptx::AND_PRED,
                BinaryOp::Or => ptx::OR_PRED,
                BinaryOp::Eq | BinaryOp::Ne => ptx::XOR_PRED,
                _ => unreachable!(),
            };
            self.emit(opcode, dest, [a, b]);
            if op == BinaryOp::Eq {
                self.emit(ptx::NOT_PRED, dest, [dest.into()]);
            }
            return;
        }

        if op == BinaryOp::Rem && ty.is_float() {
            let remainder = self.remainder(a, b);
            self.emit(ptx::mov(Ty::F32), dest, [remainder]);
            return;
        }

        let opcode = match op {
            BinaryOp::Eq => ptx::compare(Comparison::Eq, suffix(ty)),
            BinaryOp::Ne if ty.is_float() => ptx::compare(Comparison::Neu, suffix(ty)),
            BinaryOp::Ne => ptx::compare(Comparison::Ne, suffix(ty)),
            BinaryOp::Lt => ptx::compare(Comparison::Lt, suffix(ty)),
            BinaryOp::Le => ptx::compare(Comparison::Le, suffix(ty)),
            BinaryOp::Gt => ptx::compare(Comparison::Gt, suffix(ty)),
            BinaryOp::Ge => ptx::compare(Comparison::Ge, suffix(ty)),
            BinaryOp::Add => ptx::arithmetic(Arithmetic::Add, suffix(ty)),
            BinaryOp::Sub => ptx::arithmetic(Arithmetic::Sub, suffix(ty)),
            BinaryOp::Mul => ptx::arithmetic(Arithmetic::Mul, suffix(ty)),
            BinaryOp::Div => ptx::arithmetic(Arithmetic::Div, suffix(ty)),
            BinaryOp::Rem => ptx::arithmetic(Arithmetic::Rem, suffix(ty)),
            BinaryOp::And | BinaryOp::Or => unreachable!(),
        };
        self.emit(opcode, dest, [a, b]);
    }
}
