use crate::ptx::{
    self, Address, Arithmetic, Comparison, Label, Op, Parameter, Register, RegisterId, Rounding,
    Space, Special, Statement, Ty, Value, float, uint,
};
use mimir_ir::flat::*;
use std::collections::BTreeMap;

#[path = "instruction.rs"]
mod instruction;
#[path = "math.rs"]
mod math;
#[path = "matrix_emitter.rs"]
mod matrix_emitter;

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

    fn load(&mut self, ty: Ty, address: Address, result: Register) {
        self.push(Statement::Load {
            ty,
            address,
            result,
        });
    }

    fn load_value(&mut self, ty: Ty, address: Address, register_type: Ty) -> Value {
        let result = self.temp(register_type);
        self.load(ty, address, result);
        result.into()
    }

    fn store(&mut self, ty: Ty, address: Address, value: Value) {
        self.push(Statement::Store { ty, address, value });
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

    fn edge(&mut self, edge: &Edge, body: &Body) {
        let target = body.blocks.iter().find(|b| b.id == edge.target).unwrap();
        let mut staged = Vec::new();
        // Snapshot the sources of the parallel assignment before writing any destinations.
        for (&dest, &source) in target.arguments.iter().zip(&edge.arguments) {
            if let Type::RegTile { role, .. } = self.types[&dest] {
                let Operand::Value(source) = source else {
                    unreachable!("validated tile")
                };
                let (ty, slots) = self.fragment_type(dest, role);
                for slot in 0..slots {
                    let temp = self.temp(ty);
                    self.emit(
                        ptx::mov(ty),
                        temp,
                        [self.fragment_register(source, role, slot).into()],
                    );
                    staged.push((self.fragment_register(dest, role, slot), temp));
                }
            } else {
                let dest = self.value_register(dest);
                let temp = self.temp(dest.ty);
                self.copy(temp, source);
                staged.push((dest, temp));
            }
        }
        for (dest, temp) in staged {
            self.emit(ptx::mov(dest.ty), dest, [temp.into()]);
        }
        self.branch(Label::Block(edge.target.0), None, false);
    }

    fn address_of_element(
        &mut self,
        base: Value,
        index: Value,
        element: ScalarType,
        space: Space,
    ) -> Address {
        let offset = self.calc(
            ptx::MUL_WIDE_U32,
            Ty::U64,
            [index, uint(element.storage_bytes() as u32)],
        );
        let generic = self.calc(
            ptx::arithmetic(Arithmetic::Add, Ty::U64),
            Ty::U64,
            [base, offset],
        );
        let address = self.temp(Ty::U64);
        self.push(Statement::ConvertAddress {
            result: address,
            address: generic,
            space,
            to_space: true,
        });
        Address::Memory {
            space,
            base: address,
            offset: 0,
        }
    }

    fn address(&mut self, buffer: Operand, index: Operand) -> (Address, ScalarType) {
        let (base, ty) = self.operand(buffer);
        let Type::Buffer { element, space, .. } = ty else {
            unreachable!("validated buffer")
        };
        let (index, _) = self.operand(index);
        (
            self.address_of_element(base, index, element, ptx_space(space)),
            element,
        )
    }

    fn encode_low(&mut self, value: Value, ty: ScalarType) -> Value {
        use ptx::*;
        if ty == ScalarType::F16 {
            return self.calc(
                convert(Rounding::Nearest, Ty::F16, Ty::F32),
                Ty::B16,
                [value],
            );
        }
        let bits = self.calc(mov(Ty::B32), Ty::B32, [value]);
        let top = self.calc(SHR_U32, Ty::U32, [bits, uint(16)]);
        let odd = self.calc(AND_B32, Ty::B32, [top, uint(1)]);
        let bias = self.calc(
            arithmetic(Arithmetic::Add, Ty::U32),
            Ty::U32,
            [odd, uint(32767)],
        );
        let rounded = self.calc(arithmetic(Arithmetic::Add, Ty::U32), Ty::U32, [bits, bias]);
        let rounded = self.calc(SHR_U32, Ty::U32, [rounded, uint(16)]);
        let magnitude = self.calc(AND_B32, Ty::B32, [bits, uint(2147483647)]);
        let nan = self.calc(
            compare(Comparison::Gt, Ty::U32),
            Ty::Pred,
            [magnitude, uint(2139095040)],
        );
        let quiet = self.calc(OR_B32, Ty::B32, [top, uint(64)]);
        let result = self.calc(select(Ty::U32), Ty::U32, [quiet, rounded, nan]);
        self.calc(convert(Rounding::None, Ty::U16, Ty::U32), Ty::B16, [result])
    }

    fn decode_low(&mut self, value: Value, ty: ScalarType) -> Value {
        use ptx::*;
        if ty == ScalarType::F16 {
            return self.calc(convert(Rounding::None, Ty::F32, Ty::F16), Ty::F32, [value]);
        }
        let raw = self.calc(convert(Rounding::None, Ty::U32, Ty::U16), Ty::U32, [value]);
        let bits = self.calc(SHL_B32, Ty::B32, [raw, uint(16)]);
        self.calc(mov(Ty::B32), Ty::F32, [bits])
    }

    fn load_parameter(&mut self, dest: Register, parameter: Parameter, ty: Type) {
        let address = Address::Parameter(parameter);
        match ty {
            Type::Scalar(t) if t.is_low_precision() => {
                let raw = self.load_value(Ty::U16, address, Ty::B16);
                let decoded = self.decode_low(raw, t);
                self.emit(ptx::mov(Ty::F32), dest, [decoded]);
            }
            Type::Scalar(ScalarType::Bool) => {
                let raw = self.load_value(Ty::U32, address, Ty::U32);
                self.emit(ptx::compare(Comparison::Ne, Ty::U32), dest, [raw, uint(0)]);
            }
            _ => self.load(abi_type(ty), address, dest),
        }
    }

    fn store_parameter(&mut self, parameter: Parameter, value: Operand) -> Ty {
        let (mut source, ty) = self.operand(value);
        if let Type::Scalar(t) = ty {
            if t.is_low_precision() {
                let encoded = self.encode_low(source, t);
                source = self.calc(
                    ptx::convert(Rounding::None, Ty::U32, Ty::U16),
                    Ty::U32,
                    [encoded],
                );
            } else if t == ScalarType::Bool {
                source = self.calc(ptx::select(Ty::U32), Ty::U32, [uint(1), uint(0), source]);
            }
        }
        let ty = abi_type(ty);
        self.store(ty, Address::Parameter(parameter), source);
        ty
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

    pub(super) fn routine(mut self, routine: &Routine) -> ptx::Body {
        for parameter in &routine.header.parameters {
            self.parameters.insert(parameter.id, parameter.ty);
            let register = Register {
                id: RegisterId::Parameter(parameter.id.0),
                ty: register_type(parameter.ty),
            };
            self.declare(register);
            self.load_parameter(register, Parameter::Formal(parameter.id.0), parameter.ty);
        }
        for variable in &routine.header.variables {
            match *variable {
                Variable::Value { id, ty } => {
                    self.types.insert(id, ty);
                    match ty {
                        Type::MemTile { .. } => {}
                        Type::RegTile { role, .. } => {
                            let (_, slots) = self.fragment_type(id, role);
                            for slot in 0..slots {
                                self.declare(self.fragment_register(id, role, slot));
                            }
                        }
                        _ => self.declare(self.value_register(id)),
                    }
                }
                Variable::Storage {
                    id, element, space, ..
                } => {
                    let allocation = self.spec.allocations.iter().find(|a| a.id == id).unwrap();
                    self.storage.insert(
                        id,
                        Type::Buffer {
                            element,
                            space,
                            access: Access::ReadWrite,
                        },
                    );
                    let alignment = if let Some(plan) =
                        self.matrix.filter(|_| space == AddressSpace::Workgroup)
                    {
                        if plan.form == crate::matrix::CudaMatrixForm::Wmma {
                            32
                        } else {
                            16
                        }
                    } else {
                        4
                    };
                    let space = ptx_space(space);
                    self.body.declarations.push(ptx::Declaration::Storage {
                        space,
                        alignment,
                        id: id.0,
                        bytes: allocation.bytes,
                    });
                    let generic = Register {
                        id: RegisterId::Storage(id.0),
                        ty: Ty::U64,
                    };
                    self.declare(generic);
                    let address = self.temp(Ty::U64);
                    self.push(Statement::StorageAddress {
                        result: address,
                        storage: id.0,
                    });
                    self.push(Statement::ConvertAddress {
                        result: generic,
                        address: address.into(),
                        space,
                        to_space: false,
                    });
                }
            }
        }
        let body = &routine.body;
        self.branch(Label::Block(body.entry.0), None, false);
        for block in &body.blocks {
            self.mark(Label::Block(block.id.0));
            for (i, instruction) in block.instructions.iter().enumerate() {
                if self.matrix.is_some() && self.matrix_instruction(instruction) {
                    continue;
                }
                self.instruction(instruction, block.id, i);
            }
            match &block.terminator {
                Terminator::SwitchCap { .. } | Terminator::CompileError(_) => {
                    unreachable!("unpruned target terminator")
                }
                Terminator::Branch(edge) => self.edge(edge, body),
                Terminator::Conditional {
                    condition,
                    then_edge,
                    else_edge,
                } => {
                    let (condition, _) = self.operand(*condition);
                    let then_label = Label::Then(block.id.0);
                    self.branch(then_label, Some(condition), false);
                    self.edge(else_edge, body);
                    self.mark(then_label);
                    self.edge(then_edge, body);
                }
                Terminator::Return(value) => {
                    if let Some(value) = value {
                        self.store_parameter(Parameter::Return, *value);
                    }
                    self.push(Statement::Return);
                }
                Terminator::Unreachable => self.push(Statement::Trap),
            }
        }
        self.body
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
