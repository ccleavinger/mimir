use mimir_ir::flat::*;
use std::{collections::BTreeMap, fmt::Write};

#[path = "instruction.rs"]
mod instruction;
#[path = "math.rs"]
mod math;
#[path = "matrix_emitter.rs"]
mod matrix_emitter;

pub(super) struct Emitter<'a> {
    declarations: String,
    pub(super) out: String,
    pub(super) types: BTreeMap<ValueId, Type>,
    parameters: BTreeMap<ParameterId, Type>,
    storage: BTreeMap<StorageId, Type>,
    spec: &'a SpecializedRoutine,
    functions: &'a BTreeMap<FunctionInstance, String>,
    temporary: usize,
    pub(super) matrix: Option<&'a crate::matrix::Plan>,
}

fn suffix(t: ScalarType) -> &'static str {
    match t {
        ScalarType::Bool => "pred",
        ScalarType::I32 => "s32",
        ScalarType::U32 => "u32",
        ScalarType::F32 | ScalarType::F16 | ScalarType::BF16 => "f32",
    }
}

fn register_type(t: Type) -> &'static str {
    match t {
        Type::Scalar(t) => suffix(t),
        Type::Capability(_) => unreachable!("unpruned capability witness"),
        Type::RegTile { .. } | Type::MemTile { .. } => {
            unreachable!("memory views are erased before PTX emission")
        }
        Type::Buffer { .. } => "u64",
    }
}

pub(super) fn abi_type(t: Type) -> &'static str {
    match t {
        Type::Scalar(ScalarType::Bool | ScalarType::F16 | ScalarType::BF16) => "u32",
        _ => register_type(t),
    }
}

fn space_name(space: AddressSpace) -> &'static str {
    match space {
        AddressSpace::Global => "global",
        AddressSpace::Local => "local",
        AddressSpace::Workgroup => "shared",
    }
}

fn float(v: f32) -> String {
    format!("0f{:08X}", v.to_bits())
}

impl<'a> Emitter<'a> {
    pub(super) fn new(
        spec: &'a SpecializedRoutine,
        functions: &'a BTreeMap<FunctionInstance, String>,
    ) -> Self {
        Self {
            declarations: String::new(),
            out: String::new(),
            types: BTreeMap::new(),
            parameters: BTreeMap::new(),
            storage: BTreeMap::new(),
            spec,
            functions,
            temporary: 0,
            matrix: None,
        }
    }

    fn temp(&mut self, ty: &str) -> String {
        let name = format!("%t{}", self.temporary);
        self.temporary += 1;
        writeln!(self.declarations, "    .reg .{ty} {name};").unwrap();
        name
    }

    fn label(&mut self) -> String {
        let name = format!("L{}", self.temporary);
        self.temporary += 1;
        name
    }

    pub(super) fn emit(&mut self, op: &str, dest: &str, args: &[&str]) {
        writeln!(self.out, "    {op} {dest}, {};", args.join(", ")).unwrap();
    }

    pub(super) fn calc(&mut self, op: &str, ty: &str, args: &[&str]) -> String {
        let result = self.temp(ty);
        self.emit(op, &result, args);
        result
    }

    fn operand(&mut self, o: Operand) -> (String, Type) {
        match o {
            Operand::Value(v) => (format!("%v{}", v.0), self.types[&v]),
            Operand::Parameter(p) => (format!("%p{}", p.0), self.parameters[&p]),
            Operand::Storage(s) => (format!("%s{}", s.0), self.storage[&s]),
            Operand::Constant(c) => (
                self.spec.constants[&c].to_string(),
                Type::Scalar(ScalarType::U32),
            ),
            Operand::Literal(l) => {
                let value = match l {
                    Literal::Bool(b) => {
                        let p = self.temp("pred");
                        self.emit("setp.ne.u32", &p, &[if b { "1" } else { "0" }, "0"]);
                        p
                    }
                    Literal::I32(v) => v.to_string(),
                    Literal::U32(v) => v.to_string(),
                    Literal::F32(bits) => format!("0f{bits:08X}"),
                    Literal::F16(bits) => float(mimir_ir::float::f16_to_f32(bits)),
                    Literal::BF16(bits) => float(mimir_ir::float::bf16_to_f32(bits)),
                };
                (value, Type::Scalar(l.ty()))
            }
        }
    }

    fn copy(&mut self, dest: &str, source: Operand) {
        let (src, ty) = self.operand(source);
        self.emit(&format!("mov.{}", register_type(ty)), dest, &[&src]);
    }

    pub(super) fn edge(&mut self, edge: &Edge, body: &Body) {
        let target = body.blocks.iter().find(|b| b.id == edge.target).unwrap();
        // Snapshot every source before overwriting any destination (parallel assignment).
        let mut staged = Vec::new();

        for (dest, source) in target.arguments.iter().zip(&edge.arguments) {
            if let Type::RegTile { role, .. } = self.types[dest] {
                let Operand::Value(source) = source else {
                    unreachable!("validated tile")
                };
                let (ty, slots) = Self::fragment_type(role);
                for slot in 0..slots {
                    let temp = self.temp(ty);
                    self.emit(
                        &format!("mov.{ty}"),
                        &temp,
                        &[&Self::fragment_register(*source, slot)],
                    );
                    staged.push((Self::fragment_register(*dest, slot), temp, ty));
                }
                continue;
            }
            let ty = register_type(self.types[dest]);
            let temp = self.temp(ty);
            self.copy(&temp, *source);
            staged.push((format!("%v{}", dest.0), temp, ty));
        }
        for (dest, temp, ty) in staged {
            self.emit(&format!("mov.{ty}"), &dest, &[&temp]);
        }

        writeln!(self.out, "    bra block{};", edge.target.0).unwrap();
    }

    fn address(&mut self, buffer: Operand, index: Operand) -> (String, ScalarType, AddressSpace) {
        let (base, ty) = self.operand(buffer);
        let Type::Buffer { element, space, .. } = ty else {
            unreachable!("validated buffer")
        };
        let (index, _) = self.operand(index);
        let offset = self.calc(
            "mul.wide.u32",
            "u64",
            &[&index, &element.storage_bytes().to_string()],
        );
        let address = self.calc("add.u64", "u64", &[&base, &offset]);
        let address = self.calc(
            &format!("cvta.to.{}.u64", space_name(space)),
            "u64",
            &[&address],
        );

        (address, element, space)
    }

    fn encode_low(&mut self, value: &str, ty: ScalarType) -> String {
        if ty == ScalarType::F16 {
            return self.calc("cvt.rn.f16.f32", "b16", &[value]);
        }

        let bits = self.calc("mov.b32", "b32", &[value]);
        let top = self.calc("shr.u32", "u32", &[&bits, "16"]);
        let odd = self.calc("and.b32", "b32", &[&top, "1"]);
        let bias = self.calc("add.u32", "u32", &[&odd, "32767"]);
        let rounded = self.calc("add.u32", "u32", &[&bits, &bias]);
        let rounded = self.calc("shr.u32", "u32", &[&rounded, "16"]);
        let magnitude = self.calc("and.b32", "b32", &[&bits, "2147483647"]);
        let nan = self.calc("setp.gt.u32", "pred", &[&magnitude, "2139095040"]);
        let quiet = self.calc("or.b32", "b32", &[&top, "64"]);
        let result = self.calc("selp.u32", "u32", &[&quiet, &rounded, &nan]);

        self.calc("cvt.u16.u32", "b16", &[&result])
    }

    fn decode_low(&mut self, value: &str, ty: ScalarType) -> String {
        if ty == ScalarType::F16 {
            return self.calc("cvt.f32.f16", "f32", &[value]);
        }
        let raw = self.calc("cvt.u32.u16", "u32", &[value]);
        let bits = self.calc("shl.b32", "b32", &[&raw, "16"]);

        self.calc("mov.b32", "f32", &[&bits])
    }

    fn load_parameter(&mut self, dest: &str, parameter: &str, ty: Type) {
        if matches!(ty, Type::Scalar(t) if t.is_low_precision()) {
            let Type::Scalar(t) = ty else { unreachable!() };
            let raw = self.calc("ld.param.u16", "b16", &[&format!("[{parameter}]")]);
            let decoded = self.decode_low(&raw, t);
            self.emit("mov.f32", dest, &[&decoded]);
        } else if ty == Type::Scalar(ScalarType::Bool) {
            let raw = self.calc("ld.param.u32", "u32", &[&format!("[{parameter}]")]);
            self.emit("setp.ne.u32", dest, &[&raw, "0"]);
        } else {
            self.emit(
                &format!("ld.param.{}", abi_type(ty)),
                dest,
                &[&format!("[{parameter}]")],
            );
        }
    }

    fn store_parameter(&mut self, parameter: &str, value: Operand) {
        let (mut src, ty) = self.operand(value);
        if let Type::Scalar(t) = ty {
            if t.is_low_precision() {
                let encoded = self.encode_low(&src, t);
                src = self.calc("cvt.u32.u16", "u32", &[&encoded]);
            }
        }
        if ty == Type::Scalar(ScalarType::Bool) {
            src = self.calc("selp.u32", "u32", &["1", "0", &src]);
        }
        writeln!(
            self.out,
            "    st.param.{} [{parameter}], {src};",
            abi_type(ty)
        )
        .unwrap();
    }

    fn binary(&mut self, dest: &str, op: BinaryOp, a: Operand, b: Operand) {
        let (a, ty) = self.operand(a);
        let (b, _) = self.operand(b);
        let Type::Scalar(ty) = ty else { unreachable!() };

        if ty == ScalarType::Bool {
            let code = match op {
                BinaryOp::And => "and.pred",
                BinaryOp::Or => "or.pred",
                BinaryOp::Eq | BinaryOp::Ne => "xor.pred",
                _ => unreachable!(),
            };
            self.emit(code, dest, &[&a, &b]);
            if op == BinaryOp::Eq {
                self.emit("not.pred", dest, &[dest]);
            }
            return;
        }

        if op == BinaryOp::Rem && ty.is_float() {
            let r = self.remainder(&a, &b);
            self.emit("mov.f32", dest, &[&r]);
            return;
        }

        let code = match op {
            BinaryOp::Eq => "setp.eq",
            BinaryOp::Ne if ty.is_float() => "setp.neu",
            BinaryOp::Ne => "setp.ne",
            BinaryOp::Lt => "setp.lt",
            BinaryOp::Le => "setp.le",
            BinaryOp::Gt => "setp.gt",
            BinaryOp::Ge => "setp.ge",
            BinaryOp::Add if ty.is_float() => "add.rn",
            BinaryOp::Add => "add",
            BinaryOp::Sub if ty.is_float() => "sub.rn",
            BinaryOp::Sub => "sub",
            BinaryOp::Mul if ty.is_float() => "mul.rn",
            BinaryOp::Mul => "mul.lo",
            BinaryOp::Div if ty.is_float() => "div.rn",
            BinaryOp::Div => "div",
            BinaryOp::Rem => "rem",
            BinaryOp::And | BinaryOp::Or => unreachable!(),
        };

        self.emit(&format!("{code}.{}", suffix(ty)), dest, &[&a, &b]);
    }

    pub(super) fn routine(mut self, routine: &Routine) -> String {
        for p in &routine.header.parameters {
            self.parameters.insert(p.id, p.ty);
            writeln!(
                self.declarations,
                "    .reg .{} %p{};",
                register_type(p.ty),
                p.id.0
            )
            .unwrap();
            self.load_parameter(&format!("%p{}", p.id.0), &format!("param{}", p.id.0), p.ty);
        }
        for variable in &routine.header.variables {
            match *variable {
                Variable::Value { id, ty } => {
                    self.types.insert(id, ty);
                    if matches!(ty, Type::MemTile { .. }) {
                        continue;
                    }
                    if let Type::RegTile { role, .. } = ty {
                        let (register, slots) = Self::fragment_type(role);
                        for slot in 0..slots {
                            let register_name = Self::fragment_register(id, slot);
                            writeln!(self.declarations, "    .reg .{register} {register_name};")
                                .unwrap();
                        }
                        continue;
                    }
                    writeln!(
                        self.declarations,
                        "    .reg .{} %v{};",
                        register_type(ty),
                        id.0
                    )
                    .unwrap();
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
                    let alignment = if self.matrix.is_some() && space == AddressSpace::Workgroup {
                        16
                    } else {
                        4
                    };
                    writeln!(
                        self.declarations,
                        "    .{} .align {alignment} .b8 storage{}[{}];\n    .reg .u64 %s{};",
                        space_name(space),
                        id.0,
                        allocation.bytes,
                        id.0
                    )
                    .unwrap();
                    let raw = self.calc("mov.u64", "u64", &[&format!("storage{}", id.0)]);
                    self.emit(
                        &format!("cvta.{}.u64", space_name(space)),
                        &format!("%s{}", id.0),
                        &[&raw],
                    );
                }
            }
        }
        let body = &routine.body;
        writeln!(self.out, "    bra block{};", body.entry.0).unwrap();
        for block in &body.blocks {
            writeln!(self.out, "block{}:", block.id.0).unwrap();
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
                    writeln!(self.out, "    @{condition} bra then{};", block.id.0).unwrap();
                    self.edge(else_edge, body);
                    writeln!(self.out, "then{}:", block.id.0).unwrap();
                    self.edge(then_edge, body);
                }
                Terminator::Return(value) => {
                    if let Some(value) = value {
                        self.store_parameter("return_value", *value);
                    }
                    self.out.push_str("    ret;\n");
                }
                Terminator::Unreachable => self.out.push_str("    trap;\n"),
            }
        }
        format!("{{\n{}{} }}\n", self.declarations, self.out)
    }
}
