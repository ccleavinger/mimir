//! Construction and serialization of the PTX subset emitted by Mimir.
//! Instruction selection and collective/memory proofs belong to the lowering.
mod scalar;
use crate::{CompileError, Result};
pub(super) use scalar::*;
use std::fmt::{self, Display, Write};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Pred,
    B16,
    U16,
    F16,
    B32,
    U32,
    S32,
    F32,
    B64,
    U64,
}

impl Ty {
    fn width(self) -> u8 {
        match self {
            Self::Pred => 1,
            Self::B16 | Self::U16 | Self::F16 => 16,
            Self::B32 | Self::U32 | Self::S32 | Self::F32 => 32,
            Self::B64 | Self::U64 => 64,
        }
    }

    fn float(self) -> bool {
        matches!(self, Self::F16 | Self::F32)
    }

    fn bit(self) -> bool {
        matches!(self, Self::B16 | Self::B32 | Self::B64)
    }

    fn accepts(self, actual: Self) -> bool {
        self.width() == actual.width()
            && (self.float() == actual.float() || self.bit() || actual.bit())
    }
}

impl Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Pred => "pred",
            Self::B16 => "b16",
            Self::U16 => "u16",
            Self::F16 => "f16",
            Self::B32 => "b32",
            Self::U32 => "u32",
            Self::S32 => "s32",
            Self::F32 => "f32",
            Self::B64 => "b64",
            Self::U64 => "u64",
        })
    }
}

#[derive(Clone, Copy)]
pub enum RegisterId {
    Temporary(usize),
    Value(u32),
    Parameter(u32),
    Storage(u32),
    Fragment(u32, usize),
}

#[derive(Clone, Copy)]
pub struct Register {
    pub id: RegisterId,
    pub ty: Ty,
}

impl Display for Register {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.id {
            RegisterId::Temporary(id) => write!(f, "%t{id}"),
            RegisterId::Value(id) => write!(f, "%v{id}"),
            RegisterId::Parameter(id) => write!(f, "%p{id}"),
            RegisterId::Storage(id) => write!(f, "%s{id}"),
            RegisterId::Fragment(id, slot) => write!(f, "%v{id}_{slot}"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Value {
    Register(Register),
    Unsigned(u32),
    Signed(i32),
    Float(u32),
}
impl Value {
    pub fn register(self) -> Register {
        match self {
            Self::Register(register) => register,
            _ => unreachable!("lowering expected a writable register"),
        }
    }

    fn matches(self, ty: Ty) -> bool {
        match self {
            Self::Register(reg) => ty.accepts(reg.ty),
            Self::Unsigned(_) | Self::Signed(_) => !ty.float() && ty != Ty::Pred,
            Self::Float(_) => ty == Ty::F32 || ty == Ty::B32,
        }
    }
}
impl From<Register> for Value {
    fn from(value: Register) -> Self {
        Self::Register(value)
    }
}
impl Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Register(r) => r.fmt(f),
            Self::Unsigned(v) => v.fmt(f),
            Self::Signed(v) => v.fmt(f),
            Self::Float(bits) => write!(f, "0f{bits:08X}"),
        }
    }
}

pub fn uint(value: u32) -> Value {
    Value::Unsigned(value)
}

pub fn float(value: f32) -> Value {
    Value::Float(value.to_bits())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Space {
    Global,
    Local,
    Shared,
    Param,
}
impl Display for Space {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Global => "global",
            Self::Local => "local",
            Self::Shared => "shared",
            Self::Param => "param",
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Parameter {
    Formal(u32),
    Argument(usize),
    Return,
    CallResult,
}
impl Display for Parameter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Formal(id) => write!(f, "param{id}"),
            Self::Argument(id) => write!(f, "arg{id}"),
            Self::Return => f.write_str("return_value"),
            Self::CallResult => f.write_str("returned"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Address {
    Memory {
        space: Space,
        base: Register,
        offset: u32,
    },
    Parameter(Parameter),
}
impl Address {
    pub fn base(self) -> Register {
        match self {
            Self::Memory { base, .. } => base,
            Self::Parameter(_) => unreachable!("parameters do not use a base register"),
        }
    }

    pub fn with_offset(self, offset: u32) -> Self {
        match self {
            Self::Memory { space, base, .. } => Self::Memory {
                space,
                base,
                offset,
            },
            Self::Parameter(_) => unreachable!("parameter offsets are not emitted"),
        }
    }

    fn space(self) -> Space {
        match self {
            Self::Memory { space, .. } => space,
            Self::Parameter(_) => Space::Param,
        }
    }

    fn valid(self) -> bool {
        match self {
            Self::Parameter(_) => true,
            Self::Memory { space, base, .. } => match space {
                Space::Global => Ty::U64.accepts(base.ty),
                Space::Local | Space::Shared => {
                    Ty::U64.accepts(base.ty) || Ty::U32.accepts(base.ty)
                }
                Space::Param => false,
            },
        }
    }
}
impl Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory {
                base, offset: 0, ..
            } => write!(f, "[{base}]"),
            Self::Memory { base, offset, .. } => write!(f, "[{base}+{offset}]"),
            Self::Parameter(parameter) => write!(f, "[{parameter}]"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Axis {
    X,
    Y,
    Z,
}
impl Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::X => "x",
            Self::Y => "y",
            Self::Z => "z",
        })
    }
}

#[derive(Clone, Copy)]
pub enum Special {
    Lane,
    Thread(Axis),
    Block(Axis),
    BlockSize(Axis),
}
impl Display for Special {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lane => f.write_str("%laneid"),
            Self::Thread(axis) => write!(f, "%tid.{axis}"),
            Self::Block(axis) => write!(f, "%ctaid.{axis}"),
            Self::BlockSize(axis) => write!(f, "%ntid.{axis}"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Label {
    Temporary(usize),
    Block(u32),
    Then(u32),
}
impl Display for Label {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Temporary(n) => write!(f, "L{n}"),
            Self::Block(n) => write!(f, "block{n}"),
            Self::Then(n) => write!(f, "then{n}"),
        }
    }
}

#[derive(Clone, Copy)]
pub enum Target {
    Baseline,
    Volta,
    Ampere,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MatrixInput16 {
    F16,
    Bf16,
}

impl Display for MatrixInput16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
        })
    }
}

pub enum WmmaInput {
    F16([Register; 8]),
    Bf16([Register; 4]),
}

impl WmmaInput {
    fn operands(&self) -> (MatrixInput16, &[Register]) {
        match self {
            Self::F16(registers) => (MatrixInput16::F16, registers),
            Self::Bf16(registers) => (MatrixInput16::Bf16, registers),
        }
    }
}

pub enum WmmaLoad {
    A(WmmaInput),
    B(WmmaInput),
    C([Register; 8]),
}

pub enum Declaration {
    Register(Register),
    Storage {
        space: Space,
        alignment: u32,
        id: u32,
        bytes: u64,
    },
}

pub enum Statement {
    Scalar(ScalarInstruction),
    ReadSpecial(Register, Special),
    StorageAddress {
        result: Register,
        storage: u32,
    },
    ConvertAddress {
        result: Register,
        address: Value,
        space: Space,
        to_space: bool,
    },
    Load {
        ty: Ty,
        result: Register,
        address: Address,
    },
    Store {
        ty: Ty,
        address: Address,
        value: Value,
    },
    LoadVector {
        result: [Register; 4],
        address: Address,
    },
    StoreVector {
        address: Address,
        value: [Register; 4],
    },
    LoadSharedF32Pair {
        result: [Register; 2],
        address: Address,
    },
    StoreSharedF32Pair {
        address: Address,
        value: [Register; 2],
    },
    LoadMatrixX4 {
        result: [Register; 4],
        address: Address,
    },
    LoadMatrixX2Transpose {
        result: [Register; 2],
        address: Address,
    },
    MmaM16N8K16 {
        input: MatrixInput16,
        result: [Register; 4],
        a: [Register; 4],
        b: [Register; 2],
        c: [Register; 4],
    },
    WmmaM16N16K16 {
        result: [Register; 8],
        a: WmmaInput,
        b: WmmaInput,
        c: [Register; 8],
    },
    LoadWmmaM16N16K16 {
        fragment: WmmaLoad,
        address: Address,
        stride: Value,
    },
    StoreWmmaM16N16K16 {
        address: Address,
        value: [Register; 8],
        stride: Value,
    },
    Label(Label),
    Branch {
        predicate: Option<Register>,
        target: Label,
        uniform: bool,
    },
    Barrier,
    Return,
    Trap,
    Call {
        name: String,
        arguments: Vec<(Ty, Vec<Statement>)>,
        result: Option<(Ty, Vec<Statement>)>,
    },
}

fn checked(condition: bool, instruction: &str) -> Result<()> {
    if condition {
        Ok(())
    } else {
        Err(CompileError(format!(
            "invalid PTX operands or target for {instruction}"
        )))
    }
}

fn tuple(out: &mut String, registers: &[Register]) {
    out.push('{');
    for (i, register) in registers.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        write!(out, "{register}").unwrap();
    }
    out.push('}');
}

impl Statement {
    fn render(&self, out: &mut String, target: Target) -> Result<()> {
        use Statement::*;
        match self {
            Scalar(instruction) => instruction.render(out)?,
            ReadSpecial(result, source) => {
                checked(Ty::U32.accepts(result.ty), "mov from special register")?;
                writeln!(out, "    mov.u32 {result}, {source};").unwrap();
            }
            StorageAddress { result, storage } => {
                checked(Ty::U64.accepts(result.ty), "mov storage address")?;
                writeln!(out, "    mov.u64 {result}, storage{storage};").unwrap();
            }
            ConvertAddress {
                result,
                address,
                space,
                to_space,
            } => {
                checked(
                    *space != Space::Param
                        && Ty::U64.accepts(result.ty)
                        && address.matches(Ty::U64),
                    "cvta",
                )?;
                let direction = if *to_space { ".to" } else { "" };
                writeln!(out, "    cvta{direction}.{space}.u64 {result}, {address};").unwrap();
            }
            Load {
                ty,
                result,
                address,
            } => {
                checked(
                    address.valid() && *ty != Ty::Pred && ty.accepts(result.ty),
                    "ld",
                )?;
                writeln!(out, "    ld.{}.{ty} {result}, {address};", address.space()).unwrap();
            }
            Store { ty, address, value } => {
                checked(
                    address.valid() && *ty != Ty::Pred && value.matches(*ty),
                    "st",
                )?;
                writeln!(out, "    st.{}.{ty} {address}, {value};", address.space()).unwrap();
            }
            LoadVector { result, address } => {
                checked(
                    address.valid()
                        && address.space() == Space::Global
                        && result.iter().all(|r| r.ty == Ty::B32),
                    "ld.global.v4.b32",
                )?;
                out.push_str("    ld.global.v4.b32 ");
                tuple(out, result);
                writeln!(out, ", {address};").unwrap();
            }
            StoreVector { address, value } => {
                checked(
                    address.valid()
                        && address.space() == Space::Shared
                        && value.iter().all(|r| r.ty == Ty::B32),
                    "st.shared.v4.b32",
                )?;
                write!(out, "    st.shared.v4.b32 {address}, ").unwrap();
                tuple(out, value);
                out.push_str(";\n");
            }
            LoadSharedF32Pair { result, address } => {
                checked(
                    address.valid()
                        && address.space() == Space::Shared
                        && result.iter().all(|r| r.ty == Ty::F32),
                    "ld.shared.v2.f32",
                )?;
                out.push_str("    ld.shared.v2.f32 ");
                tuple(out, result);
                writeln!(out, ", {address};").unwrap();
            }
            StoreSharedF32Pair { address, value } => {
                checked(
                    address.valid()
                        && address.space() == Space::Shared
                        && value.iter().all(|r| r.ty == Ty::F32),
                    "st.shared.v2.f32",
                )?;
                write!(out, "    st.shared.v2.f32 {address}, ").unwrap();
                tuple(out, value);
                out.push_str(";\n");
            }
            LoadMatrixX4 { result, address } => {
                render_matrix_load(out, target, result, *address, false)?
            }
            LoadMatrixX2Transpose { result, address } => {
                render_matrix_load(out, target, result, *address, true)?
            }
            MmaM16N8K16 {
                input,
                result,
                a,
                b,
                c,
            } => {
                checked(
                    matches!(target, Target::Ampere)
                        && result.iter().chain(c).all(|r| r.ty == Ty::F32)
                        && a.iter().chain(b).all(|r| r.ty == Ty::B32),
                    "mma.sync m16n8k16",
                )?;
                write!(
                    out,
                    "    mma.sync.aligned.m16n8k16.row.col.f32.{input}.{input}.f32 "
                )
                .unwrap();
                for (i, registers) in [result.as_slice(), a, b, c].into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    tuple(out, registers);
                }
                out.push_str(";\n");
            }
            WmmaM16N16K16 { result, a, b, c } => {
                let (input, a) = a.operands();
                let (b_type, b) = b.operands();
                checked(
                    wmma_target(target, input)
                        && input == b_type
                        && a.iter().chain(b).all(|r| r.ty == Ty::B32)
                        && result.iter().chain(c).all(|r| r.ty == Ty::F32),
                    "wmma.mma m16n16k16",
                )?;
                out.push_str("    wmma.mma.sync.aligned.row.row.m16n16k16.f32.");
                if input == MatrixInput16::Bf16 {
                    out.push_str("bf16.bf16.");
                }
                out.push_str("f32 ");
                for (i, registers) in [result.as_slice(), a, b, c].into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    tuple(out, registers);
                }
                out.push_str(";\n");
            }
            LoadWmmaM16N16K16 {
                fragment,
                address,
                stride,
            } => {
                let (role, input) = match fragment {
                    WmmaLoad::A(input) => ("a", Some(input)),
                    WmmaLoad::B(input) => ("b", Some(input)),
                    WmmaLoad::C(_) => ("c", None),
                };
                let space = address.space();
                checked(
                    wmma_target(target, MatrixInput16::F16) && wmma_memory(*address, *stride),
                    "wmma.load address",
                )?;
                if let Some(input) = input {
                    let (ty, registers) = input.operands();
                    checked(
                        wmma_target(target, ty) && registers.iter().all(|r| r.ty == Ty::B32),
                        "wmma.load input",
                    )?;
                    write!(
                        out,
                        "    wmma.load.{role}.sync.aligned.row.m16n16k16.{space}.{ty} "
                    )
                    .unwrap();
                    tuple(out, registers);
                } else if let WmmaLoad::C(registers) = fragment {
                    checked(
                        registers.iter().all(|r| r.ty == Ty::F32),
                        "wmma.load accumulator",
                    )?;
                    write!(
                        out,
                        "    wmma.load.c.sync.aligned.row.m16n16k16.{space}.f32 "
                    )
                    .unwrap();
                    tuple(out, registers);
                }
                writeln!(out, ", {address}, {stride};").unwrap();
            }
            StoreWmmaM16N16K16 {
                address,
                value,
                stride,
            } => {
                checked(
                    wmma_target(target, MatrixInput16::F16)
                        && wmma_memory(*address, *stride)
                        && value.iter().all(|r| r.ty == Ty::F32),
                    "wmma.store",
                )?;
                write!(
                    out,
                    "    wmma.store.d.sync.aligned.row.m16n16k16.{}.f32 {address}, ",
                    address.space()
                )
                .unwrap();
                tuple(out, value);
                writeln!(out, ", {stride};").unwrap();
            }
            Label(label) => writeln!(out, "{label}:").unwrap(),
            Branch {
                predicate,
                target,
                uniform,
            } => {
                out.push_str("    ");
                if let Some(predicate) = predicate {
                    checked(predicate.ty == Ty::Pred, "bra predicate")?;
                    write!(out, "@{predicate} ").unwrap();
                }
                let modifier = if *uniform { ".uni" } else { "" };
                writeln!(out, "bra{modifier} {target};").unwrap();
            }
            Barrier => out.push_str("    bar.sync 0;\n"),
            Return => out.push_str("    ret;\n"),
            Trap => out.push_str("    trap;\n"),
            Call {
                name,
                arguments,
                result,
            } => {
                out.push_str("    {\n");
                for (i, (ty, setup)) in arguments.iter().enumerate() {
                    writeln!(out, "    .param .{ty} arg{i};").unwrap();
                    for stmt in setup {
                        stmt.render(out, target)?;
                    }
                }
                if let Some((ty, _)) = result {
                    writeln!(out, "    .param .{ty} returned;").unwrap();
                    write!(out, "    call.uni (returned), {name}, (").unwrap();
                } else {
                    write!(out, "    call.uni {name}, (").unwrap();
                }
                for i in 0..arguments.len() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write!(out, "arg{i}").unwrap();
                }
                out.push_str(");\n");
                if let Some((_, finish)) = result {
                    for stmt in finish {
                        stmt.render(out, target)?;
                    }
                }
                out.push_str("    }\n");
            }
        }
        Ok(())
    }
}

fn wmma_target(target: Target, input: MatrixInput16) -> bool {
    matches!(target, Target::Ampere)
        || matches!(target, Target::Volta) && input == MatrixInput16::F16
}

fn wmma_memory(address: Address, stride: Value) -> bool {
    matches!(address.space(), Space::Global | Space::Shared)
        && address.valid()
        && stride.matches(Ty::U32)
}

fn render_matrix_load<const N: usize>(
    out: &mut String,
    target: Target,
    result: &[Register; N],
    address: Address,
    transpose: bool,
) -> Result<()> {
    checked(
        matches!(target, Target::Ampere)
            && matches!(address, Address::Memory { space: Space::Shared, base, .. } if base.ty == Ty::U32)
            && result.iter().all(|register| register.ty == Ty::B32),
        "ldmatrix",
    )?;
    let modifier = if transpose { ".trans" } else { "" };
    write!(
        out,
        "    ldmatrix.sync.aligned.m8n8.x{N}{modifier}.shared.b16 "
    )
    .unwrap();
    tuple(out, result);
    writeln!(out, ", {address};").unwrap();
    Ok(())
}

#[derive(Default)]
pub struct Body {
    pub declarations: Vec<Declaration>,
    pub statements: Vec<Statement>,
}

pub struct Function {
    pub name: String,
    pub parameters: Vec<(Parameter, Ty)>,
    pub result: Option<Ty>,
    pub entry: bool,
    pub body: Body,
}

impl Function {
    fn signature(&self, out: &mut String) {
        if self.entry {
            out.push_str(".visible .entry ");
        } else {
            out.push_str(".func ");
            if let Some(ty) = self.result {
                write!(out, "(.param .{ty} return_value) ").unwrap();
            }
        }
        write!(out, "{}(", self.name).unwrap();
        for (i, (param, ty)) in self.parameters.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            write!(out, ".param .{ty} {param}").unwrap();
        }
        out.push(')');
    }
}

pub struct Module {
    pub target: Target,
    pub functions: Vec<Function>,
}

impl Module {
    pub fn matrix_form(&self) -> Option<crate::CudaMatrixForm> {
        self.functions
            .iter()
            .flat_map(|f| &f.body.statements)
            .find_map(|statement| match statement {
                Statement::MmaM16N8K16 { .. } => Some(crate::CudaMatrixForm::Mma),
                Statement::WmmaM16N16K16 { .. } => Some(crate::CudaMatrixForm::Wmma),
                _ => None,
            })
    }

    pub fn render(&self) -> Result<String> {
        let mut out = match self.target {
            Target::Baseline => ".version 6.0\n.target sm_50\n.address_size 64\n\n",
            Target::Volta => ".version 6.3\n.target sm_70\n.address_size 64\n\n",
            Target::Ampere => ".version 7.0\n.target sm_80\n.address_size 64\n\n",
        }
        .to_owned();
        for function in self.functions.iter().filter(|f| !f.entry) {
            function.signature(&mut out);
            out.push_str(";\n");
        }
        for function in &self.functions {
            function.signature(&mut out);
            out.push_str("\n{\n");
            function.body.render_contents(&mut out, self.target)?;
            out.push_str(" }\n");
        }
        Ok(out)
    }
}

impl Body {
    pub fn render_contents(&self, out: &mut String, target: Target) -> Result<()> {
        for declaration in &self.declarations {
            match declaration {
                Declaration::Register(reg) => writeln!(out, "    .reg .{} {reg};", reg.ty).unwrap(),
                Declaration::Storage {
                    space,
                    alignment,
                    id,
                    bytes,
                } => {
                    writeln!(
                        out,
                        "    .{space} .align {alignment} .b8 storage{id}[{bytes}];"
                    )
                    .unwrap();
                }
            }
        }
        for statement in &self.statements {
            statement.render(out, target)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn register(ty: Ty, id: usize) -> Register {
        Register {
            id: RegisterId::Temporary(id),
            ty,
        }
    }

    #[test]
    fn rejects_operand_classes_before_serialization() {
        let mut out = String::new();
        let float_register = register(Ty::F32, 0);
        let int_register = register(Ty::U32, 1);
        assert!(
            SHR_U32
                .instruction(int_register, [float_register.into(), uint(1)])
                .render(&mut out, Target::Baseline)
                .is_err()
        );
        assert!(
            Statement::ReadSpecial(float_register, Special::Lane)
                .render(&mut out, Target::Baseline)
                .is_err()
        );
        let address = Address::Memory {
            space: Space::Global,
            base: float_register,
            offset: 0,
        };
        assert!(
            Statement::Load {
                ty: Ty::U32,
                result: int_register,
                address
            }
            .render(&mut out, Target::Baseline)
            .is_err()
        );
        assert!(out.is_empty());
    }

    #[test]
    fn mma_requires_ampere_and_packed_inputs() {
        let mut out = String::new();
        let mut a = std::array::from_fn(|i| register(Ty::B32, i));
        let b = std::array::from_fn(|i| register(Ty::B32, i + 4));
        let c = std::array::from_fn(|i| register(Ty::F32, i + 6));
        let mma = Statement::MmaM16N8K16 {
            input: MatrixInput16::F16,
            result: c,
            a,
            b,
            c,
        };
        assert!(mma.render(&mut out, Target::Baseline).is_err());
        a[0].ty = Ty::F32;
        let invalid = Statement::MmaM16N8K16 {
            input: MatrixInput16::F16,
            result: c,
            a,
            b,
            c,
        };
        assert!(invalid.render(&mut out, Target::Ampere).is_err());
        assert!(out.is_empty());
        mma.render(&mut out, Target::Ampere).unwrap();
        assert_eq!(
            out,
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%t6, %t7, %t8, %t9}, {%t0, %t1, %t2, %t3}, {%t4, %t5}, {%t6, %t7, %t8, %t9};\n"
        );
    }
}
