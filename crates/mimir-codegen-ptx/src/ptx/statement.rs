//! Non-scalar instruction forms and statement serialization.

use super::{
    Address, Label, Register, ScalarInstruction, Space, Special, Target, Ty, Value, checked,
};
use crate::Result;
use std::fmt::{self, Display, Write};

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
    pub(super) fn render(&self, out: &mut String, target: Target) -> Result<()> {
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
