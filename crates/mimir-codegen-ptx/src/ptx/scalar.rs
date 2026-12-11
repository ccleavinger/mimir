//! Scalar instruction forms from the NVIDIA PTX ISA, §9.7. The catalog encodes
//! suffix spelling, operand count and operand types for the emitted subset.
use super::{Register, Statement, Ty, Value, checked, uint};
use crate::Result;
use std::fmt::Write;

const MAX_INPUTS: usize = 4;

#[derive(Clone, Copy)]
pub struct Op<const N: usize> {
    name: &'static str,
    suffixes: [Option<Ty>; 2],
    dest: Ty,
    inputs: [Ty; N],
}

impl<const N: usize> Op<N> {
    const fn new(name: &'static str, ty: Ty, dest: Ty, inputs: [Ty; N]) -> Self {
        Self {
            name,
            suffixes: [Some(ty), None],
            dest,
            inputs,
        }
    }

    pub fn instruction(self, dest: Register, inputs: [Value; N]) -> Statement {
        const { assert!(N <= MAX_INPUTS) };
        let mut operands = [(uint(0), Ty::U32); MAX_INPUTS];
        for (slot, operand) in operands.iter_mut().zip(inputs.into_iter().zip(self.inputs)) {
            *slot = operand;
        }
        Statement::Scalar(ScalarInstruction {
            name: self.name,
            suffixes: self.suffixes,
            dest,
            result_type: self.dest,
            inputs: operands,
            arity: N,
        })
    }
}

pub struct ScalarInstruction {
    name: &'static str,
    suffixes: [Option<Ty>; 2],
    dest: Register,
    result_type: Ty,
    inputs: [(Value, Ty); MAX_INPUTS],
    arity: usize,
}

impl ScalarInstruction {
    pub(super) fn render(&self, out: &mut String) -> Result<()> {
        let inputs = &self.inputs[..self.arity];
        checked(
            self.result_type.accepts(self.dest.ty)
                && inputs.iter().all(|(value, ty)| value.matches(*ty)),
            self.name,
        )?;
        write!(out, "    {}", self.name).unwrap();
        for ty in self.suffixes.into_iter().flatten() {
            write!(out, ".{ty}").unwrap();
        }
        write!(out, " {}", self.dest).unwrap();
        for (value, _) in inputs {
            write!(out, ", {value}").unwrap();
        }
        out.push_str(";\n");
        Ok(())
    }
}

// One declaration per fixed form, with operand counts determined from the
// right-hand side. The typed families below cover the varying suffixes.
macro_rules! forms {
    ($($form:ident : $mnemonic:literal $suffix:ident => $dest:ident <- [$($arg:ident),+];)*) => {
        $(pub const $form: Op<{[$(Ty::$arg),+].len()}> =
            Op::new($mnemonic, Ty::$suffix, Ty::$dest, [$(Ty::$arg),+]);)*
    };
}

forms! {
    ABS_F32: "abs" F32 => F32 <- [F32];
    SIN_F32: "sin.approx" F32 => F32 <- [F32];
    COS_F32: "cos.approx" F32 => F32 <- [F32];
    EX2_F32: "ex2.approx" F32 => F32 <- [F32];
    LG2_F32: "lg2.approx" F32 => F32 <- [F32];
    SQRT_F32: "sqrt.rn" F32 => F32 <- [F32];
    RCP_F32: "rcp.rn" F32 => F32 <- [F32];
    NOT_PRED: "not" Pred => Pred <- [Pred];
    AND_PRED: "and" Pred => Pred <- [Pred, Pred];
    OR_PRED: "or" Pred => Pred <- [Pred, Pred];
    XOR_PRED: "xor" Pred => Pred <- [Pred, Pred];
    AND_B32: "and" B32 => B32 <- [B32, B32];
    OR_B32: "or" B32 => B32 <- [B32, B32];
    AND_B64: "and" B64 => B64 <- [B64, B64];
    OR_B64: "or" B64 => B64 <- [B64, B64];
    SHL_B32: "shl" B32 => B32 <- [B32, U32];
    SHR_U32: "shr" U32 => U32 <- [U32, U32];
    MUL_WIDE_U32: "mul.wide" U32 => U64 <- [U32, U32];
    MAD_LO_U32: "mad.lo" U32 => U32 <- [U32, U32, U32];
    FMA_F32: "fma.rn" F32 => F32 <- [F32, F32, F32];
    COPYSIGN_F32: "copysign" F32 => F32 <- [F32, F32];
    SHUFFLE_INDEX: "shfl.sync.idx" B32 => B32 <- [B32, U32, U32, B32];
}

pub const fn mov(ty: Ty) -> Op<1> {
    Op::new("mov", ty, ty, [ty])
}

pub const fn neg(ty: Ty) -> Op<1> {
    assert!(matches!(ty, Ty::F32 | Ty::S32));
    Op::new("neg", ty, ty, [ty])
}

pub const fn select(ty: Ty) -> Op<3> {
    assert!(matches!(ty, Ty::U32 | Ty::B32 | Ty::F32));
    Op::new("selp", ty, ty, [ty, ty, Ty::Pred])
}

#[derive(Clone, Copy)]
pub enum Arithmetic {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Min,
    Max,
}
pub const fn arithmetic(operation: Arithmetic, ty: Ty) -> Op<2> {
    use Arithmetic::*;
    assert!(matches!(ty, Ty::U32 | Ty::S32 | Ty::U64 | Ty::F32));
    let name = match (operation, ty) {
        (Add, Ty::F32) => "add.rn",
        (Sub, Ty::F32) => "sub.rn",
        (Mul, Ty::F32) => "mul.rn",
        (Div, Ty::F32) => "div.rn",
        (Add, _) => "add",
        (Sub, _) => "sub",
        (Mul, _) => "mul.lo",
        (Div, _) => "div",
        (Rem, Ty::F32) => panic!("floating remainder is lowered explicitly"),
        (Rem, _) => "rem",
        (Min, _) => "min",
        (Max, _) => "max",
    };
    Op::new(name, ty, ty, [ty, ty])
}

#[derive(Clone, Copy)]
pub enum Comparison {
    Eq,
    Ne,
    Neu,
    Lt,
    Le,
    Gt,
    Ge,
    Nan,
}
pub const fn compare(comparison: Comparison, ty: Ty) -> Op<2> {
    use Comparison::*;
    let name = match comparison {
        Eq => "setp.eq",
        Ne => "setp.ne",
        Neu => "setp.neu",
        Lt => "setp.lt",
        Le => "setp.le",
        Gt => "setp.gt",
        Ge => "setp.ge",
        Nan => "setp.nan",
    };
    assert!(!matches!(comparison, Neu | Nan) || matches!(ty, Ty::F32));
    assert!(matches!(ty, Ty::U32 | Ty::S32 | Ty::U64 | Ty::F32));
    Op::new(name, ty, Ty::Pred, [ty, ty])
}

#[derive(Clone, Copy)]
pub enum Rounding {
    None,
    Nearest,
    Zero,
    IntegerZero,
    IntegerDown,
    IntegerUp,
}
pub const fn convert(rounding: Rounding, dest: Ty, source: Ty) -> Op<1> {
    use Rounding::*;
    use Ty::*;
    let name = match (rounding, dest, source) {
        (None, U16, U32) | (None, U32, U16 | U64) | (None, F32, F16) => "cvt",
        (Nearest, F16, F32) | (Nearest, F32, S32 | U32) => "cvt.rn",
        (Zero, F32, S32 | U32) => "cvt.rz",
        (IntegerZero, F32 | S32 | U32, F32) => "cvt.rzi",
        (IntegerDown, F32, F32) => "cvt.rmi",
        (IntegerUp, F32, F32) => "cvt.rpi",
        _ => panic!("unsupported PTX conversion form"),
    };
    Op {
        name,
        suffixes: [Some(dest), Some(source)],
        dest,
        inputs: [source],
    }
}
