//! Operand types and their PTX spelling.

use std::fmt::{self, Display};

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

    pub(super) fn accepts(self, actual: Self) -> bool {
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

    pub(super) fn matches(self, ty: Ty) -> bool {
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

    pub(super) fn space(self) -> Space {
        match self {
            Self::Memory { space, .. } => space,
            Self::Parameter(_) => Space::Param,
        }
    }

    pub(super) fn valid(self) -> bool {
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
