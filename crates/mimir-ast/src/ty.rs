#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PrimitiveTy {
    Int32,
    Uint32,
    Float32,
    Float16,
    BFloat16,
    Bool,
}

impl From<PrimitiveTy> for mimir_ir::flat::ScalarType {
    fn from(ty: PrimitiveTy) -> Self {
        match ty {
            PrimitiveTy::Int32 => Self::I32,
            PrimitiveTy::Uint32 => Self::U32,
            PrimitiveTy::Float32 => Self::F32,
            PrimitiveTy::Float16 => Self::F16,
            PrimitiveTy::BFloat16 => Self::BF16,
            PrimitiveTy::Bool => Self::Bool,
        }
    }
}

impl PrimitiveTy {
    pub fn is_numeric(self) -> bool {
        self != Self::Bool
    }

    pub fn is_integer(self) -> bool {
        matches!(self, Self::Int32 | Self::Uint32)
    }

    pub fn is_float(self) -> bool {
        matches!(self, Self::Float32 | Self::Float16 | Self::BFloat16)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Literal {
    Int32(i32),
    Uint32(u32),
    Float32(u32),
    Bool(bool),
}

impl Literal {
    #[inline]
    pub fn ty(self) -> PrimitiveTy {
        match self {
            Self::Int32(_) => PrimitiveTy::Int32,
            Self::Uint32(_) => PrimitiveTy::Uint32,
            Self::Float32(_) => PrimitiveTy::Float32,
            Self::Bool(_) => PrimitiveTy::Bool,
        }
    }

    #[inline]
    pub fn float(value: f32) -> Self {
        Self::Float32(value.to_bits())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mutability {
    Mutable,
    Constant,
}
