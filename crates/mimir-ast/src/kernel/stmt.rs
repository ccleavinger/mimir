use crate::{Binding, Mutability, PrimitiveTy, RichConstExpr, RichMimirExpr, Span, util::LocalId};

/// A statement with source metadata. Statement-specific behavior belongs here;
/// expression precedence and parentheses belong to `RichExpr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RichKernelStmt {
    pub stmt: MimirKernelStmt,
    pub span: Span,
}

impl RichKernelStmt {
    pub fn new(stmt: MimirKernelStmt, span: Span) -> Self {
        Self { stmt, span }
    }
}

pub type MimirKernelBlock = Vec<RichKernelStmt>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MimirKernelStmt {
    Capability {
        capability: mimir_ir::flat::CapabilityKind,
        witness: Binding,
        capable: MimirKernelBlock,
        fallback: MimirKernelBlock,
    },
    CapabilityAlias {
        binding: Binding,
        capability: mimir_ir::flat::CapabilityKind,
        source: LocalId,
    },
    RequireCapability {
        capability: mimir_ir::flat::CapabilityKind,
        witness: LocalId,
    },
    CompileError(String),
    RegTile {
        binding: Binding,
        declaration: Option<Mutability>,
        element: PrimitiveTy,
        role: mimir_ir::flat::MatrixRole,
        value: RegTileExpr,
    },
    MatStore {
        tile: LocalId,
        view: LocalId,
    },
    TileCopy {
        source: LocalId,
        destination: LocalId,
    },
    MemTile {
        binding: Binding,
        element: PrimitiveTy,
        access: Mutability,
        view: MemTileExpr,
    },
    TileStore {
        view: LocalId,
        index: [RichMimirExpr; 2],
        value: RichMimirExpr,
    },
    Let {
        binding: Binding,
        ty: PrimitiveTy,
        mutability: Mutability,
        value: RichMimirExpr,
    },
    SharedMem {
        binding: Binding,
        element: PrimitiveTy,
        length: RichConstExpr,
    },
    Assign {
        target: AssignTarget,
        value: RichMimirExpr,
    },
    RangeFor {
        binding: Binding,
        start: RichMimirExpr,
        end: RichMimirExpr,
        step: Option<RichMimirExpr>,
        body: MimirKernelBlock,
    },
    If {
        condition: RichMimirExpr,
        then_branch: MimirKernelBlock,
        else_branch: Option<MimirKernelBlock>,
    },
    Block(MimirKernelBlock),
    Return,
    ReturnValue(RichMimirExpr),
    Syncthreads,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MemTileExpr {
    FromBuffer {
        buffer: LocalId,
        shape: [RichMimirExpr; 2],
        strides: [RichMimirExpr; 2],
        layout: mimir_ir::flat::TileLayout,
    },
    Slice {
        view: LocalId,
        origin: [RichMimirExpr; 2],
        shape: [RichMimirExpr; 2],
    },
    Transpose {
        view: LocalId,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssignTarget {
    Var(LocalId),
    Index {
        array: LocalId,
        index: RichMimirExpr,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegTileExpr {
    Fill {
        shape: [RichMimirExpr; 2],
        value: RichMimirExpr,
    },
    Load {
        shape: [RichMimirExpr; 2],
        view: LocalId,
    },
    MulAdd {
        a: LocalId,
        b: LocalId,
        accumulator: LocalId,
        cuda_witness: Option<(LocalId, mimir_ir::flat::CapabilityKind)>,
    },
    Alias(LocalId),
}
