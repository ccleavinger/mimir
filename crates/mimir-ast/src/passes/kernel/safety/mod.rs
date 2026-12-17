//! Type, scope and mutability checks implemented as a kernel AST pass.
use mimir_ir::{
    flat::{Access, CapabilityKind, MatrixRole},
    operations::{MATMUL_ADD, OperandType, TILE_COPY},
};

use crate::{
    AssignTarget, ConstExpr, Intrinsic, IntrinsicReport, KernelAstPass, KernelParamTy, Literal,
    MimirBinOp, MimirExpr, MimirKernelAst, MimirKernelBlock, MimirKernelStmt, MimirUnOp,
    Mutability, PrimitiveTy, RichConstExpr, RichKernelStmt, RichMimirExpr, Span, ValidationError,
    passes::kernel::walk_block, util::LocalId,
};
use std::collections::{BTreeMap, BTreeSet};

fn error(span: Span, message: &str) -> ValidationError {
    ValidationError {
        span,
        message: message.into(),
    }
}

type Check<T> = Result<T, ValidationError>;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Ty {
    Capability(CapabilityKind),
    Tile(PrimitiveTy),
    RegTile(PrimitiveTy, MatrixRole),
    Scalar(PrimitiveTy),
    Array(PrimitiveTy),
}

impl Ty {
    fn operand(self, access: Mutability) -> OperandType {
        match self {
            Self::Tile(element) => OperandType::MemoryTile {
                element: element.into(),
                access: if access == Mutability::Mutable {
                    Access::ReadWrite
                } else {
                    Access::Read
                },
                space: None,
            },
            Self::RegTile(element, role) => OperandType::RegisterTile {
                element: element.into(),
                role,
            },
            _ => OperandType::Other,
        }
    }
}

/// Type, scope and mutability validation. A kernel visit resets all state, so
/// the same pass may be reused after either success or failure.
#[derive(Default)]
pub struct ValidityPass {
    vars: BTreeMap<LocalId, (Ty, Mutability)>,
    seen: BTreeSet<LocalId>,
    generics: usize,
    returns: Option<PrimitiveTy>,
}

impl ValidityPass {
    pub(crate) fn function(
        &mut self,
        kernel: &mut MimirKernelAst,
        returns: PrimitiveTy,
    ) -> Check<()> {
        *self = Self::default();
        self.returns = Some(returns);
        self.check_kernel(kernel)
    }
    fn bind(&mut self, id: LocalId, ty: Ty, access: Mutability, span: &Span) -> Check<()> {
        if !self.seen.insert(id) {
            return Err(error(span.clone(), "duplicate binding id"));
        }
        self.vars.insert(id, (ty, access));
        Ok(())
    }

    fn lookup(&self, id: LocalId, span: &Span) -> Check<(Ty, Mutability)> {
        self.vars
            .get(&id)
            .copied()
            .ok_or_else(|| error(span.clone(), "binding is not in lexical scope"))
    }

    fn check_kernel(&mut self, kernel: &mut MimirKernelAst) -> Check<()> {
        self.generics = kernel.const_generics.len();
        let mut names = BTreeSet::new();
        for name in &kernel.const_generics {
            if !names.insert(name) {
                return Err(error(0..0, "duplicate const generic name"));
            }
        }
        names.clear();
        for p in &kernel.parameters {
            if !names.insert(&p.name) {
                return Err(error(p.span.clone(), "duplicate parameter name"));
            }
            let (ty, access) = match p.ty {
                KernelParamTy::Scalar(t) => (Ty::Scalar(t), Mutability::Constant),
                KernelParamTy::Buffer { element, access } => (Ty::Array(element), access),
            };
            self.bind(p.id, ty, access, &p.span)?;
        }
        self.block(&mut kernel.body)?;
        Ok(())
    }
}

impl KernelAstPass for ValidityPass {
    type Error = ValidationError;
    type ExprOutput = PrimitiveTy;

    fn kernel(&mut self, kernel: &mut MimirKernelAst) -> Check<()> {
        *self = Self::default();
        let result = self.check_kernel(kernel);
        *self = Self::default();
        result
    }

    fn block(&mut self, body: &mut MimirKernelBlock) -> Check<()> {
        let saved = self.vars.clone();
        let result = walk_block(self, body);
        self.vars = saved;
        result
    }

    fn stmt(&mut self, s: &mut RichKernelStmt) -> Check<()> {
        let span = &s.span;
        match &mut s.stmt {
            MimirKernelStmt::Capability {
                capability,
                witness,
                capable,
                fallback,
            } => {
                let outer = self.vars.clone();
                self.bind(
                    witness.id,
                    Ty::Capability(*capability),
                    Mutability::Constant,
                    &witness.span,
                )?;
                self.block(capable)?;
                self.vars = outer;
                self.block(fallback)?;
            }
            MimirKernelStmt::CapabilityAlias {
                binding,
                capability,
                source,
            } => {
                require(
                    self.lookup(*source, span)?.0 == Ty::Capability(*capability),
                    span,
                    "expected matching capability witness",
                )?;
                self.bind(
                    binding.id,
                    Ty::Capability(*capability),
                    Mutability::Constant,
                    &binding.span,
                )?;
            }
            MimirKernelStmt::RequireCapability {
                capability,
                witness,
            } => require(
                self.lookup(*witness, span)?.0 == Ty::Capability(*capability),
                span,
                "expected matching capability witness",
            )?,
            MimirKernelStmt::CompileError(_) => {}
            MimirKernelStmt::RegTile {
                binding,
                declaration,
                element,
                role,
                value,
            } => {
                use crate::RegTileExpr::*;
                use mimir_ir::flat::MatrixRole::*;
                match value {
                    Fill { shape, value } => {
                        for e in shape {
                            require(
                                self.expr(e)? == PrimitiveTy::Uint32,
                                span,
                                "register tile shape must be u32",
                            )?;
                        }
                        require(
                            *role == Accumulator
                                && *element == PrimitiveTy::Float32
                                && self.expr(value)? == *element,
                            span,
                            "fill requires f32 accumulator",
                        )?;
                    }
                    Load { shape, view } => {
                        for e in shape {
                            require(
                                self.expr(e)? == PrimitiveTy::Uint32,
                                span,
                                "register tile shape must be u32",
                            )?;
                        }
                        require(
                            self.lookup(*view, span)?.0 == Ty::Tile(*element),
                            span,
                            "matrix load element mismatch",
                        )?;
                    }
                    MulAdd {
                        a,
                        b,
                        accumulator,
                        cuda_witness,
                    } => {
                        let a_ty = self.lookup(*a, span)?;
                        let b_ty = self.lookup(*b, span)?;
                        let acc_ty = self.lookup(*accumulator, span)?;
                        if let Some((witness, capability)) = cuda_witness {
                            require(
                                self.lookup(*witness, span)?.0 == Ty::Capability(*capability)
                                    && matches!(
                                        capability,
                                        mimir_ir::flat::CapabilityKind::MmaSync
                                            | mimir_ir::flat::CapabilityKind::Wmma
                                    )
                                    && matches!(
                                        a_ty.0,
                                        Ty::RegTile(
                                            PrimitiveTy::Float16 | PrimitiveTy::BFloat16,
                                            MatrixA
                                        )
                                    ),
                                span,
                                "explicit CUDA matrix operations require the corresponding witness and 16-bit operands",
                            )?;
                        }
                        let result = MATMUL_ADD
                            .check(&[
                                a_ty.0.operand(a_ty.1),
                                b_ty.0.operand(b_ty.1),
                                acc_ty.0.operand(acc_ty.1),
                            ])
                            .map_err(|err| error(span.clone(), err.message))?;
                        require(
                            matches!(result, Some(OperandType::RegisterTile {
                                element: result_element, role: result_role,
                            }) if result_element == (*element).into() && result_role == *role),
                            span,
                            "matrix destination must match the operation result",
                        )?;
                    }
                    Alias(source) => require(
                        self.lookup(*source, span)?.0 == Ty::RegTile(*element, *role),
                        span,
                        "register alias type mismatch",
                    )?,
                }
                let ty = Ty::RegTile(*element, *role);
                if let Some(mutability) = declaration {
                    self.bind(binding.id, ty, *mutability, &binding.span)?;
                } else {
                    require(
                        self.lookup(binding.id, span)? == (ty, Mutability::Mutable),
                        span,
                        "matrix assignment requires a matching mutable tile binding",
                    )?;
                }
            }
            MimirKernelStmt::MatStore { tile, view } => {
                let (t, _) = self.lookup(*tile, span)?;
                let (v, access) = self.lookup(*view, span)?;
                require(
                    matches!(
                        t,
                        Ty::RegTile(
                            PrimitiveTy::Float32,
                            mimir_ir::flat::MatrixRole::Accumulator
                        )
                    ) && v == Ty::Tile(PrimitiveTy::Float32)
                        && access == Mutability::Mutable,
                    span,
                    "matrix store requires accumulator and writable matching view",
                )?;
            }
            MimirKernelStmt::MemTile {
                binding,
                element,
                access,
                view,
            } => {
                use crate::MemTileExpr;
                let (source, is_buffer) = match view {
                    MemTileExpr::FromBuffer {
                        buffer,
                        shape,
                        strides,
                        ..
                    } => {
                        for e in shape.iter_mut().chain(strides) {
                            require(
                                self.expr(e)? == PrimitiveTy::Uint32,
                                &e.span,
                                "tile metadata must be u32",
                            )?;
                        }
                        (*buffer, true)
                    }
                    MemTileExpr::Slice {
                        view,
                        origin,
                        shape,
                    } => {
                        for e in origin.iter_mut().chain(shape) {
                            require(
                                self.expr(e)? == PrimitiveTy::Uint32,
                                &e.span,
                                "tile metadata must be u32",
                            )?;
                        }
                        (*view, false)
                    }
                    MemTileExpr::Transpose { view } => (*view, false),
                };
                let (actual, permissions) = self.lookup(source, span)?;
                require(
                    actual
                        == if is_buffer {
                            Ty::Array(*element)
                        } else {
                            Ty::Tile(*element)
                        },
                    span,
                    "invalid tile source",
                )?;
                require(
                    *access != Mutability::Mutable || permissions == Mutability::Mutable,
                    span,
                    "cannot promote tile permissions",
                )?;
                self.bind(binding.id, Ty::Tile(*element), *access, &binding.span)?;
            }
            MimirKernelStmt::TileCopy {
                source,
                destination,
            } => {
                let (source_ty, source_access) = self.lookup(*source, span)?;
                let (destination_ty, destination_access) = self.lookup(*destination, span)?;
                TILE_COPY
                    .check(&[
                        source_ty.operand(source_access),
                        destination_ty.operand(destination_access),
                    ])
                    .map_err(|err| error(span.clone(), err.message))?;
            }
            MimirKernelStmt::TileStore { view, index, value } => {
                let (ty, access) = self.lookup(*view, span)?;
                let Ty::Tile(element) = ty else {
                    return Err(error(span.clone(), "expected memory tile"));
                };
                require(
                    access == Mutability::Mutable,
                    span,
                    "cannot write through a read-only tile",
                )?;
                for e in index {
                    require(
                        self.expr(e)? == PrimitiveTy::Uint32,
                        &e.span,
                        "tile coordinates must be u32",
                    )?;
                }
                require(
                    self.expr(value)? == element,
                    &value.span,
                    "tile store element mismatch",
                )?;
            }
            MimirKernelStmt::Let {
                binding,
                ty,
                mutability,
                value,
            } => {
                require(
                    self.expr(value)? == *ty,
                    &value.span,
                    "initializer type mismatch",
                )?;
                self.bind(binding.id, Ty::Scalar(*ty), *mutability, &binding.span)?;
            }
            MimirKernelStmt::SharedMem {
                binding,
                element,
                length,
            } => {
                require(
                    self.const_expr(length)? == PrimitiveTy::Uint32,
                    &length.span,
                    "shared length must be u32",
                )?;
                if matches!(length.expr, ConstExpr::Literal(Literal::Uint32(0))) {
                    return Err(error(length.span.clone(), "shared length must be positive"));
                }
                self.bind(
                    binding.id,
                    Ty::Array(*element),
                    Mutability::Mutable,
                    &binding.span,
                )?;
            }
            MimirKernelStmt::Assign { target, value } => {
                let (id, index) = match target {
                    AssignTarget::Var(id) => (*id, None),
                    AssignTarget::Index { array, index } => (*array, Some(index)),
                };
                let (ty, access) = self.lookup(id, span)?;
                require(
                    access == Mutability::Mutable,
                    span,
                    "assignment to immutable binding",
                )?;
                let target_ty = match (ty, index) {
                    (Ty::Scalar(t), None) => t,
                    (Ty::Array(t), Some(i)) => {
                        require(
                            self.expr(i)?.is_integer(),
                            &i.span,
                            "array index must be integer",
                        )?;
                        t
                    }
                    _ => return Err(error(span.clone(), "invalid assignment target")),
                };
                require(
                    self.expr(value)? == target_ty,
                    &value.span,
                    "assignment type mismatch",
                )?;
            }
            MimirKernelStmt::RangeFor {
                binding,
                start,
                end,
                step,
                body,
            } => {
                let ty = self.expr(start)?;
                require(
                    ty.is_integer() && self.expr(end)? == ty,
                    span,
                    "range bounds must have the same integer type",
                )?;
                if let Some(step) = step {
                    require(
                        self.expr(step)? == ty,
                        &step.span,
                        "range step type mismatch",
                    )?;
                    require(
                        !matches!(
                            step.expr,
                            MimirExpr::Literal(Literal::Int32(0) | Literal::Uint32(0))
                        ),
                        &step.span,
                        "range step must be nonzero",
                    )?;
                }
                let outer = self.vars.clone();
                self.bind(
                    binding.id,
                    Ty::Scalar(ty),
                    Mutability::Constant,
                    &binding.span,
                )?;
                let result = self.block(body);
                self.vars = outer;
                result?;
            }
            MimirKernelStmt::If {
                condition,
                then_branch,
                else_branch,
            } => {
                require(
                    self.expr(condition)? == PrimitiveTy::Bool,
                    &condition.span,
                    "condition must be bool",
                )?;
                self.block(then_branch)?;
                if let Some(e_branch) = else_branch {
                    self.block(e_branch)?;
                }
            }
            MimirKernelStmt::Block(body) => self.block(body)?,
            MimirKernelStmt::ReturnValue(value) => {
                let ty = self.expr(value)?;
                require(self.returns == Some(ty), span, "return type mismatch")?;
            }
            MimirKernelStmt::Return => {
                require(
                    self.returns.is_none(),
                    span,
                    "device function must return a value",
                )?;
            }
            MimirKernelStmt::Syncthreads => {}
        }
        Ok(())
    }
    fn expr(&mut self, e: &mut RichMimirExpr) -> Check<PrimitiveTy> {
        let span = &e.span;
        match &mut e.expr {
            MimirExpr::TileLoad { view, index } => {
                let (ty, _) = self.lookup(*view, span)?;
                let Ty::Tile(element) = ty else {
                    return Err(error(span.clone(), "expected memory tile"));
                };
                for e in index.iter_mut() {
                    require(
                        self.expr(e)? == PrimitiveTy::Uint32,
                        &e.span,
                        "tile coordinates must be u32",
                    )?;
                }
                Ok(element)
            }
            MimirExpr::Call {
                arguments,
                parameters,
                returns,
                ..
            } => {
                require(
                    arguments.len() == parameters.len(),
                    span,
                    "device argument count mismatch",
                )?;
                for (arg, parameter) in arguments.iter_mut().zip(parameters.iter()) {
                    match parameter {
                        KernelParamTy::Scalar(t) => {
                            require(
                                self.expr(arg)? == *t,
                                &arg.span,
                                "device argument type mismatch",
                            )?;
                        }
                        KernelParamTy::Buffer { element, access } => {
                            let MimirExpr::Var(id) = arg.expr else {
                                return Err(error(arg.span.clone(), "expected buffer argument"));
                            };
                            let (ty, actual) = self.lookup(id, &arg.span)?;
                            require(
                                ty == Ty::Array(*element),
                                &arg.span,
                                "buffer element mismatch",
                            )?;
                            require(
                                *access != Mutability::Mutable || actual == Mutability::Mutable,
                                &arg.span,
                                "cannot promote buffer permissions",
                            )?;
                        }
                    }
                }
                Ok(*returns)
            }
            MimirExpr::Literal(l) => Ok(l.ty()),
            MimirExpr::Var(id) => match self.lookup(*id, span)?.0 {
                Ty::Scalar(t) => Ok(t),
                _ => Err(error(span.clone(), "array is not a scalar value")),
            },
            MimirExpr::Index { array, index } => {
                require(
                    self.expr(index)?.is_integer(),
                    &index.span,
                    "array index must be integer",
                )?;
                match self.lookup(*array, span)?.0 {
                    Ty::Array(t) => Ok(t),
                    _ => Err(error(span.clone(), "indexing a scalar")),
                }
            }
            MimirExpr::Builtin { .. } => Ok(PrimitiveTy::Uint32),
            MimirExpr::BinOp(b) => {
                binary(&b.op, self.expr(&mut b.lhs)?, self.expr(&mut b.rhs)?, span)
            }
            MimirExpr::Unary(u) => unary(&u.op, self.expr(&mut u.expr)?, span),
            MimirExpr::Cast { value, to } => {
                self.expr(value)?;
                Ok(*to)
            }
            MimirExpr::ConstExpr(c) => self.const_expr(c),
            MimirExpr::MathIntrinsic(i) => intrinsic(i, |e| self.expr(e), span),
        }
    }

    fn const_expr(&mut self, e: &mut RichConstExpr) -> Check<PrimitiveTy> {
        match &mut e.expr {
            ConstExpr::Literal(l) => Ok(l.ty()),
            ConstExpr::Generic(id) => {
                require(
                    (id.0 as usize) < self.generics,
                    &e.span,
                    "unknown const generic",
                )?;
                Ok(PrimitiveTy::Uint32)
            }
            ConstExpr::BinOp(b) => binary(
                &b.op,
                self.const_expr(&mut b.lhs)?,
                self.const_expr(&mut b.rhs)?,
                &e.span,
            ),
            ConstExpr::UnOp(u) => unary(&u.op, self.const_expr(&mut u.expr)?, &e.span),
            ConstExpr::Cast { value, to } => {
                self.const_expr(value)?;
                Ok(*to)
            }
            ConstExpr::MathIntrinsic(i) => intrinsic(i, |e| self.const_expr(e), &e.span),
        }
    }
}
fn require(ok: bool, span: &Span, message: &str) -> Check<()> {
    if ok {
        Ok(())
    } else {
        Err(error(span.clone(), message))
    }
}

fn binary(op: &MimirBinOp, lhs: PrimitiveTy, rhs: PrimitiveTy, span: &Span) -> Check<PrimitiveTy> {
    use MimirBinOp::*;
    require(lhs == rhs, span, "binary operand type mismatch")?;
    match op {
        And | Or => {
            require(
                lhs == PrimitiveTy::Bool,
                span,
                "logical operands must be bool",
            )?;
            Ok(PrimitiveTy::Bool)
        }
        Eq | Ne => Ok(PrimitiveTy::Bool),
        Lt | Lte | Gt | Gte => {
            require(
                lhs.is_numeric(),
                span,
                "comparison operands must be numeric",
            )?;
            Ok(PrimitiveTy::Bool)
        }
        _ => {
            require(
                lhs.is_numeric(),
                span,
                "arithmetic operands must be numeric",
            )?;
            Ok(lhs)
        }
    }
}

fn unary(op: &MimirUnOp, ty: PrimitiveTy, span: &Span) -> Check<PrimitiveTy> {
    require(
        match op {
            MimirUnOp::Not => ty == PrimitiveTy::Bool,
            MimirUnOp::Neg => ty == PrimitiveTy::Int32 || ty.is_float(),
        },
        span,
        "invalid unary operand",
    )?;
    Ok(ty)
}

fn intrinsic<T>(
    i: &mut Intrinsic<T>,
    mut infer: impl FnMut(&mut T) -> Check<PrimitiveTy>,
    span: &Span,
) -> Check<PrimitiveTy> {
    let (args, numeric): (&mut [T], bool) = {
        let is_numeric = i.is_numeric();
        (
            match i {
                Intrinsic::Unary(_, a) => std::slice::from_mut(a.as_mut()),
                Intrinsic::Binary(_, a) => a.as_mut(),
                Intrinsic::Ternary(_, a) => a.as_mut(),
            },
            is_numeric,
        )
    };

    let first = infer(&mut args[0])?;
    require(
        if numeric {
            first.is_numeric()
        } else {
            first == PrimitiveTy::Float32
        },
        span,
        "invalid intrinsic operand type",
    )?;
    for arg in &mut args[1..] {
        require(
            infer(arg)? == first,
            span,
            "intrinsic operand type mismatch",
        )?;
    }
    Ok(first)
}
