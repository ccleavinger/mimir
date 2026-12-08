//! Lexical name resolution and literal typing, separate from grammar parsing.
use crate::syntax::{self, Expression as E, Statement as S};
use mimir_ast::*;
use std::collections::BTreeMap;
use syn::{Ident, Lit};
type Result<T> = syn::Result<T>;
mod registers;
mod views;
/// Semantic categories remain distinct during resolution; a buffer is never
/// represented by its element's scalar type.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ResolvedTy {
    Capability(mimir_ir::flat::CapabilityKind),
    RegTile {
        element: PrimitiveTy,
        role: mimir_ir::flat::MatrixRole,
        mutable: bool,
    },
    Tile {
        element: PrimitiveTy,
        access: Mutability,
    },
    Scalar(PrimitiveTy),
    Buffer {
        element: PrimitiveTy,
        access: Mutability,
    },
}
pub(crate) struct Resolver {
    pub(crate) names: BTreeMap<String, LocalId>,
    pub(crate) generics: BTreeMap<String, ConstGenericId>,
    pub(crate) next: u32,
    pub(crate) types: BTreeMap<LocalId, ResolvedTy>,
    pub(crate) functions: BTreeMap<String, (u32, Vec<KernelParamTy>, PrimitiveTy)>,
    pub(crate) source: crate::syntax::Parsed,
}

impl Resolver {
    fn capability_kind(name: &str) -> Option<mimir_ir::flat::CapabilityKind> {
        use mimir_ir::flat::CapabilityKind::*;
        Some(match name {
            "TileCopy" => TileCopy,
            "CpAsync" => CpAsync,
            "Tma" => Tma,
            "Wmma" => Wmma,
            "MmaSync" => MmaSync,
            "Wgmma" => Wgmma,
            "Tcgen05" => Tcgen05,
            "CooperativeMatrix" => CooperativeMatrix,
            _ => return None,
        })
    }
    fn capability_statement(&mut self, e: &syntax::Expr) -> Result<Option<MimirKernelStmt>> {
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        if matches!(&callee.kind,E::Path(path) if path == &["device","unsupported"]) {
            if args.len() != 1 {
                return Err(self.error(&e.span, "unsupported requires a message"));
            }
            let E::Literal(message) = &args[0].kind else {
                return Err(self.error(&args[0].span, "unsupported requires a string literal"));
            };
            let message: syn::LitStr = syn::parse_str(message)
                .map_err(|_| self.error(&args[0].span, "expected string literal"))?;
            return Ok(Some(MimirKernelStmt::CompileError(message.value())));
        }
        if let E::Field(receiver, method) = &callee.kind {
            if method == "require" {
                if !args.is_empty() {
                    return Err(self.error(&e.span, "require takes no arguments"));
                }
                let witness = self.local(receiver)?;
                let Some(ResolvedTy::Capability(capability)) = self.types.get(&witness) else {
                    return Err(self.error(&receiver.span, "expected capability witness"));
                };
                return Ok(Some(MimirKernelStmt::RequireCapability {
                    capability: *capability,
                    witness,
                }));
            }
        }
        Ok(None)
    }
    pub(crate) fn bind(&mut self, n: &Ident) -> Binding {
        let id = LocalId(self.next);
        self.next += 1;
        self.names.insert(n.to_string(), id);
        Binding {
            id,
            name: n.to_string(),
            span: n.span().byte_range(),
        }
    }

    fn type_error(&self, e: &RichMimirExpr, message: &str) -> syn::Error {
        let spans = self
            .source
            .spans
            .iter()
            .filter(|span| {
                let bytes = span.byte_range();
                bytes.start < e.span.end && e.span.start < bytes.end
            })
            .copied()
            .collect::<Vec<_>>();
        let span = spans
            .first()
            .copied()
            .map(|first| {
                spans
                    .last()
                    .and_then(|last| first.join(*last))
                    .unwrap_or(first)
            })
            .unwrap_or_else(proc_macro2::Span::call_site);
        syn::Error::new(span, message)
    }
    fn type_of(&self, e: &RichMimirExpr) -> Result<PrimitiveTy> {
        Ok(match &e.expr {
            MimirExpr::TileLoad { view, .. } => self.tile_type(*view, &e.span)?.0,
            MimirExpr::Literal(l) => l.ty(),
            MimirExpr::Var(id) => match self.types.get(id) {
                Some(ResolvedTy::RegTile { .. }) => {
                    return Err(self.type_error(e, "register tile is not a scalar value"));
                }
                Some(ResolvedTy::Capability(_)) => {
                    return Err(self.type_error(e, "capability witness is not a scalar value"));
                }
                Some(ResolvedTy::Scalar(t)) => *t,
                Some(ResolvedTy::Tile { .. }) => {
                    return Err(self.type_error(e, "memory tile is not a scalar value"));
                }
                Some(ResolvedTy::Buffer { .. }) => {
                    return Err(self.type_error(e, "expected a scalar value, found a buffer"));
                }
                None => return Err(self.type_error(e, "unknown local type")),
            },
            MimirExpr::Index { array, .. } => match self.types.get(array) {
                Some(ResolvedTy::Buffer { element, .. }) => *element,
                _ => return Err(self.type_error(e, "indexing requires a buffer")),
            },
            MimirExpr::Cast { to, .. } => *to,
            MimirExpr::BinOp(b) => {
                if comparison(&b.op) {
                    PrimitiveTy::Bool
                } else {
                    self.type_of(&b.lhs)?
                }
            }
            MimirExpr::Unary(u) => self.type_of(&u.expr)?,
            MimirExpr::Call { returns, .. } => *returns,
            MimirExpr::MathIntrinsic(i) => match i {
                Intrinsic::Unary(_, e) => self.type_of(e)?,
                Intrinsic::Binary(_, a) => self.type_of(&a[0])?,
                Intrinsic::Ternary(_, a) => self.type_of(&a[0])?,
            },
            MimirExpr::Builtin { .. } => PrimitiveTy::Uint32,
            MimirExpr::ConstExpr(e) => constant_type(e),
        })
    }

    fn coerce(e: &mut RichMimirExpr, t: PrimitiveTy) {
        if let MimirExpr::Literal(Literal::Int32(v)) = e.expr
            && t == PrimitiveTy::Uint32
            && v >= 0
        {
            e.expr = MimirExpr::Literal(Literal::Uint32(v as u32));
        }
        if let MimirExpr::Literal(Literal::Uint32(v)) = e.expr
            && t == PrimitiveTy::Int32
        {
            e.expr = MimirExpr::Literal(Literal::Int32(v as i32));
        }
    }

    fn primitive(name: &str, span: proc_macro2::Span) -> Result<PrimitiveTy> {
        match name {
            "u32" | "usize" => Ok(PrimitiveTy::Uint32),
            "i32" => Ok(PrimitiveTy::Int32),
            "f32" => Ok(PrimitiveTy::Float32),
            "f16" | "F16" => Ok(PrimitiveTy::Float16),
            "bf16" | "BF16" => Ok(PrimitiveTy::BFloat16),
            "bool" => Ok(PrimitiveTy::Bool),
            _ => Err(syn::Error::new(
                span,
                "expected usize/u32, i32, f32, F16, BF16 or bool",
            )),
        }
    }
    fn error(&self, span: &std::ops::Range<usize>, message: &str) -> syn::Error {
        syn::Error::new(self.source.source_span(span), message)
    }
    fn named(&mut self, name: &str, span: &std::ops::Range<usize>) -> Binding {
        self.bind(&if let Some(name) = name.strip_prefix("r#") {
            Ident::new_raw(name, self.source.source_span(span))
        } else {
            Ident::new(name, self.source.source_span(span))
        })
    }
    fn local(&self, e: &syntax::Expr) -> Result<LocalId> {
        match &e.kind {
            E::Path(p) if p.len() == 1 => self
                .names
                .get(&p[0])
                .copied()
                .ok_or_else(|| self.error(&e.span, "unknown local")),
            E::Paren(e) => self.local(e),
            _ => Err(self.error(&e.span, "expected local variable")),
        }
    }
    fn binary(op: &str) -> MimirBinOp {
        match op {
            "+" => MimirBinOp::Add,
            "-" => MimirBinOp::Sub,
            "*" => MimirBinOp::Mul,
            "/" => MimirBinOp::Div,
            "%" => MimirBinOp::Mod,
            "==" => MimirBinOp::Eq,
            "!=" => MimirBinOp::Ne,
            "<" => MimirBinOp::Lt,
            "<=" => MimirBinOp::Lte,
            ">" => MimirBinOp::Gt,
            ">=" => MimirBinOp::Gte,
            "&&" => MimirBinOp::And,
            "||" => MimirBinOp::Or,
            _ => unreachable!("grammar operator"),
        }
    }
    fn expr(&mut self, e: &syntax::Expr) -> Result<RichMimirExpr> {
        let span = self.source.source_span(&e.span);
        let source = span.byte_range();
        if let Some(kind) = self.tile_load(e)? {
            return Ok(RichExpr::new(kind, source));
        }
        let kind = match &e.kind {
            E::Literal(text) => {
                let lit: syn::Lit = syn::parse_str(text).map_err(|e| syn::Error::new(span, e))?;
                MimirExpr::Literal(match lit {
                    Lit::Int(v) => match v.suffix() {
                        "i32" | "" => {
                            Literal::Int32(v.base10_parse().map_err(|e| syn::Error::new(span, e))?)
                        }
                        "u32" | "usize" => {
                            Literal::Uint32(v.base10_parse().map_err(|e| syn::Error::new(span, e))?)
                        }
                        "f32" => {
                            Literal::float(v.base10_parse().map_err(|e| syn::Error::new(span, e))?)
                        }
                        _ => return Err(self.error(&e.span, "unsupported integer type")),
                    },
                    Lit::Bool(v) => Literal::Bool(v.value),
                    Lit::Float(v) => {
                        Literal::float(v.base10_parse().map_err(|e| syn::Error::new(span, e))?)
                    }
                    _ => return Err(self.error(&e.span, "unsupported literal")),
                })
            }
            E::Path(p) => match p.as_slice() {
                [name] if name == "true" || name == "false" => {
                    MimirExpr::Literal(Literal::Bool(name == "true"))
                }
                [name] => {
                    if let Some(id) = self.generics.get(name) {
                        MimirExpr::ConstExpr(RichExpr::new(ConstExpr::Generic(*id), source.clone()))
                    } else {
                        MimirExpr::Var(
                            *self
                                .names
                                .get(name)
                                .ok_or_else(|| self.error(&e.span, "unknown local"))?,
                        )
                    }
                }
                [ty, name] if ty == "usize" || ty == "u32" => {
                    MimirExpr::Literal(Literal::Uint32(match name.as_str() {
                        "MIN" => u32::MIN,
                        "MAX" => u32::MAX,
                        "BITS" => u32::BITS,
                        _ => return Err(self.error(&e.span, "unknown unsigned index constant")),
                    }))
                }
                [ty, name] if ty == "f32" => {
                    MimirExpr::Literal(Literal::float(match name.as_str() {
                        "MIN" => f32::MIN,
                        "MAX" => f32::MAX,
                        "INFINITY" => f32::INFINITY,
                        "NEG_INFINITY" => f32::NEG_INFINITY,
                        _ => return Err(self.error(&e.span, "unknown f32 constant")),
                    }))
                }
                _ => {
                    return Err(self.error(
                        &e.span,
                        "expected local name or supported primitive constant",
                    ));
                }
            },
            E::Paren(value) => return Ok(self.expr(value)?.parenthesized()),
            E::Unary(op, value) => MimirExpr::Unary(MimirUnaryExpr::new(
                if *op == '-' {
                    MimirUnOp::Neg
                } else {
                    MimirUnOp::Not
                },
                self.expr(value)?,
            )),
            E::Binary(op, lhs, rhs) => {
                let mut lhs = self.expr(lhs)?;
                let mut rhs = self.expr(rhs)?;
                Self::coerce(&mut lhs, self.type_of(&rhs)?);
                Self::coerce(&mut rhs, self.type_of(&lhs)?);
                MimirExpr::BinOp(MimirBinOpExpr::new(lhs, Self::binary(op), rhs))
            }
            E::Cast(value, to) => {
                let value = self.expr(value)?;
                let to = Self::primitive(to, span)?;
                // The source checker has already enforced explicit usize/u32
                // conversions. Erase their identity cast so numeric
                // constants cast to usize remain valid size expressions.
                if to == PrimitiveTy::Uint32 && self.type_of(&value)? == to {
                    return Ok(value);
                }
                MimirExpr::Cast {
                    value: Box::new(value),
                    to,
                }
            }
            E::Index(array, index) => MimirExpr::Index {
                array: self.local(array)?,
                index: Box::new(self.expr(index)?),
            },
            E::Field(base, field) => {
                let E::Path(path) = &base.kind else {
                    return Err(self.error(&e.span, "expected builtin"));
                };
                let [name] = path.as_slice() else {
                    return Err(self.error(&e.span, "expected builtin"));
                };
                let builtin = match name.as_str() {
                    "global_id" => Builtin::GlobalInvocationId,
                    "thread_idx" => Builtin::ThreadIdx,
                    "block_idx" => Builtin::BlockIdx,
                    "block_dim" => Builtin::BlockDim,
                    _ => return Err(self.error(&base.span, "unknown builtin")),
                };
                let field = match field.as_str() {
                    "x" => Axis::X,
                    "y" => Axis::Y,
                    "z" => Axis::Z,
                    _ => return Err(self.error(&e.span, "expected x, y or z")),
                };
                MimirExpr::Builtin { builtin, field }
            }
            E::Call(callee, args) => {
                if let E::Field(value, method) = &callee.kind {
                    if method == "to_f32" && args.is_empty() {
                        return Ok(RichExpr::new(
                            MimirExpr::Cast {
                                value: Box::new(self.expr(value)?),
                                to: PrimitiveTy::Float32,
                            },
                            source,
                        ));
                    }
                }
                if let E::Path(path) = &callee.kind {
                    if let [ty, method] = path.as_slice() {
                        if matches!(ty.as_str(), "f16" | "F16" | "bf16" | "BF16")
                            && method == "from_f32"
                            && args.len() == 1
                        {
                            return Ok(RichExpr::new(
                                MimirExpr::Cast {
                                    value: Box::new(self.expr(&args[0])?),
                                    to: Self::primitive(ty, span)?,
                                },
                                source,
                            ));
                        }
                    }
                }
                let E::Path(path) = &callee.kind else {
                    return Err(self.error(&callee.span, "expected device function name"));
                };
                let [name] = path.as_slice() else {
                    return Err(
                        self.error(&callee.span, "device calls must use module-local names")
                    );
                };
                if let Some(intrinsic) = self.intrinsic(name, args, span)? {
                    MimirExpr::MathIntrinsic(intrinsic)
                } else {
                    let (function, parameters, returns) =
                        self.functions.get(name).cloned().ok_or_else(|| {
                            self.error(&callee.span, "unresolved device function")
                        })?;
                    let mut arguments = args
                        .iter()
                        .map(|a| self.expr(a))
                        .collect::<Result<Vec<_>>>()?;
                    for (arg, param) in arguments.iter_mut().zip(&parameters) {
                        if let KernelParamTy::Scalar(t) = param {
                            Self::coerce(arg, *t)
                        }
                    }
                    MimirExpr::Call {
                        function,
                        parameters,
                        returns,
                        arguments,
                    }
                }
            }
            _ => {
                return Err(self.error(
                    &e.span,
                    "expression is only valid in a range or shared declaration",
                ));
            }
        };
        Ok(RichExpr::new(kind, source))
    }
    fn constant(&self, e: RichMimirExpr) -> Result<RichConstExpr> {
        let expr = match e.expr {
            MimirExpr::ConstExpr(c) => return Ok(c),
            MimirExpr::Literal(l) => ConstExpr::Literal(l),
            MimirExpr::BinOp(b) => ConstExpr::BinOp(MimirBinOpExpr::new(
                self.constant(*b.lhs)?,
                b.op,
                self.constant(*b.rhs)?,
            )),
            _ => {
                return Err(syn::Error::new(
                    proc_macro2::Span::call_site(),
                    "shared length must be a constant expression",
                ));
            }
        };
        Ok(RichExpr::new(expr, e.span))
    }
    fn intrinsic(
        &mut self,
        name: &str,
        args: &[crate::syntax::Expr],
        span: proc_macro2::Span,
    ) -> Result<Option<Intrinsic<RichMimirExpr>>> {
        let arity = match name {
            "min" | "max" | "pow" | "atan2" => 2,
            "clamp" | "mix" | "fma" => 3,
            "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh"
            | "asinh" | "acosh" | "atanh" | "exp" | "log" | "exp2" | "log2" | "sqrt" | "floor"
            | "ceil" => 1,
            _ => return Ok(None),
        };
        if args.len() != arity {
            return Err(syn::Error::new(span, "intrinsic argument count mismatch"));
        }
        let mut a = args
            .iter()
            .map(|e| self.expr(e))
            .collect::<Result<Vec<_>>>()?;
        Ok(Some(match arity {
            1 => Intrinsic::Unary(
                match name {
                    "sin" => UnaryIntrinsic::Sin,
                    "cos" => UnaryIntrinsic::Cos,
                    "tan" => UnaryIntrinsic::Tan,
                    "asin" => UnaryIntrinsic::Asin,
                    "acos" => UnaryIntrinsic::Acos,
                    "atan" => UnaryIntrinsic::Atan,
                    "sinh" => UnaryIntrinsic::Sinh,
                    "cosh" => UnaryIntrinsic::Cosh,
                    "tanh" => UnaryIntrinsic::Tanh,
                    "asinh" => UnaryIntrinsic::Asinh,
                    "acosh" => UnaryIntrinsic::Acosh,
                    "atanh" => UnaryIntrinsic::Atanh,
                    "exp" => UnaryIntrinsic::Exp,
                    "log" => UnaryIntrinsic::Log,
                    "exp2" => UnaryIntrinsic::Exp2,
                    "log2" => UnaryIntrinsic::Log2,
                    "sqrt" => UnaryIntrinsic::Sqrt,
                    "floor" => UnaryIntrinsic::Floor,
                    "ceil" => UnaryIntrinsic::Ceil,
                    _ => unreachable!(),
                },
                Box::new(a.remove(0)),
            ),
            2 => Intrinsic::Binary(
                match name {
                    "min" => BinaryIntrinsic::Min,
                    "max" => BinaryIntrinsic::Max,
                    "pow" => BinaryIntrinsic::Pow,
                    _ => BinaryIntrinsic::Atan2,
                },
                Box::new([a.remove(0), a.remove(0)]),
            ),
            _ => Intrinsic::Ternary(
                match name {
                    "clamp" => TernaryIntrinsic::Clamp,
                    "mix" => TernaryIntrinsic::Mix,
                    _ => TernaryIntrinsic::Fma,
                },
                Box::new([a.remove(0), a.remove(0), a.remove(0)]),
            ),
        }))
    }

    pub(crate) fn block(&mut self, block: &syntax::Block) -> Result<MimirKernelBlock> {
        let saved = self.names.clone();
        let result = self.block_inner(block);
        self.names = saved;
        result
    }
    fn block_inner(&mut self, block: &syntax::Block) -> Result<MimirKernelBlock> {
        let mut out = vec![];
        for s in block {
            let statement = match &s.kind {
                S::Capability {
                    engine,
                    instruction,
                    binding,
                    capable,
                    fallback,
                } => {
                    if self.names.contains_key(engine) {
                        return Err(
                            self.error(&s.span, "capability queries require the builtin engine")
                        );
                    }
                    let capability = Self::capability_kind(instruction)
                        .ok_or_else(|| self.error(&s.span, "unknown instruction capability"))?;
                    if engine
                        != if capability.is_copy() {
                            "copy_engine"
                        } else {
                            "matrix_engine"
                        }
                    {
                        return Err(self.error(
                            &s.span,
                            "instruction capability queried from the wrong engine",
                        ));
                    }
                    let outer = self.names.clone();
                    let witness = self.named(binding, &s.span);
                    self.types
                        .insert(witness.id, ResolvedTy::Capability(capability));
                    let capable = self.block(capable)?;
                    self.names = outer;
                    let fallback = self.block(fallback)?;
                    MimirKernelStmt::Capability {
                        capability,
                        witness,
                        capable,
                        fallback,
                    }
                }
                S::Let {
                    shared,
                    mutable,
                    name,
                    ty,
                    value,
                } => {
                    if *shared {
                        let E::Repeat(initial, length) = &value.kind else {
                            return Err(self.error(
                                &value.span,
                                "shared allocation requires [literal; length]",
                            ));
                        };
                        let initial = self.expr(initial)?;
                        let element = self.type_of(&initial)?;
                        let length = self.expr(length)?;
                        let length = self.constant(length)?;
                        let binding = self.named(name, &s.span);
                        self.types.insert(
                            binding.id,
                            ResolvedTy::Buffer {
                                element,
                                access: Mutability::Mutable,
                            },
                        );
                        MimirKernelStmt::SharedMem {
                            binding,
                            element,
                            length,
                        }
                    } else if let E::Path(path) = &value.kind
                        && path.len() == 1
                        && let Some(id) = self.names.get(&path[0]).copied()
                        && let Some(ResolvedTy::Capability(capability)) =
                            self.types.get(&id).copied()
                    {
                        if *mutable || ty.is_some() {
                            return Err(self.error(
                                &s.span,
                                "witness aliases use immutable inferred bindings",
                            ));
                        }
                        let binding = self.named(name, &s.span);
                        self.types
                            .insert(binding.id, ResolvedTy::Capability(capability));
                        MimirKernelStmt::CapabilityAlias {
                            binding,
                            capability,
                            source: id,
                        }
                    } else if let Some((value, element, role)) = self.reg_tile(value)? {
                        if ty.is_some() {
                            return Err(self.error(&s.span, "register tiles use inferred bindings"));
                        }
                        let binding = self.named(name, &s.span);
                        self.types.insert(
                            binding.id,
                            ResolvedTy::RegTile {
                                element,
                                role,
                                mutable: *mutable,
                            },
                        );
                        MimirKernelStmt::RegTile {
                            binding,
                            declaration: Some(if *mutable {
                                Mutability::Mutable
                            } else {
                                Mutability::Constant
                            }),
                            element,
                            role,
                            value,
                        }
                    } else if let Some((view, element, access)) = self.mem_view(value)? {
                        if ty.is_some() {
                            return Err(
                                self.error(&s.span, "tile view bindings use inferred types")
                            );
                        }
                        if *mutable {
                            return Err(self.error(
                                &s.span,
                                "tile view metadata is immutable; create a new view instead",
                            ));
                        }
                        let binding = self.named(name, &s.span);
                        self.types
                            .insert(binding.id, ResolvedTy::Tile { element, access });
                        MimirKernelStmt::MemTile {
                            binding,
                            element,
                            access,
                            view,
                        }
                    } else {
                        let mut value = self.expr(value)?;
                        let ty = if let Some(ty) = ty {
                            Self::primitive(ty, self.source.source_span(&s.span))?
                        } else {
                            self.type_of(&value)?
                        };
                        Self::coerce(&mut value, ty);
                        let binding = self.named(name, &s.span);
                        self.types.insert(binding.id, ResolvedTy::Scalar(ty));
                        MimirKernelStmt::Let {
                            binding,
                            ty,
                            mutability: if *mutable {
                                Mutability::Mutable
                            } else {
                                Mutability::Constant
                            },
                            value,
                        }
                    }
                }
                S::Assign { target, op, value } => {
                    if let E::Path(path) = &target.kind
                        && path.len() == 1
                        && let Some(&id) = self.names.get(&path[0])
                        && let Some(ResolvedTy::RegTile {
                            element: expected_element,
                            role: expected_role,
                            mutable,
                        }) = self.types.get(&id).copied()
                    {
                        if !mutable {
                            return Err(self.error(
                                &target.span,
                                "cannot assign to an immutable register tile",
                            ));
                        }
                        let Some((value, element, role)) = self.reg_tile(value)? else {
                            return Err(self.error(&s.span, "expected a register tile expression"));
                        };
                        if op != "=" {
                            return Err(
                                self.error(&s.span, "register tiles require plain assignment")
                            );
                        }
                        if element != expected_element || role != expected_role {
                            return Err(self.error(
                                &s.span,
                                "register tile assignment must preserve its element type and role",
                            ));
                        }
                        out.push(RichKernelStmt::new(
                            MimirKernelStmt::RegTile {
                                binding: Binding {
                                    id,
                                    name: path[0].clone(),
                                    span: self.source.source_span(&target.span).byte_range(),
                                },
                                declaration: None,
                                element,
                                role,
                                value,
                            },
                            self.source.source_span(&s.span).byte_range(),
                        ));
                        continue;
                    }
                    let assignment = if let E::Index(array, index) = &target.kind {
                        AssignTarget::Index {
                            array: self.local(array)?,
                            index: self.expr(index)?,
                        }
                    } else {
                        AssignTarget::Var(self.local(target)?)
                    };
                    if let AssignTarget::Index { array, .. } = &assignment {
                        if matches!(
                            self.types.get(array),
                            Some(ResolvedTy::Buffer {
                                access: Mutability::Constant,
                                ..
                            })
                        ) {
                            return Err(
                                self.error(&target.span, "cannot write through a read-only buffer")
                            );
                        }
                    }
                    let mut value = self.expr(value)?;
                    let lhs = self.expr(target)?;
                    Self::coerce(&mut value, self.type_of(&lhs)?);
                    if op != "=" {
                        value = RichExpr::new(
                            MimirExpr::BinOp(MimirBinOpExpr::new(
                                lhs,
                                Self::binary(&op[..1]),
                                value,
                            )),
                            self.source.source_span(&s.span).byte_range(),
                        )
                    }
                    MimirKernelStmt::Assign {
                        target: assignment,
                        value,
                    }
                }
                S::Return(value) => {
                    if let Some(value) = value {
                        MimirKernelStmt::ReturnValue(self.expr(value)?)
                    } else {
                        MimirKernelStmt::Return
                    }
                }
                S::Block(body) => MimirKernelStmt::Block(self.block(body)?),
                S::If { condition, yes, no } => MimirKernelStmt::If {
                    condition: self.expr(condition)?,
                    then_branch: self.block(yes)?,
                    else_branch: no.as_ref().map(|b| self.block(b)).transpose()?,
                },
                S::For { name, range, body } => {
                    let mut range = range;
                    let mut step = None;
                    if let E::Call(callee, args) = &range.kind
                        && let E::Field(receiver, method) = &callee.kind
                        && method == "step_by"
                        && args.len() == 1
                    {
                        step = Some(self.expr(&args[0])?);
                        range = receiver;
                    }
                    while let E::Paren(inner) = &range.kind {
                        range = inner
                    }
                    let E::Range(start, end) = &range.kind else {
                        return Err(self.error(
                            &range.span,
                            "expected exclusive range, optionally with step_by",
                        ));
                    };
                    let mut start = self.expr(start)?;
                    let end = self.expr(end)?;
                    Self::coerce(&mut start, self.type_of(&end)?);
                    // Rust step_by takes usize even for signed ranges. The
                    // existing signed counter consumes a representable i32
                    // increment; source checking has already checked usize.
                    if self.type_of(&end)? == PrimitiveTy::Int32 {
                        if let Some(value) = step.take() {
                            let span = value.span.clone();
                            step = Some(RichExpr::new(
                                MimirExpr::Cast {
                                    value: Box::new(value),
                                    to: PrimitiveTy::Int32,
                                },
                                span,
                            ));
                        }
                    }
                    let saved = self.names.clone();
                    let binding = self.named(name, &s.span);
                    self.types
                        .insert(binding.id, ResolvedTy::Scalar(self.type_of(&end)?));
                    let body = self.block(body);
                    self.names = saved;
                    MimirKernelStmt::RangeFor {
                        binding,
                        start,
                        end,
                        step,
                        body: body?,
                    }
                }
                S::Expression(e) => {
                    if let Some(statement) = self.capability_statement(e)? {
                        statement
                    } else if let Some(store) = self.mat_store(e)? {
                        store
                    } else if let Some(copy) = self.tile_copy(e)? {
                        copy
                    } else if let Some(store) = self.tile_store(e)? {
                        store
                    } else {
                        match &e.kind {
                            E::Call(callee, args)
                                if args.is_empty()
                                    && matches!(&callee.kind,E::Path(p) if p.len()==1&&(p[0]=="syncthreads"||p[0]=="__syncthreads")) =>
                            {
                                MimirKernelStmt::Syncthreads
                            }
                            _ => return Err(self.error(&e.span, "unsupported kernel statement")),
                        }
                    }
                }
            };
            out.push(RichKernelStmt::new(
                statement,
                self.source.source_span(&s.span).byte_range(),
            ));
        }
        Ok(out)
    }
}

fn comparison(op: &MimirBinOp) -> bool {
    matches!(
        op,
        MimirBinOp::Eq
            | MimirBinOp::Ne
            | MimirBinOp::Lt
            | MimirBinOp::Lte
            | MimirBinOp::Gt
            | MimirBinOp::Gte
            | MimirBinOp::And
            | MimirBinOp::Or
    )
}
fn constant_type(e: &RichConstExpr) -> PrimitiveTy {
    match &e.expr {
        ConstExpr::Literal(l) => l.ty(),
        ConstExpr::Generic(_) => PrimitiveTy::Uint32,
        ConstExpr::Cast { to, .. } => *to,
        ConstExpr::BinOp(b) => {
            if comparison(&b.op) {
                PrimitiveTy::Bool
            } else {
                constant_type(&b.lhs)
            }
        }
        ConstExpr::UnOp(u) => constant_type(&u.expr),
        ConstExpr::MathIntrinsic(i) => match i {
            Intrinsic::Unary(_, e) => constant_type(e),
            Intrinsic::Binary(_, args) => constant_type(&args[0]),
            Intrinsic::Ternary(_, args) => constant_type(&args[0]),
        },
    }
}
