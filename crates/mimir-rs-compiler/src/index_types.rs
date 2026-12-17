//! Rust source index types, erased before the language-neutral AST/IR.
//! Unsuffixed integer literals are constrained by their uses so `let i = 0;
//! out[i]` infers usize, while explicit u32/i32 data needs a cast at an index.
use crate::{
    SourceFunction,
    syntax::{self, Expression as E, Statement as S},
};
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    Index,
    U32,
    I32,
    F32,
    F16,
    BF16,
    Bool,
}
impl Scalar {
    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "usize" => Self::Index,
            "u32" => Self::U32,
            "i32" => Self::I32,
            "f32" => Self::F32,
            "f16" | "F16" => Self::F16,
            "bf16" | "BF16" => Self::BF16,
            "bool" => Self::Bool,
            _ => return None,
        })
    }
    fn name(self) -> &'static str {
        match self {
            Self::Index => "usize",
            Self::U32 => "u32",
            Self::I32 => "i32",
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::BF16 => "bf16",
            Self::Bool => "bool",
        }
    }
    fn integer(self) -> bool {
        matches!(self, Self::Index | Self::U32 | Self::I32)
    }
}
#[derive(Clone, Copy)]
enum Spec {
    Scalar(Scalar),
    Buffer(Scalar),
    Other,
}
fn spec(t: &syn::Type) -> Spec {
    match t {
        syn::Type::Path(p) => p
            .path
            .get_ident()
            .and_then(|n| Scalar::parse(&n.to_string()))
            .map(Spec::Scalar)
            .unwrap_or(Spec::Other),
        syn::Type::Reference(r) => match r.elem.as_ref() {
            syn::Type::Slice(s) => match spec(&s.elem) {
                Spec::Scalar(t) => Spec::Buffer(t),
                _ => Spec::Other,
            },
            _ => Spec::Other,
        },
        _ => Spec::Other,
    }
}
#[derive(Clone)]
pub(crate) struct Signature {
    params: Vec<Spec>,
    returns: Spec,
}
impl Signature {
    pub(crate) fn new(f: &SourceFunction) -> Self {
        Self {
            params: f
                .sig
                .inputs
                .iter()
                .map(|a| match a {
                    syn::FnArg::Typed(a) => spec(&a.ty),
                    _ => Spec::Other,
                })
                .collect(),
            returns: match &f.sig.output {
                syn::ReturnType::Type(_, t) => spec(t),
                _ => Spec::Other,
            },
        }
    }
}
#[derive(Clone, Copy)]
enum Ty {
    Scalar(usize),
    Buffer(usize),
    Tile(usize),
    Reg(usize),
    Range(usize),
    Other,
}
struct Variable {
    parent: usize,
    kind: Option<Scalar>,
    integer: bool,
}
struct Check<'a> {
    source: &'a syntax::Parsed,
    signatures: &'a BTreeMap<String, Signature>,
    vars: Vec<Variable>,
    locals: BTreeMap<String, Ty>,
    literals: BTreeMap<(usize, usize), usize>,
    returns: Ty,
}
impl Check<'_> {
    fn error(&self, span: &std::ops::Range<usize>, message: impl std::fmt::Display) -> syn::Error {
        syn::Error::new(self.source.source_span(span), message)
    }
    fn var(&mut self, kind: Option<Scalar>, integer: bool) -> usize {
        let id = self.vars.len();
        self.vars.push(Variable {
            parent: id,
            kind,
            integer,
        });
        id
    }
    fn scalar(&mut self, s: Scalar) -> Ty {
        Ty::Scalar(self.var(Some(s), false))
    }
    fn ty(&mut self, s: Spec) -> Ty {
        match s {
            Spec::Scalar(s) => self.scalar(s),
            Spec::Buffer(s) => Ty::Buffer(self.var(Some(s), false)),
            Spec::Other => Ty::Other,
        }
    }
    fn root(&mut self, id: usize) -> usize {
        let parent = self.vars[id].parent;
        if parent != id {
            let root = self.root(parent);
            self.vars[id].parent = root;
        }
        self.vars[id].parent
    }
    fn unify(&mut self, a: Ty, b: Ty, span: &std::ops::Range<usize>) -> syn::Result<()> {
        let pair = match (a, b) {
            (Ty::Scalar(a), Ty::Scalar(b))
            | (Ty::Buffer(a), Ty::Buffer(b))
            | (Ty::Tile(a), Ty::Tile(b))
            | (Ty::Reg(a), Ty::Reg(b)) => Some((a, b)),
            _ => None,
        };
        let Some((a, b)) = pair else { return Ok(()) };
        let a = self.root(a);
        let b = self.root(b);
        if a == b {
            return Ok(());
        }
        let (ak, bk) = (self.vars[a].kind, self.vars[b].kind);
        if let (Some(a), Some(b)) = (ak, bk) {
            if a != b {
                return Err(self.error(
                    span,
                    format!(
                        "Rust source type mismatch: expected {}, found {}; use an explicit cast",
                        b.name(),
                        a.name()
                    ),
                ));
            }
        }
        let integer = self.vars[a].integer || self.vars[b].integer;
        let kind = ak.or(bk);
        if integer && kind.is_some_and(|s| !s.integer()) {
            return Err(self.error(span, "integer literal requires an integer type"));
        }
        self.vars[a].parent = b;
        self.vars[b].kind = kind;
        self.vars[b].integer = integer;
        Ok(())
    }
    fn index(&mut self, e: &syntax::Expr) -> syn::Result<Ty> {
        let ty = self.expr(e)?;
        let index = self.scalar(Scalar::Index);
        self.unify(ty,index,&e.span).map_err(|_|self.error(&e.span,"memory indices, dimensions, strides, lengths and step sizes require usize; cast numeric data with `as usize`"))?;
        Ok(ty)
    }
    fn expr(&mut self, e: &syntax::Expr) -> syn::Result<Ty> {
        Ok(match &e.kind {
            E::Literal(text) => match syn::parse_str::<syn::Lit>(text) {
                Ok(syn::Lit::Int(v)) if v.suffix().is_empty() => {
                    let id = self.var(None, true);
                    self.literals.insert((e.span.start, e.span.end), id);
                    Ty::Scalar(id)
                }
                Ok(syn::Lit::Int(v)) => Scalar::parse(v.suffix())
                    .map(|s| self.scalar(s))
                    .unwrap_or(Ty::Other),
                Ok(syn::Lit::Float(_)) => self.scalar(Scalar::F32),
                Ok(syn::Lit::Bool(_)) => self.scalar(Scalar::Bool),
                _ => Ty::Other,
            },
            E::Path(p) => match p.as_slice() {
                [name] => self.locals.get(name).copied().unwrap_or(Ty::Other),
                [name, member] if name == "usize" || name == "u32" => {
                    self.scalar(if member == "BITS" {
                        Scalar::U32
                    } else {
                        Scalar::parse(name).unwrap()
                    })
                }
                [name, _] if name == "f32" => self.scalar(Scalar::F32),
                _ => Ty::Other,
            },
            E::Paren(v) => self.expr(v)?,
            E::Cast(v, to) => {
                self.expr(v)?;
                Scalar::parse(to)
                    .map(|s| self.scalar(s))
                    .unwrap_or(Ty::Other)
            }
            E::Unary(op, v) => {
                let ty = self.expr(v)?;
                if *op == '-' {
                    if let Ty::Scalar(id) = ty {
                        let root = self.root(id);
                        if self.vars[root].kind.is_none() {
                            let signed = self.scalar(Scalar::I32);
                            self.unify(ty, signed, &v.span)?;
                        }
                    }
                }
                ty
            }
            E::Binary(op, a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                self.unify(a, b, &e.span)?;
                if matches!(
                    op.as_str(),
                    "==" | "!=" | "<" | ">" | "<=" | ">=" | "&&" | "||"
                ) {
                    self.scalar(Scalar::Bool)
                } else {
                    a
                }
            }
            E::Index(array, index) => {
                let array = self.expr(array)?;
                self.index(index)?;
                if let Ty::Buffer(t) = array {
                    Ty::Scalar(t)
                } else {
                    Ty::Other
                }
            }
            E::Field(base, _) => match &base.kind {
                E::Path(p)
                    if p.len() == 1
                        && matches!(
                            p[0].as_str(),
                            "global_id" | "thread_idx" | "block_idx" | "block_dim"
                        ) =>
                {
                    self.scalar(Scalar::Index)
                }
                _ => Ty::Other,
            },
            E::Repeat(v, n) => {
                let v = self.expr(v)?;
                self.index(n)?;
                if let Ty::Scalar(t) = v {
                    Ty::Buffer(t)
                } else {
                    Ty::Other
                }
            }
            E::Range(a, b) => {
                let a = self.expr(a)?;
                let b = self.expr(b)?;
                self.unify(a, b, &e.span)?;
                if let Ty::Scalar(t) = a {
                    Ty::Range(t)
                } else {
                    Ty::Other
                }
            }
            E::Call(callee, args) => self.call(callee, args)?,
        })
    }
    fn call(&mut self, callee: &syntax::Expr, args: &[syntax::Expr]) -> syn::Result<Ty> {
        if let E::Field(receiver, method) = &callee.kind {
            let receiver = self.expr(receiver)?;
            return Ok(match (receiver, method.as_str()) {
                (Ty::Range(t), "step_by") => {
                    for a in args {
                        self.index(a)?;
                    }
                    Ty::Range(t)
                }
                (Ty::Tile(t), "slice") => {
                    for a in args {
                        self.index(a)?;
                    }
                    Ty::Tile(t)
                }
                (Ty::Tile(t), "transpose") => Ty::Tile(t),
                (Ty::Tile(t), "load") => {
                    for a in args {
                        self.index(a)?;
                    }
                    Ty::Scalar(t)
                }
                (Ty::Tile(t), "store") => {
                    for a in args.iter().take(2) {
                        self.index(a)?;
                    }
                    if let Some(v) = args.get(2) {
                        let vty = self.expr(v)?;
                        self.unify(vty, Ty::Scalar(t), &v.span)?;
                    }
                    Ty::Other
                }
                _ => {
                    for a in args {
                        self.expr(a)?;
                    }
                    Ty::Other
                }
            });
        }
        if let E::Path(p) = &callee.kind {
            if p.len() == 2 && p[0] == "MemTile" {
                let first = args
                    .first()
                    .map(|a| self.expr(a))
                    .transpose()?
                    .unwrap_or(Ty::Other);
                let count = if p[1].starts_with("from_strided") {
                    4
                } else {
                    2
                };
                for a in args.iter().skip(1).take(count) {
                    self.index(a)?;
                }
                return Ok(if let Ty::Buffer(t) = first {
                    Ty::Tile(t)
                } else {
                    Ty::Other
                });
            }
            if p.len() == 2 && p[0] == "RegTile" {
                let start = usize::from(p[1] != "fill");
                for a in args.iter().skip(start).take(2) {
                    self.index(a)?;
                }
                return if start == 1 {
                    Ok(match args.first().map(|a| self.expr(a)).transpose()? {
                        Some(Ty::Tile(t)) => Ty::Reg(t),
                        _ => Ty::Other,
                    })
                } else {
                    if let Some(v) = args.get(2) {
                        let ty = self.expr(v)?;
                        let f32 = self.scalar(Scalar::F32);
                        self.unify(ty, f32, &v.span)?;
                    }
                    let t = self.var(Some(Scalar::F32), false);
                    Ok(Ty::Reg(t))
                };
            }
            if let [name] = p.as_slice() {
                if let Some(sig) = self.signatures.get(name).cloned() {
                    for (a, t) in args.iter().zip(sig.params) {
                        let v = self.expr(a)?;
                        let expected = self.ty(t);
                        self.unify(v, expected, &a.span)?;
                    }
                    return Ok(self.ty(sig.returns));
                }
                let mut values = vec![];
                for a in args {
                    values.push(self.expr(a)?);
                }
                if let Some(op) = mimir_ir::operations::operation(name) {
                    return Ok(op
                        .result_from
                        .and_then(|index| values.get(index).copied())
                        .unwrap_or(Ty::Other));
                }
                // Scalar intrinsics preserve their argument primitive. Detailed
                // intrinsic arity/type rules remain in the existing resolver.
                if matches!(
                    name.as_str(),
                    "min" | "max" | "clamp" | "mix" | "fma" | "pow" | "atan2"
                ) {
                    if let Some(first) = values.first().copied() {
                        for (v, a) in values.iter().zip(args).skip(1) {
                            self.unify(*v, first, &a.span)?;
                        }
                        return Ok(first);
                    }
                }
                if values.len() == 1 {
                    return Ok(values[0]);
                }
                return Ok(Ty::Other);
            }
        }
        for a in args {
            self.expr(a)?;
        }
        Ok(Ty::Other)
    }
    fn block(&mut self, body: &syntax::Block) -> syn::Result<()> {
        let outer = self.locals.clone();
        for s in body {
            match &s.kind {
                S::Let {
                    name, ty, value, ..
                } => {
                    let value = self.expr(value)?;
                    let ty = if let Some(ty) = ty {
                        if let Some(scalar) = Scalar::parse(ty) {
                            let expected = self.scalar(scalar);
                            self.unify(value, expected, &s.span)?;
                            expected
                        } else {
                            value
                        }
                    } else {
                        value
                    };
                    self.locals.insert(name.clone(), ty);
                }
                S::Assign { target, value, .. } => {
                    let target = self.expr(target)?;
                    let value_ty = self.expr(value)?;
                    self.unify(value_ty, target, &value.span)?;
                }
                S::Expression(e) => {
                    self.expr(e)?;
                }
                S::Return(Some(e)) => {
                    let value = self.expr(e)?;
                    self.unify(value, self.returns, &e.span)?;
                }
                S::For { name, range, body } => {
                    let ty = self.expr(range)?;
                    let previous = self.locals.clone();
                    if let Ty::Range(t) = ty {
                        self.locals.insert(name.clone(), Ty::Scalar(t));
                    }
                    self.block(body)?;
                    self.locals = previous;
                }
                S::If { condition, yes, no } => {
                    self.expr(condition)?;
                    self.block(yes)?;
                    if let Some(no) = no {
                        self.block(no)?;
                    }
                }
                S::Block(body) => self.block(body)?,
                S::Capability {
                    binding,
                    capable,
                    fallback,
                    ..
                } => {
                    let previous = self.locals.clone();
                    self.locals.insert(binding.clone(), Ty::Other);
                    self.block(capable)?;
                    self.locals = previous;
                    self.block(fallback)?;
                }
                S::Return(None) => {}
            }
        }
        self.locals = outer;
        Ok(())
    }
}

pub(crate) fn check(
    f: &SourceFunction,
    source: &mut syntax::Parsed,
    signatures: &BTreeMap<String, Signature>,
) -> syn::Result<()> {
    let mut check = Check {
        source,
        signatures,
        vars: vec![],
        locals: BTreeMap::new(),
        literals: BTreeMap::new(),
        returns: Ty::Other,
    };
    for g in &f.sig.generics.params {
        if let syn::GenericParam::Const(c) = g {
            let ty = check.ty(spec(&c.ty));
            check.locals.insert(c.ident.to_string(), ty);
        }
    }
    for p in &f.sig.inputs {
        if let syn::FnArg::Typed(a) = p {
            if let syn::Pat::Ident(name) = a.pat.as_ref() {
                let ty = check.ty(spec(&a.ty));
                check.locals.insert(name.ident.to_string(), ty);
            }
        }
    }
    if let syn::ReturnType::Type(_, t) = &f.sig.output {
        check.returns = check.ty(spec(t));
    }
    check.block(&source.body)?;
    let mut literals = BTreeMap::new();
    for (span, id) in check.literals.clone() {
        let root = check.root(id);
        if let Some(scalar) = check.vars[root].kind {
            literals.insert(span, scalar);
        }
    }
    drop(check);
    fn expr(e: &mut syntax::Expr, literals: &BTreeMap<(usize, usize), Scalar>) {
        if let E::Literal(text) = &mut e.kind {
            if let Some(ty @ (Scalar::Index | Scalar::U32)) =
                literals.get(&(e.span.start, e.span.end))
            {
                if let Ok(syn::Lit::Int(value)) = syn::parse_str::<syn::Lit>(text) {
                    *text = format!("{}{}", value.base10_digits(), ty.name());
                }
            }
        }
        match &mut e.kind {
            E::Paren(e) | E::Unary(_, e) | E::Cast(e, _) | E::Field(e, _) => expr(e, literals),
            E::Binary(_, a, b) | E::Index(a, b) | E::Repeat(a, b) | E::Range(a, b) => {
                expr(a, literals);
                expr(b, literals)
            }
            E::Call(c, args) => {
                expr(c, literals);
                for a in args {
                    expr(a, literals)
                }
            }
            _ => {}
        }
    }
    fn block(body: &mut syntax::Block, literals: &BTreeMap<(usize, usize), Scalar>) {
        for s in body {
            match &mut s.kind {
                S::Let { value, .. } | S::Expression(value) | S::Return(Some(value)) => {
                    expr(value, literals)
                }
                S::Assign { target, value, .. } => {
                    expr(target, literals);
                    expr(value, literals)
                }
                S::If { condition, yes, no } => {
                    expr(condition, literals);
                    block(yes, literals);
                    if let Some(no) = no {
                        block(no, literals)
                    }
                }
                S::For { range, body, .. } => {
                    expr(range, literals);
                    block(body, literals)
                }
                S::Block(body) => block(body, literals),
                S::Capability {
                    capable, fallback, ..
                } => {
                    block(capable, literals);
                    block(fallback, literals)
                }
                _ => {}
            }
        }
    }
    block(&mut source.body, &literals);
    Ok(())
}
