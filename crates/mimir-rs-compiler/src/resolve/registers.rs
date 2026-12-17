use super::*;
use mimir_ir::flat::MatrixRole;
impl Resolver {
    fn register_type(
        &self,
        id: LocalId,
        span: &std::ops::Range<usize>,
    ) -> Result<(PrimitiveTy, MatrixRole)> {
        match self.types.get(&id) {
            Some(ResolvedTy::RegTile { element, role, .. }) => Ok((*element, *role)),
            _ => Err(self.error(span, "expected register tile")),
        }
    }
    pub(super) fn reg_tile(
        &mut self,
        e: &syntax::Expr,
    ) -> Result<Option<(RegTileExpr, PrimitiveTy, MatrixRole)>> {
        use MatrixRole::*;
        if let E::Path(path) = &e.kind {
            if path.len() == 1 {
                if let Some(id) = self.names.get(&path[0]).copied() {
                    if let Some(ResolvedTy::RegTile { element, role, .. }) =
                        self.types.get(&id).copied()
                    {
                        return Ok(Some((RegTileExpr::Alias(id), element, role)));
                    }
                }
            }
        }
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        let explicit = match &callee.kind {
            E::Field(receiver, method) => {
                if let Some((capability, method)) = mimir_ir::engines::matrix_intrinsic(method) {
                    let id = self.local(receiver)?;
                    if !matches!(self.types.get(&id), Some(ResolvedTy::Capability(kind)) if *kind == capability)
                    {
                        return Err(self.error(
                            &e.span,
                            &format!("expected a {capability:?} capability witness"),
                        ));
                    }
                    Some((id, capability, method.input))
                } else {
                    None
                }
            }
            _ => None,
        };
        use mimir_ir::operations::{MATMUL_ADD, OperandType};
        if explicit.is_some()
            || matches!(&callee.kind, E::Path(path) if path.as_slice() == [MATMUL_ADD.name])
        {
            if args.len() != MATMUL_ADD.arity() {
                return Err(self.error(&e.span, MATMUL_ADD.arity_error));
            }
            let a = self.local(&args[0])?;
            let b = self.local(&args[1])?;
            let accumulator = self.local(&args[2])?;
            let a_ty = self.register_type(a, &e.span)?;
            let b_ty = self.register_type(b, &e.span)?;
            let acc_ty = self.register_type(accumulator, &e.span)?;
            let tile = |(element, role): (PrimitiveTy, MatrixRole)| OperandType::RegisterTile {
                element: element.into(),
                role,
            };
            MATMUL_ADD
                .check(&[tile(a_ty), tile(b_ty), tile(acc_ty)])
                .map_err(|error| {
                    self.error(
                        error.operand.map_or(&e.span, |index| &args[index].span),
                        error.message,
                    )
                })?;
            if explicit.is_some_and(|(_, _, element)| mimir_ir::flat::ScalarType::from(a_ty.0) != element) {
                return Err(self.error(
                    &e.span,
                    "matrix input type does not match the explicit CUDA intrinsic",
                ));
            }
            let (element, role) =
                [a_ty, b_ty, acc_ty][MATMUL_ADD.result_from.expect("matmul has a result")];
            return Ok(Some((
                RegTileExpr::MulAdd {
                    a,
                    b,
                    accumulator,
                    cuda_witness: explicit.map(|(id, capability, _)| (id, capability)),
                },
                element,
                role,
            )));
        }
        let E::Path(path) = &callee.kind else {
            return Ok(None);
        };
        let [name, method] = path.as_slice() else {
            return Ok(None);
        };
        if name != "RegTile" {
            return Ok(None);
        }
        if args.len() != 3 {
            return Err(self.error(
                &e.span,
                "register tile constructors require three arguments",
            ));
        }
        let (shape_args, role) = match method.as_str() {
            "fill" => ([&args[0], &args[1]], Accumulator),
            "load_a" => ([&args[1], &args[2]], MatrixA),
            "load_b" => ([&args[1], &args[2]], MatrixB),
            "load_acc" => ([&args[1], &args[2]], Accumulator),
            _ => return Err(self.error(&e.span, "unknown register tile constructor")),
        };
        let shape = [
            self.coordinate(shape_args[0])?,
            self.coordinate(shape_args[1])?,
        ];
        for d in &shape {
            self.constant(d.clone()).map_err(|_| {
                self.error(
                    &e.span,
                    "register tile dimensions must be specialization constants",
                )
            })?;
        }
        if method == "fill" {
            let mut value = self.expr(&args[2])?;
            Self::coerce(&mut value, PrimitiveTy::Float32);
            if self.type_of(&value)? != PrimitiveTy::Float32 {
                return Err(self.error(&e.span, "accumulator fill requires f32"));
            }
            return Ok(Some((
                RegTileExpr::Fill { shape, value },
                PrimitiveTy::Float32,
                role,
            )));
        }
        let view = self.local(&args[0])?;
        let (element, _) = self.tile_type(view, &e.span)?;
        if !matches!(
            element,
            PrimitiveTy::Float16 | PrimitiveTy::BFloat16 | PrimitiveTy::Float32
        ) || role == Accumulator && element != PrimitiveTy::Float32
        {
            return Err(self.error(
                &e.span,
                "matrix loads require f16/bf16/f32 operands or f32 accumulators",
            ));
        }
        Ok(Some((RegTileExpr::Load { shape, view }, element, role)))
    }
    pub(super) fn mat_store(&mut self, e: &syntax::Expr) -> Result<Option<MimirKernelStmt>> {
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        let E::Field(receiver, method) = &callee.kind else {
            return Ok(None);
        };
        if method != "store" {
            return Ok(None);
        }
        let tile = self.local(receiver)?;
        if !matches!(self.types.get(&tile), Some(ResolvedTy::RegTile { .. })) {
            return Ok(None);
        }
        if args.len() != 1 {
            return Err(self.error(&e.span, "accumulator store requires one destination view"));
        }
        let (element, role) = self.register_type(tile, &e.span)?;
        let view = self.local(&args[0])?;
        let (target, access) = self.tile_type(view, &e.span)?;
        if role != MatrixRole::Accumulator || element != target || access != Mutability::Mutable {
            return Err(self.error(
                &e.span,
                "matrix store requires accumulator and writable matching view",
            ));
        }
        Ok(Some(MimirKernelStmt::MatStore { tile, view }))
    }
}
