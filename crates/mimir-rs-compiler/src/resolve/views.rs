use super::*;
use mimir_ir::flat::TileLayout;
impl Resolver {
    pub(super) fn tile_type(
        &self,
        id: LocalId,
        span: &std::ops::Range<usize>,
    ) -> Result<(PrimitiveTy, Mutability)> {
        match self.types.get(&id) {
            Some(ResolvedTy::Tile { element, access }) => Ok((*element, *access)),
            _ => Err(self.error(span, "expected memory tile")),
        }
    }
    pub(super) fn coordinate(&mut self, e: &syntax::Expr) -> Result<RichMimirExpr> {
        let mut value = self.expr(e)?;
        Self::coerce(&mut value, PrimitiveTy::Uint32);
        if self.type_of(&value)? != PrimitiveTy::Uint32 {
            return Err(self.error(&e.span, "tile coordinates and metadata must be u32"));
        }
        Ok(value)
    }
    pub(super) fn mem_view(
        &mut self,
        e: &syntax::Expr,
    ) -> Result<Option<(MemTileExpr, PrimitiveTy, Mutability)>> {
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        if let E::Path(path) = &callee.kind {
            if let [name, method] = path.as_slice() {
                if name != "MemTile" {
                    return Ok(None);
                }
                let writable = method.ends_with("_mut");
                let strided = matches!(method.as_str(), "from_strided" | "from_strided_mut");
                if !strided && !matches!(method.as_str(), "from_slice" | "from_slice_mut") {
                    return Err(self.error(&callee.span, "unknown memory tile constructor"));
                }
                if args.len() != if strided { 5 } else { 4 } {
                    return Err(self.error(&e.span, "tile constructor argument count mismatch"));
                }
                let buffer = self.local(&args[0])?;
                let Some(ResolvedTy::Buffer { element, access }) = self.types.get(&buffer).copied()
                else {
                    return Err(self.error(&args[0].span, "memory tile requires a buffer"));
                };
                if writable && access != Mutability::Mutable {
                    return Err(self.error(
                        &args[0].span,
                        "cannot create a writable tile from a read-only buffer",
                    ));
                }
                let access = if writable {
                    Mutability::Mutable
                } else {
                    Mutability::Constant
                };
                let shape = [self.coordinate(&args[1])?, self.coordinate(&args[2])?];
                let (strides, layout) = if strided {
                    (
                        [self.coordinate(&args[3])?, self.coordinate(&args[4])?],
                        TileLayout::Strided,
                    )
                } else {
                    let one = RichExpr::new(MimirExpr::Literal(Literal::Uint32(1)), e.span.clone());
                    match &args[3].kind {
                        E::Path(p) if p == &["Layout", "RowMajor"] => ([shape[1].clone(), one], TileLayout::RowMajor),
                        E::Path(p) if p == &["Layout", "ColMajor"] => ([one, shape[0].clone()], TileLayout::ColMajor),
                        _ => return Err(self.error(&args[3].span, "expected Layout::RowMajor or Layout::ColMajor; use from_strided for explicit strides")),
                    }
                };
                return Ok(Some((
                    MemTileExpr::FromBuffer {
                        buffer,
                        shape,
                        strides,
                        layout,
                    },
                    element,
                    access,
                )));
            }
        }
        if let E::Field(receiver, method) = &callee.kind {
            if !matches!(method.as_str(), "slice" | "transpose") {
                return Ok(None);
            }
            let view = self.local(receiver)?;
            let (element, access) = self.tile_type(view, &receiver.span)?;
            let value = match method.as_str() {
                "slice" if args.len() == 4 => MemTileExpr::Slice {
                    view,
                    origin: [self.coordinate(&args[0])?, self.coordinate(&args[1])?],
                    shape: [self.coordinate(&args[2])?, self.coordinate(&args[3])?],
                },
                "transpose" if args.is_empty() => MemTileExpr::Transpose { view },
                _ => return Err(self.error(&e.span, "tile view argument count mismatch")),
            };
            return Ok(Some((value, element, access)));
        }
        Ok(None)
    }
    pub(super) fn tile_load(&mut self, e: &syntax::Expr) -> Result<Option<MimirExpr>> {
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        let E::Field(receiver, method) = &callee.kind else {
            return Ok(None);
        };
        if method != "load" {
            return Ok(None);
        }
        let view = self.local(receiver)?;
        self.tile_type(view, &receiver.span)?;
        if args.len() != 2 {
            return Err(self.error(&e.span, "tile load requires row and column"));
        }
        Ok(Some(MimirExpr::TileLoad {
            view,
            index: Box::new([self.coordinate(&args[0])?, self.coordinate(&args[1])?]),
        }))
    }
    pub(super) fn tile_copy(&mut self, e: &syntax::Expr) -> Result<Option<MimirKernelStmt>> {
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        use mimir_ir::operations::{OperandType, TILE_COPY};
        if !matches!(&callee.kind, E::Path(path) if path.as_slice() == [TILE_COPY.name]) {
            return Ok(None);
        }
        if args.len() != TILE_COPY.arity() {
            return Err(self.error(&e.span, TILE_COPY.arity_error));
        }
        let source = self.local(&args[0])?;
        let destination = self.local(&args[1])?;
        let tile = |id, span| -> Result<OperandType> {
            let (element, access) = self.tile_type(id, span)?;
            Ok(OperandType::MemoryTile {
                element: element.into(),
                access: if access == Mutability::Mutable {
                    mimir_ir::flat::Access::ReadWrite
                } else {
                    mimir_ir::flat::Access::Read
                },
                space: None,
            })
        };
        TILE_COPY
            .check(&[
                tile(source, &args[0].span)?,
                tile(destination, &args[1].span)?,
            ])
            .map_err(|error| {
                self.error(
                    error.operand.map_or(&e.span, |index| &args[index].span),
                    error.message,
                )
            })?;
        Ok(Some(MimirKernelStmt::TileCopy {
            source,
            destination,
        }))
    }
    pub(super) fn tile_store(&mut self, e: &syntax::Expr) -> Result<Option<MimirKernelStmt>> {
        let E::Call(callee, args) = &e.kind else {
            return Ok(None);
        };
        let E::Field(receiver, method) = &callee.kind else {
            return Ok(None);
        };
        if method != "store" {
            return Ok(None);
        }
        let view = self.local(receiver)?;
        let (element, access) = self.tile_type(view, &receiver.span)?;
        if access != Mutability::Mutable {
            return Err(self.error(&receiver.span, "cannot write through a read-only tile"));
        }
        if args.len() != 3 {
            return Err(self.error(&e.span, "tile store requires row, column and value"));
        }
        let index = [self.coordinate(&args[0])?, self.coordinate(&args[1])?];
        let mut value = self.expr(&args[2])?;
        Self::coerce(&mut value, element);
        Ok(Some(MimirKernelStmt::TileStore { view, index, value }))
    }
}
