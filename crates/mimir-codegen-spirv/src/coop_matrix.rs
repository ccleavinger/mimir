//! KHR subgroup matrices. Selection uses enabled, exact operation properties;
//! view metadata remains non-owning until native load/store emission.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MatrixValue {
    pub shape: [u32; 2],
    pub element: ScalarType,
    pub role: MatrixRole,
}

#[derive(Clone)]
struct View {
    buffer: Operand,
    shape: [Operand; 2],
    strides: [Operand; 2],
    offset: Vec<(Operand, Operand)>,
}

#[derive(Default)]
pub(super) struct NativePlan {
    pub tiles: BTreeMap<ValueId, MatrixValue>,
    definitions: BTreeMap<ValueId, ValueOp>,
    constants: BTreeMap<ConstantId, u32>,
    types: BTreeMap<ValueId, Type>,
}

impl NativePlan {
    fn error(message: &str) -> CompileError {
        CompileError(message.into())
    }

    fn literal(&self, o: Operand, depth: usize) -> Option<u32> {
        if depth > 64 {
            return None;
        }
        match o {
            Operand::Literal(Literal::U32(n)) => Some(n),
            Operand::Constant(id) => self.constants.get(&id).copied(),
            Operand::Value(id) => match self.definitions.get(&id)? {
                ValueOp::Copy(a) => self.literal(*a, depth + 1),
                ValueOp::Binary { op, lhs, rhs } => {
                    let a = self.literal(*lhs, depth + 1)?;
                    let b = self.literal(*rhs, depth + 1)?;
                    match op {
                        BinaryOp::Add => a.checked_add(b),
                        BinaryOp::Sub => a.checked_sub(b),
                        BinaryOp::Mul => a.checked_mul(b),
                        BinaryOp::Div => a.checked_div(b),
                        BinaryOp::Rem => a.checked_rem(b),
                        _ => None,
                    }
                }
                _ => None,
            },
            _ => None,
        }
    }

    fn view(&self, o: Operand, depth: usize) -> Option<View> {
        if depth > 64 {
            return None;
        }

        let Operand::Value(id) = o else { return None };

        match self.definitions.get(&id)? {
            ValueOp::MemTile {
                buffer,
                shape,
                strides,
                ..
            } => Some(View {
                buffer: *buffer,
                shape: *shape,
                strides: *strides,
                offset: vec![],
            }),
            ValueOp::TileSlice {
                view,
                origin,
                shape,
            } => {
                let mut v = self.view(*view, depth + 1)?;
                v.offset.extend(origin.iter().copied().zip(v.strides));
                v.shape = *shape;
                Some(v)
            }
            ValueOp::TileTranspose { view } => {
                let mut v = self.view(*view, depth + 1)?;
                v.shape.swap(0, 1);
                v.strides.swap(0, 1);
                Some(v)
            }
            ValueOp::Copy(source) => self.view(*source, depth + 1),
            _ => None,
        }
    }

    fn layout(&self, v: &View) -> Option<(u32, Operand)> {
        if self.literal(v.strides[1], 0) == Some(1) {
            Some((0, v.strides[0]))
        } else if self.literal(v.strides[0], 0) == Some(1) {
            Some((1, v.strides[1]))
        } else {
            None
        }
    }

    fn multiple(&self, o: Operand, divisor: u32, depth: usize) -> bool {
        if divisor == 1 {
            return true;
        }
        if depth > 64 {
            return false;
        }
        if let Some(n) = self.literal(o, 0) {
            return n % divisor == 0;
        }

        let Operand::Value(id) = o else { return false };

        match self.definitions.get(&id) {
            Some(ValueOp::Copy(a)) => self.multiple(*a, divisor, depth + 1),
            Some(ValueOp::Binary {
                op: BinaryOp::Mul,
                lhs,
                rhs,
            }) => {
                self.multiple(*lhs, divisor, depth + 1) || self.multiple(*rhs, divisor, depth + 1)
            }
            Some(ValueOp::Binary {
                op: BinaryOp::Add,
                lhs,
                rhs,
            }) => {
                self.multiple(*lhs, divisor, depth + 1) && self.multiple(*rhs, divisor, depth + 1)
            }
            _ => false,
        }
    }

    fn matrix(&mut self, o: Operand, depth: usize) -> Result<MatrixValue> {
        if depth > 64 {
            return Err(Self::error("matrix definition nesting is too deep"));
        }
        let Operand::Value(id) = o else {
            return Err(Self::error("expected matrix SSA value"));
        };
        if let Some(v) = self.tiles.get(&id) {
            return Ok(*v);
        }
        let Some(Type::RegTile { element, role }) = self.types.get(&id).copied() else {
            return Err(Self::error("expected matrix type"));
        };

        let op = self
            .definitions
            .get(&id)
            .cloned()
            .ok_or_else(|| Self::error("missing matrix definition"))?;

        let shape = match op {
            ValueOp::MatFill { shape, .. } | ValueOp::MatLoad { shape, .. } => {
                let r = self.literal(shape[0], 0).ok_or_else(|| {
                    Self::error("matrix dimensions must resolve to specialization constants")
                })?;
                let c = self.literal(shape[1], 0).ok_or_else(|| {
                    Self::error("matrix dimensions must resolve to specialization constants")
                })?;
                if r == 0 || c == 0 || r.checked_mul(c).is_none() {
                    return Err(Self::error(
                        "matrix dimensions must be positive and element count must fit u32",
                    ));
                }
                [r, c]
            }
            ValueOp::Copy(source) => self.matrix(source, depth + 1)?.shape,
            ValueOp::MatMulAdd { a, b, accumulator } => {
                let a = self.matrix(a, depth + 1)?;
                let b = self.matrix(b, depth + 1)?;
                let c = self.matrix(accumulator, depth + 1)?;
                if a.shape[1] != b.shape[0] || c.shape != [a.shape[0], b.shape[1]] {
                    return Err(Self::error(
                        "matrix multiply dimensions must be A[M,K], B[K,N], accumulator[M,N]",
                    ));
                }
                c.shape
            }
            _ => return Err(Self::error("invalid matrix definition")),
        };

        let value = MatrixValue {
            shape,
            element,
            role,
        };
        self.tiles.insert(id, value);

        Ok(value)
    }
}

/// Whether this complete kernel matrix graph can use the enabled KHR path.
/// Unsupported types, shapes, memory layouts, and launch scopes retain scalar
/// emulation. Device helper bodies participate through the existing inliner.
pub fn uses_native_matrices(
    module: &ValidatedModule,
    spec: &SpecializedKernel,
    workgroup: [u32; 3],
    options: &CompileOptions,
) -> Result<bool> {
    if options.cooperative_matrices.is_empty() || !module.uses_reg_tiles(spec.kernel_index) {
        return Ok(false);
    }

    if !spec.functions.is_empty() {
        let m = inline::inline(module, spec)?;
        let s = m
            .specialize_kernel(0, &[])
            .map_err(|e| CompileError(e.to_string()))?;

        return uses_native_matrices(&m, &s, workgroup, options);
    }

    if select(module, spec, workgroup, options)?.is_none() {
        return Ok(false);
    }
    let lowered = module
        .lower_mem_tiles_for_matrices(spec.kernel_index, &spec.constant_values)
        .map_err(|error| CompileError(error.to_string()))?;
    let Some(lowered) = lowered else {
        return Ok(false);
    };
    let spec = lowered
        .specialize_kernel(0, &spec.constant_values)
        .map_err(|error| CompileError(error.to_string()))?;
    Ok(select(&lowered, &spec, workgroup, options)?.is_some())
}
pub(super) fn select(
    module: &ValidatedModule,
    spec: &SpecializedKernel,
    workgroup: [u32; 3],
    options: &CompileOptions,
) -> Result<Option<NativePlan>> {
    let count = workgroup
        .into_iter()
        .try_fold(1u32, |a, b| a.checked_mul(b));

    if options.subgroup_size == 0
        || workgroup[0] % options.subgroup_size != 0
        || count.is_none_or(|n| n == 0 || n % options.subgroup_size != 0)
        || options.cooperative_matrices.is_empty()
    {
        return Ok(None);
    }

    let r = &module.module().kernels[spec.kernel_index].routine;
    if !subgroup_matrices_are_uniform(r) {
        return Ok(None);
    }
    let mut p = NativePlan {
        constants: spec.kernel.constants.clone(),
        ..Default::default()
    };

    for v in &r.header.variables {
        if let Variable::Value { id, ty } = v {
            p.types.insert(*id, *ty);
        }
    }
    for (id, shape) in
        matrix_argument_shapes(r, &p.constants).map_err(|error| CompileError(error.to_string()))?
    {
        if let Type::RegTile { element, role } = p.types[&id] {
            p.tiles.insert(
                id,
                MatrixValue {
                    shape,
                    element,
                    role,
                },
            );
        }
    }
    for i in r.body.blocks.iter().flat_map(|b| &b.instructions) {
        if let Instruction::Value { result, op } = i {
            p.definitions.insert(*result, op.clone());
        }
    }

    let ids: Vec<_> = p
        .types
        .iter()
        .filter_map(|(id, t)| matches!(t, Type::RegTile { .. }).then_some(*id))
        .collect();

    if ids.is_empty() {
        return Ok(None);
    }

    for id in ids {
        p.matrix(Operand::Value(id), 0)?;
    }

    for v in p.tiles.values() {
        if v.element == ScalarType::F16 && !options.cooperative_f16
            || v.element == ScalarType::BF16 && !options.cooperative_bf16
        {
            return Ok(None);
        }
        let supported = options.cooperative_matrices.iter().any(|t| match v.role {
            MatrixRole::MatrixA => t.a == v.element && v.shape == [t.m, t.k],
            MatrixRole::MatrixB => t.b == v.element && v.shape == [t.k, t.n],
            MatrixRole::Accumulator => {
                t.accumulator == v.element && t.result == v.element && v.shape == [t.m, t.n]
            }
        });
        if !supported {
            return Ok(None);
        }
    }

    for i in r.body.blocks.iter().flat_map(|b| &b.instructions) {
        let access = match i {
            Instruction::Value {
                result,
                op: ValueOp::MatLoad { view, .. },
            } => Some((Operand::Value(*result), *view, false)),
            Instruction::MatStore { tile, view } => Some((*tile, *view, true)),
            Instruction::Value {
                op: ValueOp::MatMulAdd { a, b, accumulator },
                ..
            } => {
                let a = p.matrix(*a, 0)?;
                let b = p.matrix(*b, 0)?;
                let c = p.matrix(*accumulator, 0)?;

                if !options.cooperative_matrices.iter().any(|t| {
                    t.m == c.shape[0]
                        && t.n == c.shape[1]
                        && t.k == a.shape[1]
                        && t.a == a.element
                        && t.b == b.element
                        && t.accumulator == c.element
                        && t.result == c.element
                }) {
                    return Ok(None);
                }

                None
            }
            _ => None,
        };

        if let Some((tile, view, store)) = access {
            let tile = p.matrix(tile, 0)?;
            let Some(v) = p.view(view, 0) else {
                return Ok(None);
            };

            for axis in 0..2 {
                if p.literal(v.shape[axis], 0)
                    .is_some_and(|n| n != tile.shape[axis])
                {
                    return Err(NativePlan::error(
                        "matrix and memory tile shapes must match",
                    ));
                }
            }

            let Some((layout, stride)) = p.layout(&v) else {
                return Ok(None);
            };

            let width = tile.shape[if layout == 0 { 1 } else { 0 }];
            let bytes = tile.element.storage_bytes() as u32;
            let alignment = 16.min(width.saturating_mul(bytes)) / bytes;

            // Base storage alignment and u32 wraparound preserve these
            // divisibility proofs for power-of-two requirements only.
            if !alignment.is_power_of_two()
                || !p.multiple(stride, alignment, 0)
                || !v
                    .offset
                    .iter()
                    .all(|(a, b)| p.multiple(*a, alignment, 0) || p.multiple(*b, alignment, 0))
            {
                return Ok(None);
            }

            if store && p.literal(stride, 0) == Some(0) {
                return Ok(None);
            }

            let space = match v.buffer {
                Operand::Parameter(id) => {
                    r.header
                        .parameters
                        .iter()
                        .find(|a| a.id == id)
                        .and_then(|a| {
                            if let Type::Buffer { space, .. } = a.ty {
                                Some(space)
                            } else {
                                None
                            }
                        })
                }
                Operand::Storage(id) => r.header.variables.iter().find_map(|v| {
                    if let Variable::Storage {
                        id: other, space, ..
                    } = v
                    {
                        (*other == id).then_some(*space)
                    } else {
                        None
                    }
                }),
                _ => None,
            };

            // Initial native path uses real 16-bit memory elements. Packed-word
            // buffers need alignment/stride adaptation and retain scalar fallback.
            if tile.element.is_low_precision()
                && !space.is_some_and(|s| options.low_precision.native_storage(tile.element, s))
            {
                return Ok(None);
            }
        }
    }

    Ok(Some(p))
}

impl Compiler {
    pub(super) fn matrix_type(&mut self, value: coop_matrix::MatrixValue) -> u32 {
        if let Some((_, ty)) = self.matrix_types.iter().find(|(v, _)| *v == value) {
            return *ty;
        }

        let component = if value.element.is_low_precision() {
            self.narrow_float(value.element)
        } else {
            self.ty(value.element)
        };

        let scope = self.literal(Literal::U32(Scope::Subgroup as u32));
        let rows = self.literal(Literal::U32(value.shape[0]));
        let cols = self.literal(Literal::U32(value.shape[1]));
        let usage = self.literal(Literal::U32(match value.role {
            MatrixRole::MatrixA => 0,
            MatrixRole::MatrixB => 1,
            MatrixRole::Accumulator => 2,
        }));

        let ty = self
            .b
            .type_cooperative_matrix_khr(component, scope, rows, cols, usage);
        self.matrix_types.push((value, ty));

        ty
    }

    fn matrix_pointer(&mut self, view: Operand) -> Result<(u32, u32, u32)> {
        let v = self
            .matrices
            .view(view, 0)
            .ok_or_else(|| NativePlan::error("unsupported native matrix view"))?;
        let (layout, stride) = self
            .matrices
            .layout(&v)
            .ok_or_else(|| NativePlan::error("unsupported native matrix strides"))?;
        let stride = self.operand(stride).0;
        let t = self.ty(ScalarType::U32);

        let mut offset = self.literal(Literal::U32(0));
        for (coordinate, step) in v.offset {
            let a = self.operand(coordinate).0;
            let b = self.operand(step).0;
            let term = build(self.b.i_mul(t, None, a, b))?;
            offset = build(self.b.i_add(t, None, offset, term))?;
        }

        // Native eligibility guarantees an unpacked memory element. Build an
        // array-element pointer using the same physical type as scalar loads.
        let (buffer, bt) = self.operand(v.buffer);
        let Type::Buffer { element, space, .. } = bt else {
            return Err(NativePlan::error("expected matrix backing buffer"));
        };

        let mt = self.memory_type(element, space);
        let ptr = self.b.type_pointer(None, storage_class(space), mt);
        let indices = if space == AddressSpace::Global {
            vec![self.literal(Literal::U32(0)), offset]
        } else {
            vec![offset]
        };

        let ptr = build(self.b.access_chain(ptr, None, buffer, indices))?;
        let layout = self.literal(Literal::U32(layout));

        Ok((ptr, layout, stride))
    }

    pub(super) fn matrix_instruction(&mut self, i: &Instruction) -> Result<bool> {
        match i {
            Instruction::Value {
                op:
                    ValueOp::MemTile { .. } | ValueOp::TileSlice { .. } | ValueOp::TileTranspose { .. },
                ..
            } => return Ok(true),
            Instruction::Value { result, op } if self.matrices.tiles.contains_key(result) => {
                let id = self.values[result].0;
                let ty = self.matrix_type(self.matrices.tiles[result]);

                match op {
                    ValueOp::MatFill { value, .. } => {
                        let value = self.operand(*value).0;
                        build(self.b.composite_construct(ty, Some(id), [value]))?;
                    }
                    ValueOp::MatLoad { view, .. } => {
                        let (ptr, layout, stride) = self.matrix_pointer(*view)?;
                        build(self.b.cooperative_matrix_load_khr(
                            ty,
                            Some(id),
                            ptr,
                            layout,
                            Some(stride),
                            Some(MemoryAccess::NON_PRIVATE_POINTER),
                            [],
                        ))?;
                    }
                    ValueOp::MatMulAdd { a, b, accumulator } => {
                        let a = self.operand(*a).0;
                        let b = self.operand(*b).0;
                        let c = self.operand(*accumulator).0;

                        build(
                            self.b
                                .cooperative_matrix_mul_add_khr(ty, Some(id), a, b, c, None),
                        )?;
                    }
                    ValueOp::Copy(source) => {
                        let value = self.operand(*source).0;

                        build(self.b.copy_object(ty, Some(id), value))?;
                    }
                    _ => return Err(NativePlan::error("unsupported native matrix operation")),
                }
                return Ok(true);
            }
            Instruction::MatStore { tile, view } => {
                let value = self.operand(*tile).0;
                let (ptr, layout, stride) = self.matrix_pointer(*view)?;

                build(self.b.cooperative_matrix_store_khr(
                    ptr,
                    value,
                    layout,
                    Some(stride),
                    Some(MemoryAccess::NON_PRIVATE_POINTER),
                    [],
                ))?;

                return Ok(true);
            }
            _ => {}
        }
        Ok(false)
    }
}
